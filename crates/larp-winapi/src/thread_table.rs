//! Thread objects: the runtime behind `CreateThread` and its handle.
//!
//! A thread is a [`std::thread`] whose entry installs the Windows thread
//! environment before the title's entry point runs: a TEB
//! ([`larp_win64::teb::install_thread`], which also runs the images'
//! `DLL_THREAD_ATTACH` callbacks and, when it drops, `DLL_THREAD_DETACH`) and
//! the SEH alternate signal stack
//! ([`larp_win64::seh::install_for_thread`]).
//!
//! Thread handles are ids into [`crate::foundation`]'s table like event
//! handles, so `WaitForSingleObject` waits on the thread's exit event and
//! `CloseHandle` releases the handle. The exit event is manual-reset and set
//! once the entry point has returned (or `ExitThread` ran), after the TEB is
//! gone, so a waiter that wakes sees the final exit code and every
//! `DLL_THREAD_DETACH` callback has finished.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, Weak};

use crate::Win32::Foundation::HANDLE;
use crate::foundation::{Event, Object, make_handle};
use crate::threading::ThreadStartRoutine;

/// `STILL_ACTIVE`: the exit code of a thread that has not exited.
pub const STILL_ACTIVE: u32 = 259;
/// `CREATE_SUSPENDED`: start the thread with a suspend count of one.
pub const CREATE_SUSPENDED: u32 = 4;
/// `GetCurrentThread`'s pseudo handle.
pub const CURRENT_THREAD: isize = -2;
/// The stack of a thread created with size 0 (Windows gives 1 MiB).
const DEFAULT_STACK: usize = 1 << 20;
/// The smallest stack we give a thread.
const MIN_STACK: usize = 64 << 10;
/// The exit code recorded when the entry point unwinds (a Rust panic):
/// `STATUS_STACK_BUFFER_OVERRUN`, what a Windows fail-fast reports.
const UNHANDLED_EXCEPTION: u32 = 0xC000_0409;

/// One thread, behind its handle.
pub struct ThreadObject {
    /// The Windows thread id: the TEB's client id (the Linux tid).
    id: AtomicU32,
    /// `STILL_ACTIVE` until the entry point returns or `ExitThread` runs.
    exit_code: Mutex<u32>,
    /// Signalled (manual reset) once the thread has exited.
    exited: Arc<Event>,
    /// The suspend count: nonzero keeps the thread before its entry point.
    suspend_count: Mutex<u32>,
    suspend_changed: Condvar,
    /// Whether the exit code is final and the exit event set.
    signalled: std::sync::atomic::AtomicBool,
    /// The std thread, detached when the last handle closes.
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// Live threads by id, for calls given a thread id rather than a handle.
/// Weak: the handle table and the thread itself own the object.
fn registry() -> &'static Mutex<HashMap<u32, Weak<ThreadObject>>> {
    static REGISTRY: std::sync::OnceLock<Mutex<HashMap<u32, Weak<ThreadObject>>>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The live thread with this id, if any.
pub fn thread_by_id(id: u32) -> Option<Arc<ThreadObject>> {
    registry()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(&id)?
        .upgrade()
}

impl ThreadObject {
    fn new(suspended: bool) -> Arc<Self> {
        Arc::new(Self {
            id: AtomicU32::new(0),
            exit_code: Mutex::new(STILL_ACTIVE),
            exited: Event::new(true, false),
            suspend_count: Mutex::new(u32::from(suspended)),
            suspend_changed: Condvar::new(),
            signalled: std::sync::atomic::AtomicBool::new(false),
            join: Mutex::new(None),
        })
    }

    /// The thread id (0 until the thread has installed its TEB).
    pub fn id(&self) -> u32 {
        self.id.load(Ordering::Acquire)
    }

    /// The exit code: `STILL_ACTIVE` while the thread runs.
    pub fn exit_code(&self) -> u32 {
        *self
            .exit_code
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// Waits up to `milliseconds` (`u32::MAX` forever) for the thread to
    /// exit; returns whether it has.
    pub fn wait(&self, milliseconds: u32) -> bool {
        self.exited.wait(milliseconds)
    }

    /// Records the final exit code and sets the exit event, once.
    fn signal_exit(&self, code: u32) {
        if self.signalled.swap(true, Ordering::SeqCst) {
            return;
        }
        *self
            .exit_code
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = code;
        self.exited.set();
    }

    /// Blocks while the suspend count is nonzero. The count is rechecked
    /// after every wakeup, so a `SuspendThread` racing a `ResumeThread`
    /// keeps the thread blocked.
    fn wait_until_resumed(&self) {
        let mut count = self
            .suspend_count
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        while *count > 0 {
            count = self
                .suspend_changed
                .wait(count)
                .unwrap_or_else(|error| error.into_inner());
        }
    }

    /// `ResumeThread`: decrements the suspend count and returns the previous
    /// one (0 when the thread was not suspended).
    pub fn resume(&self) -> u32 {
        let mut count = self
            .suspend_count
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = *count;
        if previous > 0 {
            *count = previous - 1;
            if previous == 1 {
                self.suspend_changed.notify_all();
            }
        }
        previous
    }

    /// `SuspendThread`: increments the suspend count and returns the
    /// previous one.
    pub fn suspend(&self) -> u32 {
        let mut count = self
            .suspend_count
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = *count;
        *count = previous.saturating_add(1);
        previous
    }
}

impl Drop for ThreadObject {
    fn drop(&mut self) {
        let id = self.id.load(Ordering::Acquire);
        if id == 0 {
            return;
        }
        let mut table = registry().lock().unwrap_or_else(|error| error.into_inner());
        // Only remove our own entry: a later thread may have reused the id.
        if table.get(&id).is_some_and(|weak| weak.upgrade().is_none()) {
            table.remove(&id);
        }
    }
}

/// The thread a handle names: the current-thread pseudo handle, a handle from
/// the table, or a live thread's id passed as a handle.
pub fn thread_or_current(handle: HANDLE) -> Option<Arc<ThreadObject>> {
    if handle as isize == CURRENT_THREAD {
        return current_object();
    }
    if let Some(thread) = crate::foundation::thread(handle) {
        return Some(thread);
    }
    thread_by_id(handle as usize as u32)
}

/// The thread object of the calling thread, if it was created here.
fn current_object() -> Option<Arc<ThreadObject>> {
    CURRENT.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|current| Arc::clone(&current.object))
    })
}

/// The calling thread's Windows id: its TEB's client id when one is
/// installed, else a stable stand-in.
pub fn current_thread_id() -> u32 {
    let teb = larp_win64::teb::current_teb();
    if !teb.is_null() {
        // SAFETY: a TEB installed on this thread is alive until it is
        // uninstalled.
        return unsafe { (*teb).client_id_thread as u32 };
    }
    fallback_thread_id()
}

/// A stable per-thread number when there is no TEB: the std thread id,
/// hashed (std does not expose the tid).
fn fallback_thread_id() -> u32 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    hasher.finish() as u32
}

/// A raw pointer handed to another thread (the title's entry parameter).
struct SendPtr(*mut c_void);

// SAFETY: the pointer is the entry point's parameter, handed to the new
// thread; what it points at is the title's responsibility, as on Windows.
unsafe impl Send for SendPtr {}

/// This thread's runtime state, reachable from `ExitThread`.
struct Current {
    object: Arc<ThreadObject>,
    environment: Environment,
}

thread_local! {
    static CURRENT: RefCell<Option<Current>> = const { RefCell::new(None) };
}

/// The Windows thread environment a created thread runs with.
struct Environment {
    teb: Option<larp_win64::teb::ThreadEnvironment>,
    seh: Option<larp_win64::seh::AltStack>,
}

impl Environment {
    fn install() -> Self {
        Self {
            teb: larp_win64::teb::install_thread().ok(),
            seh: larp_win64::seh::install_for_thread().ok(),
        }
    }

    fn id(&self) -> u32 {
        match &self.teb {
            // SAFETY: the TEB is installed on this thread and alive while
            // the environment is.
            Some(environment) => unsafe { (*environment.teb()).client_id_thread as u32 },
            None => fallback_thread_id(),
        }
    }

    /// Takes the environment down: the TEB first (its drop runs the images'
    /// `DLL_THREAD_DETACH` callbacks), then the SEH alt-stack.
    fn leave(&mut self) {
        drop(self.teb.take());
        drop(self.seh.take());
    }
}

/// Creates a thread running `start(parameter)` under a Windows thread
/// environment; returns its handle and id (the TEB's).
pub fn spawn(
    stack_size: usize,
    start: ThreadStartRoutine,
    parameter: *mut c_void,
    flags: u32,
) -> Option<(HANDLE, u32)> {
    let object = ThreadObject::new(flags & CREATE_SUSPENDED != 0);
    let (id_sender, id_receiver) = std::sync::mpsc::channel();
    let thread_object = Arc::clone(&object);
    let parameter = SendPtr(parameter);
    let stack_size = match stack_size {
        0 => DEFAULT_STACK,
        size => size.max(MIN_STACK),
    };
    let join = std::thread::Builder::new()
        .stack_size(stack_size)
        .spawn(move || thread_body(thread_object, start, parameter, id_sender))
        .ok()?;
    *object
        .join
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = Some(join);
    // The thread publishes its id once its TEB is installed and before it
    // runs the entry point (or waits out `CREATE_SUSPENDED`), so this
    // returns promptly even for a suspended thread.
    let id = id_receiver.recv().unwrap_or(0);
    object.id.store(id, Ordering::Release);
    if id != 0 {
        registry()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(id, Arc::downgrade(&object));
    }
    Some((make_handle(Object::Thread(object)), id))
}

/// The new thread: install the environment, publish the id, wait out a
/// suspended start, run the entry point, then record its exit code.
fn thread_body(
    object: Arc<ThreadObject>,
    start: ThreadStartRoutine,
    parameter: SendPtr,
    id_sender: Sender<u32>,
) {
    // From here on, however the body leaves (return, `ExitThread`, panic),
    // the exit code is recorded and the exit event set: a waiter never
    // hangs.
    let guard = ExitGuard {
        object: Arc::clone(&object),
        code: Cell::new(None),
    };
    let environment = Environment::install();
    let id = environment.id();
    CURRENT.with(|slot| {
        *slot.borrow_mut() = Some(Current {
            object: Arc::clone(&object),
            environment,
        });
    });
    let _ = id_sender.send(id);
    object.wait_until_resumed();
    guard.code.set(run_with_exit_target(start, parameter));
}

/// Runs the entry point with an `ExitThread` target installed; returns its
/// code, or `None` when the thread left through `ExitThread` (the code is
/// already recorded).
///
/// `ExitThread` cannot use `pthread_exit` here: glibc's forced unwind for it
/// is caught by the Rust thread wrapper's panic catch, which glibc then
/// reports as "exception not rethrown" (and may abort the process). Jumping
/// back to this frame instead leaves the std thread normally, so its TLS
/// destructors still run, and it never unwinds through title frames.
#[inline(never)]
fn run_with_exit_target(start: ThreadStartRoutine, parameter: SendPtr) -> Option<u32> {
    let mut buffer = JmpBuf::zeroed();
    // SAFETY: `_setjmp` saves the calling context in `buffer`, which lives on
    // this frame until the function returns; `ExitThread`'s `longjmp`
    // restores it exactly once and this function then returns normally.
    let jumped = unsafe { _setjmp(&mut buffer) };
    if jumped != 0 {
        EXIT_TARGET.with(|target| target.set(std::ptr::null_mut()));
        return None;
    }
    EXIT_TARGET.with(|target| target.set(&mut buffer));
    // SAFETY: `CreateThread`'s caller passes a thread entry point of this ABI
    // with a parameter it owns.
    let code = unsafe { start(parameter.0) };
    EXIT_TARGET.with(|target| target.set(std::ptr::null_mut()));
    Some(code)
}

/// Records the exit code (or the unhandled-exception code) when the entry
/// point leaves, however it leaves.
struct ExitGuard {
    object: Arc<ThreadObject>,
    code: Cell<Option<u32>>,
}

impl Drop for ExitGuard {
    fn drop(&mut self) {
        // The environment goes before the exit event is set; `ExitThread`
        // may already have done both (then this is a no-op).
        let current = CURRENT.with(|slot| slot.borrow_mut().take());
        if let Some(mut current) = current {
            current.environment.leave();
        }
        self.object
            .signal_exit(self.code.take().unwrap_or(UNHANDLED_EXCEPTION));
    }
}

/// Ends the calling thread's Windows environment: detaches static TLS
/// (running `DLL_THREAD_DETACH` callbacks) and signals the exit event with
/// `code`. Does nothing when the environment is already gone.
pub fn finish(code: u32) {
    let current = CURRENT.with(|slot| slot.borrow_mut().take());
    let Some(mut current) = current else {
        return;
    };
    current.environment.leave();
    current.object.signal_exit(code);
}

/// `ExitThread`: records `code`, tears the environment down and ends the
/// calling thread without unwinding.
pub fn exit_thread(code: u32) -> ! {
    finish(code);
    let target = EXIT_TARGET.with(|target| target.get());
    if !target.is_null() {
        // SAFETY: the target is the live `_setjmp` buffer of this thread's
        // entry (`run_with_exit_target`); this frame and the title frames
        // below it are abandoned, as `ExitThread` abandons them on Windows.
        unsafe { longjmp(target, 1) }
    }
    // A thread not created here has no target: end it the POSIX way.
    // SAFETY: ends the calling thread; glibc runs its cleanup handlers and
    // TLS destructors.
    unsafe { pthread_exit(code as usize as *mut c_void) }
}

/// `jmp_buf` on glibc x86-64: a `__jmp_buf_tag` (eight saved registers, the
/// signal-mask flag and the mask).
#[repr(C, align(16))]
struct JmpBuf([u8; 200]);

impl JmpBuf {
    fn zeroed() -> Self {
        Self([0; 200])
    }
}

thread_local! {
    /// The `_setjmp` target `ExitThread` jumps back to, on this thread.
    static EXIT_TARGET: Cell<*mut JmpBuf> = const { Cell::new(std::ptr::null_mut()) };
}

unsafe extern "C" {
    fn _setjmp(env: *mut JmpBuf) -> i32;
    fn longjmp(env: *mut JmpBuf, value: i32) -> !;
    fn pthread_exit(retval: *mut c_void) -> !;
}
