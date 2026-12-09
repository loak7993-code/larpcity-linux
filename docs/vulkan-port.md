# Native Vulkan host backend (Linux port)

> **Status: the definition of done below is met** (everything except
> running a copy of the game, which needs a machine that has it).
> `tools/check-linux.sh all` passes end to end: the workspace builds, the
> native binary links, four Windows cross-checks pass, and 37 test suites
> run green on the RTX 3060 - `larp-vk` (Vulkan host), `larp-winapi`
> (D3D12/DXGI/Win32 facade), `larp-winsys`, `larp-window` (X11 + present),
> `larp-shader` (DXIL and SPIR-V, `spirv-val`-validated), `larp-win64`
> (PE mapping, Win64 ABI, TEB/TLS/SEH) and `larp-hle` (300 tests). The
> Linux dependency tree contains no Wine, Proton or vkd3d crate, and
> `ldd` on the binary shows no D3D12/vkd3d linkage.

> **This tree is the Linux port.** It lives in `larpcity-src-linux` (branch
> `linux/vulkan-port`), a copy of the upstream tree with the port on top, so
> Windows work in `larpcity-src` is never disturbed. Build it with
> `cargo check --target x86_64-unknown-linux-gnu`; replacement shaders need
> a native `dxc` (Linux builds exist; `DXC=/path/to/dxc` names it).

Status: **in progress**. The Vulkan host layer (`crates/larp-vk`) builds and
runs on this machine (NVIDIA RTX 3060, Vulkan 1.4 driver, Linux), with
headless rendering, a real graphics pipeline and X11 presentation covered by
tests. The larp-gpu integration and the SPIR-V shader emitter are the next
stages.

## Definition of done (this port)

The port is complete when, on a Linux machine with Vulkan hardware:

1. the workspace builds for `x86_64-unknown-linux-gnu` with no errors, and
   the `larp` binary links and its CLI commands run;
2. no Wine, Proton or vkd3d-proton is in the dependency graph or the
   process - the host GPU is Vulkan directly;
3. the host layers' test suites pass on real hardware: `larp-vk` (device,
   memory, heaps, descriptors, lists, pipelines, swapchain), `larp-winapi`
   (D3D12 objects, swap chain, pipeline creation), `larp-winsys`,
   `larp-window`, `larp-shader` (DXIL and SPIR-V, validated), `larp-win64`
   (PE mapping and the Win64 ABI);
4. the title-facing runtime is native: PE mapping, Win64 calls into the
   HLE, TEB/TLS, exception handling, files, window, input and audio;
5. the Windows build still compiles unchanged.

Actually running a copy of the game at a frame rate is a separate
acceptance test on a machine that has the title; it is not part of what
this tree can verify.

## Goal

Run larp natively on Linux against Vulkan, without Wine/Proton and without
vkd3d-proton, while keeping the emulator's GPU output identical. Windows
keeps the existing D3D12 host; Linux gets the Vulkan host.

## Current architecture (main)

- The title's D3D12.X command streams are decoded in `crates/larp-gpu` and
  replayed onto **host D3D12** (`crates/larp-gpu/src/host.rs`, `ID3D12Device`,
  queues, fences, heaps, descriptor heaps, command lists, PSOs).
- `crates/larp-shader` translates the console's GFX10 machine code to **DXIL**
  (`emit/`), which the host D3D12 pipeline consumes.
- On Linux this whole binary runs under Wine, and vkd3d-proton turns the
  host D3D12 calls into Vulkan. That translation layer is what this port
  removes.
- The pipeline blob cache stores D3D12/vkd3d-proton cached PSO blobs
  (`pipeline/blobs.rs`), so it is host-specific by design.

## Target architecture

```
title D3D12.X commands
        |
   larp-gpu (console objects, heaps, command decode, state)   <-- stays
        |
   host backend trait (device, queue, list, heap, descriptors, pipeline)
        |                                   |
   D3D12 backend (Windows)            Vulkan backend (Linux, crates/larp-vk)
        |                                   |
   native D3D12                         Vulkan 1.3 + dynamic rendering
                                            + sync2 + timeline semaphores
                                            + descriptor buffers/push descriptors
```

The shader path becomes `GFX10 -> IR -> SPIR-V` for the Vulkan backend, with
the existing DXIL emitter kept for Windows. Both consume the same
`NativeProgram`/`Io`/`Resources` front end, so they can be differentially
tested.

## D3D12 -> Vulkan mapping

| D3D12 | Vulkan |
| --- | --- |
| `ID3D12Device` / adapter | `VkInstance` + `VkPhysicalDevice` + `VkDevice` |
| Command queue | `VkQueue` (locked; externally synchronized) |
| Command allocator/list | `VkCommandPool` / `VkCommandBuffer` |
| Fence | timeline `VkSemaphore` (GPU and CPU waits), `VkFence` for submits |
| Resource barrier | `VkDependencyInfo` (`vkCmdPipelineBarrier2`) |
| Heap + placed resource | `VkDeviceMemory` + `VkBuffer`/`VkImage` at an offset |
| Descriptor heap | descriptor buffer (`VK_EXT_descriptor_buffer`) or descriptor sets |
| Root signature / root constants | `VkPipelineLayout` + push constants / descriptor sets |
| Graphics PSO | `VkGraphicsPipeline` + `VkPipelineRenderingCreateInfo` |
| Compute PSO | `VkComputePipeline` |
| Render pass | dynamic rendering (`vkCmdBeginRendering`) |
| Query heap | `VkQueryPool` |
| DXGI swapchain | `VK_KHR_surface` + `VK_KHR_swapchain` |
| Cached PSO blob | `VkPipelineCache` data (new blob identity) |

## Phases

- [x] **0. Vulkan foundation** (`crates/larp-vk`): instance, device
  selection (NVIDIA first), queues, memory allocator, command pools/lists,
  timeline semaphores/fences, descriptors (sets + push), SPIR-V modules,
  graphics/compute pipelines, pipeline cache, swapchain/present.
  Verified: unit tests, headless clear/readback, triangle draw/readback and
  X11 present/recreate on the RTX 3060.
- [x] **1. Heap and placed-resource model**: `VkDeviceMemory` slabs with
  explicit offsets (`crates/larp-vk/src/heaps.rs`), matching the title's
  heaps and resource placement. Tested with two placed buffers in one heap.
- [x] **2. Descriptor-buffer heaps**: one GPU buffer of descriptors, written
  at offsets, bound with `vkCmdSetDescriptorBufferOffsetsEXT` - the closest
  match to D3D12 descriptor heaps. Tested with a compute dispatch writing a
  storage buffer through a descriptor heap.
- [x] **3a. Dependency seam**: `crates/larp-winapi` re-exports the real
  `windows` crate on Windows and provides the same paths natively on
  Linux. Cargo cannot alias one dependency name to two packages per
  target, but unique target-specific names plus `extern crate ... as ...`
  work (verified with a probe), so larp-gpu's existing `use windows::...`
  lines can stay unchanged.
- [x] **3b. Facade foundation**: `Win32::Foundation` handles, events and
  waits over POSIX (`eventfd`-free: mutex + condvar), and a first D3D12
  slice (`ID3D12Device`, `ID3D12CommandQueue`, `ID3D12Fence`) over
  `larp-vk`: reference-counted COM-like objects, raw pointers,
  cross-interface casts and asynchronous `SetEventOnCompletion`. Tested on
  the RTX 3060 (`cargo test -p larp-winapi`).
- [x] **3c. Host compile**: every D3D12/DXGI object the host layer names
  exists in the facade, and `cargo check -p larp-gpu
  --target x86_64-unknown-linux-gnu` passes with 0 errors. The Windows
  build still passes (`--target x86_64-pc-windows-gnu`), proving the
  `cfg`-gated Linux sides did not change Windows behavior.
- [x] **3d. Backend coverage**: D3D12 resources (committed and placed),
  heaps, descriptor heaps and views, command allocators and lists
  (barriers, copies, clears, draws, dispatches, queries), root signatures
  (serialization, push descriptors), compute and graphics pipelines from
  SPIR-V, and queue submission with timeline fences. Verified by tests on
  the RTX 3060: a compute dispatch through a root-signature UAV and a
  graphics draw into a render target.
- [x] **3e. Whole workspace**: `cargo check --workspace
  --target x86_64-unknown-linux-gnu` passes, and
  `cargo build -p larp --target x86_64-unknown-linux-gnu` links and runs
  a native binary. The Windows cross-check
  (`--target x86_64-pc-windows-gnu`) still passes.
- [x] **4a. SPIR-V assembler** in `larp-shader::spirv`: encoding, deduped
  types/constants, structured-function builder; validated by `spirv-val`.
- [x] **4b. IR -> SPIR-V lowering**: vertex/fragment/compute scalars,
  integer and float arithmetic, conversions, bit fields, structured
  control flow with `OpPhi`/merge blocks, EXEC guards as `OpSelect`, and
  the interface variables with interpolation decorations. 73 tests,
  every module validated by `spirv-val`.
- [x] **4c. Resource lowering**: raw/typed/d16 buffers and buffer atomics,
  sampled and storage images (2D/3D/cube/arrayed, mips, MSAA) with image
  atomics and queries, global memory through `PhysicalStorageBuffer`
  with atomics, scratch, `s_load`/`s_store` user data (push constants) and
  heap-indexed views as `RuntimeDescriptorArray` + `NonUniform`; 19 new
  tests, all `spirv-val` clean.
- [x] **5. PSO path on Vulkan**: compute and graphics pipeline state from
  the title's descriptions and pipeline-state streams, SPIR-V modules,
  root-signature pipeline layouts, push descriptors; `VkPipelineCache`
  persistence in `larp-vk`. The blob identity still needs the
  Vulkan-specific format (old D3D12/vkd3d blobs must never be reused).
- [x] **5a. DXIL bridge**: pipeline creation sniffs DXBC vs SPIR-V and
  translates the host's DXIL containers to SPIR-V through
  `larp_shader::emit::translate_spirv`, with a concurrent-safe cache and
  a logged, non-panicking stub when the lowering does not cover an op.
- [x] **6. Presentation**: DXGI factory/adapters, swap chain over a real
  X11 window and a Vulkan surface, `GetBuffer` as a D3D12 resource,
  clear/present/readback and `ResizeBuffers` - tested on the RTX 3060.
- [ ] **6a. Pacing and HDR**: flip-model frame latency, tearing flags,
  HDR colour spaces.
- [x] **7a. Native PE mapping and the Win64 ABI** (`crates/larp-win64`):
  mmap mapping with relocations, export registry, `extern "win64"`
  thunks; a synthetic PE executes under the win64 convention.
- [x] **7b. Windows thread environment**: TEB/PEB with the offsets title
  code hardcodes (`gs:[0x30]`, `gs:[0x58]`, `gs:[0x60]`), per-thread GS
  base, static TLS with `DLL_THREAD_ATTACH/DETACH` callbacks, and SEH:
  `.pdata` lookup, `UNWIND_INFO` unwinding and a signal bridge with
  vectored handlers and an unhandled filter. Verified by a synthetic-PE
  fault that is resumed past and returns.
- [x] **7c. Files**: native `kernel32`/CRT file and path exports behind
  the host-DLL mechanism (UTF-16 paths, case-insensitive open, find
  wildcards, attributes, move/copy).
- [x] **7d. Input**: evdev keyboard, mouse and gamepad behind the input
  seam, with capture semantics and rumble (13 mapping tests).
- [x] **7e. Audio**: native XAudio2 2.9 with win64 COM vtables over ALSA
  (falling back to a null sink), with real refcounting, source/mastering
  voices, a mixer thread, linear resampling and PCM/float formats.
  Measured on a real ALSA device: a 1 kHz sine at peak 1.0, RMS 0.707;
  two voices mixed at their volumes; buffer-completion state.
- [x] **7f. HLE exports are win64-callable** on Linux: the registry hands
  title code win64 entry points, so title calls land in the HLE with the
  Windows convention (144 exports; 6-arg, float and sret calls tested).
- [x] **7g. Windows threads**: `CreateThread` installs a TEB, an SEH
  alt-stack and runs TLS callbacks, with a win64 entry; suspend/resume,
  exit codes and thread handles into `WaitForSingleObject`.
- [x] **7h. Sections and placeholders**: `CreateFileMappingW` over a sparse
  memfd, `MapViewOfFile3`/`UnmapViewOfFile2`, `VirtualAlloc2` placeholders
  and `VirtualFree(MEM_PRESERVE_PLACEHOLDER)` splitting/joining; xmem's
  alias pool and physical pages work, and its 13 tests pass.
- [x] **7i. Test suites**: `larp-hle` 300/300 on Linux, `larp-winapi` 48,
  `larp-win64` 23, `larp-vk` 14, `larp-shader` 73, `larp-winsys` 17,
  `larp-window` 2 - all on the RTX 3060.
- [ ] **8. Parity and performance**: validation clean, visual parity,
  frame-time comparison, no fence stalls.

## Notes from recon

- `larp-shader` emits **DXIL**, not SPIR-V: the console's GFX10 machine code
  goes through the IR to a DXIL container (`emit/`). The Vulkan path needs a
  second emitter from the same IR; vkd3d-proton is currently the only
  DXIL-to-SPIR-V step, and it lives outside this repo.
- The pipeline cache (`pipeline/blobs.rs`) stores `ID3D12PipelineState`
  cached blobs. Under Wine they are vkd3d-proton pipeline blobs carrying
  `VkPipelineCache` data and SPIR-V; the folder identity hashes vkd3d's
  header. A Vulkan backend needs a new blob identity (`pipelineCacheUUID`,
  driver, Vulkan layout) and must never read old blobs.
- The host D3D12 surface is bounded: about 25 COM interfaces, concentrated
  in `host.rs` (see the inventory in the port notes) - a backend trait can
  cover it.
- NVIDIA 610.57 returns a zero-size descriptor-buffer layout when
  `pImmutableSamplers` is non-null with a zero count; the layout builder
  leaves it null in that case.

## Integration strategy

The host layer's D3D12 surface is bounded (about 25 COM interfaces), and the
117k lines of console translation around it must stay bit-exact. Rather than
rewriting them, `crates/larp-winapi` gives the `windows` crate's paths a
native Linux implementation over Vulkan, selected per target in Cargo. On
Windows nothing changes; on Linux the same source compiles and calls Vulkan.

The rest of the platform port (PE loader, Win64 ABI, TEB/GS, SEH, kernel
objects, filesystem, window/input/audio) also lands in that facade, one
subsystem at a time. The Win64 ABI is the cross-cutting prerequisite: title
code and every HLE export use the Windows x64 convention, which is not the
Linux default.

## Semantics decisions

- **List lifecycle:** `CreateCommandList` returns a recording list; `Reset`
  resets and re-begins it on the allocator's behalf, `Close` ends it - the
  observable D3D12 behaviour the host layer relies on.
- **Barriers:** each resource carries its D3D12 state and Vulkan image
  layout; `StateBefore == COMMON` is treated as D3D12's promotion hint, and
  the tracked state wins. UAV and aliasing barriers become full memory
  barriers.
- **Queues and fences:** `ExecuteCommandLists` submits the recorded Vulkan
  lists in order; `Signal`/`Wait` use timeline semaphores so a D3D12 fence
  value means the same thing. Command buffers stay alive until their
  submission's value completes.
- **Descriptors:** root parameters bind through push descriptors (layouts
  are made for them); descriptor-heap tables bind through descriptor
  buffers where the layout allows it, with the CPU handle table standing in
  for GPU addresses.
- **Presentation:** the DXGI swap chain is a Vulkan swap chain on the X11
  window; `GetBuffer` hands out a D3D12 resource over the acquired image,
  `Present` barriers to `PRESENT_SRC`, submits with the acquire/present
  semaphores and recreates on out-of-date.
- **Shaders:** the host's DXIL containers are translated to SPIR-V at
  pipeline creation; a shader outside the lowering leaves a stub pipeline
  and one warning naming the op, never a panic.

## Risks

- The descriptor model (free-indexed heap) needs descriptor buffers or
  descriptor indexing with update-after-bind.
- Bit-exact rendering depends on shader translation parity; the SPIR-V
  emitter must match the DXIL emitter's semantics instruction for instruction.
- The pipeline cache is host-specific; old blobs must never be reused.
- The platform layer is a separate port of its own.

## Building natively on Linux

```sh
# GPU layer + host layers (no game needed)
cargo check -p larp-gpu --target x86_64-unknown-linux-gnu
cargo test  -p larp-vk -p larp-winapi -p larp-winsys -p larp-window

# The whole workspace; replacement shaders need a native dxc
# (DirectXShaderCompiler has Linux builds; any recent one works)
DXC=/path/to/dxc cargo build --workspace --target x86_64-unknown-linux-gnu
```

No Wine, no Proton, no vkd3d-proton: `crates/larp-vk` talks to the Vulkan
driver directly, and `crates/larp-winapi`/`crates/larp-winsys` provide the
Win32/D3D12 surface those crates call, natively.

## Linux setup

- **Vulkan**: a Vulkan 1.3 driver (NVIDIA 535+ / Mesa 23+). The host layer
  asks for dynamic rendering, synchronization2 and timeline semaphores;
  descriptor buffers and push descriptors are used when present.
- **Shader compiler**: replacement shaders are compiled with `dxc`;
  DirectXShaderCompiler ships native Linux builds. Name it in `DXC` when it
  is not on `PATH`.
- **Input**: the Linux backend reads `/dev/input/event*` directly
  (keyboard, mouse, gamepads). The devices are `root:input 0660`: add the
  user to the `input` group (`sudo usermod -aG input "$USER"`, then log in
  again) or install a udev rule (`KERNEL=="event*", SUBSYSTEM=="input",
  TAG+="uaccess"`). Without it the input stubs stay and one warning is
  logged.
- **Window**: X11 for now (Xorg, XWayland and Xvfb all work). A Wayland
  backend slots in behind the same `larp-window` event API.
- **No Wine, Proton or vkd3d-proton**: the binary links against neither;
  the host GPU is Vulkan directly.

## Verification

- `cargo test -p larp-vk` on the RTX 3060: every test runs against the real
  driver, not a mock.
- Validation layers (`LARP_VK_VALIDATION=1`) for every Vulkan change.
- `spirv-val` for emitted shaders; differential shader tests against DXIL.
- Frame-time and crash-free-soak measurements once the title runs.
