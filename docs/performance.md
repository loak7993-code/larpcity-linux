# Performance: how the port is measured

Everything here runs on the Linux host without the title: the goal is to
keep the CPU out of the GPU's way, which is where the removed
Wine/vkd3d-proton stack used to cost the most (translation, fence stalls
and shader-compile hitches).

## What to measure, in order of user-visible impact

1. **Frame time / p99 CPU time per recorded frame.** The title records one
   command list (or a few) per frame through `larp-gpu`; the host cost per
   draw is what our translation adds. Benchmark: record N draws,
   dispatches, barriers and copies through the D3D12 facade and time it
   (release build, idle GPU).
2. **Submission and fence waits.** A native Vulkan host must never wait
   for the device on the submit path. Benchmark: submit 1/8/64 lists and
   measure CPU time; assert no `queue_wait_idle`/`device_wait_idle` on the
   path. The old stack's periodic crashes were fence stalls here.
3. **Descriptor and root-parameter binds.** D3D12 root parameters become
   push descriptors; the per-draw cost must stay O(changed parameters),
   not O(whole root signature) and never O(resources in the device).
4. **First-use pipeline and shader cost.** Translation is cached in
   process and on disk (`SPIR-V` per container hash, `VkPipelineCache` per
   adapter/driver), so a warm run compiles nothing it saw before.
5. **Present path.** Acquire, render, present with the X11 swap chain;
   mean CPU frame time and any stalls.

## Benchmarks in the tree

| Layer | Where |
|---|---|
| Vulkan host | `crates/larp-vk/tests/` benchmark binaries (command recording, descriptor writes, submission, present loop) |
| D3D12 facade | `crates/larp-winapi/tests/` benchmark binaries (per-draw path, table binds, copies, submissions, frame loop) |
| Shader/pipeline caches | `crates/larp-winapi/tests/` cache tests (cold vs warm translation and pipeline creation) |

Run them with `--release` and `--nocapture`; each prints ns/op and the
frame-loop mean.

## What the numbers do not say yet

- The frame-loop figures are **recording** cost for 100 compute dispatches,
  not a draw-heavy frame, and they exclude fence waits (which are printed
  separately and were seen to track the GPU, not the facade). They need a
  p50/p99 breakdown and an output check (the dispatch result) before they
  can prioritise frame-pacing work.
- The descriptor-table benchmark records and closes a list without
  submitting it: it measures the CPU write path, not GPU behaviour.
- In-game frame time, crash-freedom over a soak, and the 10-30% target are
  unmeasured until the title runs.

## Rules that keep the numbers honest

- Compare the same machine, driver, build profile and workload.
- Report p50 and p99, not only the mean; a translation layer that hitches
  once a second is worse than one slightly slower on average.
- Any optimisation lands with its before/after numbers in the commit and
  in this file's table (once the titles run, the same table carries the
  in-game frame-time comparison).
- The Vulkan validation layer stays available (`LARP_VK_VALIDATION=1`);
  optimisations never trade a spec violation for a number.

## Measured results (RTX 3060, driver 610.57.04, release builds)

Vulkan host (`f4a5c0d`):

| Operation | Before | After | Δ |
|---|---:|---:|---:|
| `push_descriptors`, 16 bindings | 2052 ns | 333 ns | -84% |
| `PushWrites` build, 16 bindings | 260 ns | 140 ns | -46% |
| barrier batch, 64 images (per barrier) | 380 ns | 62 ns | 6x |
| submit, 64 command buffers | 15.1 us | 11.7 us | -23% |

Shader and pipeline caches (`0c19b2b`):

| Path | Time |
|---|---:|
| SPIR-V memory hit | 88 ns |
| SPIR-V disk hit | 7.3 us |
| SPIR-V disk miss | 3.0 us |
| pipeline creation, cold pipeline cache | 4.03 ms |
| pipeline creation, warm pipeline cache | 94 us (43x) |
| same-device pipeline rebuild | 11 us |

D3D12 facade recording (`e958364`), release, same machine:

| Workload | Before | After | Change |
|---|---:|---:|---:|
| compute root UAV + dispatch + barrier, per draw | 1348 ns | 1245 ns | -7.6% |
| 64-entry descriptor table + draw (recorded, not submitted) | 3429 ns | 439 ns | **-87% (7.8x)** |
| address resolution among 2048 buffers | 9304 ns | 745 ns | **-92% (12.5x)** |
| frame loop, 100 compute dispatches, depth 1 (recording) | 40.6 us | 33.4 us | -17.7% |
| frame loop, 100 compute dispatches, depth 3 (recording) | 40.9 us | 31.3 us | -23.5% |
| submit, 32 empty lists | 5.0 us | 4.3 us | -14.8% |

Mechanisms: the device's resource registry became a GPU-address interval
index (the old code scanned it under a mutex on every root bind), root
parameters are pushed only when changed (diffed constants, cached buffer
descriptors and table binds keyed by heap generation), and submission
reuses scratch and reaps the in-flight table every 32 submissions. The
copy and barrier paths already allocated nothing.

The present loop is vsync-bound (acquire ~12.5 ms/frame at FIFO); host
recording is ~33-41 us/frame, so the CPU side is far from the limit.

## What is left for the title run

The in-game number (60 fps, frame-time p99, no crashes over hours) needs a
machine that has the game; the port's layers are benchmarked here so that
run starts from a CPU-light host.
