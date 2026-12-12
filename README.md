<p align="center">
  <img src="logo.webp" alt="LarpCity — Linux / Vulkan" width="360">
</p>

# LarpCity — Native Linux / Vulkan Port

[![Linux native](https://github.com/loak7993-code/larpcity-linux/actions/workflows/linux-native.yml/badge.svg?branch=linux%2Fvulkan-port)](https://github.com/loak7993-code/larpcity-linux/actions/workflows/linux-native.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Vulkan-7d81b8)
![Rust](https://img.shields.io/badge/rust-1.88%2B-orange)
![Runtime](https://img.shields.io/badge/runtime-native%20%E2%80%94%20no%20Wine%20%7C%20Proton-2ea44f)
![Status](https://img.shields.io/badge/status-experimental-yellow)

A native Linux build of the LarpCity compatibility layer. **No Wine, no
Proton, no vkd3d-proton.** The host GPU backend talks to Vulkan directly,
and the Windows runtime surface (PE loader, Win64 ABI, Win32/D3D12 facades)
is implemented natively.

> **This repository contains no game files, code or assets.** You need your
> own copy of the title. It is not affiliated with or endorsed by the
> game's developer or publisher.

> **This is an experimental port.** It is a snapshot of the
> `linux/vulkan-port` branch of [larpcity/larp](https://github.com/larpcity/larp),
> kept separate so Windows work upstream is never disturbed. The Windows
> build still compiles unchanged from this tree.

---

## What changed from upstream

Upstream LarpCity decodes the title's D3D12.X command streams and replays
them on a **Windows D3D12 host**. On Linux that normally means running the
whole binary under Wine with vkd3d-proton translating D3D12 to Vulkan.
This port removes that translation layer:

```
title D3D12.X commands
          │
   larp-gpu  (console objects, heaps, command decode, state)   ← unchanged
          │
   host backend  (device, queue, list, heap, descriptors, pipeline)
          │                              │
   D3D12 backend (Windows)        Vulkan backend (Linux, crates/larp-vk)
          │                              │
   native D3D12                   Vulkan 1.3, dynamic rendering,
                                  sync2, timeline semaphores,
                                  descriptor buffers / push descriptors
```

The shader path gains a **GFX10 → IR → SPIR-V** emitter alongside the
existing DXIL emitter. Both consume the same IR front end, so the two
outputs can be differentially tested.

### Highlights

- **Native Vulkan host** (`larp-vk`): instance/device selection, queues,
  memory heaps with placed resources, command pools and lists, barriers,
  timeline semaphores, descriptors, SPIR-V modules, graphics/compute
  pipelines, pipeline cache and swapchain presentation.
- **Native Windows-surface facades** (`larp-winapi`, `larp-winsys`): the
  D3D12/DXGI/Win32 paths the host layer calls, implemented over Vulkan and
  POSIX and selected per Cargo target. Windows keeps the real `windows`
  crate; no source in `larp-gpu` had to change.
- **Native title runtime** (`larp-win64`, `larp-hle`, `larp-loader`):
  `mmap` PE mapping with relocations, Win64 call thunks, TEB/PEB with the
  offsets title code hardcodes, static TLS and SEH unwinding, plus native
  `kernel32`/CRT exports and win64-callable HLE entry points.
- **Input and audio**: evdev keyboard, mouse and gamepads with capture
  semantics and rumble; XAudio2 2.9 over ALSA with real COM refcounting
  (null sink when no device is present).
- **X11 presentation**: the DXGI swap chain is a Vulkan swap chain on a
  real X11 window; `GetBuffer` hands out a D3D12 resource over the
  acquired image.

---

## Requirements

| Requirement | Notes |
|---|---|
| Linux x86-64, Rust **1.88** | Edition 2024; see `rust-toolchain.toml` |
| Vulkan **1.3** driver | NVIDIA 535+ / Mesa 23+; dynamic rendering, synchronization2 and timeline semaphores |
| `vulkan-tools` | `vulkaninfo` is used by the hardware preflight |
| Native `dxc` | For replacement shaders; DirectXShaderCompiler ships Linux builds. Set `DXC=/path/to/dxc` when it is not on `PATH` |
| X11 display | Xorg, XWayland or Xvfb all work. A Wayland backend is not implemented yet |
| `/dev/input` access | Add the user to the `input` group (`sudo usermod -aG input "$USER"` then log in again), or install `KERNEL=="event*", SUBSYSTEM=="input", TAG+="uaccess"` |
| ALSA | Optional; audio falls back to a null sink when no device is available |

---

## Build

```sh
git clone https://github.com/loak7993-code/larpcity-linux.git
cd larpcity-src-linux

# Type-check the whole workspace for Linux
cargo check --workspace --target x86_64-unknown-linux-gnu

# Build the native binary (release code generation + diagnostics)
cargo build -p larp --profile diag --features diagnostics --target x86_64-unknown-linux-gnu
```

Replacement shaders need a native `dxc`:

```sh
DXC=/path/to/dxc cargo build --workspace --target x86_64-unknown-linux-gnu
```

Profiles mirror upstream: `diag` adds the diagnostics feature and `tracy`
adds profiling instrumentation, each in its own target folder.

### Verification script

`tools/check-linux.sh` runs the same checks the port uses for sign-off:

```sh
tools/check-linux.sh check  # workspace check + native binary + 4 Windows cross-checks
tools/check-linux.sh test   # hardware test suites (needs a Vulkan device and a display)
tools/check-linux.sh all    # both
```

The `test` mode refuses to report success if `vulkaninfo` sees no device or
there is no display, so tests cannot silently skip.

### Windows cross-check

The port must not change Windows behavior. These still compile from this
tree:

```sh
for c in larp-gpu larp-winapi larp-loader larp-hle; do
  cargo check -p "$c" --target x86_64-pc-windows-gnu
done
```

---

## Status

On the development machine (NVIDIA RTX 3060, Vulkan 1.4 driver) the port's
definition of done is met: `tools/check-linux.sh all` passes end to end —
workspace builds, native binary links, Windows cross-checks pass and the
host/runtime test suites run green on real hardware (`larp-vk`,
`larp-winapi`, `larp-winsys`, `larp-window`, `larp-shader`, `larp-win64`,
`larp-hle`). Emitted SPIR-V is validated with `spirv-val`.

**Not yet done:**

- Running an actual copy of the title at frame rate — a separate acceptance
  test that needs a machine with the game.
- Flip-model frame pacing / tearing flags and HDR colour spaces.
- Full visual parity, frame-time comparison and validation-clean soak.

See [docs/vulkan-port.md](docs/vulkan-port.md) for the phase-by-phase
checklist, the D3D12 → Vulkan mapping and the design decisions.

---

## Repository layout

| Path | What lives there |
|---|---|
| `apps/larp` | The `larp` binary and CLI |
| `crates/larp-gpu` | Console D3D12.X objects, heaps, command decode and state |
| `crates/larp-vk` | Vulkan host backend |
| `crates/larp-winapi`, `crates/larp-winsys` | D3D12/DXGI/Win32 facades, target-gated |
| `crates/larp-win64` | Win64 ABI, TEB/TLS, SEH and PE mapping |
| `crates/larp-hle`, `crates/larp-loader`, `crates/larp-pe` | Title-call HLE, loader, PE parsing |
| `crates/larp-shader` | GFX10 → IR → DXIL and SPIR-V translation |
| `crates/larp-pipeline`, `crates/larp-formats`, `crates/larp-core` | Pipeline state, formats, shared types |
| `shaders/replace` | Replacement shader sources |
| `tools/check-linux.sh` | Linux build/test sign-off script |
| `docs/` | Setup, port notes, troubleshooting and reference material |

---

## Documentation

- [Native Vulkan port notes](docs/vulkan-port.md) — architecture, phases, D3D12 → Vulkan mapping
- [Setup & quick start](docs/setup-and-quickstart.md) — folder layout, presets, save migration
- [Controls & input](docs/controls-and-input.md) — keyboard, mouse, gamepad, mods
- [Troubleshooting & exit codes](docs/troubleshooting-and-crashes.md)
- [CLI & environment variables](docs/environment-variables.md)
- [Community FAQ](docs/faq.md)
- [Releases](docs/releases.md)
- [Contributing](CONTRIBUTING.md) and [agent rules](AGENTS.md)

---

## Credits & license

LarpCity is a modified version of [VIctory](https://github.com/Marvisak/VIctory),
which itself descends from CNF's original `larp`. This tree carries the
Linux/Vulkan port on top of LarpCity. See the upstream
[credits](https://github.com/larpcity/larp#credits-contributors--license)
and the full [LICENSE](LICENSE).

Licensed under **GPL-3.0-or-later**. No binaries, game assets or
copyrighted material are included in this repository.
