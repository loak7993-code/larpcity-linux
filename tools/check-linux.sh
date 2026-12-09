#!/usr/bin/env bash
# Builds and tests the Linux port the way CI would: the GPU host layer, the
# Windows-surface facades, the window layer, the shader translators, and the
# whole workspace, all against native Vulkan - no Wine, no Proton, no
# vkd3d-proton.
#
# Usage: tools/check-linux.sh [check|test|all]
#   check  (default) type-check everything on x86_64-unknown-linux-gnu
#   test   run the test suites (they need a Vulkan device and an X display)
#   all    both
#
# Replacement shaders are compiled with dxc; set DXC to a native Linux dxc
# binary (DirectXShaderCompiler ships Linux builds) when it is not on PATH.
set -euo pipefail

cd "$(dirname "$0")/.."
mode="${1:-check}"
target=x86_64-unknown-linux-gnu

say() { printf '\n== %s\n' "$*"; }

if [ "$mode" = check ] || [ "$mode" = all ]; then
    say "workspace check ($target)"
    cargo check --workspace --target "$target"

    say "native binary"
    cargo build -p larp --target "$target"

    say "Windows cross-check (the port must not change Windows behavior)"
    for crate in larp-gpu larp-winapi larp-loader larp-hle; do
        cargo check -p "$crate" --target x86_64-pc-windows-gnu
    done
fi

if [ "$mode" = test ] || [ "$mode" = all ]; then
    say "Vulkan host layer"
    cargo test -p larp-vk

    say "Windows-surface facades"
    cargo test -p larp-winapi
    cargo test -p larp-winsys

    say "window layer (X11 + present)"
    cargo test -p larp-window

    say "shader translators (DXIL and SPIR-V)"
    cargo test -p larp-shader

    say "PE mapping and the Win64 ABI"
    cargo test -p larp-win64
fi

say "done"
