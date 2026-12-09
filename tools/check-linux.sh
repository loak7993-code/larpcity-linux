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
case "$mode" in
    check|test|all) ;;
    *)
        printf 'unknown mode: %s (use check, test or all)\n' "$mode" >&2
        exit 2
        ;;
esac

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
    # The tests need a real GPU and an X display; say so instead of letting
    # every suite skip and still reporting success.
    command -v vulkaninfo >/dev/null 2>&1 || {
        printf 'vulkaninfo is missing: install vulkan-tools\n' >&2
        exit 1
    }
    vulkaninfo --summary 2>/dev/null | grep -q "deviceName" || {
        printf 'no Vulkan device is visible: the GPU tests would all skip\n' >&2
        exit 1
    }
    if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
        printf 'no display: the window and present tests would all skip\n' >&2
        exit 1
    fi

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

    say "title runtime (hle, loader, win64, input, audio)"
    cargo test -p larp-hle
    cargo test -p larp-loader
fi

say "done"
