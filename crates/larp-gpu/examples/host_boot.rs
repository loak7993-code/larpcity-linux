// Boots larp-gpu's host device on this build's D3D12 host.
//
// `Host::create` is the path a run takes: `create_host_device` (which needs
// `D3D12_OPTIONS12.EnhancedBarriersSupported`, an `ID3D12GraphicsCommandList7`
// and the `D3D12_OPTIONS3`/`OPTIONS7`/`SHADER_MODEL` answers), then the
// direct, compute and copy queues, their fences, and the shader and
// ray-tracing capability checks. `create` makes no window and no swap
// chain (the presenter is lazy), so this stops before any present.
//
// `larp_gpu::ffx::backend` is the shortest public call that asks
// `host::host()` for the device; it answers only when the host booted.
//
// Run: `cargo run -p larp-gpu --release --bin host_boot` (the same program;
// the bin runs while the example's dev-dependency does not build yet).
//
// Note: larp-gpu's dev-dependency `larp-shader = { features = ["host"] }`
// is built for examples too, so this needs that feature to compile (it is
// the shader layer's own host path, in progress separately).

fn main() {
    // Booting the device: `host()` runs `create()` and the capability
    // checks inside it, then hands the device to `ffx`.
    let Some(backend) = larp_gpu::ffx::backend() else {
        eprintln!("host device: did not boot (no D3D12 device was made)");
        std::process::exit(1);
    };
    if backend.device.is_null() {
        eprintln!("host device: booted, but its D3D12 device is null");
        std::process::exit(1);
    }
    println!(
        "host device: booted natively (D3D12 device {:#x})",
        backend.device as usize
    );
    println!(
        "host device: capability checks passed (SV_Barycentrics, mesh shaders at shader model 6.6)"
    );
}
