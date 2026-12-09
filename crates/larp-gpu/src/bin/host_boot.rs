// Boots larp-gpu's host device, as examples/host_boot.rs does.
//
// A bin rather than only an example: Cargo builds larp-gpu's dev-dependency
// `larp-shader = { features = ["host"] }` for examples too, and that
// feature (the shader layer's own host path) does not compile against the
// facade yet. Bins take the normal dependencies only, so this runs today.
// The example is the same program and runs once that feature lands.

include!("../../examples/host_boot.rs");
