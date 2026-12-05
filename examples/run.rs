//! cargo run --example run [-- pfad/zum/skript.rhai]
use rhai::packages::Package;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "examples/analyse.rhai".into());
    let mut engine = rhai::Engine::new();
    engine.register_global_module(rhai_sci::SciPackage::new().as_shared_module());
    decyra_rhai_math::register(&mut engine);
    if let Err(e) = engine.run_file(path.into()) {
        eprintln!("Fehler: {e}");
        std::process::exit(1);
    }
}
