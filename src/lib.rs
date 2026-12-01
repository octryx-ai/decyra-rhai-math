//! decyra-rhai-math – Mathematik, Statistik und Hilfsfunktionen fuer Rhai.
//!
//! Ergaenzt rhai-sci (Matrizen, Integration, Regression), ohne dessen Funktionsnamen zu
//! ueberschreiben. Einbindung:
//!
//! ```
//! let mut engine = rhai::Engine::new();
//! decyra_rhai_math::register(&mut engine);
//! let p: f64 = engine.eval("normcdf(1.96)").unwrap();
//! assert!((p - 0.9750021048517795).abs() < 1e-9);
//! ```
//!
//! Die Null-Regel steht in [`util`].

use rhai::{exported_module, Engine, Module, Shared};

mod fft;
mod geo;
mod linalg;
mod ode;
mod optim;
mod random;
mod stats;
mod text;
mod time;
pub mod util;

/// Alle Funktionen als ein Modul (fuer `engine.register_global_module`).
pub fn module() -> Shared<Module> {
    let mut m = stats::scalar_module();
    m.combine_flatten(exported_module!(stats::stats));
    m.combine_flatten(exported_module!(linalg::linalg));
    m.combine_flatten(exported_module!(random::random));
    m.combine_flatten(exported_module!(optim::optim));
    m.combine_flatten(exported_module!(fft::fft));
    m.combine_flatten(exported_module!(ode::ode));
    m.combine_flatten(exported_module!(time::time));
    m.combine_flatten(time::parts_module());
    m.combine_flatten(exported_module!(geo::geo));
    m.combine_flatten(exported_module!(text::text));
    m.build_index();
    m.into()
}

/// Registriert alle Funktionen global in der Engine.
pub fn register(engine: &mut Engine) {
    engine.register_global_module(module());
}
