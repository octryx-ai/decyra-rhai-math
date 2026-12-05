//! decyra-rhai-math – mathematics, statistics and utility functions for Rhai.
//!
//! Complements rhai-sci (matrices, integration, regression) without overriding any of its
//! function names. Integration:
//!
//! ```
//! let mut engine = rhai::Engine::new();
//! decyra_rhai_math::register(&mut engine);
//! let p: f64 = engine.eval("normcdf(1.96)").unwrap();
//! assert!((p - 0.9750021048517795).abs() < 1e-9);
//! ```
//!
//! The null rule is documented in [`util`].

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

/// All functions as a single module (for `engine.register_global_module`).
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

/// Registers all functions globally in the engine.
pub fn register(engine: &mut Engine) {
    engine.register_global_module(module());
}
