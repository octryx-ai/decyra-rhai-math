//! Random numbers from distributions (rand + rand_distr). `set_seed(n)` makes runs reproducible.

use rhai::plugin::*;
use std::cell::RefCell;

thread_local! {
    static RNG: RefCell<rand::rngs::StdRng> = RefCell::new(<rand::rngs::StdRng as rand::SeedableRng>::from_os_rng());
}

fn sample<D: rand_distr::Distribution<f64>>(
    d: D,
    n: i64,
) -> Result<rhai::Array, Box<rhai::EvalAltResult>> {
    if n < 0 {
        return Err("count must be >= 0".into());
    }
    Ok(RNG.with(|r| {
        let mut r = r.borrow_mut();
        (0..n)
            .map(|_| rhai::Dynamic::from_float(d.sample(&mut *r)))
            .collect()
    }))
}

use rand_distr::{Binomial, Distribution, Exp, Normal, Poisson, StandardNormal, Uniform};
use rhai::Array;
use rhai::{FLOAT, INT};

fn bad(func: &str, e: impl std::fmt::Display) -> Box<EvalAltResult> {
    format!("{func}: invalid parameters ({e})").into()
}

#[export_module]
pub mod random {
    use super::*;

    /// Seeds the random number generator with a fixed value (reproducible results).
    pub fn set_seed(seed: INT) {
        RNG.with(|r| {
            *r.borrow_mut() = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(seed as u64)
        });
    }

    /// n standard normally distributed numbers.
    #[rhai_fn(return_raw)]
    pub fn randn(n: INT) -> Result<Array, Box<EvalAltResult>> {
        sample(StandardNormal, n)
    }

    #[rhai_fn(return_raw)]
    pub fn random_normal(mu: FLOAT, sigma: FLOAT, n: INT) -> Result<Array, Box<EvalAltResult>> {
        sample(
            Normal::new(mu, sigma).map_err(|e| bad("random_normal", e))?,
            n,
        )
    }

    #[rhai_fn(return_raw)]
    pub fn random_uniform(a: FLOAT, b: FLOAT, n: INT) -> Result<Array, Box<EvalAltResult>> {
        sample(Uniform::new(a, b).map_err(|e| bad("random_uniform", e))?, n)
    }

    /// Exponentially distributed with mean mu (like MATLAB exprnd).
    #[rhai_fn(return_raw)]
    pub fn random_exp(mu: FLOAT, n: INT) -> Result<Array, Box<EvalAltResult>> {
        sample(Exp::new(1.0 / mu).map_err(|e| bad("random_exp", e))?, n)
    }

    #[rhai_fn(return_raw)]
    pub fn random_poisson(lambda: FLOAT, n: INT) -> Result<Array, Box<EvalAltResult>> {
        let d = Poisson::new(lambda).map_err(|e| bad("random_poisson", e))?;
        Ok(sample(d, n)?
            .into_iter()
            .map(|v| Dynamic::from_int(v.as_float().unwrap_or(0.0) as INT))
            .collect())
    }

    #[rhai_fn(return_raw)]
    pub fn random_binomial(trials: INT, p: FLOAT, n: INT) -> Result<Array, Box<EvalAltResult>> {
        if trials < 0 || n < 0 {
            return Err("random_binomial: trials and n must be >= 0".into());
        }
        let d = Binomial::new(trials as u64, p).map_err(|e| bad("random_binomial", e))?;
        Ok(RNG.with(|r| {
            let mut r = r.borrow_mut();
            (0..n)
                .map(|_| Dynamic::from_int(d.sample(&mut *r) as INT))
                .collect()
        }))
    }
}
