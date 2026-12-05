//! Optimierung und Nullstellen (argmin). Die Zielfunktion ist eine Rhai-Funktion (Closure oder Fn("name")).

use rhai::plugin::*;

use crate::util::*;
use argmin::core::{CostFunction, Error, Executor, State, TerminationReason, TerminationStatus};
use argmin::solver::brent::{BrentOpt, BrentRoot};
use argmin::solver::neldermead::NelderMead;
use rhai::{Array, FnPtr, Map, NativeCallContext};
use std::cell::RefCell;

/// Sicherheitsnetz: ein Panic im Loeser wird zum Rhai-Fehler statt die Anwendung abzubrechen.
fn guarded<T>(func: &str, run: impl FnOnce() -> T) -> RResult<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
        .map_err(|_| format!("{func}: interner Fehler im Loeser").into())
}

fn converged(s: &TerminationStatus) -> bool {
    matches!(
        s,
        TerminationStatus::Terminated(TerminationReason::SolverConverged)
    )
}

#[export_module]
pub mod optim {
    use super::*;

    struct RhaiFn<'a> {
        ctx: &'a NativeCallContext<'a>,
        f: &'a FnPtr,
        name: &'static str,
        error: &'a RefCell<Option<String>>,
    }

    impl RhaiFn<'_> {
        fn eval(&self, arg: Dynamic) -> Result<f64, Error> {
            // Nach dem ersten Fehler die Rhai-Funktion nicht mehr aufrufen
            if let Some(msg) = self.error.borrow().as_ref() {
                return Err(Error::msg(msg.clone()));
            }
            let out: Dynamic = self.f.call_within_context(self.ctx, (arg,)).map_err(|e| {
                let msg = format!("{}: Fehler in der Zielfunktion: {e}", self.name);
                *self.error.borrow_mut() = Some(msg.clone());
                Error::msg(msg)
            })?;
            match num(self.name, &out) {
                Ok(Some(v)) => Ok(v),
                _ => {
                    let msg = format!(
                        "{}: Zielfunktion muss eine Zahl liefern, erhalten {}",
                        self.name,
                        out.type_name()
                    );
                    *self.error.borrow_mut() = Some(msg.clone());
                    Err(Error::msg(msg))
                }
            }
        }
    }

    struct Multi<'a>(RhaiFn<'a>);
    impl CostFunction for Multi<'_> {
        type Param = Vec<f64>;
        type Output = f64;
        fn cost(&self, p: &Vec<f64>) -> Result<f64, Error> {
            // argmin 0.11 ruft cost() in NelderMead::init mit unwrap() auf. Damit ein Skriptfehler
            // keinen Panic ausloest, wird er gemerkt (self.0.error) und +inf geliefert; nach dem
            // Lauf wird der gemerkte Fehler gemeldet.
            Ok(self
                .0
                .eval(Dynamic::from_array(from_vec(p)))
                .unwrap_or(f64::INFINITY))
        }
    }

    struct Scalar<'a>(RhaiFn<'a>);
    impl CostFunction for Scalar<'_> {
        type Param = f64;
        type Output = f64;
        fn cost(&self, p: &f64) -> Result<f64, Error> {
            self.0.eval(f(*p))
        }
    }

    /// Minimum einer Funktion mehrerer Variablen ohne Ableitungen (Nelder-Mead, wie MATLAB fminsearch).
    /// f bekommt ein Array und liefert eine Zahl. Ergebnis: #{x, fval, iterations, converged}.
    #[rhai_fn(return_raw)]
    pub fn fminsearch(ctx: NativeCallContext, func: FnPtr, x0: Array) -> RResult<Map> {
        let x0 = vec_strict("fminsearch", &x0)?;
        if x0.is_empty() {
            return err("fminsearch", "Startpunkt x0 ist leer");
        }
        // Start-Simplex wie SciPy: 5 % Schritt je Koordinate, 0.00025 bei 0
        let mut simplex = vec![x0.clone()];
        for i in 0..x0.len() {
            let mut p = x0.clone();
            p[i] = if p[i] != 0.0 { p[i] * 1.05 } else { 0.00025 };
            simplex.push(p);
        }
        let solver = NelderMead::new(simplex)
            .with_sd_tolerance(1e-12)
            .map_err(|e| format!("fminsearch: {e}"))?;
        let error = RefCell::new(None);
        let problem = Multi(RhaiFn {
            ctx: &ctx,
            f: &func,
            name: "fminsearch",
            error: &error,
        });
        let res = guarded("fminsearch", || {
            Executor::new(problem, solver)
                .configure(|s| s.max_iters(1000 * x0.len() as u64))
                .run()
        })?;
        if let Some(e) = error.borrow().clone() {
            return Err(e.into());
        }
        let res = match res {
            Ok(r) => r,
            Err(e) => return err("fminsearch", e),
        };
        let st = res.state();
        let mut out = Map::new();
        out.insert(
            "x".into(),
            Dynamic::from_array(from_vec(
                st.get_best_param().map(|v| v.as_slice()).unwrap_or(&[]),
            )),
        );
        out.insert("fval".into(), f(st.get_best_cost()));
        out.insert("iterations".into(), Dynamic::from_int(st.get_iter() as INT));
        out.insert(
            "converged".into(),
            Dynamic::from_bool(converged(st.get_termination_status())),
        );
        Ok(out)
    }

    /// Minimum einer Funktion einer Variablen im Intervall [a, b] (Brent, wie MATLAB fminbnd).
    /// Ergebnis: #{x, fval, iterations, converged}.
    #[rhai_fn(return_raw)]
    pub fn fminbnd(ctx: NativeCallContext, func: FnPtr, a: Dynamic, b: Dynamic) -> RResult<Map> {
        let (a, b) = (req("fminbnd", "a", &a)?, req("fminbnd", "b", &b)?);
        if a >= b {
            return err("fminbnd", "a muss kleiner als b sein");
        }
        let error = RefCell::new(None);
        let problem = Scalar(RhaiFn {
            ctx: &ctx,
            f: &func,
            name: "fminbnd",
            error: &error,
        });
        let res = guarded("fminbnd", || {
            Executor::new(problem, BrentOpt::new(a, b))
                .configure(|s| s.max_iters(500))
                .run()
        })?;
        if let Some(e) = error.borrow().clone() {
            return Err(e.into());
        }
        let res = match res {
            Ok(r) => r,
            Err(e) => return err("fminbnd", e),
        };
        let st = res.state();
        let mut out = Map::new();
        out.insert("x".into(), f(*st.get_best_param().unwrap_or(&f64::NAN)));
        out.insert("fval".into(), f(st.get_best_cost()));
        out.insert("iterations".into(), Dynamic::from_int(st.get_iter() as INT));
        out.insert(
            "converged".into(),
            Dynamic::from_bool(converged(st.get_termination_status())),
        );
        Ok(out)
    }

    /// Nullstelle einer Funktion einer Variablen im Intervall [a, b] mit Vorzeichenwechsel (Brent, wie MATLAB fzero).
    #[rhai_fn(return_raw)]
    pub fn fzero(ctx: NativeCallContext, func: FnPtr, a: Dynamic, b: Dynamic) -> RResult<Dynamic> {
        let (a, b) = (req("fzero", "a", &a)?, req("fzero", "b", &b)?);
        let error = RefCell::new(None);
        let probe = RhaiFn {
            ctx: &ctx,
            f: &func,
            name: "fzero",
            error: &error,
        };
        let (fa, fb) = (probe.eval(f(a)), probe.eval(f(b)));
        let (fa, fb) = match (fa, fb) {
            (Ok(x), Ok(y)) => (x, y),
            (Err(e), _) | (_, Err(e)) => return err("fzero", e),
        };
        if fa == 0.0 {
            return Ok(f(a));
        }
        if fb == 0.0 {
            return Ok(f(b));
        }
        if fa.signum() == fb.signum() {
            return err(
                "fzero",
                format!("kein Vorzeichenwechsel: f({a})={fa}, f({b})={fb}"),
            );
        }
        let problem = Scalar(probe);
        let res = guarded("fzero", || {
            Executor::new(problem, BrentRoot::new(a, b, 1e-14))
                .configure(|s| s.param(a).max_iters(500))
                .run()
        })?;
        if let Some(e) = error.borrow().clone() {
            return Err(e.into());
        }
        match res {
            Ok(r) => Ok(f(*r.state().get_best_param().unwrap_or(&f64::NAN))),
            Err(e) => err("fzero", e),
        }
    }
}
