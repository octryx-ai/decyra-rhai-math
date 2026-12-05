//! Gewoehnliche Differentialgleichungen (ode_solvers, Dormand-Prince 5(4) mit Schrittweitensteuerung).

use rhai::plugin::*;

use crate::util::*;
use ode_solvers::{DVector, Dopri5, System};
use rhai::{Array, FnPtr, Map, NativeCallContext};
use std::cell::RefCell;

fn opt(opts: &Map, key: &str, default: f64) -> RResult<f64> {
    match opts.get(key) {
        Some(v) => req("ode45", key, v),
        None => Ok(default),
    }
}

#[export_module]
pub mod ode {
    use super::*;

    struct Sys<'a> {
        ctx: &'a NativeCallContext<'a>,
        f: &'a FnPtr,
        error: &'a RefCell<Option<String>>,
    }

    impl Sys<'_> {
        fn call(&self, t: f64, y: &DVector<f64>) -> Result<Vec<f64>, String> {
            let out: Dynamic = self
                .f
                .call_within_context(
                    self.ctx,
                    (f(t), Dynamic::from_array(from_vec(y.as_slice()))),
                )
                .map_err(|e| format!("ode45: Fehler in f(t, y): {e}"))?;
            let arr = out
                .into_array()
                .map_err(|t| format!("ode45: f(t, y) muss ein Array liefern, erhalten {t}"))?;
            let v = vec_strict("ode45", &arr).map_err(|e| e.to_string())?;
            if v.len() != y.len() {
                return Err(format!(
                    "ode45: f(t, y) liefert {} Werte, erwartet {}",
                    v.len(),
                    y.len()
                ));
            }
            Ok(v)
        }
    }

    impl System<f64, DVector<f64>> for Sys<'_> {
        fn system(&self, t: f64, y: &DVector<f64>, dy: &mut DVector<f64>) {
            if self.error.borrow().is_some() {
                dy.fill(0.0);
                return;
            }
            match self.call(t, y) {
                Ok(v) => dy.copy_from_slice(&v),
                Err(e) => {
                    *self.error.borrow_mut() = Some(e);
                    dy.fill(0.0);
                }
            }
        }

        fn solout(&mut self, _t: f64, _y: &DVector<f64>, _dy: &DVector<f64>) -> bool {
            self.error.borrow().is_some()
        }
    }

    /// Loest y' = f(t, y) von tspan[0] bis tspan[1] ab y0.
    /// opts (optional): #{rtol: 1e-6, atol: 1e-9, step: (t1-t0)/100} – step ist der Ausgabe-Abstand.
    /// Ergebnis: #{t: [...], y: [[y1, y2, ...], ...]} (eine Zeile je Zeitpunkt, wie MATLAB).
    #[rhai_fn(name = "ode45", return_raw)]
    pub fn ode45_opts(
        ctx: NativeCallContext,
        func: FnPtr,
        tspan: Array,
        y0: Array,
        opts: Map,
    ) -> RResult<Map> {
        let ts = vec_strict("ode45", &tspan)?;
        if ts.len() != 2 || ts[1] <= ts[0] {
            return err("ode45", "tspan muss [t0, t1] mit t1 > t0 sein");
        }
        let y0 = vec_strict("ode45", &y0)?;
        if y0.is_empty() {
            return err("ode45", "y0 ist leer");
        }
        let rtol = opt(&opts, "rtol", 1e-6)?;
        let atol = opt(&opts, "atol", 1e-9)?;
        let step = opt(&opts, "step", (ts[1] - ts[0]) / 100.0)?;
        if step <= 0.0 {
            return err("ode45", "step muss > 0 sein");
        }
        let error = RefCell::new(None);
        let sys = Sys {
            ctx: &ctx,
            f: &func,
            error: &error,
        };
        let mut solver = Dopri5::new(sys, ts[0], ts[1], step, DVector::from_vec(y0), rtol, atol);
        let res = solver.integrate();
        let (t_out, y_out) = (solver.x_out().clone(), solver.y_out().clone());
        drop(solver);
        // Fehler aus der Rhai-Funktion haben Vorrang
        if let Some(e) = error.into_inner() {
            return Err(e.into());
        }
        if let Err(e) = res {
            return err("ode45", format!("Integration abgebrochen: {e:?}"));
        }
        let mut out = Map::new();
        out.insert("t".into(), Dynamic::from_array(from_vec(&t_out)));
        out.insert(
            "y".into(),
            Dynamic::from_array(
                y_out
                    .iter()
                    .map(|y| Dynamic::from_array(from_vec(y.as_slice())))
                    .collect(),
            ),
        );
        Ok(out)
    }

    #[rhai_fn(name = "ode45", return_raw)]
    pub fn ode45(ctx: NativeCallContext, func: FnPtr, tspan: Array, y0: Array) -> RResult<Map> {
        ode45_opts(ctx, func, tspan, y0, Map::new())
    }
}
