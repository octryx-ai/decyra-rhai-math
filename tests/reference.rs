//! Vergleicht jeden Fall aus tests/reference.json (erzeugt mit SciPy/NumPy, siehe
//! tools/gen_reference.py) mit dem Ergebnis in Rhai. rhai-sci ist mit eingebunden,
//! damit auch das Zusammenspiel geprueft wird.

use rhai::packages::Package;
use rhai::{Dynamic, Engine};
use serde_json::Value;

fn engine() -> Engine {
    let mut e = Engine::new();
    e.register_global_module(rhai_sci::SciPackage::new().as_shared_module());
    decyra_rhai_math::register(&mut e);
    e
}

fn compare(path: &str, got: &Dynamic, exp: &Value, tol: f64) -> Result<(), String> {
    match exp {
        Value::Number(n) => {
            let e = n.as_f64().unwrap();
            let g = got
                .as_float()
                .ok()
                .or_else(|| got.as_int().ok().map(|i| i as f64))
                .ok_or_else(|| {
                    format!(
                        "{path}: Zahl erwartet, erhalten {} ({got})",
                        got.type_name()
                    )
                })?;
            let scale = e.abs().max(1.0);
            if (g - e).abs() > tol * scale {
                return Err(format!(
                    "{path}: erhalten {g}, erwartet {e} (Toleranz {tol})"
                ));
            }
            Ok(())
        }
        Value::Bool(b) => match got.as_bool() {
            Ok(g) if g == *b => Ok(()),
            _ => Err(format!("{path}: erhalten {got}, erwartet {b}")),
        },
        Value::String(s) => {
            if got.to_string() == *s {
                Ok(())
            } else {
                Err(format!("{path}: erhalten {got:?}, erwartet {s:?}"))
            }
        }
        Value::Array(items) => {
            let arr = got
                .clone()
                .into_array()
                .map_err(|t| format!("{path}: Array erwartet, erhalten {t}"))?;
            if arr.len() != items.len() {
                return Err(format!(
                    "{path}: Laenge {} statt {}",
                    arr.len(),
                    items.len()
                ));
            }
            for (i, (g, e)) in arr.iter().zip(items).enumerate() {
                compare(&format!("{path}[{i}]"), g, e, tol)?;
            }
            Ok(())
        }
        Value::Object(fields) => {
            let map = got
                .clone()
                .try_cast::<rhai::Map>()
                .ok_or_else(|| format!("{path}: Map erwartet, erhalten {}", got.type_name()))?;
            for (k, e) in fields {
                let g = map
                    .get(k.as_str())
                    .ok_or_else(|| format!("{path}: Feld '{k}' fehlt"))?;
                compare(&format!("{path}.{k}"), g, e, tol)?;
            }
            Ok(())
        }
        Value::Null => Err(format!("{path}: null im Referenzfall")),
    }
}

#[test]
fn reference_values_match_scipy() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("reference.json")).unwrap();
    let e = engine();
    let mut failures = Vec::new();
    for c in &cases {
        let expr = c["expr"].as_str().unwrap();
        let tol = c["tol"].as_f64().unwrap().max(1e-12);
        match e.eval::<Dynamic>(expr) {
            Ok(got) => {
                if let Err(msg) = compare(expr, &got, &c["expected"], tol) {
                    failures.push(msg);
                }
            }
            Err(err) => failures.push(format!("{expr}: Fehler {err}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} von {} Faellen falsch:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    println!("{} Referenzfaelle korrekt", cases.len());
}
