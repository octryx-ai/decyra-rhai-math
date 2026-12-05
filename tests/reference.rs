//! Compares every case in tests/reference.json (generated with SciPy/NumPy, see
//! tools/gen_reference.py) with the result in Rhai. rhai-sci is registered as well,
//! so that the interplay between the two is tested too.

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
                    format!("{path}: expected a number, got {} ({got})", got.type_name())
                })?;
            let scale = e.abs().max(1.0);
            if (g - e).abs() > tol * scale {
                return Err(format!("{path}: got {g}, expected {e} (tolerance {tol})"));
            }
            Ok(())
        }
        Value::Bool(b) => match got.as_bool() {
            Ok(g) if g == *b => Ok(()),
            _ => Err(format!("{path}: got {got}, expected {b}")),
        },
        Value::String(s) => {
            if got.to_string() == *s {
                Ok(())
            } else {
                Err(format!("{path}: got {got:?}, expected {s:?}"))
            }
        }
        Value::Array(items) => {
            let arr = got
                .clone()
                .into_array()
                .map_err(|t| format!("{path}: expected an array, got {t}"))?;
            if arr.len() != items.len() {
                return Err(format!(
                    "{path}: length {} instead of {}",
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
                .ok_or_else(|| format!("{path}: expected a map, got {}", got.type_name()))?;
            for (k, e) in fields {
                let g = map
                    .get(k.as_str())
                    .ok_or_else(|| format!("{path}: field '{k}' missing"))?;
                compare(&format!("{path}.{k}"), g, e, tol)?;
            }
            Ok(())
        }
        Value::Null => Err(format!("{path}: null in reference case")),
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
            Err(err) => failures.push(format!("{expr}: error {err}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases wrong:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    println!("{} reference cases correct", cases.len());
}
