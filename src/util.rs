//! Gemeinsame Umwandlungen zwischen Rhai-Werten und Rust-Zahlen.
//!
//! Null-Regel (gilt fuer die ganze Bibliothek):
//! - Skalare Funktionen: `()` als Argument -> Ergebnis `()`.
//! - Aggregate ueber Arrays: `()`-Elemente werden uebersprungen; bleibt nichts
//!   uebrig, ist das Ergebnis `()`.
//! - Paarweise Funktionen (Korrelation, gepaarte Tests): Paare, in denen eine
//!   Seite `()` ist, fallen weg.
//! - Matrizen: `()` in einer Matrix ist ein Fehler (kein stilles NaN).
//! - Ungueltige Parameter (z. B. sigma <= 0) sind ein Fehler.

use nalgebra::DMatrix;
use rhai::{Array, Dynamic, EvalAltResult};
pub use rhai::{FLOAT, INT};

pub type RResult<T> = Result<T, Box<EvalAltResult>>;

/// Fehler mit Funktionsnamen als Praefix.
pub fn err<T>(func: &str, msg: impl std::fmt::Display) -> RResult<T> {
    Err(format!("{func}: {msg}").into())
}

/// Zahl aus Dynamic lesen. `()` -> `None`, int/float -> `Some`, sonst Fehler.
pub fn num(func: &str, v: &Dynamic) -> RResult<Option<f64>> {
    if v.is_unit() {
        return Ok(None);
    }
    if let Some(f) = v.clone().try_cast::<FLOAT>() {
        return Ok(Some(f));
    }
    if let Some(i) = v.clone().try_cast::<INT>() {
        return Ok(Some(i as f64));
    }
    err(func, format!("Zahl erwartet, erhalten: {}", v.type_name()))
}

/// Zahl, die nicht `()` sein darf (Parameter).
pub fn req(func: &str, name: &str, v: &Dynamic) -> RResult<f64> {
    match num(func, v)? {
        Some(x) => Ok(x),
        None => err(func, format!("Parameter '{name}' darf nicht () sein")),
    }
}

/// Array -> Zahlen, `()`-Elemente werden uebersprungen.
pub fn vec_skip(func: &str, a: &Array) -> RResult<Vec<f64>> {
    let mut out = Vec::with_capacity(a.len());
    for v in a {
        if let Some(x) = num(func, v)? {
            out.push(x);
        }
    }
    Ok(out)
}

/// Array -> Zahlen, `()` ist ein Fehler (Vektoren fuer Algorithmen).
pub fn vec_strict(func: &str, a: &Array) -> RResult<Vec<f64>> {
    a.iter()
        .enumerate()
        .map(|(i, v)| match num(func, v)? {
            Some(x) => Ok(x),
            None => err(func, format!("Element {i} ist ()")),
        })
        .collect()
}

/// Zwei Arrays paarweise; Paare mit `()` fallen weg.
pub fn pairs(func: &str, a: &Array, b: &Array) -> RResult<(Vec<f64>, Vec<f64>)> {
    if a.len() != b.len() {
        return err(
            func,
            format!("ungleiche Laengen {} und {}", a.len(), b.len()),
        );
    }
    let mut x = Vec::with_capacity(a.len());
    let mut y = Vec::with_capacity(a.len());
    for (u, v) in a.iter().zip(b.iter()) {
        if let (Some(p), Some(q)) = (num(func, u)?, num(func, v)?) {
            x.push(p);
            y.push(q);
        }
    }
    Ok((x, y))
}

/// Matrix im rhai-sci-Format (Array aus Zeilen-Arrays) -> DMatrix.
/// Ein flaches Zahlen-Array wird als Spaltenvektor gelesen.
pub fn to_dmatrix(func: &str, m: &Array) -> RResult<DMatrix<f64>> {
    if m.is_empty() {
        return err(func, "leere Matrix");
    }
    if !m[0].is_array() {
        let v = vec_strict(func, m)?;
        return Ok(DMatrix::from_column_slice(v.len(), 1, &v));
    }
    let rows = m.len();
    let mut data = Vec::new();
    let mut cols = None;
    for (i, row) in m.iter().enumerate() {
        let Some(r) = row.read_lock::<Array>() else {
            return err(func, format!("Zeile {i} ist kein Array"));
        };
        let vals = vec_strict(func, &r)?;
        match cols {
            None => cols = Some(vals.len()),
            Some(c) if c != vals.len() => {
                return err(
                    func,
                    format!("Zeile {i} hat {} statt {c} Spalten", vals.len()),
                );
            }
            _ => {}
        }
        data.extend(vals);
    }
    Ok(DMatrix::from_row_slice(rows, cols.unwrap_or(0), &data))
}

pub fn from_dmatrix(m: &DMatrix<f64>) -> Array {
    (0..m.nrows())
        .map(|i| {
            let row: Array = (0..m.ncols())
                .map(|j| Dynamic::from_float(m[(i, j)]))
                .collect();
            Dynamic::from_array(row)
        })
        .collect()
}

pub fn from_vec(v: &[f64]) -> Array {
    v.iter().map(|x| Dynamic::from_float(*x)).collect()
}

pub fn unit() -> Dynamic {
    Dynamic::UNIT
}

pub fn f(x: f64) -> Dynamic {
    Dynamic::from_float(x)
}
