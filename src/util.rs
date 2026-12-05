//! Shared conversions between Rhai values and Rust numbers.
//!
//! Null rule (applies to the whole library):
//! - Scalar functions: `()` as an argument -> result `()`.
//! - Aggregates over arrays: `()` elements are skipped; if nothing remains,
//!   the result is `()`.
//! - Pairwise functions (correlation, paired tests): pairs in which either
//!   side is `()` are dropped.
//! - Matrices: `()` in a matrix is an error (no silent NaN).
//! - Invalid parameters (e.g. sigma <= 0) are an error.

use nalgebra::DMatrix;
use rhai::{Array, Dynamic, EvalAltResult};
pub use rhai::{FLOAT, INT};

pub type RResult<T> = Result<T, Box<EvalAltResult>>;

/// Error prefixed with the function name.
pub fn err<T>(func: &str, msg: impl std::fmt::Display) -> RResult<T> {
    Err(format!("{func}: {msg}").into())
}

/// Reads a number from a Dynamic. `()` -> `None`, int/float -> `Some`, otherwise an error.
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
    err(func, format!("expected a number, got: {}", v.type_name()))
}

/// A number that must not be `()` (a parameter).
pub fn req(func: &str, name: &str, v: &Dynamic) -> RResult<f64> {
    match num(func, v)? {
        Some(x) => Ok(x),
        None => err(func, format!("parameter '{name}' must not be ()")),
    }
}

/// Array -> numbers; `()` elements are skipped.
pub fn vec_skip(func: &str, a: &Array) -> RResult<Vec<f64>> {
    let mut out = Vec::with_capacity(a.len());
    for v in a {
        if let Some(x) = num(func, v)? {
            out.push(x);
        }
    }
    Ok(out)
}

/// Array -> numbers; `()` is an error (vectors for algorithms).
pub fn vec_strict(func: &str, a: &Array) -> RResult<Vec<f64>> {
    a.iter()
        .enumerate()
        .map(|(i, v)| match num(func, v)? {
            Some(x) => Ok(x),
            None => err(func, format!("element {i} is ()")),
        })
        .collect()
}

/// Two arrays pairwise; pairs containing `()` are dropped.
pub fn pairs(func: &str, a: &Array, b: &Array) -> RResult<(Vec<f64>, Vec<f64>)> {
    if a.len() != b.len() {
        return err(func, format!("unequal lengths {} and {}", a.len(), b.len()));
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

/// Matrix in rhai-sci format (array of row arrays) -> DMatrix.
/// A flat array of numbers is read as a column vector.
pub fn to_dmatrix(func: &str, m: &Array) -> RResult<DMatrix<f64>> {
    if m.is_empty() {
        return err(func, "empty matrix");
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
            return err(func, format!("row {i} is not an array"));
        };
        let vals = vec_strict(func, &r)?;
        match cols {
            None => cols = Some(vals.len()),
            Some(c) if c != vals.len() => {
                return err(
                    func,
                    format!("row {i} has {} columns instead of {c}", vals.len()),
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
