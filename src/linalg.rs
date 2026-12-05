//! Lineare Algebra ueber nalgebra. Ergaenzt rhai-sci (inv, eigs, svd, qr),
//! ohne dessen Namen zu ueberschreiben.

use rhai::plugin::*;

use crate::util::*;
use nalgebra::DMatrix;
use rhai::{Array, Dynamic, Map};

fn square(func: &str, m: &DMatrix<f64>) -> RResult<()> {
    if m.nrows() != m.ncols() {
        return err(
            func,
            format!(
                "quadratische Matrix erwartet, erhalten {}x{}",
                m.nrows(),
                m.ncols()
            ),
        );
    }
    Ok(())
}

#[export_module]
pub mod linalg {
    use super::*;

    /// Determinante.
    #[rhai_fn(return_raw)]
    pub fn det(m: Array) -> RResult<Dynamic> {
        let a = to_dmatrix("det", &m)?;
        square("det", &a)?;
        Ok(f(a.determinant()))
    }

    /// Spur (Summe der Diagonale).
    #[rhai_fn(return_raw)]
    pub fn trace(m: Array) -> RResult<Dynamic> {
        let a = to_dmatrix("trace", &m)?;
        square("trace", &a)?;
        Ok(f(a.trace()))
    }

    /// Rang (SVD, Toleranz wie MATLAB: max(size) * eps * sigma_max).
    #[rhai_fn(return_raw)]
    pub fn rank(m: Array) -> RResult<Dynamic> {
        let a = to_dmatrix("rank", &m)?;
        let svd = a.clone().svd(false, false);
        let smax = svd.singular_values.max();
        let tol = (a.nrows().max(a.ncols()) as f64) * f64::EPSILON * smax;
        Ok(Dynamic::from_int(
            svd.singular_values.iter().filter(|s| **s > tol).count() as i64,
        ))
    }

    /// Frobenius-Norm (Matrix) bzw. euklidische Norm (Vektor).
    #[rhai_fn(name = "norm", return_raw)]
    pub fn norm_fro(m: Array) -> RResult<Dynamic> {
        Ok(f(to_dmatrix("norm", &m)?.norm()))
    }

    /// Norm mit Typ: 1, 2, "inf", "fro".
    #[rhai_fn(name = "norm", return_raw)]
    pub fn norm_kind(m: Array, kind: Dynamic) -> RResult<Dynamic> {
        let a = to_dmatrix("norm", &m)?;
        let is_vec = a.ncols() == 1 || a.nrows() == 1;
        let k = if kind.is_string() {
            kind.into_string().unwrap_or_default()
        } else {
            kind.to_string()
        };
        let v = match k.as_str() {
            "fro" => a.norm(),
            "1" | "1.0" if is_vec => a.iter().map(|x| x.abs()).sum(),
            "1" | "1.0" => (0..a.ncols())
                .map(|j| a.column(j).iter().map(|x| x.abs()).sum::<f64>())
                .fold(0.0, f64::max),
            "2" | "2.0" if is_vec => a.norm(),
            "2" | "2.0" => a.svd(false, false).singular_values.max(),
            "inf" if is_vec => a.iter().map(|x| x.abs()).fold(0.0, f64::max),
            "inf" => (0..a.nrows())
                .map(|i| a.row(i).iter().map(|x| x.abs()).sum::<f64>())
                .fold(0.0, f64::max),
            other => {
                return err(
                    "norm",
                    format!("unbekannter Normtyp '{other}' (1, 2, \"inf\", \"fro\")"),
                )
            }
        };
        Ok(f(v))
    }

    /// Konditionszahl (2-Norm).
    #[rhai_fn(return_raw)]
    pub fn cond(m: Array) -> RResult<Dynamic> {
        let s = to_dmatrix("cond", &m)?.svd(false, false).singular_values;
        let min = s.min();
        Ok(f(if min == 0.0 {
            f64::INFINITY
        } else {
            s.max() / min
        }))
    }

    /// Loest A x = b (LU mit Pivotisierung; ueberbestimmt: kleinste Quadrate per SVD).
    #[rhai_fn(return_raw)]
    pub fn solve(a: Array, b: Array) -> RResult<Array> {
        let am = to_dmatrix("solve", &a)?;
        let bm = to_dmatrix("solve", &b)?;
        if am.nrows() != bm.nrows() {
            return err(
                "solve",
                format!("A hat {} Zeilen, b hat {}", am.nrows(), bm.nrows()),
            );
        }
        let x = if am.is_square() {
            match am.clone().lu().solve(&bm) {
                Some(x) => x,
                None => return err("solve", "Matrix ist singulaer"),
            }
        } else {
            am.svd(true, true)
                .solve(&bm, 1e-12)
                .map_err(|e| format!("solve: {e}"))?
        };
        // Vektor rein -> Vektor raus
        if b.first().map(|v| !v.is_array()).unwrap_or(false) {
            Ok(from_vec(x.column(0).as_slice()))
        } else {
            Ok(from_dmatrix(&x))
        }
    }

    /// LU-Zerlegung: #{l, u, p} mit P A = L U.
    #[rhai_fn(return_raw)]
    pub fn lu(m: Array) -> RResult<Map> {
        let a = to_dmatrix("lu", &m)?;
        square("lu", &a)?;
        let n = a.nrows();
        let lu = a.lu();
        let mut p = DMatrix::<f64>::identity(n, n);
        lu.p().permute_rows(&mut p);
        let mut out = Map::new();
        out.insert("l".into(), Dynamic::from_array(from_dmatrix(&lu.l())));
        out.insert("u".into(), Dynamic::from_array(from_dmatrix(&lu.u())));
        out.insert("p".into(), Dynamic::from_array(from_dmatrix(&p)));
        Ok(out)
    }

    /// Cholesky: untere Dreiecksmatrix L mit A = L L^T. Fehler, wenn A nicht positiv definit.
    #[rhai_fn(return_raw)]
    pub fn chol(m: Array) -> RResult<Array> {
        let a = to_dmatrix("chol", &m)?;
        square("chol", &a)?;
        match a.cholesky() {
            Some(c) => Ok(from_dmatrix(&c.l())),
            None => err("chol", "Matrix ist nicht symmetrisch positiv definit"),
        }
    }

    /// Pseudoinverse (Moore-Penrose).
    #[rhai_fn(return_raw)]
    pub fn pinv(m: Array) -> RResult<Array> {
        let a = to_dmatrix("pinv", &m)?;
        let tol = (a.nrows().max(a.ncols()) as f64)
            * f64::EPSILON
            * a.clone().svd(false, false).singular_values.max();
        let p = a.pseudo_inverse(tol).map_err(|e| format!("pinv: {e}"))?;
        Ok(from_dmatrix(&p))
    }

    /// Eigenwerte, auch komplexe (Schur-Zerlegung): #{re: [...], im: [...]}.
    /// Symmetrische Matrizen werden mit dem symmetrischen Verfahren gerechnet (exakt reell).
    #[rhai_fn(return_raw)]
    pub fn eig(m: Array) -> RResult<Map> {
        let a = to_dmatrix("eig", &m)?;
        square("eig", &a)?;
        let symmetric = a.relative_eq(&a.transpose(), 1e-12, 1e-12);
        let mut vals: Vec<(f64, f64)> = if symmetric {
            a.symmetric_eigenvalues()
                .iter()
                .map(|x| (*x, 0.0))
                .collect()
        } else {
            a.complex_eigenvalues()
                .iter()
                .map(|c| (c.re, c.im))
                .collect()
        };
        // stabile Reihenfolge: absteigend nach Realteil, dann Imaginaerteil
        vals.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        let mut out = Map::new();
        out.insert(
            "re".into(),
            Dynamic::from_array(vals.iter().map(|v| f(v.0)).collect()),
        );
        out.insert(
            "im".into(),
            Dynamic::from_array(vals.iter().map(|v| f(v.1)).collect()),
        );
        Ok(out)
    }

    /// Kronecker-Produkt.
    #[rhai_fn(return_raw)]
    pub fn kron(a: Array, b: Array) -> RResult<Array> {
        Ok(from_dmatrix(
            &to_dmatrix("kron", &a)?.kronecker(&to_dmatrix("kron", &b)?),
        ))
    }
}
