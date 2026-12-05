//! Verteilungen, Spezialfunktionen, beschreibende Statistik und Tests (statrs).
//!
//! Parametrisierung wie MATLAB (z. B. `exppdf(x, mu)` mit Mittelwert mu,
//! `gampdf(x, a, b)` mit Form a und Skala b).

use crate::util::*;
use rhai::{Dynamic, Module};
use statrs::distribution::{
    Beta, Binomial, ChiSquared, Continuous, ContinuousCDF, Discrete, DiscreteCDF, Exp,
    FisherSnedecor, Gamma, LogNormal, Normal, Poisson, StudentsT, Uniform,
};

fn bad(func: &str, e: impl std::fmt::Display) -> Box<rhai::EvalAltResult> {
    format!("{func}: ungueltige Parameter ({e})").into()
}

fn prob(func: &str, p: f64) -> RResult<f64> {
    if !(0.0..=1.0).contains(&p) {
        return err(
            func,
            format!("Wahrscheinlichkeit p={p} liegt nicht in [0, 1]"),
        );
    }
    Ok(p)
}

fn reg1(m: &mut Module, name: &'static str, g: fn(f64) -> RResult<f64>) {
    m.set_native_fn(name, move |a: Dynamic| -> RResult<Dynamic> {
        match num(name, &a)? {
            Some(a) => Ok(f(g(a)?)),
            None => Ok(unit()),
        }
    });
}

fn reg2(m: &mut Module, name: &'static str, g: fn(f64, f64) -> RResult<f64>) {
    m.set_native_fn(name, move |a: Dynamic, b: Dynamic| -> RResult<Dynamic> {
        match (num(name, &a)?, num(name, &b)?) {
            (Some(a), Some(b)) => Ok(f(g(a, b)?)),
            _ => Ok(unit()),
        }
    });
}

fn reg3(m: &mut Module, name: &'static str, g: fn(f64, f64, f64) -> RResult<f64>) {
    m.set_native_fn(
        name,
        move |a: Dynamic, b: Dynamic, c: Dynamic| -> RResult<Dynamic> {
            match (num(name, &a)?, num(name, &b)?, num(name, &c)?) {
                (Some(a), Some(b), Some(c)) => Ok(f(g(a, b, c)?)),
                _ => Ok(unit()),
            }
        },
    );
}

fn count(func: &str, k: f64) -> RResult<u64> {
    if k < 0.0 || k.fract() != 0.0 {
        return err(func, format!("ganze Zahl >= 0 erwartet, erhalten {k}"));
    }
    Ok(k as u64)
}

/// Skalare Verteilungs- und Spezialfunktionen.
pub fn scalar_module() -> Module {
    let mut m = Module::new();
    // Normalverteilung
    reg1(&mut m, "normpdf", |x| Ok(Normal::standard().pdf(x)));
    reg1(&mut m, "normcdf", |x| Ok(Normal::standard().cdf(x)));
    reg1(&mut m, "norminv", |p| {
        Ok(Normal::standard().inverse_cdf(prob("norminv", p)?))
    });
    reg3(&mut m, "normpdf", |x, mu, s| {
        Ok(Normal::new(mu, s).map_err(|e| bad("normpdf", e))?.pdf(x))
    });
    reg3(&mut m, "normcdf", |x, mu, s| {
        Ok(Normal::new(mu, s).map_err(|e| bad("normcdf", e))?.cdf(x))
    });
    reg3(&mut m, "norminv", |p, mu, s| {
        Ok(Normal::new(mu, s)
            .map_err(|e| bad("norminv", e))?
            .inverse_cdf(prob("norminv", p)?))
    });
    // Student-t
    reg2(&mut m, "tpdf", |x, nu| {
        Ok(StudentsT::new(0.0, 1.0, nu)
            .map_err(|e| bad("tpdf", e))?
            .pdf(x))
    });
    reg2(&mut m, "tcdf", |x, nu| {
        Ok(StudentsT::new(0.0, 1.0, nu)
            .map_err(|e| bad("tcdf", e))?
            .cdf(x))
    });
    reg2(&mut m, "tinv", |p, nu| {
        Ok(StudentsT::new(0.0, 1.0, nu)
            .map_err(|e| bad("tinv", e))?
            .inverse_cdf(prob("tinv", p)?))
    });
    // Chi-Quadrat
    reg2(&mut m, "chi2pdf", |x, k| {
        Ok(ChiSquared::new(k).map_err(|e| bad("chi2pdf", e))?.pdf(x))
    });
    reg2(&mut m, "chi2cdf", |x, k| {
        Ok(ChiSquared::new(k).map_err(|e| bad("chi2cdf", e))?.cdf(x))
    });
    reg2(&mut m, "chi2inv", |p, k| {
        Ok(ChiSquared::new(k)
            .map_err(|e| bad("chi2inv", e))?
            .inverse_cdf(prob("chi2inv", p)?))
    });
    // F
    reg3(&mut m, "fpdf", |x, a, b| {
        Ok(FisherSnedecor::new(a, b)
            .map_err(|e| bad("fpdf", e))?
            .pdf(x))
    });
    reg3(&mut m, "fcdf", |x, a, b| {
        Ok(FisherSnedecor::new(a, b)
            .map_err(|e| bad("fcdf", e))?
            .cdf(x))
    });
    reg3(&mut m, "finv", |p, a, b| {
        Ok(FisherSnedecor::new(a, b)
            .map_err(|e| bad("finv", e))?
            .inverse_cdf(prob("finv", p)?))
    });
    // Exponential (mu = Mittelwert)
    reg2(&mut m, "exppdf", |x, mu| {
        Ok(Exp::new(1.0 / mu).map_err(|e| bad("exppdf", e))?.pdf(x))
    });
    reg2(&mut m, "expcdf", |x, mu| {
        Ok(Exp::new(1.0 / mu).map_err(|e| bad("expcdf", e))?.cdf(x))
    });
    reg2(&mut m, "expinv", |p, mu| {
        Ok(Exp::new(1.0 / mu)
            .map_err(|e| bad("expinv", e))?
            .inverse_cdf(prob("expinv", p)?))
    });
    // Gleichverteilung
    reg3(&mut m, "unifpdf", |x, a, b| {
        Ok(Uniform::new(a, b).map_err(|e| bad("unifpdf", e))?.pdf(x))
    });
    reg3(&mut m, "unifcdf", |x, a, b| {
        Ok(Uniform::new(a, b).map_err(|e| bad("unifcdf", e))?.cdf(x))
    });
    // Gamma (a = Form, b = Skala)
    reg3(&mut m, "gampdf", |x, a, b| {
        Ok(Gamma::new(a, 1.0 / b).map_err(|e| bad("gampdf", e))?.pdf(x))
    });
    reg3(&mut m, "gamcdf", |x, a, b| {
        Ok(Gamma::new(a, 1.0 / b).map_err(|e| bad("gamcdf", e))?.cdf(x))
    });
    reg3(&mut m, "gaminv", |p, a, b| {
        Ok(Gamma::new(a, 1.0 / b)
            .map_err(|e| bad("gaminv", e))?
            .inverse_cdf(prob("gaminv", p)?))
    });
    // Beta
    reg3(&mut m, "betapdf", |x, a, b| {
        Ok(Beta::new(a, b).map_err(|e| bad("betapdf", e))?.pdf(x))
    });
    reg3(&mut m, "betacdf", |x, a, b| {
        Ok(Beta::new(a, b).map_err(|e| bad("betacdf", e))?.cdf(x))
    });
    reg3(&mut m, "betainv", |p, a, b| {
        Ok(Beta::new(a, b)
            .map_err(|e| bad("betainv", e))?
            .inverse_cdf(prob("betainv", p)?))
    });
    // Lognormal
    reg3(&mut m, "lognpdf", |x, mu, s| {
        Ok(LogNormal::new(mu, s).map_err(|e| bad("lognpdf", e))?.pdf(x))
    });
    reg3(&mut m, "logncdf", |x, mu, s| {
        Ok(LogNormal::new(mu, s).map_err(|e| bad("logncdf", e))?.cdf(x))
    });
    reg3(&mut m, "logninv", |p, mu, s| {
        Ok(LogNormal::new(mu, s)
            .map_err(|e| bad("logninv", e))?
            .inverse_cdf(prob("logninv", p)?))
    });
    // Poisson
    reg2(&mut m, "poisspdf", |k, l| {
        Ok(Poisson::new(l)
            .map_err(|e| bad("poisspdf", e))?
            .pmf(count("poisspdf", k)?))
    });
    reg2(&mut m, "poisscdf", |k, l| {
        Ok(Poisson::new(l)
            .map_err(|e| bad("poisscdf", e))?
            .cdf(count("poisscdf", k)?))
    });
    // Binomial
    reg3(&mut m, "binopdf", |k, n, p| {
        Ok(Binomial::new(p, count("binopdf", n)?)
            .map_err(|e| bad("binopdf", e))?
            .pmf(count("binopdf", k)?))
    });
    reg3(&mut m, "binocdf", |k, n, p| {
        Ok(Binomial::new(p, count("binocdf", n)?)
            .map_err(|e| bad("binocdf", e))?
            .cdf(count("binocdf", k)?))
    });
    // Spezialfunktionen
    reg1(&mut m, "gamma", |x| Ok(statrs::function::gamma::gamma(x)));
    reg1(&mut m, "gammaln", |x| {
        if x <= 0.0 {
            return err("gammaln", "x muss > 0 sein");
        }
        Ok(statrs::function::gamma::ln_gamma(x))
    });
    reg2(&mut m, "beta", |a, b| {
        if a <= 0.0 || b <= 0.0 {
            return err("beta", "a und b muessen > 0 sein");
        }
        Ok(statrs::function::beta::beta(a, b))
    });
    reg1(&mut m, "erf", |x| Ok(statrs::function::erf::erf(x)));
    reg1(&mut m, "erfc", |x| Ok(statrs::function::erf::erfc(x)));
    reg1(&mut m, "erfinv", |x| {
        if !(-1.0..=1.0).contains(&x) {
            return err("erfinv", "x muss in [-1, 1] liegen");
        }
        Ok(statrs::function::erf::erf_inv(x))
    });
    m
}

use rhai::{Array, Map};

fn mean_of(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn central_moment(x: &[f64], k: i32) -> f64 {
    let m = mean_of(x);
    x.iter().map(|v| (v - m).powi(k)).sum::<f64>() / x.len() as f64
}

fn sample_var(x: &[f64]) -> f64 {
    let m = mean_of(x);
    x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() as f64 - 1.0)
}

fn need(func: &str, x: &[f64], n: usize) -> RResult<()> {
    if x.len() < n {
        return err(
            func,
            format!("mindestens {n} Werte noetig, vorhanden {}", x.len()),
        );
    }
    Ok(())
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean_of(x), mean_of(y));
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx).powi(2);
        syy += (b - my).powi(2);
    }
    sxy / (sxx * syy).sqrt()
}

/// Raenge mit Durchschnittsrang bei Gleichstand (1-basiert).
fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|a, b| {
        x[*a]
            .partial_cmp(&x[*b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

fn two_sided_t(t: f64, df: f64) -> f64 {
    let d = StudentsT::new(0.0, 1.0, df).expect("df > 0");
    2.0 * d.sf(t.abs())
}

fn result(pairs: &[(&str, f64)]) -> Map {
    pairs.iter().map(|(k, v)| ((*k).into(), f(*v))).collect()
}

fn columns(func: &str, m: &Array) -> RResult<Vec<Vec<f64>>> {
    let d = to_dmatrix(func, m)?;
    if d.nrows() < 2 {
        return err(func, "mindestens 2 Zeilen (Beobachtungen) noetig");
    }
    Ok((0..d.ncols())
        .map(|j| d.column(j).iter().copied().collect())
        .collect())
}

fn quantile_sorted(s: &[f64], p: f64) -> f64 {
    let h = (s.len() as f64 - 1.0) * p;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    s[lo] + (h - lo as f64) * (s[hi] - s[lo])
}

fn chi2_result(stat: f64, df: f64) -> RResult<Map> {
    let p = ChiSquared::new(df)
        .map_err(|e| format!("chi2: {e}"))?
        .sf(stat);
    Ok(result(&[("chi2", stat), ("df", df), ("p", p)]))
}

#[rhai::plugin::export_module]
pub mod stats {
    use super::*;

    /// Schiefe (Populationsformel wie MATLAB skewness(x) und SciPy skew(x)).
    #[rhai_fn(return_raw)]
    pub fn skewness(x: Array) -> RResult<Dynamic> {
        let v = vec_skip("skewness", &x)?;
        if v.is_empty() {
            return Ok(unit());
        }
        Ok(f(central_moment(&v, 3) / central_moment(&v, 2).powf(1.5)))
    }

    /// Kurtosis, nicht-exzess (MATLAB kurtosis(x); Normalverteilung = 3).
    #[rhai_fn(return_raw)]
    pub fn kurtosis(x: Array) -> RResult<Dynamic> {
        let v = vec_skip("kurtosis", &x)?;
        if v.is_empty() {
            return Ok(unit());
        }
        Ok(f(central_moment(&v, 4) / central_moment(&v, 2).powi(2)))
    }

    /// Pearson-Korrelation zweier Arrays.
    #[rhai_fn(return_raw)]
    pub fn corr(x: Array, y: Array) -> RResult<Dynamic> {
        let (a, b) = pairs("corr", &x, &y)?;
        if a.len() < 2 {
            return Ok(unit());
        }
        Ok(f(pearson(&a, &b)))
    }

    /// Spearman-Rangkorrelation (Durchschnittsraenge bei Gleichstand).
    #[rhai_fn(return_raw)]
    pub fn spearman(x: Array, y: Array) -> RResult<Dynamic> {
        let (a, b) = pairs("spearman", &x, &y)?;
        if a.len() < 2 {
            return Ok(unit());
        }
        Ok(f(pearson(&ranks(&a), &ranks(&b))))
    }

    /// Stichproben-Kovarianz (n-1).
    #[rhai_fn(return_raw)]
    pub fn cov(x: Array, y: Array) -> RResult<Dynamic> {
        let (a, b) = pairs("cov", &x, &y)?;
        if a.len() < 2 {
            return Ok(unit());
        }
        let (ma, mb) = (mean_of(&a), mean_of(&b));
        Ok(f(a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p - ma) * (q - mb))
            .sum::<f64>()
            / (a.len() as f64 - 1.0)))
    }

    /// Kovarianzmatrix; Spalten = Variablen, Zeilen = Beobachtungen.
    #[rhai_fn(return_raw)]
    pub fn covmat(m: Array) -> RResult<Array> {
        let cols = columns("covmat", &m)?;
        let k = cols.len();
        let mut out = nalgebra::DMatrix::<f64>::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let (mi, mj) = (mean_of(&cols[i]), mean_of(&cols[j]));
                out[(i, j)] = cols[i]
                    .iter()
                    .zip(&cols[j])
                    .map(|(a, b)| (a - mi) * (b - mj))
                    .sum::<f64>()
                    / (cols[i].len() as f64 - 1.0);
            }
        }
        Ok(from_dmatrix(&out))
    }

    /// Korrelationsmatrix; Spalten = Variablen.
    #[rhai_fn(return_raw)]
    pub fn corrcoef(m: Array) -> RResult<Array> {
        let cols = columns("corrcoef", &m)?;
        let k = cols.len();
        let out = nalgebra::DMatrix::<f64>::from_fn(k, k, |i, j| {
            if i == j {
                1.0
            } else {
                pearson(&cols[i], &cols[j])
            }
        });
        Ok(from_dmatrix(&out))
    }

    /// z-Werte (x - Mittelwert) / Standardabweichung (n-1). `()` bleibt an seiner Stelle `()`.
    #[rhai_fn(return_raw)]
    pub fn zscore(x: Array) -> RResult<Array> {
        let v = vec_skip("zscore", &x)?;
        need("zscore", &v, 2)?;
        let (m, s) = (mean_of(&v), sample_var(&v).sqrt());
        x.iter()
            .map(|d| {
                Ok(match num("zscore", d)? {
                    Some(val) => f((val - m) / s),
                    None => unit(),
                })
            })
            .collect()
    }

    /// Quantil mit linearer Interpolation (wie numpy.quantile, Methode "linear").
    /// p als Zahl oder Array von Zahlen.
    #[rhai_fn(return_raw)]
    pub fn quantile(x: Array, p: Dynamic) -> RResult<Dynamic> {
        let mut v = vec_skip("quantile", &x)?;
        if v.is_empty() {
            return Ok(unit());
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let one = |p: f64| -> RResult<Dynamic> {
            if !(0.0..=1.0).contains(&p) {
                return err("quantile", format!("p={p} liegt nicht in [0, 1]"));
            }
            Ok(f(quantile_sorted(&v, p)))
        };
        if p.is_array() {
            let ps = vec_strict("quantile", &p.into_array().unwrap_or_default())?;
            Ok(Dynamic::from_array(
                ps.into_iter().map(one).collect::<RResult<Array>>()?,
            ))
        } else {
            match num("quantile", &p)? {
                Some(p) => one(p),
                None => Ok(unit()),
            }
        }
    }

    /// Shannon-Entropie (Bit) der Werteverteilung; Werte werden ueber ihre Textform gezaehlt.
    pub fn entropy(x: Array) -> Dynamic {
        let mut counts = std::collections::HashMap::<String, usize>::new();
        let mut n = 0usize;
        for v in x.iter().filter(|v| !v.is_unit()) {
            *counts.entry(v.to_string()).or_default() += 1;
            n += 1;
        }
        if n == 0 {
            return unit();
        }
        f(-counts
            .values()
            .map(|c| {
                let p = *c as f64 / n as f64;
                p * p.log2()
            })
            .sum::<f64>())
    }

    /// Gini-Koeffizient (Werte >= 0).
    #[rhai_fn(return_raw)]
    pub fn gini(x: Array) -> RResult<Dynamic> {
        let mut v = vec_skip("gini", &x)?;
        if v.is_empty() {
            return Ok(unit());
        }
        if v.iter().any(|a| *a < 0.0) {
            return err("gini", "Werte muessen >= 0 sein");
        }
        let total: f64 = v.iter().sum();
        if total == 0.0 {
            return Ok(f(0.0));
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len() as f64;
        let weighted: f64 = v
            .iter()
            .enumerate()
            .map(|(i, a)| (i as f64 + 1.0) * a)
            .sum();
        Ok(f(2.0 * weighted / (n * total) - (n + 1.0) / n))
    }

    /// Autokorrelation bei Lag k (wie statsmodels acf).
    #[rhai_fn(return_raw)]
    pub fn autocorr(x: Array, lag: rhai::INT) -> RResult<Dynamic> {
        let v = vec_skip("autocorr", &x)?;
        if lag < 0 || lag as usize >= v.len() {
            return err("autocorr", format!("lag {lag} ausserhalb 0..{}", v.len()));
        }
        let m = mean_of(&v);
        let den: f64 = v.iter().map(|a| (a - m).powi(2)).sum();
        let k = lag as usize;
        let num: f64 = (0..v.len() - k).map(|t| (v[t] - m) * (v[t + k] - m)).sum();
        Ok(f(num / den))
    }

    /// Einstichproben-t-Test gegen mu: #{t, df, p} (zweiseitig).
    #[rhai_fn(return_raw)]
    pub fn ttest(x: Array, mu: rhai::FLOAT) -> RResult<Map> {
        let v = vec_skip("ttest", &x)?;
        need("ttest", &v, 2)?;
        let n = v.len() as f64;
        let t = (mean_of(&v) - mu) / (sample_var(&v).sqrt() / n.sqrt());
        Ok(result(&[
            ("t", t),
            ("df", n - 1.0),
            ("p", two_sided_t(t, n - 1.0)),
        ]))
    }

    #[rhai_fn(name = "ttest", return_raw)]
    pub fn ttest_int(x: Array, mu: rhai::INT) -> RResult<Map> {
        ttest(x, mu as f64)
    }

    /// Welch-t-Test fuer zwei unabhaengige Stichproben: #{t, df, p}.
    #[rhai_fn(return_raw)]
    pub fn ttest2(x: Array, y: Array) -> RResult<Map> {
        let a = vec_skip("ttest2", &x)?;
        let b = vec_skip("ttest2", &y)?;
        need("ttest2", &a, 2)?;
        need("ttest2", &b, 2)?;
        let (na, nb) = (a.len() as f64, b.len() as f64);
        let (va, vb) = (sample_var(&a) / na, sample_var(&b) / nb);
        let t = (mean_of(&a) - mean_of(&b)) / (va + vb).sqrt();
        let df = (va + vb).powi(2) / (va * va / (na - 1.0) + vb * vb / (nb - 1.0));
        Ok(result(&[("t", t), ("df", df), ("p", two_sided_t(t, df))]))
    }

    /// Gepaarter t-Test: #{t, df, p}. Paare mit () fallen weg.
    #[rhai_fn(return_raw)]
    pub fn ttest_paired(x: Array, y: Array) -> RResult<Map> {
        let (a, b) = pairs("ttest_paired", &x, &y)?;
        let d: Array = a.iter().zip(&b).map(|(p, q)| f(p - q)).collect();
        ttest(d, 0.0)
    }

    /// z-Test mit bekannter Standardabweichung sigma: #{z, p} (zweiseitig).
    #[rhai_fn(return_raw)]
    pub fn ztest(x: Array, mu: Dynamic, sigma: Dynamic) -> RResult<Map> {
        let v = vec_skip("ztest", &x)?;
        need("ztest", &v, 1)?;
        let mu = req("ztest", "mu", &mu)?;
        let sigma = req("ztest", "sigma", &sigma)?;
        if sigma <= 0.0 {
            return err("ztest", "sigma muss > 0 sein");
        }
        let z = (mean_of(&v) - mu) / (sigma / (v.len() as f64).sqrt());
        Ok(result(&[
            ("z", z),
            ("p", 2.0 * Normal::standard().sf(z.abs())),
        ]))
    }

    /// Chi-Quadrat-Anpassungstest, erwartet gleichverteilt: #{chi2, df, p}.
    #[rhai_fn(name = "chi2gof", return_raw)]
    pub fn chi2gof_uniform(observed: Array) -> RResult<Map> {
        let o = vec_strict("chi2gof", &observed)?;
        need("chi2gof", &o, 2)?;
        let e = o.iter().sum::<f64>() / o.len() as f64;
        chi2_result(
            o.iter().map(|v| (v - e).powi(2) / e).sum(),
            o.len() as f64 - 1.0,
        )
    }

    /// Chi-Quadrat-Anpassungstest mit erwarteten Haeufigkeiten: #{chi2, df, p}.
    #[rhai_fn(return_raw)]
    pub fn chi2gof(observed: Array, expected: Array) -> RResult<Map> {
        let o = vec_strict("chi2gof", &observed)?;
        let e = vec_strict("chi2gof", &expected)?;
        if o.len() != e.len() || o.len() < 2 {
            return err(
                "chi2gof",
                "observed und expected brauchen gleiche Laenge >= 2",
            );
        }
        if e.iter().any(|v| *v <= 0.0) {
            return err("chi2gof", "erwartete Haeufigkeiten muessen > 0 sein");
        }
        chi2_result(
            o.iter().zip(&e).map(|(a, b)| (a - b).powi(2) / b).sum(),
            o.len() as f64 - 1.0,
        )
    }

    /// Chi-Quadrat-Unabhaengigkeitstest fuer eine Kontingenztafel (ohne Yates-Korrektur).
    #[rhai_fn(return_raw)]
    pub fn chi2test(table: Array) -> RResult<Map> {
        let t = to_dmatrix("chi2test", &table)?;
        if t.nrows() < 2 || t.ncols() < 2 {
            return err("chi2test", "Tafel braucht mindestens 2x2");
        }
        let total = t.sum();
        let rows: Vec<f64> = (0..t.nrows()).map(|i| t.row(i).sum()).collect();
        let cols: Vec<f64> = (0..t.ncols()).map(|j| t.column(j).sum()).collect();
        let mut stat = 0.0;
        for i in 0..t.nrows() {
            for j in 0..t.ncols() {
                let e = rows[i] * cols[j] / total;
                if e == 0.0 {
                    return err("chi2test", "Zeile oder Spalte mit Summe 0");
                }
                stat += (t[(i, j)] - e).powi(2) / e;
            }
        }
        chi2_result(stat, ((t.nrows() - 1) * (t.ncols() - 1)) as f64)
    }

    /// Konfidenzintervall fuer den Mittelwert (t-Verteilung): #{mean, lower, upper}.
    #[rhai_fn(return_raw)]
    pub fn ci_mean(x: Array, level: rhai::FLOAT) -> RResult<Map> {
        if !(0.0..1.0).contains(&level) || level == 0.0 {
            return err("ci_mean", "level muss in (0, 1) liegen");
        }
        let v = vec_skip("ci_mean", &x)?;
        need("ci_mean", &v, 2)?;
        let n = v.len() as f64;
        let m = mean_of(&v);
        let q = StudentsT::new(0.0, 1.0, n - 1.0)
            .expect("df>0")
            .inverse_cdf(0.5 + level / 2.0);
        let h = q * sample_var(&v).sqrt() / n.sqrt();
        Ok(result(&[("mean", m), ("lower", m - h), ("upper", m + h)]))
    }

    #[rhai_fn(name = "ci_mean", return_raw)]
    pub fn ci_mean95(x: Array) -> RResult<Map> {
        ci_mean(x, 0.95)
    }
}
