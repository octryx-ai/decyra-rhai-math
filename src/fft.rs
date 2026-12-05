//! Fourier-Transformation (rustfft). Komplexe Werte als #{re: [...], im: [...]}.

use rhai::plugin::*;

use crate::util::*;
use num_complex::Complex;
use rhai::{Array, Map};
use rustfft::FftPlanner;

fn to_map(buf: &[Complex<f64>]) -> Map {
    let mut m = Map::new();
    m.insert(
        "re".into(),
        Dynamic::from_array(buf.iter().map(|c| f(c.re)).collect()),
    );
    m.insert(
        "im".into(),
        Dynamic::from_array(buf.iter().map(|c| f(c.im)).collect()),
    );
    m
}

fn run(mut buf: Vec<Complex<f64>>, inverse: bool) -> Vec<Complex<f64>> {
    let mut planner = FftPlanner::new();
    let plan = if inverse {
        planner.plan_fft_inverse(buf.len())
    } else {
        planner.plan_fft_forward(buf.len())
    };
    plan.process(&mut buf);
    if inverse {
        let n = buf.len() as f64;
        buf.iter_mut().for_each(|c| *c /= n);
    }
    buf
}

fn from_map(func: &str, m: &Map) -> RResult<Vec<Complex<f64>>> {
    let get = |k: &str| -> RResult<Vec<f64>> {
        match m
            .get(k)
            .and_then(|v| v.read_lock::<Array>().map(|a| a.clone()))
        {
            Some(a) => vec_strict(func, &a),
            None => err(func, format!("Map braucht das Feld '{k}' als Array")),
        }
    };
    let (re, im) = (get("re")?, get("im")?);
    if re.len() != im.len() {
        return err(func, "re und im haben ungleiche Laengen");
    }
    Ok(re
        .into_iter()
        .zip(im)
        .map(|(r, i)| Complex::new(r, i))
        .collect())
}

#[export_module]
pub mod fft {
    use super::*;

    /// FFT eines reellen Signals: #{re, im} (gleiche Laenge, unnormiert wie MATLAB fft).
    #[rhai_fn(return_raw)]
    pub fn fft(x: Array) -> RResult<Map> {
        let v = vec_strict("fft", &x)?;
        if v.is_empty() {
            return err("fft", "leeres Signal");
        }
        Ok(to_map(&run(
            v.into_iter().map(|r| Complex::new(r, 0.0)).collect(),
            false,
        )))
    }

    /// FFT eines komplexen Signals #{re, im}.
    #[rhai_fn(name = "fft", return_raw)]
    pub fn fft_complex(x: Map) -> RResult<Map> {
        Ok(to_map(&run(from_map("fft", &x)?, false)))
    }

    /// Inverse FFT (mit 1/n normiert wie MATLAB ifft): #{re, im}.
    #[rhai_fn(return_raw)]
    pub fn ifft(x: Map) -> RResult<Map> {
        Ok(to_map(&run(from_map("ifft", &x)?, true)))
    }

    /// Betrag des Spektrums |FFT(x)|.
    #[rhai_fn(return_raw)]
    pub fn fft_abs(x: Array) -> RResult<Array> {
        let v = vec_strict("fft_abs", &x)?;
        if v.is_empty() {
            return err("fft_abs", "leeres Signal");
        }
        Ok(
            run(v.into_iter().map(|r| Complex::new(r, 0.0)).collect(), false)
                .iter()
                .map(|c| f(c.norm()))
                .collect(),
        )
    }

    /// Frequenzachse zu einer FFT der Laenge n bei Abtastrate fs (wie numpy.fft.fftfreq * fs).
    #[rhai_fn(return_raw)]
    pub fn fftfreq(n: INT, fs: Dynamic) -> RResult<Array> {
        let fs = req("fftfreq", "fs", &fs)?;
        if n <= 0 {
            return err("fftfreq", "n muss > 0 sein");
        }
        let half = (n - 1) / 2 + 1;
        Ok((0..n)
            .map(|k| f(if k < half { k } else { k - n } as f64 * fs / n as f64))
            .collect())
    }
}
