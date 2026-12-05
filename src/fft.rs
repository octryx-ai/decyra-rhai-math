//! Fourier transform (rustfft). Complex values as #{re: [...], im: [...]}.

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
            None => err(func, format!("map needs the field '{k}' as an array")),
        }
    };
    let (re, im) = (get("re")?, get("im")?);
    if re.len() != im.len() {
        return err(func, "re and im have unequal lengths");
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

    /// FFT of a real signal: #{re, im} (same length, unnormalized like MATLAB fft).
    #[rhai_fn(return_raw)]
    pub fn fft(x: Array) -> RResult<Map> {
        let v = vec_strict("fft", &x)?;
        if v.is_empty() {
            return err("fft", "empty signal");
        }
        Ok(to_map(&run(
            v.into_iter().map(|r| Complex::new(r, 0.0)).collect(),
            false,
        )))
    }

    /// FFT of a complex signal #{re, im}.
    #[rhai_fn(name = "fft", return_raw)]
    pub fn fft_complex(x: Map) -> RResult<Map> {
        Ok(to_map(&run(from_map("fft", &x)?, false)))
    }

    /// Inverse FFT (normalized by 1/n like MATLAB ifft): #{re, im}.
    #[rhai_fn(return_raw)]
    pub fn ifft(x: Map) -> RResult<Map> {
        Ok(to_map(&run(from_map("ifft", &x)?, true)))
    }

    /// Magnitude of the spectrum |FFT(x)|.
    #[rhai_fn(return_raw)]
    pub fn fft_abs(x: Array) -> RResult<Array> {
        let v = vec_strict("fft_abs", &x)?;
        if v.is_empty() {
            return err("fft_abs", "empty signal");
        }
        Ok(
            run(v.into_iter().map(|r| Complex::new(r, 0.0)).collect(), false)
                .iter()
                .map(|c| f(c.norm()))
                .collect(),
        )
    }

    /// Frequency axis for an FFT of length n at sample rate fs (like numpy.fft.fftfreq * fs).
    #[rhai_fn(return_raw)]
    pub fn fftfreq(n: INT, fs: Dynamic) -> RResult<Array> {
        let fs = req("fftfreq", "fs", &fs)?;
        if n <= 0 {
            return err("fftfreq", "n must be > 0");
        }
        let half = (n - 1) / 2 + 1;
        Ok((0..n)
            .map(|k| f(if k < half { k } else { k - n } as f64 * fs / n as f64))
            .collect())
    }
}
