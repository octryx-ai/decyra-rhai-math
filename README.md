# decyra-rhai-math

Mathematics, statistics, optimization, FFT, differential equations, time, geo and text for
[Rhai](https://rhai.rs). The library **complements [rhai-sci](https://github.com/rhaiscript/rhai-sci)**
and does not override any of its function names. Together, the two cover the core of MATLAB,
plus parts of the Statistics, Optimization and Signal Processing Toolboxes.

The computations use established Rust crates, not hand-written numerics:
nalgebra, statrs, argmin, rustfft, ode_solvers, rand/rand_distr, jiff, regex, strsim.
Every numeric value is checked against SciPy/NumPy (`tests/reference.json`, 109 cases).

## Integration

```toml
[dependencies]
rhai = "1.27"
rhai-sci = { version = "0.4", default-features = false, features = ["nalgebra", "rand"] }
decyra-rhai-math = { path = "../decyra-rhai-math" }
```

```rust
use rhai::packages::Package;

let mut engine = rhai::Engine::new();
engine.register_global_module(rhai_sci::SciPackage::new().as_shared_module()); // optional
decyra_rhai_math::register(&mut engine);
```

Example: `cargo run --example run` runs `examples/analyse.rhai`.

## Null rule

| Case | Behavior |
|---|---|
| Scalar function with `()` as argument | Result `()` (`normcdf(())` → `()`) |
| Aggregate over an array | `()` elements are skipped; if nothing remains → `()` |
| `zscore` | `()` stays `()` in its position |
| Pairwise (`corr`, `spearman`, `cov`, `ttest_paired`) | Pairs containing `()` are dropped |
| `()` in a matrix, signal (FFT), start value or ODE state | Error, so that no silent NaN arises |
| Invalid parameters (σ ≤ 0, p ∉ [0, 1], unknown time zone …) | Error with function name and reason |
| Error in a passed-in Rhai function (optimization, ODE) | Reported as a Rhai error, never as a panic |

## Functions

Matrices use the rhai-sci format: an array of row arrays. Complex results are returned as
`#{re: [...], im: [...]}`. The parameterization follows MATLAB.

### Distributions and special functions
| Distribution | pdf / pmf | cdf | inv (quantile) |
|---|---|---|---|
| Normal | `normpdf(x[, mu, sigma])` | `normcdf` | `norminv(p[, mu, sigma])` |
| Student's t | `tpdf(x, nu)` | `tcdf` | `tinv` |
| Chi² | `chi2pdf(x, k)` | `chi2cdf` | `chi2inv` |
| F | `fpdf(x, d1, d2)` | `fcdf` | `finv` |
| Exponential (mu = mean) | `exppdf(x, mu)` | `expcdf` | `expinv` |
| Uniform | `unifpdf(x, a, b)` | `unifcdf` | – |
| Gamma (a = shape, b = scale) | `gampdf(x, a, b)` | `gamcdf` | `gaminv` |
| Beta | `betapdf(x, a, b)` | `betacdf` | `betainv` |
| Lognormal | `lognpdf(x, mu, sigma)` | `logncdf` | `logninv` |
| Poisson | `poisspdf(k, lambda)` | `poisscdf` | – |
| Binomial | `binopdf(k, n, p)` | `binocdf` | – |

Special functions: `gamma`, `gammaln`, `beta(a, b)`, `erf`, `erfc`, `erfinv`.

### Descriptive statistics
`skewness(x)` (population, like MATLAB and SciPy), `kurtosis(x)` (non-excess, normal = 3, like MATLAB),
`corr(x, y)` (Pearson), `spearman(x, y)`, `cov(x, y)` (n-1), `covmat(M)`, `corrcoef(M)` (columns = variables),
`zscore(x)` (n-1), `quantile(x, p | [p...])` (linear, like NumPy), `entropy(values)` (bits),
`gini(x)`, `autocorr(x, lag)`.
Mean, median, standard deviation, variance, `prctile`, `iqr`, `mad` and `regress` are provided by rhai-sci.

### Tests
| Function | Result |
|---|---|
| `ttest(x, mu)` | `#{t, df, p}` (one-sample, two-sided) |
| `ttest2(x, y)` | `#{t, df, p}` (Welch) |
| `ttest_paired(x, y)` | `#{t, df, p}` |
| `ztest(x, mu, sigma)` | `#{z, p}` |
| `chi2gof(observed[, expected])` | `#{chi2, df, p}` |
| `chi2test(table)` | `#{chi2, df, p}` (independence, without Yates' correction) |
| `ci_mean(x[, level])` | `#{mean, lower, upper}` (default 0.95) |

### Linear algebra (nalgebra)
`det`, `trace`, `rank`, `norm(M[, 1 | 2 | "inf" | "fro"])`, `cond`, `solve(A, b)` (least squares for
overdetermined systems), `lu(A)` → `#{l, u, p}` with `P·A = L·U`, `chol(A)` (lower triangular matrix),
`pinv`, `eig(A)` → `#{re, im}` (including complex eigenvalues, sorted in descending order), `kron`.
`inv`, `eigs`, `svd`, `qr`, `mtimes` and `transpose` are provided by rhai-sci.

### Random numbers
`set_seed(n)`, `randn(n)`, `random_normal(mu, sigma, n)`, `random_uniform(a, b, n)`,
`random_exp(mu, n)`, `random_poisson(lambda, n)`, `random_binomial(trials, p, n)`.

### Optimization and root finding (argmin)
The objective function is a Rhai closure or `Fn("name")`.

| Function | Method | Result |
|---|---|---|
| `fminsearch(f, x0)` | Nelder-Mead, f receives an array | `#{x, fval, iterations, converged}` |
| `fminbnd(f, a, b)` | Brent | `#{x, fval, iterations, converged}` |
| `fzero(f, a, b)` | Brent, requires a sign change | x |

### FFT (rustfft)
`fft(x)` or `fft(#{re, im})` → `#{re, im}` (unnormalized), `ifft(#{re, im})` (with 1/n),
`fft_abs(x)`, `fftfreq(n, fs)`.

### Differential equations (ode_solvers)
`ode45(f, [t0, t1], y0[, #{rtol, atol, step}])` with `f(t, y) -> Array` → `#{t: [...], y: [[...], ...]}`.
Method: Dormand-Prince 5(4) with adaptive step size control. Defaults: rtol 1e-6, atol 1e-9,
output interval (t1 - t0) / 100.

### Time (jiff)
Timestamps are **epoch milliseconds (INT)**. The time zone is optional as the last argument
(IANA, e.g. `"Europe/Zurich"`); the default is UTC. Durations are given as text:
`"500ms"`, `"30s"`, `"5m"`, `"1h30m"`, `"2d"`, `"1w"`.

`now_ms()`, `parse_datetime(s[, tz])`, `format_datetime(ts, fmt[, tz])`, `duration_ms(d)`,
`add_duration(ts, d)`, `sub_duration(ts, d)`, `within(ts, now, d)`, `diff_days/diff_hours/diff_minutes(a, b)`,
`start_of_day(ts[, tz])`, `time_bucket(ts, d)`, `is_business_hours(ts, tz, start_hour, end_hour)`,
`hour_of_day`, `minute_of_hour`, `day_of_week` (Mon = 1), `day_of_month`, `day_of_year`, `month_of_year`,
`year_of`, `quarter_of_year`, `week_of_year` (ISO), `is_weekend`.

### Geo
`geo_distance_km(lat1, lon1, lat2, lon2)`, `geo_distance_miles`, `geo_in_radius(lat, lon, clat, clon, km)`,
`geo_bbox_contains(lat, lon, min_lat, min_lon, max_lat, max_lon)` (the antimeridian is taken into account).
Computed with the haversine formula on a sphere, mean Earth radius 6371.0088 km.

### Text (only what Rhai cannot do itself)
`regex_match`, `regex_extract` (first group, otherwise the whole match, otherwise `()`), `regex_find_all`,
`regex_replace` (`$1` allowed in the replacement), `regex_split`, `levenshtein`, `damerau_levenshtein`,
`levenshtein_similarity`, `jaro_winkler`, `dice_similarity`, `string_entropy`.
Compiled patterns are cached. The regex engine runs in linear time and is therefore
not vulnerable to ReDoS.

## Example: velocity directly in the script

```rhai
let now = tx.ts;
let recent = history.filter(|t| within(t.ts, now, "5m"));
let ratio = recent.len() / max(baseline, 1.0);
```

## Tests

```bash
cargo test                       # SciPy reference values + behavior (null rule, errors, seeds)
python3 tools/gen_reference.py   # regenerate reference values (numpy, scipy)
```

## Limitations

- No symbolic mathematics.
- Matrices are converted between Rhai arrays and nalgebra on every call. For very large
  matrices, a dedicated matrix type would be faster.
- `ode45` is intended for non-stiff systems; stiff systems are not yet covered.
- Geo computes on a sphere. Survey-grade accuracy would require an ellipsoid model.
- Still open (stage 2): adaptive integration, splines, linear and quadratic programming,
  sparse matrices, automatic differentiation.

## License

Apache License 2.0, see [LICENSE](LICENSE).
