# decyra-rhai-math

Mathematik, Statistik, Optimierung, FFT, Differentialgleichungen, Zeit, Geo und Text für
[Rhai](https://rhai.rs). Die Bibliothek **ergänzt [rhai-sci](https://github.com/rhaiscript/rhai-sci)**
und überschreibt keinen ihrer Funktionsnamen. Zusammen decken beide den Grundumfang von MATLAB ab,
dazu Teile der Statistics, Optimization und Signal Processing Toolbox.

Gerechnet wird mit etablierten Rust-Crates, nicht mit selbst geschriebener Numerik:
nalgebra, statrs, argmin, rustfft, ode_solvers, rand/rand_distr, jiff, regex, strsim.
Jeder Zahlenwert ist gegen SciPy/NumPy geprüft (`tests/reference.json`, 109 Fälle).

## Einbinden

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

Beispiel: `cargo run --example run` führt `examples/analyse.rhai` aus.

## Null-Regel

| Fall | Verhalten |
|---|---|
| Skalare Funktion mit `()` als Argument | Ergebnis `()` (`normcdf(())` → `()`) |
| Aggregat über ein Array | `()`-Elemente werden übersprungen; bleibt nichts übrig → `()` |
| `zscore` | `()` bleibt an seiner Stelle `()` |
| Paarweise (`corr`, `spearman`, `cov`, `ttest_paired`) | Paare mit `()` fallen weg |
| `()` in Matrix, Signal (FFT), Startwert oder ODE-Zustand | Fehler, damit kein stilles NaN entsteht |
| Ungültige Parameter (σ ≤ 0, p ∉ [0, 1], unbekannte Zeitzone …) | Fehler mit Funktionsname und Grund |
| Fehler in einer übergebenen Rhai-Funktion (Optimierung, ODE) | Wird als Rhai-Fehler gemeldet, nie als Panic |

## Funktionen

Matrizen haben das rhai-sci-Format: ein Array aus Zeilen-Arrays. Komplexe Ergebnisse kommen als
`#{re: [...], im: [...]}`. Die Parametrisierung folgt MATLAB.

### Verteilungen und Spezialfunktionen
| Verteilung | pdf / pmf | cdf | inv (Quantil) |
|---|---|---|---|
| Normal | `normpdf(x[, mu, sigma])` | `normcdf` | `norminv(p[, mu, sigma])` |
| Student-t | `tpdf(x, nu)` | `tcdf` | `tinv` |
| Chi² | `chi2pdf(x, k)` | `chi2cdf` | `chi2inv` |
| F | `fpdf(x, d1, d2)` | `fcdf` | `finv` |
| Exponential (mu = Mittelwert) | `exppdf(x, mu)` | `expcdf` | `expinv` |
| Gleichverteilung | `unifpdf(x, a, b)` | `unifcdf` | – |
| Gamma (a = Form, b = Skala) | `gampdf(x, a, b)` | `gamcdf` | `gaminv` |
| Beta | `betapdf(x, a, b)` | `betacdf` | `betainv` |
| Lognormal | `lognpdf(x, mu, sigma)` | `logncdf` | `logninv` |
| Poisson | `poisspdf(k, lambda)` | `poisscdf` | – |
| Binomial | `binopdf(k, n, p)` | `binocdf` | – |

Spezialfunktionen: `gamma`, `gammaln`, `beta(a, b)`, `erf`, `erfc`, `erfinv`.

### Beschreibende Statistik
`skewness(x)` (Population, wie MATLAB und SciPy), `kurtosis(x)` (nicht-Exzess, Normal = 3, wie MATLAB),
`corr(x, y)` (Pearson), `spearman(x, y)`, `cov(x, y)` (n-1), `covmat(M)`, `corrcoef(M)` (Spalten = Variablen),
`zscore(x)` (n-1), `quantile(x, p | [p...])` (linear wie NumPy), `entropy(values)` (Bit),
`gini(x)`, `autocorr(x, lag)`.
Mittelwert, Median, Standardabweichung, Varianz, `prctile`, `iqr`, `mad` und `regress` liefert rhai-sci.

### Tests
| Funktion | Ergebnis |
|---|---|
| `ttest(x, mu)` | `#{t, df, p}` (Einstichprobe, zweiseitig) |
| `ttest2(x, y)` | `#{t, df, p}` (Welch) |
| `ttest_paired(x, y)` | `#{t, df, p}` |
| `ztest(x, mu, sigma)` | `#{z, p}` |
| `chi2gof(observed[, expected])` | `#{chi2, df, p}` |
| `chi2test(table)` | `#{chi2, df, p}` (Unabhängigkeit, ohne Yates-Korrektur) |
| `ci_mean(x[, level])` | `#{mean, lower, upper}` (Standard 0.95) |

### Lineare Algebra (nalgebra)
`det`, `trace`, `rank`, `norm(M[, 1 | 2 | "inf" | "fro"])`, `cond`, `solve(A, b)` (bei überbestimmten
Systemen kleinste Quadrate), `lu(A)` → `#{l, u, p}` mit `P·A = L·U`, `chol(A)` (untere Dreiecksmatrix),
`pinv`, `eig(A)` → `#{re, im}` (auch komplexe Eigenwerte, absteigend sortiert), `kron`.
`inv`, `eigs`, `svd`, `qr`, `mtimes` und `transpose` liefert rhai-sci.

### Zufallszahlen
`set_seed(n)`, `randn(n)`, `random_normal(mu, sigma, n)`, `random_uniform(a, b, n)`,
`random_exp(mu, n)`, `random_poisson(lambda, n)`, `random_binomial(trials, p, n)`.

### Optimierung und Nullstellen (argmin)
Die Zielfunktion ist eine Rhai-Closure oder `Fn("name")`.

| Funktion | Verfahren | Ergebnis |
|---|---|---|
| `fminsearch(f, x0)` | Nelder-Mead, f bekommt ein Array | `#{x, fval, iterations, converged}` |
| `fminbnd(f, a, b)` | Brent | `#{x, fval, iterations, converged}` |
| `fzero(f, a, b)` | Brent, braucht einen Vorzeichenwechsel | x |

### FFT (rustfft)
`fft(x)` bzw. `fft(#{re, im})` → `#{re, im}` (unnormiert), `ifft(#{re, im})` (mit 1/n),
`fft_abs(x)`, `fftfreq(n, fs)`.

### Differentialgleichungen (ode_solvers)
`ode45(f, [t0, t1], y0[, #{rtol, atol, step}])` mit `f(t, y) -> Array` → `#{t: [...], y: [[...], ...]}`.
Verfahren: Dormand-Prince 5(4) mit Schrittweitensteuerung. Standard: rtol 1e-6, atol 1e-9,
Ausgabeabstand (t1 - t0) / 100.

### Zeit (jiff)
Zeitpunkte sind **Epoch-Millisekunden (INT)**. Die Zeitzone ist optional als letztes Argument
(IANA, z. B. `"Europe/Zurich"`), Standard ist UTC. Dauern werden als Text angegeben:
`"500ms"`, `"30s"`, `"5m"`, `"1h30m"`, `"2d"`, `"1w"`.

`now_ms()`, `parse_datetime(s[, tz])`, `format_datetime(ts, fmt[, tz])`, `duration_ms(d)`,
`add_duration(ts, d)`, `sub_duration(ts, d)`, `within(ts, now, d)`, `diff_days/diff_hours/diff_minutes(a, b)`,
`start_of_day(ts[, tz])`, `time_bucket(ts, d)`, `is_business_hours(ts, tz, start_hour, end_hour)`,
`hour_of_day`, `minute_of_hour`, `day_of_week` (Mo = 1), `day_of_month`, `day_of_year`, `month_of_year`,
`year_of`, `quarter_of_year`, `week_of_year` (ISO), `is_weekend`.

### Geo
`geo_distance_km(lat1, lon1, lat2, lon2)`, `geo_distance_miles`, `geo_in_radius(lat, lon, clat, clon, km)`,
`geo_bbox_contains(lat, lon, min_lat, min_lon, max_lat, max_lon)` (die Datumsgrenze wird berücksichtigt).
Berechnet wird mit Haversine auf der Kugel, mittlerer Erdradius 6371.0088 km.

### Text (nur was Rhai nicht selbst kann)
`regex_match`, `regex_extract` (erste Gruppe, sonst der ganze Treffer, sonst `()`), `regex_find_all`,
`regex_replace` (`$1` im Ersatz erlaubt), `regex_split`, `levenshtein`, `damerau_levenshtein`,
`levenshtein_similarity`, `jaro_winkler`, `dice_similarity`, `string_entropy`.
Kompilierte Muster werden zwischengespeichert. Die Regex-Engine arbeitet in linearer Zeit und ist damit
nicht anfällig für ReDoS.

## Beispiel: Velocity direkt im Skript

```rhai
let now = tx.ts;
let recent = history.filter(|t| within(t.ts, now, "5m"));
let ratio = recent.len() / max(baseline, 1.0);
```

## Tests

```bash
cargo test                       # SciPy-Referenzwerte + Verhalten (Null-Regel, Fehler, Seeds)
python3 tools/gen_reference.py   # Referenzwerte neu erzeugen (numpy, scipy)
```

## Grenzen

- Keine symbolische Mathematik.
- Matrizen werden bei jedem Aufruf zwischen Rhai-Arrays und nalgebra umgewandelt. Für sehr große
  Matrizen wäre ein eigener Matrixtyp schneller.
- `ode45` ist für nicht-steife Systeme gedacht; steife Systeme sind noch nicht abgedeckt.
- Geo rechnet auf der Kugel. Für Vermessungsgenauigkeit wäre ein Ellipsoidmodell nötig.
- Noch offen (Stufe 2): adaptive Integration, Splines, lineare und quadratische Optimierung,
  dünnbesetzte Matrizen, automatisches Ableiten.

## Lizenz

Apache License 2.0, siehe [LICENSE](LICENSE).
