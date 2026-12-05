"""Generates tests/reference.json: Rhai expressions + expected values from SciPy/NumPy.

Usage: python3 tools/gen_reference.py   (requires numpy, scipy)
"""
import json, math, datetime, zoneinfo, pathlib
import numpy as np
from scipy import stats, special, linalg

cases = []
def case(expr, expected, tol=1e-9):
    def conv(v):
        if isinstance(v, (np.ndarray, list, tuple)): return [conv(x) for x in v]
        if isinstance(v, str): return v
        if isinstance(v, dict): return {k: conv(x) for k, x in v.items()}
        if isinstance(v, (bool, np.bool_)): return bool(v)
        if isinstance(v, (int, np.integer)): return int(v)
        return float(v)
    cases.append({"expr": expr, "expected": conv(expected), "tol": tol})

def arr(v): return "[" + ", ".join(repr(float(x)) for x in v) + "]"
def mat(m): return "[" + ", ".join(arr(r) for r in m) + "]"

# --- Distributions ---
case("normpdf(0.5)", stats.norm.pdf(0.5)); case("normcdf(1.96)", stats.norm.cdf(1.96)); case("norminv(0.975)", stats.norm.ppf(0.975))
case("normpdf(1.2, 0.5, 2.0)", stats.norm.pdf(1.2, 0.5, 2.0)); case("normcdf(1.2, 0.5, 2.0)", stats.norm.cdf(1.2, 0.5, 2.0)); case("norminv(0.3, 1.0, 2.0)", stats.norm.ppf(0.3, 1, 2))
case("tpdf(0.7, 5.0)", stats.t.pdf(0.7, 5)); case("tcdf(2.1, 7.0)", stats.t.cdf(2.1, 7)); case("tinv(0.95, 12.0)", stats.t.ppf(0.95, 12), 1e-8)
case("chi2pdf(3.0, 4.0)", stats.chi2.pdf(3, 4)); case("chi2cdf(3.0, 4.0)", stats.chi2.cdf(3, 4)); case("chi2inv(0.9, 3.0)", stats.chi2.ppf(0.9, 3), 1e-8)
case("fpdf(1.5, 3.0, 10.0)", stats.f.pdf(1.5, 3, 10)); case("fcdf(1.5, 3.0, 10.0)", stats.f.cdf(1.5, 3, 10)); case("finv(0.95, 3.0, 10.0)", stats.f.ppf(0.95, 3, 10), 1e-7)
case("exppdf(1.5, 2.0)", stats.expon.pdf(1.5, scale=2)); case("expcdf(1.5, 2.0)", stats.expon.cdf(1.5, scale=2)); case("expinv(0.5, 2.0)", stats.expon.ppf(0.5, scale=2))
case("unifpdf(0.3, 0.0, 2.0)", stats.uniform.pdf(0.3, 0, 2)); case("unifcdf(0.3, 0.0, 2.0)", stats.uniform.cdf(0.3, 0, 2))
case("gampdf(2.0, 3.0, 1.5)", stats.gamma.pdf(2, 3, scale=1.5)); case("gamcdf(2.0, 3.0, 1.5)", stats.gamma.cdf(2, 3, scale=1.5)); case("gaminv(0.7, 3.0, 1.5)", stats.gamma.ppf(0.7, 3, scale=1.5), 1e-7)
case("betapdf(0.3, 2.0, 5.0)", stats.beta.pdf(0.3, 2, 5)); case("betacdf(0.3, 2.0, 5.0)", stats.beta.cdf(0.3, 2, 5)); case("betainv(0.5, 2.0, 5.0)", stats.beta.ppf(0.5, 2, 5), 1e-7)
case("lognpdf(1.5, 0.2, 0.8)", stats.lognorm.pdf(1.5, 0.8, scale=math.exp(0.2))); case("logncdf(1.5, 0.2, 0.8)", stats.lognorm.cdf(1.5, 0.8, scale=math.exp(0.2))); case("logninv(0.6, 0.2, 0.8)", stats.lognorm.ppf(0.6, 0.8, scale=math.exp(0.2)), 1e-8)
case("poisspdf(3, 2.5)", stats.poisson.pmf(3, 2.5)); case("poisscdf(3, 2.5)", stats.poisson.cdf(3, 2.5))
case("binopdf(4, 10, 0.3)", stats.binom.pmf(4, 10, 0.3)); case("binocdf(4, 10, 0.3)", stats.binom.cdf(4, 10, 0.3))
# --- Special functions ---
case("gamma(4.5)", special.gamma(4.5)); case("gammaln(10.5)", special.gammaln(10.5)); case("beta(2.5, 3.5)", special.beta(2.5, 3.5))
case("erf(0.7)", special.erf(0.7)); case("erfc(0.7)", special.erfc(0.7)); case("erfinv(0.4)", special.erfinv(0.4))

# --- Descriptive statistics ---
x = np.array([2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 6.1, 4.0, 3.7]); y = np.array([1.0, 2.2, 1.4, 4.1, 3.9, 2.0, 2.5, 5.2, 3.1, 3.0])
X, Y = arr(x), arr(y)
case(f"skewness({X})", stats.skew(x)); case(f"kurtosis({X})", stats.kurtosis(x, fisher=False))
case(f"corr({X}, {Y})", stats.pearsonr(x, y)[0]); case(f"spearman({X}, {Y})", stats.spearmanr(x, y)[0]); case(f"cov({X}, {Y})", np.cov(x, y)[0, 1])
M = np.column_stack([x, y, x * y]); case(f"covmat({mat(M)})", np.cov(M, rowvar=False), 1e-8); case(f"corrcoef({mat(M)})", np.corrcoef(M, rowvar=False))
case(f"zscore({X})", stats.zscore(x, ddof=1)); case(f"quantile({X}, 0.3)", np.quantile(x, 0.3)); case(f"quantile({X}, [0.1, 0.5, 0.9])", np.quantile(x, [0.1, 0.5, 0.9]))
xs = np.sort(x); n = len(x); case(f"gini({X})", 2 * np.sum(np.arange(1, n + 1) * xs) / (n * xs.sum()) - (n + 1) / n)
m = x.mean(); case(f"autocorr({X}, 2)", np.sum((x[:-2] - m) * (x[2:] - m)) / np.sum((x - m) ** 2))
case('entropy(["a", "b", "a", "c", "a", "b"])', stats.entropy([3, 2, 1], base=2))
case("string_entropy(\"aabbbc\")", stats.entropy([2, 3, 1], base=2))
# --- Tests ---
r = stats.ttest_1samp(x, 3.0); case(f"ttest({X}, 3.0)", {"t": r.statistic, "df": n - 1, "p": r.pvalue})
r = stats.ttest_ind(x, y, equal_var=False); case(f"ttest2({X}, {Y})", {"t": r.statistic, "p": r.pvalue})
r = stats.ttest_rel(x, y); case(f"ttest_paired({X}, {Y})", {"t": r.statistic, "df": n - 1, "p": r.pvalue})
z = (x.mean() - 3.0) / (1.2 / math.sqrt(n)); case(f"ztest({X}, 3.0, 1.2)", {"z": z, "p": 2 * stats.norm.sf(abs(z))})
r = stats.chisquare([18, 22, 30, 30]); case("chi2gof([18, 22, 30, 30])", {"chi2": r.statistic, "df": 3, "p": r.pvalue})
r = stats.chisquare([18, 22, 30, 30], [20, 20, 25, 35]); case("chi2gof([18, 22, 30, 30], [20, 20, 25, 35])", {"chi2": r.statistic, "p": r.pvalue})
T = [[12, 5, 9], [7, 14, 6]]; c2, p, dof, _ = stats.chi2_contingency(T, correction=False); case("chi2test([[12, 5, 9], [7, 14, 6]])", {"chi2": c2, "df": dof, "p": p})
lo, hi = stats.t.interval(0.9, n - 1, loc=x.mean(), scale=stats.sem(x)); case(f"ci_mean({X}, 0.9)", {"mean": x.mean(), "lower": lo, "upper": hi})

# --- Linear algebra ---
A = np.array([[4.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 4.0]]); B = np.array([[2.0, 1.0, 3.0], [0.5, -1.0, 2.0], [4.0, 0.0, 1.0]])
case(f"det({mat(B)})", np.linalg.det(B)); case(f"trace({mat(B)})", np.trace(B)); case("rank([[1.0, 2.0], [2.0, 4.0]])", 1)
case(f"norm({mat(B)})", np.linalg.norm(B)); case(f"norm({mat(B)}, 1)", np.linalg.norm(B, 1)); case(f"norm({mat(B)}, 2)", np.linalg.norm(B, 2)); case(f'norm({mat(B)}, "inf")', np.linalg.norm(B, np.inf))
case("norm([3.0, 4.0], 1)", 7.0); case(f"cond({mat(B)})", np.linalg.cond(B), 1e-8)
b = np.array([1.0, 2.0, 3.0]); case(f"solve({mat(B)}, {arr(b)})", np.linalg.solve(B, b))
O = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]); ob = np.array([6.0, 5.0, 7.0, 10.0]); case(f"solve({mat(O)}, {arr(ob)})", np.linalg.lstsq(O, ob, rcond=None)[0])
case(f"chol({mat(A)})", np.linalg.cholesky(A)); case(f"pinv({mat(O)})", np.linalg.pinv(O), 1e-9)
R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]]); ev = np.linalg.eigvals(R); ev = sorted(ev, key=lambda c: (-c.real, -c.imag))
case(f"eig({mat(R)})", {"re": [c.real for c in ev], "im": [c.imag for c in ev]}, 1e-9)
ev = sorted(np.linalg.eigvalsh(A), reverse=True); case(f"eig({mat(A)})", {"re": ev, "im": [0.0] * 3}, 1e-9)
case("kron([[1.0, 2.0], [3.0, 4.0]], [[0.0, 1.0], [1.0, 0.0]])", np.kron([[1, 2], [3, 4]], [[0, 1], [1, 0]]))

# --- FFT ---
s = np.array([1.0, 2.0, 0.5, -1.0, 3.0, 0.0, -2.0, 1.5]); F = np.fft.fft(s)
case(f"fft({arr(s)})", {"re": F.real, "im": F.imag}); case(f"fft_abs({arr(s)})", np.abs(F))
case(f"ifft(fft({arr(s)})).re", s); case("fftfreq(8, 100.0)", np.fft.fftfreq(8, 1 / 100)); case("fftfreq(5, 10.0)", np.fft.fftfreq(5, 1 / 10))

# --- Optimization, ODE (known analytically) ---
case("fminsearch(|p| (1.0 - p[0])**2 + 100.0 * (p[1] - p[0]**2)**2, [-1.2, 1.0]).x", [1.0, 1.0], 1e-4)
case("fminbnd(|x| (x - 2.0)**2 + 1.0, 0.0, 5.0).x", 2.0, 1e-6)
case("fzero(|x| cos(x) - x, 0.0, 1.0)", 0.7390851332151607, 1e-10)
case("let r = ode45(|t, y| [-2.0 * y[0]], [0.0, 1.0], [1.0]); r.y[r.y.len() - 1][0]", math.exp(-2), 1e-6)
case("let r = ode45(|t, y| [y[1], -y[0]], [0.0, 3.14159265358979], [0.0, 1.0]); r.y[r.y.len() - 1]", [math.sin(math.pi), math.cos(math.pi)], 1e-5)

# --- Geo ---
def hav(a, b, c, d, R=6371.0088):
    a, b, c, d = map(math.radians, (a, b, c, d))
    h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))
case("geo_distance_km(47.3769, 8.5417, 40.7128, -74.0060)", hav(47.3769, 8.5417, 40.7128, -74.0060))
case("geo_distance_miles(47.3769, 8.5417, 46.2044, 6.1432)", hav(47.3769, 8.5417, 46.2044, 6.1432) / 1.609344)
case("geo_in_radius(47.37, 8.54, 47.3769, 8.5417, 1.0)", True); case("geo_bbox_contains(10.0, 179.5, 0.0, 170.0, 20.0, -170.0)", True)

# --- Time ---
zh = zoneinfo.ZoneInfo("Europe/Zurich")
t = datetime.datetime(2026, 3, 29, 1, 30, tzinfo=datetime.timezone.utc); ms = int(t.timestamp() * 1000)
case('parse_datetime("2026-03-29T01:30:00Z")', ms, 0)
case('parse_datetime("2026-03-29 01:30:00", "Europe/Zurich")', int(datetime.datetime(2026, 3, 29, 1, 30, tzinfo=zh).timestamp() * 1000), 0)
case(f'hour_of_day({ms}, "Europe/Zurich")', t.astimezone(zh).hour, 0)
case(f"day_of_week({ms})", t.isoweekday(), 0); case(f"week_of_year({ms})", t.isocalendar()[1], 0); case(f"is_weekend({ms})", True)
case(f"quarter_of_year({ms})", 1, 0); case(f"day_of_year({ms})", t.timetuple().tm_yday, 0)
case(f'format_datetime({ms}, "%Y-%m-%d %H:%M", "Europe/Zurich")', t.astimezone(zh).strftime("%Y-%m-%d %H:%M"))
case('duration_ms("1h30m")', 5_400_000, 0); case('time_bucket(1000000123, "15m")', 1000000123 // 900000 * 900000, 0)
case(f'within({ms - 120000}, {ms}, "5m")', True); case(f'within({ms - 600000}, {ms}, "5m")', False)
case(f"diff_days({ms}, {ms + 36 * 3600000})", 1.5)

# --- Text ---
case('levenshtein("kitten", "sitting")', 3, 0); case('jaro_winkler("MARTHA", "MARHTA")', 0.9611111111111111)
case('regex_match("ABC-1234", "^[A-Z]{3}-\\\\d{4}$")', True); case('regex_find_all("a1b22c333", "\\\\d+").len()', 3, 0)

out = pathlib.Path(__file__).resolve().parent.parent / "tests" / "reference.json"
out.write_text(json.dumps(cases, indent=1))
print(f"{len(cases)} cases -> {out}")
