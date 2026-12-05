// Example: rhai-sci and decyra-rhai-math together.

// 1) Data and descriptive statistics
set_seed(1);
let x = random_normal(100.0, 15.0, 200);
let y = x.map(|v| 0.8 * v + 20.0);
print(`Mean ${mean(x)}, skewness ${skewness(x)}, kurtosis ${kurtosis(x)}`);
print(`Correlation ${corr(x, y)}, 95% quantile ${quantile(x, 0.95)}`);

// 2) Test: does the mean differ from 100?
let t = ttest(x, 100.0);
print(`t = ${t.t}, p = ${t.p}`);

// 3) Linear algebra: system of equations and complex eigenvalues
let a = [[4.0, 1.0], [2.0, 3.0]];
print(`solve: ${solve(a, [1.0, 2.0])}, det ${det(a)}, inv (rhai-sci) ${inv(a)}`);
print(`eig rotation: ${eig([[0.0, -1.0], [1.0, 0.0]])}`);

// 4) Optimization: Rosenbrock
let r = fminsearch(|p| (1.0 - p[0])**2 + 100.0 * (p[1] - p[0]**2)**2, [-1.2, 1.0]);
print(`Minimum at ${r.x} after ${r.iterations} iterations`);

// 5) Differential equation: damped oscillation
let sol = ode45(|t, y| [y[1], -0.2 * y[1] - y[0]], [0.0, 10.0], [1.0, 0.0]);
print(`y(10) = ${sol.y[sol.y.len() - 1]}`);

// 6) Spectrum of a 5 Hz signal at a 64 Hz sample rate
let fs = 64.0;
let sig = linspace(0.0, 1.0 - 1.0 / fs, 64).map(|t| sin(2.0 * PI() * 5.0 * t));
let mag = fft_abs(sig);
print(`Peak at ${fftfreq(64, fs)[argmax(mag)]} Hz`);

// 7) Time and velocity
let now = parse_datetime("2026-03-01T12:00:00Z");
let history = [now - duration_ms("1m"), now - duration_ms("3m"), now - duration_ms("2h")];
print(`Transactions in 5 minutes: ${history.filter(|ts| within(ts, now, "5m")).len()}`);
print(`Zurich ${format_datetime(now, "%Y-%m-%d %H:%M", "Europe/Zurich")}`);
