// Beispiel: rhai-sci und decyra-rhai-math zusammen.

// 1) Daten und beschreibende Statistik
set_seed(1);
let x = random_normal(100.0, 15.0, 200);
let y = x.map(|v| 0.8 * v + 20.0);
print(`Mittelwert ${mean(x)}, Schiefe ${skewness(x)}, Kurtosis ${kurtosis(x)}`);
print(`Korrelation ${corr(x, y)}, 95%-Quantil ${quantile(x, 0.95)}`);

// 2) Test: weicht der Mittelwert von 100 ab?
let t = ttest(x, 100.0);
print(`t = ${t.t}, p = ${t.p}`);

// 3) Lineare Algebra: Gleichungssystem und komplexe Eigenwerte
let a = [[4.0, 1.0], [2.0, 3.0]];
print(`solve: ${solve(a, [1.0, 2.0])}, det ${det(a)}, inv (rhai-sci) ${inv(a)}`);
print(`eig Drehung: ${eig([[0.0, -1.0], [1.0, 0.0]])}`);

// 4) Optimierung: Rosenbrock
let r = fminsearch(|p| (1.0 - p[0])**2 + 100.0 * (p[1] - p[0]**2)**2, [-1.2, 1.0]);
print(`Minimum bei ${r.x} nach ${r.iterations} Iterationen`);

// 5) Differentialgleichung: gedaempfte Schwingung
let sol = ode45(|t, y| [y[1], -0.2 * y[1] - y[0]], [0.0, 10.0], [1.0, 0.0]);
print(`y(10) = ${sol.y[sol.y.len() - 1]}`);

// 6) Spektrum eines 5-Hz-Signals bei 64 Hz Abtastrate
let fs = 64.0;
let sig = linspace(0.0, 1.0 - 1.0 / fs, 64).map(|t| sin(2.0 * PI() * 5.0 * t));
let mag = fft_abs(sig);
print(`Spitze bei ${fftfreq(64, fs)[argmax(mag)]} Hz`);

// 7) Zeit und Velocity
let now = parse_datetime("2026-03-01T12:00:00Z");
let history = [now - duration_ms("1m"), now - duration_ms("3m"), now - duration_ms("2h")];
print(`Transaktionen in 5 Minuten: ${history.filter(|ts| within(ts, now, "5m")).len()}`);
print(`Zuerich ${format_datetime(now, "%Y-%m-%d %H:%M", "Europe/Zurich")}`);
