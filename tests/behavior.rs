//! Verhalten jenseits der Zahlenwerte: Null-Regel, Fehler, Reproduzierbarkeit, Zusammenspiel mit rhai-sci.

use rhai::packages::Package;
use rhai::{Dynamic, Engine};

fn engine() -> Engine {
    let mut e = Engine::new();
    e.register_global_module(rhai_sci::SciPackage::new().as_shared_module());
    decyra_rhai_math::register(&mut e);
    e
}

fn eval(s: &str) -> Dynamic {
    engine()
        .eval::<Dynamic>(s)
        .unwrap_or_else(|e| panic!("{s}: {e}"))
}

fn fails(s: &str, contains: &str) {
    match engine().eval::<Dynamic>(s) {
        Ok(v) => panic!("{s}: Fehler erwartet, erhalten {v}"),
        Err(e) => assert!(
            e.to_string().contains(contains),
            "{s}: Meldung '{e}' enthaelt nicht '{contains}'"
        ),
    }
}

#[test]
fn null_scalar_propagates() {
    for s in [
        "normcdf(())",
        "normpdf(1.0, (), 2.0)",
        "erf(())",
        "hour_of_day(())",
        "parse_datetime(())",
        "geo_distance_km((), 8.5, 47.0, 8.0)",
        "levenshtein((), \"a\")",
        "regex_match((), \"a\")",
        "within((), 1000, \"5m\")",
    ] {
        assert!(eval(s).is_unit(), "{s} sollte () liefern");
    }
}

#[test]
fn null_aggregates_skip() {
    let with_null = eval("skewness([1.0, (), 2.0, 5.0, ()])")
        .as_float()
        .unwrap();
    let without = eval("skewness([1.0, 2.0, 5.0])").as_float().unwrap();
    assert!((with_null - without).abs() < 1e-15);
    assert!(eval("skewness([(), ()])").is_unit());
    assert!(eval("quantile([], 0.5)").is_unit());
    assert!(eval("entropy([(), ()])").is_unit());
    // zscore laesst () an seiner Stelle stehen
    let z = eval("zscore([1.0, (), 3.0])").into_array().unwrap();
    assert!(z[1].is_unit());
    assert!((z[0].as_float().unwrap() + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
}

#[test]
fn null_pairs_are_dropped() {
    let a = eval("corr([1.0, 2.0, (), 4.0, 5.0], [2.0, 4.1, 9.0, 8.2, ()])")
        .as_float()
        .unwrap();
    let b = eval("corr([1.0, 2.0, 4.0], [2.0, 4.1, 8.2])")
        .as_float()
        .unwrap();
    assert!((a - b).abs() < 1e-15);
}

#[test]
fn null_in_matrix_is_error() {
    fails("det([[1.0, ()], [3.0, 4.0]])", "Element 1 ist ()");
    fails("fft([1.0, ()])", "ist ()");
}

#[test]
fn invalid_parameters_are_errors() {
    fails("normpdf(0.0, 0.0, -1.0)", "normpdf: ungueltige Parameter");
    fails("norminv(1.5)", "nicht in [0, 1]");
    fails("poisspdf(2.5, 1.0)", "ganze Zahl");
    fails(
        "chol([[1.0, 2.0], [2.0, 1.0]])",
        "nicht symmetrisch positiv definit",
    );
    fails("solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])", "singulaer");
    fails("det([[1.0, 2.0, 3.0]])", "quadratische Matrix");
    fails(
        "fzero(|x| x * x + 1.0, -1.0, 1.0)",
        "kein Vorzeichenwechsel",
    );
    fails("duration_ms(\"5x\")", "unbekannte Einheit");
    fails("hour_of_day(0, \"Mars/Olympus\")", "unbekannte Zeitzone");
    fails("regex_match(\"a\", \"(\")", "ungueltiges Muster");
    fails(
        "geo_distance_km(95.0, 0.0, 0.0, 0.0)",
        "ausserhalb [-90, 90]",
    );
    fails(
        "ode45(|t, y| [y[0], y[0]], [0.0, 1.0], [1.0])",
        "liefert 2 Werte, erwartet 1",
    );
}

#[test]
fn callback_errors_surface() {
    fails("fminsearch(|p| p[0] + \"x\", [1.0])", "fminsearch");
    fails(
        "fminsearch(|p| \"keine Zahl\", [1.0])",
        "muss eine Zahl liefern",
    );
    fails(
        "ode45(|t, y| throw \"kaputt\", [0.0, 1.0], [1.0])",
        "kaputt",
    );
}

#[test]
fn seeded_random_is_reproducible() {
    let a = eval("set_seed(42); random_normal(10.0, 2.0, 5)").to_string();
    let b = eval("set_seed(42); random_normal(10.0, 2.0, 5)").to_string();
    assert_eq!(a, b);
    let n = eval("set_seed(7); let x = randn(20000); mean(x)")
        .as_float()
        .unwrap();
    assert!(n.abs() < 0.05, "Mittelwert {n}");
    let p = eval("set_seed(7); let x = random_poisson(3.0, 20000); mean(x)")
        .as_float()
        .unwrap();
    assert!((p - 3.0).abs() < 0.1, "Poisson-Mittelwert {p}");
}

#[test]
fn lu_reconstructs_matrix() {
    let ok = eval(
        r#"
        let a = [[2.0, 1.0, 3.0], [0.5, -1.0, 2.0], [4.0, 0.0, 1.0]];
        let r = lu(a);
        let pa = mtimes(r.p, a);
        let lu = mtimes(r.l, r.u);
        let maxdiff = 0.0;
        for i in 0..3 { for j in 0..3 { maxdiff = max(maxdiff, abs(pa[i][j] - lu[i][j])); } }
        maxdiff < 1e-12
        "#,
    );
    assert!(ok.as_bool().unwrap());
}

#[test]
fn works_together_with_rhai_sci() {
    // rhai-sci inv + unsere det: det(inv(A)) = 1/det(A)
    let v = eval("let a = [[2.0, 1.0], [1.0, 3.0]]; det(inv(a)) * det(a)")
        .as_float()
        .unwrap();
    assert!((v - 1.0).abs() < 1e-12);
    // rhai-sci linspace als Eingabe fuer fft_abs
    assert_eq!(
        eval("fft_abs(linspace(0.0, 1.0, 16)).len()")
            .as_int()
            .unwrap(),
        16
    );
}

#[test]
fn velocity_in_script() {
    let n = eval(
        r#"
        let now = parse_datetime("2026-03-01T12:00:00Z");
        let history = [
            #{ ts: now - duration_ms("1m"), amount: 20.0 },
            #{ ts: now - duration_ms("4m"), amount: 35.0 },
            #{ ts: now - duration_ms("2h"), amount: 10.0 },
        ];
        history.filter(|t| within(t.ts, now, "5m")).len()
        "#,
    );
    assert_eq!(n.as_int().unwrap(), 2);
}

#[test]
fn time_formatting_and_text() {
    assert_eq!(
        eval(
            r#"format_datetime(parse_datetime("2026-07-01T10:00:00Z"), "%H:%M", "Europe/Zurich")"#
        )
        .to_string(),
        "12:00"
    );
    assert_eq!(
        eval(r#"regex_extract("IBAN CH93 0076 2011", "CH(\\d{2})")"#).to_string(),
        "93"
    );
    assert!(eval(r#"regex_extract("abc", "\\d")"#).is_unit());
    assert_eq!(
        eval(r##"regex_replace("a1b2", "\\d", "#")"##).to_string(),
        "a#b#"
    );
}
