//! Was Rhai bei Text nicht selbst kann: regulaere Ausdruecke (regex) und Textaehnlichkeit (strsim).
//! Kompilierte Muster werden je Thread zwischengespeichert (max. 256).

use rhai::plugin::*;
use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    static CACHE: RefCell<HashMap<String, regex::Regex>> = RefCell::new(HashMap::new());
}

const MAX_PATTERN: usize = 1000;
const MAX_CACHE: usize = 256;

fn compiled(func: &str, pat: &str) -> Result<regex::Regex, Box<EvalAltResult>> {
    if pat.len() > MAX_PATTERN {
        return Err(format!("{func}: Muster laenger als {MAX_PATTERN} Zeichen").into());
    }
    CACHE.with(|c| {
        if let Some(r) = c.borrow().get(pat) {
            return Ok(r.clone());
        }
        // Groessenlimit gegen uebergrosse Automaten (regex ist ohnehin linear, kein Backtracking)
        let r = regex::RegexBuilder::new(pat)
            .size_limit(1 << 20)
            .build()
            .map_err(|e| format!("{func}: ungueltiges Muster ({e})"))?;
        let mut c = c.borrow_mut();
        if c.len() >= MAX_CACHE {
            c.clear();
        }
        c.insert(pat.to_string(), r.clone());
        Ok(r)
    })
}

use crate::util::*;
use rhai::Array;

fn s(v: &Dynamic) -> Option<String> {
    v.read_lock::<ImmutableString>().map(|x| x.to_string())
}

fn sim2(a: &Dynamic, b: &Dynamic, g: impl Fn(&str, &str) -> Dynamic) -> Dynamic {
    match (s(a), s(b)) {
        (Some(x), Some(y)) => g(&x, &y),
        _ => unit(),
    }
}

#[export_module]
pub mod text {
    use super::*;

    /// true, wenn das Muster irgendwo im Text vorkommt.
    #[rhai_fn(return_raw)]
    pub fn regex_match(text: Dynamic, pattern: ImmutableString) -> RResult<Dynamic> {
        let Some(t) = s(&text) else { return Ok(unit()) };
        Ok(Dynamic::from_bool(
            compiled("regex_match", &pattern)?.is_match(&t),
        ))
    }

    /// Erste Fundstelle: erste Gruppe, falls vorhanden, sonst der ganze Treffer; kein Treffer -> ().
    #[rhai_fn(return_raw)]
    pub fn regex_extract(text: Dynamic, pattern: ImmutableString) -> RResult<Dynamic> {
        let Some(t) = s(&text) else { return Ok(unit()) };
        let r = compiled("regex_extract", &pattern)?;
        Ok(match r.captures(&t) {
            Some(c) => c
                .get(1)
                .or_else(|| c.get(0))
                .map(|m| Dynamic::from(m.as_str().to_string()))
                .unwrap_or(unit()),
            None => unit(),
        })
    }

    /// Alle Treffer (ganze Treffer) als Array.
    #[rhai_fn(return_raw)]
    pub fn regex_find_all(text: Dynamic, pattern: ImmutableString) -> RResult<Dynamic> {
        let Some(t) = s(&text) else { return Ok(unit()) };
        let r = compiled("regex_find_all", &pattern)?;
        Ok(Dynamic::from_array(
            r.find_iter(&t)
                .map(|m| Dynamic::from(m.as_str().to_string()))
                .collect::<Array>(),
        ))
    }

    /// Alle Treffer ersetzen; im Ersatz sind $1, ${name} erlaubt.
    #[rhai_fn(return_raw)]
    pub fn regex_replace(
        text: Dynamic,
        pattern: ImmutableString,
        replacement: ImmutableString,
    ) -> RResult<Dynamic> {
        let Some(t) = s(&text) else { return Ok(unit()) };
        Ok(Dynamic::from(
            compiled("regex_replace", &pattern)?
                .replace_all(&t, replacement.as_str())
                .into_owned(),
        ))
    }

    /// Text an Muster aufteilen.
    #[rhai_fn(return_raw)]
    pub fn regex_split(text: Dynamic, pattern: ImmutableString) -> RResult<Dynamic> {
        let Some(t) = s(&text) else { return Ok(unit()) };
        let r = compiled("regex_split", &pattern)?;
        Ok(Dynamic::from_array(
            r.split(&t)
                .map(|p| Dynamic::from(p.to_string()))
                .collect::<Array>(),
        ))
    }

    /// Levenshtein-Distanz (Anzahl Einfuegen/Loeschen/Ersetzen).
    pub fn levenshtein(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| {
            Dynamic::from_int(strsim::levenshtein(x, y) as INT)
        })
    }

    /// Damerau-Levenshtein (zusaetzlich Vertauschen benachbarter Zeichen).
    pub fn damerau_levenshtein(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| {
            Dynamic::from_int(strsim::damerau_levenshtein(x, y) as INT)
        })
    }

    /// Levenshtein-Aehnlichkeit normiert auf 0..1 (1 = gleich).
    pub fn levenshtein_similarity(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| f(strsim::normalized_levenshtein(x, y)))
    }

    /// Jaro-Winkler-Aehnlichkeit 0..1 (gut fuer Namen).
    pub fn jaro_winkler(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| f(strsim::jaro_winkler(x, y)))
    }

    /// Soerensen-Dice auf Bigrammen 0..1.
    pub fn dice_similarity(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| f(strsim::sorensen_dice(x, y)))
    }

    /// Shannon-Entropie der Zeichen in Bit pro Zeichen (Zufallsstrings haben hohe Werte).
    pub fn string_entropy(text: Dynamic) -> Dynamic {
        let Some(t) = s(&text) else { return unit() };
        let n = t.chars().count();
        if n == 0 {
            return f(0.0);
        }
        let mut counts = std::collections::HashMap::<char, usize>::new();
        t.chars().for_each(|c| *counts.entry(c).or_default() += 1);
        f(-counts
            .values()
            .map(|c| {
                let p = *c as f64 / n as f64;
                p * p.log2()
            })
            .sum::<f64>())
    }
}
