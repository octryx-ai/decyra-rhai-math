//! What Rhai cannot do with text on its own: regular expressions (regex) and text similarity (strsim).
//! Compiled patterns are cached per thread (max. 256).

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
        return Err(format!("{func}: pattern longer than {MAX_PATTERN} characters").into());
    }
    CACHE.with(|c| {
        if let Some(r) = c.borrow().get(pat) {
            return Ok(r.clone());
        }
        // size limit against oversized automata (regex is linear anyway, no backtracking)
        let r = regex::RegexBuilder::new(pat)
            .size_limit(1 << 20)
            .build()
            .map_err(|e| format!("{func}: invalid pattern ({e})"))?;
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

    /// true if the pattern occurs anywhere in the text.
    #[rhai_fn(return_raw)]
    pub fn regex_match(text: Dynamic, pattern: ImmutableString) -> RResult<Dynamic> {
        let Some(t) = s(&text) else { return Ok(unit()) };
        Ok(Dynamic::from_bool(
            compiled("regex_match", &pattern)?.is_match(&t),
        ))
    }

    /// First occurrence: the first group if present, otherwise the whole match; no match -> ().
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

    /// All matches (whole matches) as an array.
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

    /// Replaces all matches; $1 and ${name} are allowed in the replacement.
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

    /// Splits the text at the pattern.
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

    /// Levenshtein distance (number of insertions/deletions/substitutions).
    pub fn levenshtein(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| {
            Dynamic::from_int(strsim::levenshtein(x, y) as INT)
        })
    }

    /// Damerau-Levenshtein (additionally counts transpositions of adjacent characters).
    pub fn damerau_levenshtein(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| {
            Dynamic::from_int(strsim::damerau_levenshtein(x, y) as INT)
        })
    }

    /// Levenshtein similarity normalized to 0..1 (1 = identical).
    pub fn levenshtein_similarity(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| f(strsim::normalized_levenshtein(x, y)))
    }

    /// Jaro-Winkler similarity 0..1 (good for names).
    pub fn jaro_winkler(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| f(strsim::jaro_winkler(x, y)))
    }

    /// Sorensen-Dice on bigrams 0..1.
    pub fn dice_similarity(a: Dynamic, b: Dynamic) -> Dynamic {
        sim2(&a, &b, |x, y| f(strsim::sorensen_dice(x, y)))
    }

    /// Shannon entropy of the characters in bits per character (random strings have high values).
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
