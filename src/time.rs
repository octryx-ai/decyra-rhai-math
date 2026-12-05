//! Datum und Zeit (jiff). Zeitpunkte sind Epoch-Millisekunden (INT), damit Skripte
//! einfach rechnen koennen (`now - t.ts <= duration_ms("5m")`).
//! Zeitzone als IANA-Name (z. B. "Europe/Zurich"), Standard "UTC".
//! Dauer-Format: Zahl + Einheit, kombinierbar: "500ms", "30s", "5m", "1h30m", "2d", "1w".

use rhai::plugin::*;

use crate::util::*;
use jiff::civil::{Date, DateTime};
use jiff::{Timestamp, ZonedDateTime as Zoned};

const UTC: &str = "UTC";

fn zoned(func: &str, ms: INT, tz: &str) -> RResult<Zoned> {
    let ts = Timestamp::from_millisecond(ms)
        .map_err(|e| format!("{func}: ungueltiger Zeitpunkt {ms} ({e})"))?;
    ts.in_tz(tz)
        .map_err(|e| format!("{func}: unbekannte Zeitzone '{tz}' ({e})").into())
}

fn ms_of(func: &str, v: &Dynamic) -> RResult<Option<INT>> {
    if v.is_unit() {
        return Ok(None);
    }
    if let Some(i) = v.clone().try_cast::<INT>() {
        return Ok(Some(i));
    }
    if let Some(x) = v.clone().try_cast::<FLOAT>() {
        return Ok(Some(x as INT));
    }
    err(
        func,
        format!(
            "Zeitpunkt als Epoch-Millisekunden erwartet, erhalten {}",
            v.type_name()
        ),
    )
}

fn dur(func: &str, d: &Dynamic) -> RResult<INT> {
    if let Some(s) = d.read_lock::<ImmutableString>() {
        return parse_duration(func, &s);
    }
    match ms_of(func, d)? {
        Some(v) => Ok(v),
        None => err(func, "Dauer darf nicht () sein"),
    }
}

fn diff(func: &str, a: &Dynamic, b: &Dynamic, unit_ms: f64) -> RResult<Dynamic> {
    match (ms_of(func, a)?, ms_of(func, b)?) {
        (Some(a), Some(b)) => Ok(f((b - a) as f64 / unit_ms)),
        _ => Ok(unit()),
    }
}

/// Dauer-Text -> Millisekunden.
pub(crate) fn parse_duration(func: &str, s: &str) -> RResult<INT> {
    let s = s.trim();
    if s.is_empty() {
        return err(func, "leere Dauer");
    }
    let (mut total, mut i) = (0i64, 0usize);
    let b = s.as_bytes();
    let sign = if b[0] == b'-' {
        i = 1;
        -1
    } else {
        1
    };
    while i < b.len() {
        let start = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
            i += 1;
        }
        let n: f64 = s[start..i]
            .parse()
            .map_err(|_| format!("{func}: ungueltige Dauer '{s}'"))?;
        let ustart = i;
        while i < b.len() && b[i].is_ascii_alphabetic() {
            i += 1;
        }
        let factor = match &s[ustart..i] {
            "ms" => 1.0,
            "s" => 1_000.0,
            "m" => 60_000.0,
            "h" => 3_600_000.0,
            "d" => 86_400_000.0,
            "w" => 604_800_000.0,
            u => {
                return err(
                    func,
                    format!("unbekannte Einheit '{u}' in '{s}' (ms, s, m, h, d, w)"),
                )
            }
        };
        total += (n * factor).round() as i64;
    }
    Ok(sign * total)
}

/// Kalenderteile eines Zeitpunkts, jeweils mit und ohne Zeitzone.
pub fn parts_module() -> rhai::Module {
    let mut m = rhai::Module::new();
    type Part = (&'static str, fn(&Zoned) -> Dynamic);
    let defs: [Part; 10] = [
        ("hour_of_day", |z| Dynamic::from_int(z.hour() as INT)),
        ("minute_of_hour", |z| Dynamic::from_int(z.minute() as INT)),
        ("day_of_week", |z| {
            Dynamic::from_int(z.weekday().to_monday_one_offset() as INT)
        }),
        ("day_of_month", |z| Dynamic::from_int(z.day() as INT)),
        ("day_of_year", |z| Dynamic::from_int(z.day_of_year() as INT)),
        ("month_of_year", |z| Dynamic::from_int(z.month() as INT)),
        ("year_of", |z| Dynamic::from_int(z.year() as INT)),
        ("quarter_of_year", |z| {
            Dynamic::from_int(((z.month() - 1) / 3 + 1) as INT)
        }),
        ("week_of_year", |z| {
            Dynamic::from_int(z.date().iso_week_date().week() as INT)
        }),
        ("is_weekend", |z| {
            Dynamic::from_bool(z.weekday().to_monday_one_offset() >= 6)
        }),
    ];
    for (name, g) in defs {
        let with_tz = move |ts: Dynamic, tz: ImmutableString| -> RResult<Dynamic> {
            match ms_of(name, &ts)? {
                None => Ok(unit()),
                Some(ms) => Ok(g(&zoned(name, ms, &tz)?)),
            }
        };
        m.set_native_fn(name, with_tz);
        m.set_native_fn(name, move |ts: Dynamic| with_tz(ts, UTC.into()));
    }
    m
}

#[export_module]
pub mod time {
    use super::*;

    /// Aktuelle Zeit in Epoch-Millisekunden.
    pub fn now_ms() -> INT {
        Timestamp::now().as_millisecond()
    }

    /// Text -> Epoch-ms. RFC 3339 mit Offset ("2026-03-01T10:00:00+01:00", "...Z") oder
    /// lokale Angabe ("2026-03-01 10:00:00", "2026-03-01T10:00", "2026-03-01") in der Zeitzone tz.
    #[rhai_fn(name = "parse_datetime", return_raw)]
    pub fn parse_datetime_tz(s: Dynamic, tz: ImmutableString) -> RResult<Dynamic> {
        if s.is_unit() {
            return Ok(unit());
        }
        let Some(s) = s.read_lock::<ImmutableString>().map(|x| x.to_string()) else {
            return err("parse_datetime", "Text erwartet");
        };
        if let Ok(ts) = s.parse::<Timestamp>() {
            return Ok(Dynamic::from_int(ts.as_millisecond()));
        }
        let civil = s
            .parse::<DateTime>()
            .or_else(|_| {
                s.parse::<Date>()
                    .map(|d| d.to_datetime(jiff::civil::Time::midnight()))
            })
            .map_err(|e| format!("parse_datetime: '{s}' nicht lesbar ({e})"))?;
        let z = civil
            .in_tz(&tz)
            .map_err(|e| format!("parse_datetime: {e}"))?;
        Ok(Dynamic::from_int(z.timestamp().as_millisecond()))
    }

    #[rhai_fn(name = "parse_datetime", return_raw)]
    pub fn parse_datetime(s: Dynamic) -> RResult<Dynamic> {
        parse_datetime_tz(s, UTC.into())
    }

    /// Epoch-ms -> Text (strftime-Format, z. B. "%Y-%m-%d %H:%M:%S").
    #[rhai_fn(name = "format_datetime", return_raw)]
    pub fn format_datetime_tz(
        ts: Dynamic,
        fmt: ImmutableString,
        tz: ImmutableString,
    ) -> RResult<Dynamic> {
        match ms_of("format_datetime", &ts)? {
            None => Ok(unit()),
            Some(ms) => {
                let z = zoned("format_datetime", ms, &tz)?;
                let mut out = String::new();
                use std::fmt::Write;
                write!(out, "{}", z.strftime(fmt.as_str()))
                    .map_err(|_| format!("format_datetime: ungueltiges Format '{fmt}'"))?;
                Ok(out.into())
            }
        }
    }

    #[rhai_fn(name = "format_datetime", return_raw)]
    pub fn format_datetime(ts: Dynamic, fmt: ImmutableString) -> RResult<Dynamic> {
        format_datetime_tz(ts, fmt, UTC.into())
    }

    /// Dauer-Text -> Millisekunden ("1h30m" -> 5400000).
    #[rhai_fn(return_raw)]
    pub fn duration_ms(d: ImmutableString) -> RResult<INT> {
        parse_duration("duration_ms", &d)
    }

    /// Zeitpunkt + Dauer ("5m" oder ms als Zahl).
    #[rhai_fn(return_raw)]
    pub fn add_duration(ts: Dynamic, d: Dynamic) -> RResult<Dynamic> {
        let Some(ms) = ms_of("add_duration", &ts)? else {
            return Ok(unit());
        };
        Ok(Dynamic::from_int(ms + dur("add_duration", &d)?))
    }

    #[rhai_fn(return_raw)]
    pub fn sub_duration(ts: Dynamic, d: Dynamic) -> RResult<Dynamic> {
        let Some(ms) = ms_of("sub_duration", &ts)? else {
            return Ok(unit());
        };
        Ok(Dynamic::from_int(ms - dur("sub_duration", &d)?))
    }

    /// true, wenn ts hoechstens die Dauer d vor now liegt (0 <= now - ts <= d).
    #[rhai_fn(return_raw)]
    pub fn within(ts: Dynamic, now: Dynamic, d: Dynamic) -> RResult<Dynamic> {
        match (ms_of("within", &ts)?, ms_of("within", &now)?) {
            (Some(t), Some(n)) => {
                let delta = n - t;
                Ok(Dynamic::from_bool(
                    delta >= 0 && delta <= dur("within", &d)?,
                ))
            }
            _ => Ok(unit()),
        }
    }

    /// (b - a) in Tagen (Kommazahl).
    #[rhai_fn(return_raw)]
    pub fn diff_days(a: Dynamic, b: Dynamic) -> RResult<Dynamic> {
        diff("diff_days", &a, &b, 86_400_000.0)
    }
    #[rhai_fn(return_raw)]
    pub fn diff_hours(a: Dynamic, b: Dynamic) -> RResult<Dynamic> {
        diff("diff_hours", &a, &b, 3_600_000.0)
    }
    #[rhai_fn(return_raw)]
    pub fn diff_minutes(a: Dynamic, b: Dynamic) -> RResult<Dynamic> {
        diff("diff_minutes", &a, &b, 60_000.0)
    }

    /// Mitternacht des Tages von ts in der Zeitzone tz, als Epoch-ms.
    #[rhai_fn(name = "start_of_day", return_raw)]
    pub fn start_of_day_tz(ts: Dynamic, tz: ImmutableString) -> RResult<Dynamic> {
        let Some(ms) = ms_of("start_of_day", &ts)? else {
            return Ok(unit());
        };
        let z = zoned("start_of_day", ms, &tz)?
            .start_of_day()
            .map_err(|e| format!("start_of_day: {e}"))?;
        Ok(Dynamic::from_int(z.timestamp().as_millisecond()))
    }

    #[rhai_fn(name = "start_of_day", return_raw)]
    pub fn start_of_day(ts: Dynamic) -> RResult<Dynamic> {
        start_of_day_tz(ts, UTC.into())
    }

    /// Montag bis Freitag und start_hour <= Stunde < end_hour in der Zeitzone tz.
    #[rhai_fn(return_raw)]
    pub fn is_business_hours(
        ts: Dynamic,
        tz: ImmutableString,
        start_hour: INT,
        end_hour: INT,
    ) -> RResult<Dynamic> {
        let Some(ms) = ms_of("is_business_hours", &ts)? else {
            return Ok(unit());
        };
        let z = zoned("is_business_hours", ms, &tz)?;
        let h = z.hour() as INT;
        Ok(Dynamic::from_bool(
            z.weekday().to_monday_one_offset() <= 5 && h >= start_hour && h < end_hour,
        ))
    }

    /// Zeitpunkt auf den Beginn seines Intervalls abrunden (UTC-Raster), z. B. "15m".
    #[rhai_fn(return_raw)]
    pub fn time_bucket(ts: Dynamic, size: Dynamic) -> RResult<Dynamic> {
        let Some(ms) = ms_of("time_bucket", &ts)? else {
            return Ok(unit());
        };
        let s = dur("time_bucket", &size)?;
        if s <= 0 {
            return err("time_bucket", "Intervall muss > 0 sein");
        }
        Ok(Dynamic::from_int(ms.div_euclid(s) * s))
    }
}
