//! Language of the texts written for people: English, unless `--lang fr` or `SURGEON_LANG=fr`.
//! JSON keys, error codes, file formats and identifiers never change with it.
//!
//! One process-wide setting, read when a message is built: `surgeon` sets it once from its
//! command line before parsing (`main.rs`), the desktop app from its language setting. The
//! library never reads the environment on its own, so its tests always run in English.
//!
//! Each message is written in both languages at its call site:
//!
//! ```
//! use weight_surgeon::{i18n, tr};
//! let n = 3;
//! assert_eq!(tr!("{n} tensors", "{n} tenseurs"), "3 tensors");
//! assert_eq!(i18n::pick("missing", "manquant"), "missing");
//! ```

use std::ffi::OsString;
use std::sync::atomic::{AtomicBool, Ordering};

/// Environment variable read when the command line has no `--lang`.
pub const LANG_ENV: &str = "SURGEON_LANG";

static FRENCH: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Lang {
    #[default]
    En,
    Fr,
}

impl Lang {
    /// `en` or `fr`, as `--lang` and `SURGEON_LANG` spell them; anything else is `None`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "en" => Some(Self::En),
            "fr" => Some(Self::Fr),
            _ => None,
        }
    }
}

pub fn set(lang: Lang) {
    FRENCH.store(lang == Lang::Fr, Ordering::Relaxed);
}

pub fn current() -> Lang {
    match is_fr() {
        true => Lang::Fr,
        false => Lang::En,
    }
}

pub fn is_fr() -> bool {
    FRENCH.load(Ordering::Relaxed)
}

/// The English or the French text, for messages without arguments.
pub fn pick(en: &'static str, fr: &'static str) -> &'static str {
    match is_fr() {
        true => fr,
        false => en,
    }
}

/// The language of a `surgeon` command line: the last `--lang X` or `--lang=X`, else the
/// value of [`LANG_ENV`], else English. A value other than `en` or `fr` counts as English
/// here; clap then rejects it with its own error.
pub fn from_args(args: impl IntoIterator<Item = OsString>, env: Option<OsString>) -> Lang {
    let mut from_flag = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let value = match arg.to_str() {
            Some("--") => break,
            Some("--lang") => args.next(),
            Some(a) => a.strip_prefix("--lang=").map(OsString::from),
            None => None,
        };
        if let Some(value) = value {
            from_flag = Some(value);
        }
    }
    from_flag
        .or(env)
        .and_then(|v| v.to_str().and_then(Lang::parse))
        .unwrap_or_default()
}

/// `format!` of the English or the French format string, with the same arguments.
#[macro_export]
macro_rules! tr {
    ($en:literal, $fr:literal $($args:tt)*) => {
        match $crate::i18n::is_fr() {
            true => format!($fr $($args)*),
            false => format!($en $($args)*),
        }
    };
}

/// `write!` of the English or the French format string, for `Display` implementations.
#[macro_export]
macro_rules! trw {
    ($dst:expr, $en:literal, $fr:literal $($args:tt)*) => {
        match $crate::i18n::is_fr() {
            true => write!($dst, $fr $($args)*),
            false => write!($dst, $en $($args)*),
        }
    };
}

/// `writeln!` of the English or the French format string.
#[macro_export]
macro_rules! trwln {
    ($dst:expr, $en:literal, $fr:literal $($args:tt)*) => {
        match $crate::i18n::is_fr() {
            true => writeln!($dst, $fr $($args)*),
            false => writeln!($dst, $en $($args)*),
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lang(args: &[&str], env: Option<&str>) -> Lang {
        from_args(args.iter().map(OsString::from), env.map(OsString::from))
    }

    #[test]
    fn the_flag_beats_the_environment_and_english_is_the_default() {
        assert_eq!(lang(&["surgeon", "doctor"], None), Lang::En);
        assert_eq!(lang(&["surgeon", "doctor"], Some("fr")), Lang::Fr);
        assert_eq!(lang(&["surgeon", "--lang", "fr", "doctor"], None), Lang::Fr);
        assert_eq!(
            lang(&["surgeon", "doctor", "--lang=fr"], Some("en")),
            Lang::Fr
        );
        assert_eq!(lang(&["surgeon", "--lang", "en"], Some("fr")), Lang::En);
        assert_eq!(
            lang(&["surgeon", "--lang=fr", "--lang", "en"], None),
            Lang::En
        );
    }

    #[test]
    fn unknown_values_and_arguments_after_the_separator_are_english() {
        assert_eq!(lang(&["surgeon"], Some("fr_FR.UTF-8")), Lang::En);
        assert_eq!(lang(&["surgeon", "--lang", "de"], None), Lang::En);
        assert_eq!(lang(&["surgeon", "--", "--lang", "fr"], None), Lang::En);
        assert_eq!(lang(&["surgeon", "--lang"], Some("fr")), Lang::Fr);
    }

    #[test]
    fn messages_are_english_unless_a_binary_asked_for_french() {
        // No test of this crate calls `set`: French is checked on the binary (tests/i18n.rs).
        use std::fmt::Write;
        let n = 2;
        assert_eq!(tr!("{n} tensors", "{n} tenseurs"), "2 tensors");
        assert_eq!(pick("missing", "manquant"), "missing");
        let mut out = String::new();
        trw!(&mut out, "{} file", "{} fichier", 1).unwrap();
        assert_eq!(out, "1 file");
    }
}
