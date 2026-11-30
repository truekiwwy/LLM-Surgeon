//! Language of the interface: English, unless `--lang fr` or `SURGEON_LANG=fr`, the same
//! switch as `surgeon`. `main.rs` sets it once; the library never reads the environment.

use std::sync::atomic::{AtomicBool, Ordering};

static FRENCH: AtomicBool = AtomicBool::new(false);

pub fn set_french(french: bool) {
    FRENCH.store(french, Ordering::Relaxed);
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

#[cfg(test)]
mod tests {
    #[test]
    fn messages_are_english_unless_main_asked_for_french() {
        let n = 2;
        assert_eq!(tr!("{n} tensors", "{n} tenseurs"), "2 tensors");
        assert_eq!(super::pick("ready", "prêt"), "ready");
    }
}
