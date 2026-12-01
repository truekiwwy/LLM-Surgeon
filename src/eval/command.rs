use std::path::Path;
use std::process::Child;

use super::error::EvalError;

/// Kills and reaps the child on every exit path, so no zombie survives an early return.
pub(crate) struct ChildGuard(pub(crate) Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(crate) fn spawn_error(program: &Path, e: std::io::Error) -> EvalError {
    if e.kind() == std::io::ErrorKind::NotFound {
        EvalError::BinaryNotFound {
            name: program.display().to_string(),
            hint: crate::i18n::pick(
                "check the path, or that the program is in the PATH",
                "vérifiez le chemin, ou que le programme est dans le PATH",
            )
            .into(),
        }
    } else {
        EvalError::Spawn {
            program: program.to_path_buf(),
            message: e.to_string(),
        }
    }
}

pub(crate) fn last_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_lines_keeps_the_end() {
        let text: String = (1..=50).map(|i| format!("line {i}\n")).collect();
        let tail = last_lines(&text, 20);
        assert_eq!(tail.lines().count(), 20);
        assert!(tail.starts_with("line 31") && tail.ends_with("line 50"));
        assert_eq!(last_lines("a\nb", 20), "a\nb");
    }

    #[test]
    fn missing_program_is_binary_not_found() {
        let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert!(matches!(
            spawn_error(Path::new("absent-engine"), missing),
            EvalError::BinaryNotFound { .. }
        ));
    }
}
