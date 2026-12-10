//! A child process that does not outlive surgeon, whatever kills it (a `SIGKILL` runs no
//! destructor). Linux only (`PR_SET_PDEATHSIG`); elsewhere the `Drop` of the owner is the
//! only guard.

use std::io;
use std::process::{Child, Command};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, OnceLock};

type Request = (Command, Sender<io::Result<Child>>);

/// Spawns `cmd` so that it gets `SIGTERM` when surgeon dies. The death signal follows the
/// thread that forked, so every spawn goes through one thread that lives as long as the
/// process: a short-lived caller (an HTTP connection, a GUI worker) cannot take it down.
pub fn spawn_owned(mut cmd: Command) -> io::Result<Child> {
    die_with_parent(&mut cmd);
    static SPAWNER: OnceLock<Mutex<Sender<Request>>> = OnceLock::new();
    let spawner = SPAWNER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::spawn(move || {
            for (mut cmd, reply) in rx {
                let _ = reply.send(cmd.spawn());
            }
        });
        Mutex::new(tx)
    });
    let (reply, answer) = mpsc::channel();
    spawner
        .lock()
        .map_err(|_| io::Error::other("spawner lock poisoned"))?
        .send((cmd, reply))
        .map_err(|_| io::Error::other("spawner thread gone"))?;
    answer
        .recv()
        .map_err(|_| io::Error::other("spawner thread gone"))?
}

#[cfg(target_os = "linux")]
fn die_with_parent(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: the hook runs in the child between fork and exec and only calls prctl, which is
    // async-signal-safe and touches no memory of the parent.
    unsafe {
        cmd.pre_exec(
            || match libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0) {
                -1 => Err(io::Error::last_os_error()),
                _ => Ok(()),
            },
        );
    }
}

// shortcut: no job object on Windows nor kqueue watch on macOS; the engine supervisor runs
// the ROCm/CUDA mistral.rs on Linux today. Add one if it is supervised elsewhere.
#[cfg(not(target_os = "linux"))]
fn die_with_parent(_cmd: &mut Command) {}
