//! Tells `deepstrix-powerd` (lumi-flake `modules/deepstrix-power.nix`) whether the hub has work, so the
//! performance host tuning (governor, C-states off, POLL idle on the link CCX, iGPU clock pin: ~+20%
//! decode, ~50 W of idle SoC power per box) is applied only while it does.
//!
//! Protocol: one unix stream to [`SOCK`], lines `perf` / `idle`; a closed connection counts as idle,
//! so a dead hub releases the box. The daemon applies performance at once and low power only after
//! its hold time (30 s), so short idle blips between an agent's turns never switch anything.
//!
//! Callers: the HTTP handlers call [`busy`] on arrival (the earliest point a request is known: the
//! wake-up overlaps tokenization and the queue); the engine thread calls [`busy`] while it has work
//! and [`idle`] right before it blocks for the next request. Never fails a request and never blocks
//! for more than a short local write: without a daemon (or with `V41_POWER_SIGNAL=0`) the box simply
//! stays at whatever host-tuning set at boot.

use std::io::Write;
use std::os::unix::net::UnixStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const SOCK: &str = "/run/deepstrix-power/sock";
/// `perf` is re-sent this often while busy: a restarted daemon starts with no clients and would drop
/// to low power under a long generation; the re-send is also what notices a dead socket.
const REFRESH: Duration = Duration::from_secs(2);
/// A missing daemon is retried at most this often.
const RETRY: Duration = Duration::from_secs(5);

struct Link {
    sock: Option<UnixStream>,
    /// The last state the daemon acknowledged receiving (a successful write).
    sent: Option<bool>,
    sent_at: Option<Instant>,
    tried_at: Option<Instant>,
    warned: bool,
}

static LINK: Mutex<Link> = Mutex::new(Link { sock: None, sent: None, sent_at: None, tried_at: None, warned: false });

/// The hub has work (idempotent, cheap when nothing changed).
pub fn busy() {
    set(true)
}

/// The engine is about to block with nothing queued.
pub fn idle() {
    set(false)
}

fn set(perf: bool) {
    if !crate::knobs::POWER_SIGNAL.on() {
        return;
    }
    let mut l = LINK.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if l.sock.is_some() && l.sent == Some(perf) && !(perf && l.sent_at.is_some_and(|t| now - t >= REFRESH)) {
        return;
    }
    if l.sock.is_none() {
        if l.tried_at.is_some_and(|t| now - t < RETRY) {
            return;
        }
        l.tried_at = Some(now);
        match UnixStream::connect(SOCK) {
            Ok(s) => {
                // A local daemon reads at once; the timeout only bounds a wedged one.
                let _ = s.set_write_timeout(Some(Duration::from_millis(20)));
                tracing::info!(sock = SOCK, "power: connected to deepstrix-powerd");
                l.sock = Some(s);
                l.sent = None;
                l.warned = false;
            }
            Err(e) => {
                if !l.warned {
                    l.warned = true;
                    tracing::warn!(sock = SOCK, error = %e, "power: no deepstrix-powerd (host power profile stays as booted); retrying quietly");
                }
                return;
            }
        }
    }
    let line: &[u8] = if perf { b"perf\n" } else { b"idle\n" };
    let res = l.sock.as_mut().map(|s| s.write_all(line));
    match res {
        Some(Ok(())) => {
            if l.sent != Some(perf) {
                tracing::debug!(target: "power", perf, "power: state sent");
            }
            l.sent = Some(perf);
            l.sent_at = Some(now);
        }
        Some(Err(e)) => {
            tracing::warn!(error = %e, "power: lost deepstrix-powerd; reconnecting on the next change");
            l.sock = None;
            l.sent = None;
            // Reconnect at once on the next call: the daemon was just there.
            l.tried_at = None;
        }
        None => {}
    }
}
