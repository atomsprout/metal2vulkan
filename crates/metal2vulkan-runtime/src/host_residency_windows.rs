//! Guest RAM chunk idle timing on Windows; per-buffer import residency is Unix-only.
use std::time::Duration;
pub(super) const IDLE: Duration = Duration::from_secs(2);
pub(super) const IDLE_MOST: Duration = Duration::from_secs(64);
pub(super) const TICK: Duration = Duration::from_millis(500);
