//! Embedded help text and flag list, byte-for-byte the C++ engine's (`--help`, `--list-flags`).

use crate::log;

/// `v0.7.2`, the engine version printed by `--version`.
pub const VERSION: &str = "0.7.2";

/// The usage text (`src/program/cli/help.cpp`), captured from the reference binary.
pub const HELP: &str = include_str!("../data/help.txt");

/// The sorted flag list (`--list-flags`).
pub const FLAGS: &str = include_str!("../data/flags.txt");

pub fn usage() {
    log::raw(HELP);
}
