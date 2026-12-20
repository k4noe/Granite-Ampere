//! The engine's log format: `tag: text`, `tag: warning: text`, `tag: error: text` on stderr.

use std::io::Write;

fn emit(line: &str) {
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(line.as_bytes());
    let _ = err.flush();
}

pub fn info(tag: &str, text: &str) {
    emit(&format!("{tag}: {text}\n"));
}

pub fn warn(tag: &str, text: &str) {
    emit(&format!("{tag}: warning: {text}\n"));
}

pub fn error(tag: &str, text: &str) {
    emit(&format!("{tag}: error: {text}\n"));
}

pub fn raw(text: &str) {
    emit(text);
}
