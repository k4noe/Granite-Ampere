//! Platform helpers matching `src/platform/file.cpp`, `system.cpp`, `process.cpp` on Windows.

use std::path::{Component, Path, PathBuf};

#[cfg(windows)]
mod win {
    use std::os::windows::ffi::OsStringExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleFileNameW(hmodule: *mut core::ffi::c_void, filename: *mut u16, size: u32) -> u32;
    }

    pub fn module_path() -> String {
        let mut buf = vec![0u16; 4096];
        let cap = (buf.len() - 1) as u32;
        let n = unsafe { GetModuleFileNameW(std::ptr::null_mut(), buf.as_mut_ptr(), cap) };
        if n == 0 || n >= cap {
            return String::new();
        }
        buf.truncate(n as usize);
        let os = std::ffi::OsString::from_wide(&buf);
        os.to_string_lossy().into_owned()
    }
}

#[cfg(not(windows))]
mod win {
    pub fn module_path() -> String {
        std::env::current_exe().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

pub fn module_path() -> String {
    win::module_path()
}

/// Strips the executable's name, then its directory (`platform::install_root`).
pub fn install_root() -> String {
    let mut dir = module_path();
    for _ in 0..2 {
        match dir.rfind(['/', '\\']) {
            Some(0) | None => return String::new(),
            Some(cut) => dir.truncate(cut),
        }
    }
    dir
}

pub fn file_size(path: &str) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some(meta.len())
}

pub fn path_executable(path: &str) -> bool {
    std::fs::metadata(path).map(|m| !m.is_dir()).unwrap_or(false)
}

pub fn python_interpreter(root: &str) -> String {
    #[cfg(windows)]
    {
        let venv = format!("{root}/.venv/Scripts/python.exe");
        if path_executable(&venv) { venv } else { "python".into() }
    }
    #[cfg(not(windows))]
    {
        let venv = format!("{root}/.venv/bin/python");
        if path_executable(&venv) { venv } else { "python3".into() }
    }
}

pub fn absolute_path(path: &str) -> Option<String> {
    if path.is_empty() {
        return None;
    }
    let base = std::env::current_dir().ok()?;
    let joined = if Path::new(path).is_absolute() { PathBuf::from(path) } else { base.join(path) };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    let s = out.to_string_lossy().into_owned();
    if s.is_empty() { None } else { Some(s) }
}

pub fn set_working_dir(path: &str) -> std::io::Result<()> {
    std::env::set_current_dir(path)
}

pub fn set_env(key: &str, value: &str) {
    // SAFETY: single-threaded startup before any worker threads exist.
    unsafe { std::env::set_var(key, value) };
}

pub fn env_set(key: &str) -> bool {
    std::env::var_os(key).is_some()
}

/// Finds the reference C++ engine (`basalt.exe`) when one is present: an explicit
/// `BASALT_CPP_ENGINE`, a sibling `basalt.exe`, or `bin/basalt.exe` in an ancestor directory
/// (the repository layout: `Rusting/target/debug` -> `bin/basalt.exe`).
pub fn find_reference_engine() -> Option<PathBuf> {
    let exe = module_path();
    let same_file = |candidate: &PathBuf| -> bool {
        if exe.is_empty() {
            return false;
        }
        let self_canon = std::fs::canonicalize(&exe).ok();
        let cand_canon = std::fs::canonicalize(candidate).ok();
        if let (Some(a), Some(b)) = (self_canon, cand_canon) {
            return a == b;
        }
        let self_low = exe.replace('/', "\\").to_lowercase();
        let cand_low = candidate.to_string_lossy().replace('/', "\\").to_lowercase();
        self_low == cand_low
    };
    if let Some(p) = std::env::var_os("BASALT_CPP_ENGINE") {
        let path = PathBuf::from(p);
        if path.is_file() && !same_file(&path) {
            return Some(path);
        }
    }
    if exe.is_empty() {
        return None;
    }
    let mut dir = PathBuf::from(&exe);
    dir.pop();
    for _ in 0..5 {
        let sibling = dir.join("basalt.exe");
        if sibling.is_file() && !same_file(&sibling) {
            return Some(sibling);
        }
        let in_bin = dir.join("bin").join("basalt.exe");
        if in_bin.is_file() && !same_file(&in_bin) {
            return Some(in_bin);
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

/// Finds the directory holding `relative` by walking up from the executable's directory. Used as
/// a development-tree fallback when the binary is not installed beside `serve/` and `tui/` yet.
pub fn find_ancestor_with(relative: &str) -> Option<PathBuf> {
    find_ancestor_where(&|d| d.join(relative).exists())
}

/// Same walk, but only accepts a directory that also has the repository's Python environment
/// (`.venv/Scripts/python.exe`), so `serve` finds the tree whose interpreter has its packages.
pub fn find_ancestor_with_venv(relative: &str) -> Option<PathBuf> {
    find_ancestor_where(&|d| d.join(relative).is_file() && d.join(".venv/Scripts/python.exe").is_file())
}

fn find_ancestor_where(pred: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    let exe = module_path();
    if exe.is_empty() {
        return None;
    }
    let mut dir = PathBuf::from(exe);
    dir.pop();
    for _ in 0..6 {
        if pred(&dir) {
            return Some(dir);
        }
        if !dir.pop() {
            break;
        }
    }
    None
}
