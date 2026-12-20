//! `basalt serve` and `basalt --ui` (`src/program/cli/serve.cpp`, `ui.cpp`).

use crate::log;
use crate::platform;
use crate::util;
use std::process::{Command, Stdio};

fn exit_code_of(status: std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(1)
}

/// Runs the reference C++ engine with the same argv (the generation/session runtime bridge).
/// The Rust binary reuses the already-built CUDA/SM86 kernels until they are ported; output and
/// exit code are the reference engine's own.
pub fn exec_reference(engine: &std::path::Path, args: &[String]) -> i32 {
    let mut cmd = Command::new(engine);
    for a in args {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
    match cmd.spawn() {
        Ok(mut child) => match child.wait() {
            Ok(status) => exit_code_of(status),
            Err(e) => {
                let code = e.raw_os_error().unwrap_or(0);
                log::error("basalt", &format!("cannot run {}: {}", engine.display(), util::strerror(code)));
                1
            }
        },
        Err(e) => {
            let code = e.raw_os_error().unwrap_or(0);
            log::error("basalt", &format!("cannot run {}: {}", engine.display(), util::strerror(code)));
            1
        }
    }
}

/// `basalt serve --config FILE` or `basalt serve MODEL.basalt [--python PY] [server args...]`.
pub fn serve_subcommand(argv: &[String]) -> i32 {
    let mut python = String::new();
    let mut extra: Vec<String> = Vec::new();
    let mut have_model = false;
    let absolute = |path: &str| -> String {
        match platform::absolute_path(path) {
            Some(real) => real,
            None => {
                log::error("basalt serve", &format!("cannot open {path}"));
                std::process::exit(1);
            }
        }
    };
    let mut i = 2usize;
    while i < argv.len() {
        let a = argv[i].clone();
        let joined = |flag: &str| -> Option<String> {
            let n = flag.len();
            if a.len() > n && a.starts_with(flag) && a.as_bytes()[n] == b'=' {
                Some(a[n + 1..].to_string())
            } else {
                None
            }
        };
        if let Some(v) = joined("--model") {
            extra.push("--model".into());
            extra.push(absolute(&v));
            have_model = true;
        } else if let Some(v) = joined("--config") {
            extra.push("--config".into());
            extra.push(absolute(&v));
        } else if a == "--python" {
            if i + 1 >= argv.len() {
                log::error("basalt serve", &format!("{a} needs a value"));
                std::process::exit(2);
            }
            i += 1;
            python = argv[i].clone();
        } else if a == "--model" {
            if i + 1 >= argv.len() {
                log::error("basalt serve", &format!("{a} needs a value"));
                std::process::exit(2);
            }
            i += 1;
            extra.push("--model".into());
            extra.push(absolute(&argv[i]));
            have_model = true;
        } else if a == "--config" {
            if i + 1 >= argv.len() {
                log::error("basalt serve", &format!("{a} needs a value"));
                std::process::exit(2);
            }
            i += 1;
            extra.push("--config".into());
            extra.push(absolute(&argv[i]));
        } else if i == 2 && !have_model && !a.is_empty() && !a.starts_with('-') {
            extra.push("--model".into());
            extra.push(absolute(&a));
            have_model = true;
        } else {
            extra.push(a);
        }
        i += 1;
    }
    if extra.is_empty() {
        log::error("basalt", "usage: basalt serve --config FILE | MODEL.basalt [--python PY] [server args...]");
        return 2;
    }
    let exe = platform::module_path();
    if exe.is_empty() {
        log::error("basalt serve", "cannot find this binary");
        return 1;
    }
    let mut root = platform::install_root();
    if root.is_empty() {
        log::error("basalt serve", "cannot find the directory above this binary");
        return 1;
    }
    if !std::path::Path::new(&root).join("serve").join("server.py").is_file()
        || !std::path::Path::new(&root).join(".venv").join("Scripts").join("python.exe").is_file()
    {
        if let Some(dev_root) = platform::find_ancestor_with_venv("serve/server.py")
            .or_else(|| platform::find_ancestor_with("serve/server.py"))
        {
            root = dev_root.to_string_lossy().into_owned();
        }
    }
    if python.is_empty() {
        python = platform::python_interpreter(&root);
    }
    if platform::set_working_dir(&root).is_err() {
        log::error("basalt serve", &format!("cannot enter {root}"));
        return 1;
    }
    let mut cmd = Command::new(&python);
    cmd.arg("-m").arg("serve.server").arg("--engine-bin").arg(&exe);
    for a in &extra {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
    match cmd.spawn() {
        Ok(mut child) => match child.wait() {
            Ok(status) => std::process::exit(exit_code_of(status)),
            Err(e) => {
                let code = e.raw_os_error().unwrap_or(0);
                log::error("basalt serve", &format!("cannot run {python}: {}", util::strerror(code)));
                return 1;
            }
        },
        Err(e) => {
            let code = e.raw_os_error().unwrap_or(0);
            log::error("basalt serve", &format!("cannot run {python}: {}", util::strerror(code)));
            return 1;
        }
    }
}

/// `basalt --ui [args...]` (also `--UI`, `ui`, `-ui`).
pub fn ui_subcommand(argv: &[String]) -> i32 {
    let extra: Vec<String> = argv.iter().skip(2).cloned().collect();
    let exe = platform::module_path();
    if exe.is_empty() {
        log::error("basalt --ui", "cannot find this binary");
        return 1;
    }
    let mut root = platform::install_root();
    if root.is_empty() {
        log::error("basalt --ui", "cannot find the directory above this binary");
        return 1;
    }
    if !std::path::Path::new(&root).join("tui").join("granite_basalt_tui.py").is_file()
        && !std::path::Path::new(&root).join("tools").join("tui").join("granite_basalt_tui.py").is_file()
    {
        if let Some(dev_root) = platform::find_ancestor_with("tui/granite_basalt_tui.py") {
            root = dev_root.to_string_lossy().into_owned();
        }
    }
    let exe_dir = match exe.rfind(['/', '\\']) {
        Some(cut) => exe[..cut].to_string(),
        None => String::new(),
    };
    // Phase A2: prefer the Rust TUI binary, then fall back to the bundled Python TUI.
    let mut tui_exe = String::new();
    let mut rust_tui_candidates = vec![
        format!("{exe_dir}/granite-basalt-tui.exe"),
        format!("{exe_dir}/tui/granite-basalt-tui.exe"),
        format!("{root}/bin/granite-basalt-tui.exe"),
        format!("{root}/granite-basalt-tui.exe"),
        format!("{root}/target/release/granite-basalt-tui.exe"),
        format!("{root}/target/debug/granite-basalt-tui.exe"),
        format!("{root}/Rusting/target/release/granite-basalt-tui.exe"),
        format!("{root}/Rusting/target/debug/granite-basalt-tui.exe"),
    ];
    if let Some(dev_root) = platform::find_ancestor_with("Rusting/target/debug/granite-basalt-tui.exe") {
        let r = dev_root.to_string_lossy();
        rust_tui_candidates.push(format!("{r}/Rusting/target/debug/granite-basalt-tui.exe"));
        rust_tui_candidates.push(format!("{r}/Rusting/target/release/granite-basalt-tui.exe"));
    }
    if let Some(dev_root) = platform::find_ancestor_with("Rusting/target/release/granite-basalt-tui.exe") {
        let r = dev_root.to_string_lossy();
        rust_tui_candidates.push(format!("{r}/Rusting/target/release/granite-basalt-tui.exe"));
    }
    for candidate in rust_tui_candidates {
        if platform::file_size(&candidate).is_some() {
            tui_exe = candidate;
            break;
        }
    }
    if !tui_exe.is_empty() {
        platform::set_env("GRANITE_BASALT_ENGINE", &exe);
        let mut cmd = Command::new(&tui_exe);
        for a in &extra {
            cmd.arg(a);
        }
        cmd.stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
        match cmd.spawn() {
            Ok(mut child) => match child.wait() {
                Ok(status) => return exit_code_of(status),
                Err(_) => {}
            },
            Err(_) => {}
        }
    }
    let mut script = String::new();
    for candidate in [
        format!("{exe_dir}/tui/granite_basalt_tui.py"),
        format!("{root}/tui/granite_basalt_tui.py"),
        format!("{root}/tools/tui/granite_basalt_tui.py"),
    ] {
        if platform::file_size(&candidate).is_some() {
            script = candidate;
            break;
        }
    }
    if script.is_empty() {
        log::error(
            "basalt --ui",
            &format!(
                "Granite-Basalt TUI not found (looked for tui/granite_basalt_tui.py beside basalt.exe and under {root})"
            ),
        );
        return 1;
    }
    let mut python = platform::python_interpreter(&root);
    if python.is_empty() {
        python = "python".into();
    }
    platform::set_env("GRANITE_BASALT_ENGINE", &exe);
    platform::set_env("PYTHONUTF8", "1");
    platform::set_env("PYTHONIOENCODING", "utf-8");
    let mut cmd = Command::new(&python);
    cmd.arg(&script);
    for a in &extra {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::inherit()).stdout(Stdio::inherit()).stderr(Stdio::inherit());
    match cmd.spawn() {
        Ok(mut child) => match child.wait() {
            Ok(status) => exit_code_of(status),
            Err(_) => 1,
        },
        Err(e) => {
            let code = e.raw_os_error().unwrap_or(0);
            log::error("basalt --ui", &format!("cannot run {python}: {}", util::strerror(code)));
            1
        }
    }
}
