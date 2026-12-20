//! Skills discovery and the agent tools (read/write/edit/patch/glob/grep/bash/webfetch/websearch/skill).

use crate::config::home_dir;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub body: String,
}

fn frontmatter(text: &str) -> (String, String, String) {
    let mut name = String::new();
    let mut desc = String::new();
    let mut body = text.to_string();
    if let Some(rest) = text.strip_prefix("---") {
        let rest = rest.strip_prefix('\n').or_else(|| rest.strip_prefix("\r\n")).unwrap_or(rest);
        if let Some(end) = rest.find("\n---") {
            let fm = &rest[..end];
            body = rest[end + 4..].trim_start_matches(['\r', '\n']).to_string();
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
                    if k == "name" {
                        name = v;
                    } else if k == "description" {
                        desc = v;
                    }
                }
            }
        }
    }
    (name, desc, body)
}

pub fn discover_skills(cwd: &str) -> Vec<Skill> {
    let roots = [
        Path::new(cwd).join(".granite-basalt").join("skills"),
        Path::new(cwd).join(".granite").join("skills"),
        Path::new(cwd).join(".claude").join("skills"),
        Path::new(cwd).join(".opencode").join("skills"),
        home_dir().join(".config").join("granite-basalt").join("skills"),
        crate::config::config_dir().join("skills"),
    ];
    let mut out = Vec::new();
    for root in roots {
        let Ok(rd) = fs::read_dir(&root) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            let skill_file = if p.is_dir() { p.join("SKILL.md") } else if p.file_name().and_then(|n| n.to_str()) == Some("SKILL.md") { p.clone() } else { continue };
            let Ok(text) = fs::read_to_string(&skill_file) else { continue };
            let (name, desc, body) = frontmatter(&text);
            let name = if name.is_empty() {
                p.parent().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "skill".into())
            } else { name };
            out.push(Skill { name, description: desc, path: skill_file, body });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out.dedup_by(|a, b| a.name == b.name);
    out
}

pub fn tool_specs(agent: &str) -> Vec<Value> {
    if agent == "ask" {
        return Vec::new();
    }
    let spec = |name: &str, desc: &str, props: Value, required: Vec<&str>| -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": { "type": "object", "properties": props, "required": required }
            }
        })
    };
    let mut all = vec![
        spec("read", "Read a file from the workspace", json!({
            "path": {"type": "string", "description": "File path"},
            "offset": {"type": "integer", "description": "Start line"},
            "limit": {"type": "integer", "description": "Max lines"}
        }), vec!["path"]),
        spec("write", "Write a file", json!({
            "path": {"type": "string"}, "content": {"type": "string"}
        }), vec!["path", "content"]),
        spec("edit", "Replace the first occurrence of old_text with new_text in a file.", json!({
            "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}
        }), vec!["path", "old_text", "new_text"]),
        spec("patch", "Apply a list of old_text/new_text replacements to one file.", json!({
            "path": {"type": "string"},
            "edits": {"type": "array", "items": {"type": "object", "properties": {
                "old_text": {"type": "string"}, "new_text": {"type": "string"}
            }, "required": ["old_text", "new_text"]}}
        }), vec!["path", "edits"]),
        spec("glob", "Find files by glob pattern", json!({
            "pattern": {"type": "string"}, "path": {"type": "string"}
        }), vec!["pattern"]),
        spec("grep", "Search file contents", json!({
            "pattern": {"type": "string"}, "path": {"type": "string"}
        }), vec!["pattern"]),
        spec("bash", "Run a shell command in the workspace", json!({
            "command": {"type": "string"}, "timeout": {"type": "integer"}
        }), vec!["command"]),
        spec("webfetch", "Fetch a web page or URL", json!({
            "url": {"type": "string"}
        }), vec!["url"]),
        spec("websearch", "Search the web", json!({
            "query": {"type": "string"}
        }), vec!["query"]),
        spec("skill", "Load instructions for a skill", json!({
            "name": {"type": "string"}
        }), vec!["name"]),
    ];
    if agent == "plan" {
        let allowed = ["read", "glob", "grep", "webfetch", "websearch", "skill"];
        all.retain(|t| {
            let name = t.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
            allowed.contains(&name)
        });
    }
    all
}

pub fn needs_permission(mode: &str, tool: &str) -> bool {
    if mode == "auto" || mode == "full" {
        return false;
    }
    if mode == "ask" {
        return true;
    }
    matches!(tool, "write" | "edit" | "patch" | "bash" | "shell")
}

fn resolve(cwd: &str, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() { path.to_path_buf() } else { Path::new(cwd).join(path) }
}

fn wildcard_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    fn go(p: &[char], t: &[char]) -> bool {
        if p.is_empty() {
            return t.is_empty();
        }
        if p[0] == '*' {
            if p.len() >= 2 && p[1] == '*' {
                return go(&p[2..], t) || (!t.is_empty() && go(p, &t[1..]));
            }
            return go(&p[1..], t) || (!t.is_empty() && go(p, &t[1..]));
        }
        if t.is_empty() {
            return false;
        }
        if p[0] == '?' || p[0] == t[0] {
            go(&p[1..], &t[1..])
        } else {
            false
        }
    }
    let pat_norm = pat.replace('\\', "/");
    let text_norm = text.replace('\\', "/");
    go(&pat_norm.chars().collect::<Vec<_>>(), &text_norm.chars().collect::<Vec<_>>())
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 12 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        if name == ".git" || name == "target" || name == "node_modules" {
            continue;
        }
        if p.is_dir() {
            walk_files(&p, out, depth + 1);
        } else {
            out.push(p);
        }
    }
}

fn strip_html(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn http_get(url: &str) -> Result<String, String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .new_agent();
    let mut resp = agent.get(url).call().map_err(|e| format!("webfetch error: {e}"))?;
    resp.body_mut().read_to_string().map_err(|e| format!("webfetch read error: {e}"))
}

pub fn execute_tool(cwd: &str, name: &str, args: &Value, skills: &[Skill]) -> (String, bool) {
    let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    match name {
        "read" => {
            let path = resolve(cwd, &s("path"));
            let text = match fs::read_to_string(&path) {
                Ok(t) => t,
                Err(e) => return (format!("ERROR: cannot read {}: {e}", path.display()), false),
            };
            let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let limit = args.get("limit").and_then(|v| v.as_u64()).map(|n| n as usize);
            let lines: Vec<&str> = text.lines().collect();
            let end = limit.map(|l| (offset + l).min(lines.len())).unwrap_or(lines.len());
            let mut out = String::new();
            for (i, line) in lines.iter().enumerate().skip(offset).take(end.saturating_sub(offset)) {
                out.push_str(&format!("{:>5} {}\n", i + 1, line));
            }
            (out, true)
        }
        "write" => {
            let path = resolve(cwd, &s("path"));
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            match fs::write(&path, s("content")) {
                Ok(()) => (format!("Wrote {}", path.display()), true),
                Err(e) => (format!("ERROR: cannot write {}: {e}", path.display()), false),
            }
        }
        "edit" => {
            let path = resolve(cwd, &s("path"));
            let old = s("old_text");
            let new = s("new_text");
            let text = match fs::read_to_string(&path) {
                Ok(t) => t,
                Err(e) => return (format!("ERROR: cannot read {}: {e}", path.display()), false),
            };
            if !text.contains(&old) {
                return (format!("ERROR: text to replace not found in {}", path.display()), false);
            }
            let replaced = text.replacen(&old, &new, 1);
            match fs::write(&path, replaced) {
                Ok(()) => (format!("Updated {}", path.display()), true),
                Err(e) => (format!("ERROR: cannot write {}: {e}", path.display()), false),
            }
        }
        "patch" => {
            let path = resolve(cwd, &s("path"));
            let text = match fs::read_to_string(&path) {
                Ok(t) => t,
                Err(e) => return (format!("ERROR: cannot read {}: {e}", path.display()), false),
            };
            let mut out = text;
            let edits = args.get("edits").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let mut count = 0usize;
            for e in edits {
                let old = e.get("old_text").and_then(|v| v.as_str()).unwrap_or("");
                let new = e.get("new_text").and_then(|v| v.as_str()).unwrap_or("");
                if !old.is_empty() && out.contains(old) {
                    out = out.replacen(old, new, 1);
                    count += 1;
                }
            }
            if count == 0 {
                return ("ERROR: no edits matched".into(), false);
            }
            match fs::write(&path, out) {
                Ok(()) => (format!("Updated {} ({} edits)", path.display(), count), true),
                Err(e) => (format!("ERROR: cannot write {}: {e}", path.display()), false),
            }
        }
        "glob" => {
            let pat = s("pattern");
            let base = if args.get("path").and_then(|v| v.as_str()).map(|p| !p.is_empty()).unwrap_or(false) {
                resolve(cwd, &s("path"))
            } else {
                PathBuf::from(cwd)
            };
            let mut files = Vec::new();
            walk_files(&base, &mut files, 0);
            let mut out: Vec<String> = files
                .into_iter()
                .filter_map(|p| p.strip_prefix(&base).ok().map(|r| r.to_string_lossy().replace('\\', "/")))
                .filter(|rel| wildcard_match(&pat, rel))
                .collect();
            out.sort();
            (out.join("\n"), true)
        }
        "grep" => {
            let pat = s("pattern");
            let base = if args.get("path").and_then(|v| v.as_str()).map(|p| !p.is_empty()).unwrap_or(false) {
                resolve(cwd, &s("path"))
            } else {
                PathBuf::from(cwd)
            };
            let mut files = Vec::new();
            if base.is_file() {
                files.push(base.clone());
            } else {
                walk_files(&base, &mut files, 0);
            }
            let mut lines = Vec::new();
            for f in files {
                if let Ok(text) = fs::read_to_string(&f) {
                    for (i, line) in text.lines().enumerate() {
                        if line.contains(&pat) {
                            let rel = f.strip_prefix(&base).unwrap_or(&f).display();
                            lines.push(format!("{rel}:{}:{line}", i + 1));
                            if lines.len() >= 500 {
                                break;
                            }
                        }
                    }
                }
                if lines.len() >= 500 {
                    break;
                }
            }
            (lines.join("\n"), true)
        }
        "bash" | "shell" => {
            let cmd = s("command");
            if cmd.is_empty() {
                return ("ERROR: empty command".into(), false);
            }
            let timeout = args.get("timeout").and_then(|v| v.as_u64()).unwrap_or(60).clamp(1, 600);
            let output = if cfg!(windows) {
                Command::new("cmd").arg("/C").arg(&cmd).current_dir(cwd).output()
            } else {
                Command::new("sh").arg("-c").arg(&cmd).current_dir(cwd).output()
            };
            match output {
                Ok(o) => {
                    let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
                    let err = String::from_utf8_lossy(&o.stderr);
                    if !err.is_empty() {
                        if !text.is_empty() && !text.ends_with('\n') {
                            text.push('\n');
                        }
                        text.push_str(&err);
                    }
                    if !o.status.success() {
                        text.push_str(&format!("\n[exit {}]", o.status.code().unwrap_or(-1)));
                    }
                    let _ = timeout;
                    (text, o.status.success())
                }
                Err(e) => (format!("ERROR: {e}"), false),
            }
        }
        "webfetch" => match http_get(&s("url")) {
            Ok(body) => {
                let plain = strip_html(&body);
                (plain.chars().take(20000).collect(), true)
            }
            Err(e) => (format!("ERROR: {e}"), false),
        },
        "websearch" => {
            let q = s("query");
            let url = format!("https://html.duckduckgo.com/html/?q={}", urlencode(&q));
            match http_get(&url) {
                Ok(body) => (strip_html(&body).chars().take(12000).collect(), true),
                Err(e) => (format!("ERROR: {e}"), false),
            }
        }
        "skill" => {
            let want = s("name");
            if let Some(sk) = skills.iter().find(|s| s.name == want) {
                (sk.body.clone(), true)
            } else {
                (format!("ERROR: skill '{want}' not found"), false)
            }
        }
        other => (format!("ERROR: unknown tool {other}"), false),
    }
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}
