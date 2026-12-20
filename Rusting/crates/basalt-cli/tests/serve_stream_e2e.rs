//! Ignored end-to-end test: bundled Python server + native Rust Qwen4 CUDA engine, streaming SSE
//! through the same `/v1/chat/completions` endpoint the TUI uses. Needs the real Qwen4 pack, CUDA,
//! and the repository's Python server/.venv.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn pack_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BASALT_QWEN4_PACK") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    let default = PathBuf::from(r"C:\AI\Model\basalt\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt");
    default.exists().then_some(default)
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}



struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let pid = self.0.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = self.0.wait();
    }
}

#[test]
#[ignore]
fn streaming_chat_through_python_server_and_rust_engine() {
    let Some(pack) = pack_path() else {
        eprintln!("skipping serve e2e: no Qwen4 pack");
        return;
    };
    let exe = env!("CARGO_BIN_EXE_basalt-rust");
    let port = free_port();
    let root = PathBuf::from(exe).ancestors().nth(3).map(|p| p.to_path_buf()).unwrap_or_default();
    let log_path = std::env::temp_dir().join("basalt-rust-serve-e2e.log");
    let log = std::fs::File::create(&log_path).expect("create e2e server log");
    let log_err = log.try_clone().expect("clone e2e log");
    let mut cmd = Command::new(exe);
    cmd.args([
        "serve",
        pack.to_str().unwrap(),
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--max-context",
        "128",
        "--reasoning-effort",
        "none",
    ])
    .current_dir(if root.is_dir() { root } else { std::env::current_dir().unwrap() })
    .env("BASALT_RUST_EXPERT_VRAM_MB", "1024")
    .env("BASALT_RUST_EXPERT_RAM_MB", "512")
    .stdin(Stdio::null())
    .stdout(Stdio::from(log))
    .stderr(Stdio::from(log_err));
    let child = ChildGuard(cmd.spawn().expect("spawn basalt-rust serve"));
    let result = (|| -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(180);
        let health = format!("http://127.0.0.1:{port}/health");
        loop {
            if Instant::now() > deadline {
                return Err("server did not become ready".into());
            }
            if let Ok(out) = Command::new("curl.exe").args(["-sS", "--max-time", "3", &health]).output() {
                if out.status.success() && String::from_utf8_lossy(&out.stdout).contains("\"loaded\": true") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        std::thread::sleep(Duration::from_millis(1000));
        let body = r#"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":8,"temperature":0,"stream":true}"#;
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let mut resp = String::new();
        let mut last_err = String::new();
        for attempt in 0..3 {
            let out = Command::new("curl.exe")
                .args(["-sS", "-N", "--max-time", "120", "-X", "POST", &url, "-H", "Content-Type: application/json", "-d", body])
                .output()
                .map_err(|e| format!("run curl: {e}"))?;
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            if out.status.success() && text.contains("data: [DONE]") {
                resp = text;
                break;
            }
            last_err = format!("curl status {:?}: {}", out.status.code(), String::from_utf8_lossy(&out.stderr));
            if attempt < 2 {
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        if resp.is_empty() {
            return Err(format!("chat request failed after retries: {last_err}"));
        }
        assert!(resp.contains("text/event-stream") || resp.contains("\"object\": \"chat.completion.chunk\""), "not an SSE response: {}", &resp[..resp.len().min(300)]);
        assert!(resp.contains("data: [DONE]"), "stream did not finish with [DONE]: {}", &resp[resp.len().saturating_sub(300)..]);
        let mut content_chunks = 0usize;
        for line in resp.lines() {
            let Some(data) = line.trim().strip_prefix("data:") else { continue };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            if data.contains("\"delta\"") && data.contains("\"content\"") {
                content_chunks += 1;
            }
        }
        assert!(content_chunks > 0, "SSE stream carried no content chunks");
        Ok(())
    })();
    drop(child);
    if let Err(e) = result {
        panic!("serve e2e failed: {e}");
    }
}


