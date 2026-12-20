//! `basalt-runtime` — the Rust engine runtime API (Phase R2).
//!
//! The runtime has one session configuration type, one token event type, one error type and one
//! backend trait. The reference C++ engine is available now as [`ReferenceBackend`] behind the
//! same trait; future native Rust/CUDA kernels will implement the same trait without changing
//! callers.

pub mod sampler;
pub mod tokenizer;
pub mod unicode_flags;

pub use sampler::{philox_uniform, Sampler, SamplerParams};
pub use tokenizer::{pretok_qwen35, OutputAssembler, TextChunk, Tokenizer};

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

pub type SessionId = u64;

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub model: String,
    pub tokens: Vec<i64>,
    pub max_new: i64,
    pub max_context: i64,
    pub greedy: bool,
    pub seed: u64,
    pub top_k: i32,
    pub top_p: f32,
    pub temperature: f32,
    pub stop_eos: bool,
    pub eos_ids: Vec<i64>,
    pub diag_logits: Option<PathBuf>,
    pub extra_args: Vec<String>,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            tokens: Vec::new(),
            max_new: 16,
            max_context: 8192,
            greedy: true,
            seed: 0,
            top_k: 20,
            top_p: 0.95,
            temperature: 1.0,
            stop_eos: false,
            eos_ids: Vec::new(),
            diag_logits: None,
            extra_args: Vec::new(),
        }
    }
}

impl SessionConfig {
    /// The command-line arguments the reference engine takes for this session config.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut a: Vec<String> = Vec::new();
        fn push(a: &mut Vec<String>, k: &str, v: String) {
            a.push(k.to_string());
            a.push(v);
        }
        if !self.model.is_empty() {
            push(&mut a, "--model", self.model.clone());
        }
        if !self.tokens.is_empty() {
            let toks = self.tokens.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
            push(&mut a, "--tokens", toks);
        }
        push(&mut a, "--max-new", self.max_new.to_string());
        push(&mut a, "--max-context", self.max_context.to_string());
        if self.greedy {
            a.push("--greedy".into());
        } else {
            push(&mut a, "--seed", self.seed.to_string());
        }
        push(&mut a, "--top-k", self.top_k.to_string());
        push(&mut a, "--top-p", self.top_p.to_string());
        push(&mut a, "--temperature", self.temperature.to_string());
        if self.stop_eos {
            a.push("--stop-eos".into());
        }
        if !self.eos_ids.is_empty() {
            let ids = self.eos_ids.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
            push(&mut a, "--eos-ids", ids);
        }
        if let Some(p) = &self.diag_logits {
            push(&mut a, "--diag-logits", p.to_string_lossy().into_owned());
        }
        a.extend(self.extra_args.iter().cloned());
        a
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        if self.model.trim().is_empty() {
            return Err(EngineError::InvalidConfig("model path is required".into()));
        }
        if self.tokens.is_empty() {
            return Err(EngineError::InvalidConfig("prompt token list is empty".into()));
        }
        if self.max_context < self.tokens.len() as i64 + self.max_new.max(0) {
            return Err(EngineError::InvalidConfig(format!(
                "max_context {} cannot hold {} prompt + {} new tokens",
                self.max_context,
                self.tokens.len(),
                self.max_new
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(EngineError::InvalidConfig("top_p must be in (0, 1]".into()));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(EngineError::InvalidConfig("temperature must be finite and >= 0".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenEvent {
    Token { id: u32 },
    Done { generated: Option<u64>, reason: Option<String> },
}

#[derive(Debug)]
pub enum EngineError {
    InvalidConfig(String),
    NotFound(String),
    Lifecycle(String),
    Backend(String),
    Io(String),
    Unsupported(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid session config: {m}"),
            Self::NotFound(m) => write!(f, "not found: {m}"),
            Self::Lifecycle(m) => write!(f, "session lifecycle error: {m}"),
            Self::Backend(m) => write!(f, "backend error: {m}"),
            Self::Io(m) => write!(f, "io error: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// The backend contract every inference engine implements.
pub trait EngineBackend {
    fn load_model(&mut self, config: &SessionConfig) -> Result<(), EngineError>;
    fn create_session(&mut self, config: &SessionConfig) -> Result<SessionId, EngineError>;
    fn prefill(&mut self, session: SessionId, tokens: &[i64]) -> Result<(), EngineError>;
    fn decode_step(&mut self, session: SessionId) -> Result<Vec<TokenEvent>, EngineError>;
    fn logits(&mut self, session: SessionId) -> Result<Vec<f32>, EngineError>;
    fn shutdown(&mut self) -> Result<(), EngineError>;
}

/// One created engine session; owns its backend and enforces the lifecycle order.
pub struct EngineSession<B: EngineBackend> {
    backend: B,
    session: Option<SessionId>,
    config: SessionConfig,
    prefilled: bool,
    logits: Option<Vec<f32>>,
}

impl<B: EngineBackend> EngineSession<B> {
    pub fn new(mut backend: B, config: SessionConfig) -> Result<Self, EngineError> {
        config.validate()?;
        backend.load_model(&config)?;
        let session = backend.create_session(&config)?;
        Ok(Self { backend, session: Some(session), config, prefilled: false, logits: None })
    }

    pub fn config(&self) -> &SessionConfig {
        &self.config
    }

    pub fn session_id(&self) -> Option<SessionId> {
        self.session
    }

    pub fn prefill(&mut self, tokens: &[i64]) -> Result<(), EngineError> {
        let id = self.session.ok_or_else(|| EngineError::Lifecycle("session is closed".into()))?;
        if tokens.is_empty() {
            return Err(EngineError::InvalidConfig("prefill tokens are empty".into()));
        }
        self.backend.prefill(id, tokens)?;
        self.prefilled = true;
        Ok(())
    }

    pub fn prefill_config_tokens(&mut self) -> Result<(), EngineError> {
        let tokens = self.config.tokens.clone();
        self.prefill(&tokens)
    }

    pub fn decode_step(&mut self) -> Result<Vec<TokenEvent>, EngineError> {
        let id = self.session.ok_or_else(|| EngineError::Lifecycle("session is closed".into()))?;
        if !self.prefilled {
            return Err(EngineError::Lifecycle("prefill must run before decode_step".into()));
        }
        self.backend.decode_step(id)
    }

    pub fn logits(&mut self) -> Result<Vec<f32>, EngineError> {
        let id = self.session.ok_or_else(|| EngineError::Lifecycle("session is closed".into()))?;
        if let Some(v) = &self.logits {
            return Ok(v.clone());
        }
        let v = self.backend.logits(id)?;
        self.logits = Some(v.clone());
        Ok(v)
    }

    pub fn shutdown(&mut self) -> Result<(), EngineError> {
        if self.session.take().is_some() {
            self.backend.shutdown()?;
        }
        self.prefilled = false;
        self.logits = None;
        Ok(())
    }
}

impl<B: EngineBackend> Drop for EngineSession<B> {
    fn drop(&mut self) {
        if self.session.take().is_some() {
            let _ = self.backend.shutdown();
        }
    }
}

// ---- reference C++ engine subprocess backend ----

struct RefSession {
    config: SessionConfig,
    prompt: Vec<i64>,
    events: Option<Vec<TokenEvent>>,
    logits: Option<Vec<f32>>,
}

/// Backend that runs the existing `basalt.exe` reference engine as a subprocess. This keeps the
/// Rust runtime API usable before native kernels land (Phase R5).
pub struct ReferenceBackend {
    engine: PathBuf,
    sessions: HashMap<SessionId, RefSession>,
    next_id: SessionId,
    loaded: bool,
}

impl ReferenceBackend {
    pub fn new(engine: impl Into<PathBuf>) -> Self {
        Self { engine: engine.into(), sessions: HashMap::new(), next_id: 1, loaded: false }
    }

    pub fn engine_path(&self) -> &Path {
        &self.engine
    }

    pub fn find_reference_engine() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("BASALT_CPP_ENGINE") {
            let p = PathBuf::from(p);
            if p.is_file() {
                return Some(p);
            }
        }
        let exe = std::env::current_exe().ok()?;
        let mut dir = exe.parent()?.to_path_buf();
        for _ in 0..5 {
            let sibling = dir.join("basalt.exe");
            if sibling.is_file() {
                return Some(sibling);
            }
            let in_bin = dir.join("bin").join("basalt.exe");
            if in_bin.is_file() {
                return Some(in_bin);
            }
            if !dir.pop() {
                break;
            }
        }
        None
    }

    fn parse_reference_output(stdout: &str) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        for line in stdout.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("T ") {
                if let Ok(id) = rest.trim().parse::<u32>() {
                    events.push(TokenEvent::Token { id });
                }
            } else if let Some(rest) = line.strip_prefix("DONE ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let generated = parts.first().and_then(|v| v.parse::<u64>().ok());
                let reason = parts.get(4).map(|s| s.to_string());
                events.push(TokenEvent::Done { generated, reason });
            }
        }
        events
    }

    fn run_session(&self, session: &RefSession, want_logits: bool) -> Result<(Vec<TokenEvent>, Option<Vec<f32>>), EngineError> {
        if !self.engine.is_file() {
            return Err(EngineError::NotFound(format!(
                "reference engine not found: {}",
                self.engine.display()
            )));
        }
        let mut cfg = session.config.clone();
        if !session.prompt.is_empty() {
            cfg.tokens = session.prompt.clone();
        }
        let mut args = cfg.to_cli_args();
        // Temporary logits file for logits() when requested.
        let logits_path = if want_logits && cfg.diag_logits.is_none() {
            Some(std::env::temp_dir().join(format!(
                "basalt-runtime-logits-{}-{}.bin",
                std::process::id(),
                self.next_id
            )))
        } else {
            None
        };
        if let Some(p) = &logits_path {
            args.push("--diag-logits".into());
            args.push(p.to_string_lossy().into_owned());
        }
        let out = Command::new(&self.engine).args(&args).output().map_err(|e| {
            EngineError::Backend(format!("cannot run {}: {e}", self.engine.display()))
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            let tail: String = stderr.chars().rev().take(600).collect::<String>().chars().rev().collect();
            return Err(EngineError::Backend(format!(
                "reference engine exited with {}: {}",
                out.status.code().unwrap_or(-1),
                tail.trim()
            )));
        }
        let events = Self::parse_reference_output(&stdout);
        let mut logits = None;
        if let Some(p) = logits_path {
            if let Ok(bytes) = std::fs::read(&p) {
                let mut vals = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                logits = Some(vals);
            }
            let _ = std::fs::remove_file(&p);
        } else if let Some(p) = &cfg.diag_logits {
            if let Ok(bytes) = std::fs::read(p) {
                let mut vals = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                logits = Some(vals);
            }
        }
        Ok((events, logits))
    }
}

impl EngineBackend for ReferenceBackend {
    fn load_model(&mut self, config: &SessionConfig) -> Result<(), EngineError> {
        if config.model.trim().is_empty() {
            return Err(EngineError::InvalidConfig("model path is required".into()));
        }
        let p = Path::new(&config.model);
        if !p.is_file() {
            return Err(EngineError::NotFound(format!("model file not found: {}", config.model)));
        }
        if !self.engine.is_file() {
            return Err(EngineError::NotFound(format!(
                "reference engine not found: {}",
                self.engine.display()
            )));
        }
        self.loaded = true;
        Ok(())
    }

    fn create_session(&mut self, config: &SessionConfig) -> Result<SessionId, EngineError> {
        if !self.loaded {
            return Err(EngineError::Lifecycle("load_model must run before create_session".into()));
        }
        config.validate()?;
        let id = self.next_id;
        self.next_id += 1;
        self.sessions.insert(
            id,
            RefSession {
                config: config.clone(),
                prompt: config.tokens.clone(),
                events: None,
                logits: None,
            },
        );
        Ok(id)
    }

    fn prefill(&mut self, session: SessionId, tokens: &[i64]) -> Result<(), EngineError> {
        let s = self
            .sessions
            .get_mut(&session)
            .ok_or_else(|| EngineError::Lifecycle(format!("unknown session {session}")))?;
        if tokens.is_empty() {
            return Err(EngineError::InvalidConfig("prefill tokens are empty".into()));
        }
        if s.config.max_context < tokens.len() as i64 + s.config.max_new.max(0) {
            return Err(EngineError::InvalidConfig(format!(
                "max_context {} cannot hold {} prompt + {} new tokens",
                s.config.max_context,
                tokens.len(),
                s.config.max_new
            )));
        }
        s.prompt = tokens.to_vec();
        s.events = None;
        s.logits = None;
        Ok(())
    }

    fn decode_step(&mut self, session: SessionId) -> Result<Vec<TokenEvent>, EngineError> {
        let s = self
            .sessions
            .get(&session)
            .ok_or_else(|| EngineError::Lifecycle(format!("unknown session {session}")))?;
        if let Some(ev) = &s.events {
            return Ok(ev.clone());
        }
        let (events, _logits) = self.run_session(s, false)?;
        let s = self.sessions.get_mut(&session).unwrap();
        s.events = Some(events.clone());
        Ok(events)
    }

    fn logits(&mut self, session: SessionId) -> Result<Vec<f32>, EngineError> {
        let s = self
            .sessions
            .get(&session)
            .ok_or_else(|| EngineError::Lifecycle(format!("unknown session {session}")))?;
        if let Some(v) = &s.logits {
            return Ok(v.clone());
        }
        let (events, logits) = self.run_session(s, true)?;
        let s = self.sessions.get_mut(&session).unwrap();
        s.events = Some(events);
        if let Some(v) = logits {
            s.logits = Some(v.clone());
            return Ok(v);
        }
        Err(EngineError::Unsupported(
            "reference engine produced no logits (use --diag-logits with a model that supports it)".into(),
        ))
    }

    fn shutdown(&mut self) -> Result<(), EngineError> {
        self.sessions.clear();
        self.loaded = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_args_and_validation() {
        let mut cfg = SessionConfig::default();
        assert!(cfg.validate().is_err());
        cfg.model = "model.basalt".into();
        cfg.tokens = vec![1, 2, 3];
        assert!(cfg.validate().is_ok());
        let args = cfg.to_cli_args();
        assert!(args.windows(2).any(|w| w == ["--model", "model.basalt"]));
        assert!(args.windows(2).any(|w| w == ["--tokens", "1,2,3"]));
        assert!(args.iter().any(|a| a == "--greedy"));
        cfg.max_context = 4;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn reference_output_parser_reads_tokens_and_done() {
        let ev = ReferenceBackend::parse_reference_output("T 42\nT 7\nDONE 2 3 10 20 stop 0\n");
        assert_eq!(ev, vec![
            TokenEvent::Token { id: 42 },
            TokenEvent::Token { id: 7 },
            TokenEvent::Done { generated: Some(2), reason: Some("stop".into()) },
        ]);
    }
}
