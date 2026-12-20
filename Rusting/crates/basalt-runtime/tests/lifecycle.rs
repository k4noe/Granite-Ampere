//! Integration tests for the Phase R2 runtime lifecycle and error propagation.

use basalt_runtime::{EngineBackend, EngineError, EngineSession, ReferenceBackend, SessionConfig, SessionId, TokenEvent};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Default)]
struct Log {
    calls: Vec<String>,
}

struct MockBackend {
    log: Rc<RefCell<Log>>,
    loaded: bool,
    fail_load: bool,
    fail_create: bool,
    fail_prefill: bool,
    fail_decode: bool,
    fail_logits: bool,
    fail_shutdown: bool,
}

impl MockBackend {
    fn new(log: Rc<RefCell<Log>>) -> Self {
        Self {
            log, loaded: false, fail_load: false, fail_create: false,
            fail_prefill: false, fail_decode: false, fail_logits: false, fail_shutdown: false,
        }
    }
}

impl EngineBackend for MockBackend {
    fn load_model(&mut self, cfg: &SessionConfig) -> Result<(), EngineError> {
        self.log.borrow_mut().calls.push(format!("load:{}", cfg.model));
        if self.fail_load {
            return Err(EngineError::Backend("load failed".into()));
        }
        self.loaded = true;
        Ok(())
    }
    fn create_session(&mut self, _cfg: &SessionConfig) -> Result<SessionId, EngineError> {
        self.log.borrow_mut().calls.push("create".into());
        if self.fail_create {
            return Err(EngineError::Lifecycle("create failed".into()));
        }
        Ok(7)
    }
    fn prefill(&mut self, id: SessionId, tokens: &[i64]) -> Result<(), EngineError> {
        self.log.borrow_mut().calls.push(format!("prefill:{id}:{}", tokens.len()));
        if self.fail_prefill {
            return Err(EngineError::Backend("prefill failed".into()));
        }
        Ok(())
    }
    fn decode_step(&mut self, id: SessionId) -> Result<Vec<TokenEvent>, EngineError> {
        self.log.borrow_mut().calls.push(format!("decode:{id}"));
        if self.fail_decode {
            return Err(EngineError::Backend("decode failed".into()));
        }
        Ok(vec![TokenEvent::Token { id: 11 }, TokenEvent::Done { generated: Some(1), reason: Some("stop".into()) }])
    }
    fn logits(&mut self, id: SessionId) -> Result<Vec<f32>, EngineError> {
        self.log.borrow_mut().calls.push(format!("logits:{id}"));
        if self.fail_logits {
            return Err(EngineError::Unsupported("no logits".into()));
        }
        Ok(vec![0.25, -0.5, 1.0])
    }
    fn shutdown(&mut self) -> Result<(), EngineError> {
        self.log.borrow_mut().calls.push("shutdown".into());
        if self.fail_shutdown {
            return Err(EngineError::Backend("shutdown failed".into()));
        }
        Ok(())
    }
}

fn cfg() -> SessionConfig {
    let mut c = SessionConfig::default();
    c.model = "mock.basalt".into();
    c.tokens = vec![1, 2, 3];
    c
}

#[test]
fn lifecycle_order_and_events() {
    let log = Rc::new(RefCell::new(Log::default()));
    let backend = MockBackend::new(log.clone());
    {
        let mut session = EngineSession::new(backend, cfg()).expect("session starts");
        assert_eq!(session.session_id(), Some(7));
        assert!(matches!(session.decode_step(), Err(EngineError::Lifecycle(_))));
        session.prefill(&[1, 2, 3]).unwrap();
        let ev = session.decode_step().unwrap();
        assert_eq!(ev[0], TokenEvent::Token { id: 11 });
        assert_eq!(ev.len(), 2);
        let l1 = session.logits().unwrap();
        let l2 = session.logits().unwrap();
        assert_eq!(l1, vec![0.25, -0.5, 1.0]);
        assert_eq!(l1, l2);
        session.shutdown().unwrap();
        assert!(matches!(session.decode_step(), Err(EngineError::Lifecycle(_))));
    }
    let calls = &log.borrow().calls;
    assert_eq!(calls, &[
        "load:mock.basalt", "create", "prefill:7:3", "decode:7", "logits:7", "shutdown"
    ]);
}

#[test]
fn validation_and_error_propagation() {
    let mut bad = SessionConfig::default();
    bad.model = "x".into();
    assert!(matches!(EngineSession::new(MockBackend::new(Rc::new(RefCell::new(Log::default()))), bad), Err(EngineError::InvalidConfig(_))));

    let log = Rc::new(RefCell::new(Log::default()));
    let mut b = MockBackend::new(log.clone());
    b.fail_load = true;
    assert!(matches!(EngineSession::new(b, cfg()), Err(EngineError::Backend(_))));

    let log = Rc::new(RefCell::new(Log::default()));
    let mut b = MockBackend::new(log.clone());
    b.fail_create = true;
    assert!(matches!(EngineSession::new(b, cfg()), Err(EngineError::Lifecycle(_))));

    let log = Rc::new(RefCell::new(Log::default()));
    let mut b = MockBackend::new(log.clone());
    b.fail_prefill = true;
    let mut s = EngineSession::new(b, cfg()).unwrap();
    assert!(matches!(s.prefill(&[]), Err(EngineError::InvalidConfig(_))));
    let err = s.prefill(&[9, 8]).unwrap_err();
    assert!(matches!(err, EngineError::Backend(_)));
    s.shutdown().unwrap();

    let log = Rc::new(RefCell::new(Log::default()));
    let mut b = MockBackend::new(log);
    b.fail_logits = true;
    let mut s = EngineSession::new(b, cfg()).unwrap();
    s.prefill(&[1]).unwrap();
    assert!(matches!(s.logits(), Err(EngineError::Unsupported(_))));
}

#[test]
fn reference_backend_missing_model_propagates() {
    let engine = std::env::temp_dir().join(format!("basalt-runtime-missing-engine-{}.exe", std::process::id()));
    let mut backend = ReferenceBackend::new(engine);
    let mut c = SessionConfig::default();
    c.model = std::env::temp_dir().join("basalt-runtime-no-such-model.basalt").to_string_lossy().into_owned();
    c.tokens = vec![1];
    let err = backend.load_model(&c).unwrap_err();
    assert!(matches!(err, EngineError::NotFound(_)), "{err}");
    // create_session before load_model is a lifecycle error even when config is valid.
    let mut c2 = c.clone();
    c2.model = "x".into();
    assert!(matches!(backend.create_session(&c2), Err(EngineError::Lifecycle(_))));
}

#[test]
fn reference_backend_config_roundtrip_args() {
    let c = cfg();
    let args = c.to_cli_args();
    assert!(args.windows(2).any(|w| w == ["--model", "mock.basalt"]));
    assert!(args.windows(2).any(|w| w == ["--tokens", "1,2,3"]));
    assert!(args.iter().any(|a| a == "--greedy"));
}
