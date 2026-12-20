//! Native Qwen4-Exp stdin/stdout serve engine for `basalt-rust` (Phase R6).
//!
//! Speaks the `serve/engine/process.py` protocol subset used by the bundled Python HTTP server
//! for text chat: `INFO`/`READY`, `GEN`/`GENT` (and slot `SGEN` as solo), streaming `T`/`P`/`PP`,
//! `RESUME` for prompt-cache prefix reuse, `DONE`, `STOP`, `QUIT`, `VRAM`, and `CONV` facts.
//! Prompt state lives in the engine between requests; displaced conversations can be parked in a
//! bounded RAM conversation cache using `EngineSnapshot` captures.
//!
//! Batched `BGEN`/prompt-handle scheduling remains a solo-compatible path: the engine advertises
//! `batch_slots=0` so the server serializes requests, while one request's prompt/answer is cached
//! across turns. `--serve` generation never launches `basalt.exe` for Qwen4.

use crate::log;
use crate::options::Options;
use basalt_container::{GgufFile, ModelFile};
use basalt_model_qwen4exp::{ControlVector, EngineSnapshot, ModelGeometry, PackWeights, Qwen4CudaEngine};
use basalt_runtime::{sampler::Sampler, sampler::SamplerParams, Tokenizer};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::Instant;

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct GenRequest {
    max_new: usize,
    ids: Vec<i64>,
    keys: HashMap<String, String>,
    from_text: bool,
    clip: bool,
    plain: Vec<(usize, usize)>,
    cuts: Vec<usize>,
}

#[allow(dead_code)]
#[derive(Debug)]
enum Command {
    Gen(GenRequest),
    Gent { max_new: usize, keys: HashMap<String, String>, tail: Vec<String>, slot: Option<usize>, payload: Vec<u8> },
    SlotGen { slot: usize, req: GenRequest },
    BatchGen { slot: usize, req: GenRequest },
    Stop,
    Quit,
    Vram(Option<i64>),
    Trim,
    Stats,
    Prompt { text: Vec<u8>, header_keys: HashMap<String, String> },
    PromptIds { ids: Vec<i64>, img: bool },
    PromptMatch(usize),
    PromptFree(usize),
    Unknown(String),
}

fn parse_kv(tok: &str, keys: &mut HashMap<String, String>) -> bool {
    match tok.split_once('=') {
        Some((k, v)) => {
            keys.insert(k.to_string(), v.to_string());
            true
        }
        None => false,
    }
}

fn parse_ids(s: &str) -> Result<Vec<i64>, String> {
    if s.is_empty() || s.starts_with('@') || s.starts_with('#') {
        return Err("prompt handle references are not supported by the solo serve engine".into());
    }
    let mut out = Vec::new();
    for p in s.split(',') {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<i64>().map_err(|_| format!("bad token id '{p}'"))?);
    }
    if out.is_empty() {
        return Err("prompt is empty".into());
    }
    Ok(out)
}

fn parse_gen_like(tokens: &[&str], start: usize) -> Result<(GenRequest, Option<usize>), String> {
    let mut keys = HashMap::new();
    let mut i = start;
    let slot = if tokens[0] == "SGEN" || tokens[0] == "BGEN" || tokens[0] == "SGENI" || tokens[0] == "BGENI" {
        if i >= tokens.len() {
            return Err("missing slot".into());
        }
        let s = tokens[i].parse::<usize>().map_err(|_| "bad slot".to_string())?;
        i += 1;
        Some(s)
    } else {
        None
    };
    if i >= tokens.len() {
        return Err("missing max_new".into());
    }
    let max_new = tokens[i].parse::<usize>().map_err(|_| "bad max_new".to_string())?;
    i += 1;
    let mut id_tok = None;
    let mut emb = None;
    let is_img = tokens[0] == "GENI" || tokens[0] == "SGENI" || tokens[0] == "BGENI";
    while i < tokens.len() {
        let t = tokens[i];
        if t.contains('=') {
            parse_kv(t, &mut keys);
            i += 1;
        } else if is_img && emb.is_none() && id_tok.is_none() {
            emb = Some(t);
            i += 1;
        } else {
            id_tok = Some(t);
            break;
        }
    }
    if is_img && emb.is_none() {
        return Err("GENI needs an embeddings file".into());
    }
    let ids = parse_ids(id_tok.unwrap_or(""))?;
    Ok((
        GenRequest {
            max_new,
            ids,
            keys,
            from_text: false,
            clip: false,
            plain: Vec::new(),
            cuts: Vec::new(),
        },
        slot,
    ))
}

fn parse_gent(tokens: &[&str], start: usize, slot: bool) -> Result<(usize, HashMap<String, String>, usize, Vec<String>, Option<usize>), String> {
    let mut keys = HashMap::new();
    let mut i = start;
    if slot {
        if i >= tokens.len() || tokens[i].parse::<usize>().is_err() {
            return Err("bad slot".into());
        }
        i += 1;
    }
    if i >= tokens.len() {
        return Err("missing max_new".into());
    }
    let max_new = tokens[i].parse::<usize>().map_err(|_| "bad max_new".to_string())?;
    i += 1;
    let mut nbytes = None;
    let mut tail = Vec::new();
    while i < tokens.len() {
        let t = tokens[i];
        if nbytes.is_none() && !t.contains('=') {
            nbytes = Some(t.parse::<usize>().map_err(|_| "bad byte count".to_string())?);
        } else if nbytes.is_some() {
            if t.contains('=') {
                parse_kv(t, &mut keys);
            } else {
                tail.push(t.to_string());
            }
        } else if !parse_kv(t, &mut keys) {
            return Err("bad GENT header".into());
        }
        i += 1;
    }
    let nbytes = nbytes.ok_or_else(|| "missing text byte count".to_string())?;
    Ok((max_new, keys, nbytes, tail, if slot { Some(0) } else { None }))
}

fn spawn_reader() -> Receiver<Command> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut br = BufReader::new(stdin.lock());
        loop {
            let mut line = String::new();
            match br.read_line(&mut line) {
                Ok(0) => {
                    let _ = tx.send(Command::Quit);
                    break;
                }
                Ok(_) => {}
                Err(_) => {
                    let _ = tx.send(Command::Quit);
                    break;
                }
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let is_gent = matches!(tokens[0], "GENT" | "SGENT" | "BGENT");
            let cmd = if is_gent {
                match parse_gent(&tokens, 1, tokens[0] != "GENT") {
                    Ok((max_new, keys, nbytes, tail, slot)) => {
                        let mut buf = vec![0u8; nbytes];
                        if br.read_exact(&mut buf).is_err() {
                            let _ = tx.send(Command::Quit);
                            break;
                        }
                        Ok(Command::Gent { max_new, keys, tail, slot, payload: buf })
                    }
                    Err(e) => Err(e),
                }
            } else {
                match tokens[0] {
                    "QUIT" => Ok(Command::Quit),
                    "STOP" => Ok(Command::Stop),
                    "STATS" => Ok(Command::Stats),
                    "TRIM" => Ok(Command::Trim),
                    "VRAM" => {
                        let v = tokens.get(1).and_then(|s| s.parse::<i64>().ok());
                        Ok(Command::Vram(v))
                    }
                    "GEN" | "GENI" => parse_gen_like(&tokens, 1).map(|(r, _)| Command::Gen(r)),
                    "SGEN" | "SGENI" => parse_gen_like(&tokens, 1).map(|(r, s)| Command::SlotGen { slot: s.unwrap_or(0), req: r }),
                    "BGEN" | "BGENI" => parse_gen_like(&tokens, 1).map(|(r, s)| Command::BatchGen { slot: s.unwrap_or(0), req: r }),
                    "PROMPT" => {
                        let mut nbytes = None;
                        let mut keys = HashMap::new();
                        for t in tokens.iter().skip(1) {
                            if nbytes.is_none() && !t.contains('=') {
                                nbytes = t.parse::<usize>().ok();
                            } else {
                                parse_kv(t, &mut keys);
                            }
                        }
                        match nbytes {
                            Some(n) => {
                                let mut buf = vec![0u8; n];
                                if br.read_exact(&mut buf).is_err() {
                                    let _ = tx.send(Command::Quit);
                                    break;
                                }
                                Ok(Command::Prompt { text: buf, header_keys: keys })
                            }
                            None => Err("bad PROMPT header".into()),
                        }
                    }
                    "PROMPTI" => {
                        let img = tokens.iter().any(|t| *t == "img");
                        let ids_tok = tokens.last().copied().unwrap_or("");
                        parse_ids(ids_tok).map(|ids| Command::PromptIds { ids, img })
                    }
                    "PMATCH" => tokens.get(1).and_then(|s| s.parse().ok()).map(Command::PromptMatch).ok_or_else(|| "bad PMATCH".to_string()),
                    "PFREE" => tokens.get(1).and_then(|s| s.parse().ok()).map(Command::PromptFree).ok_or_else(|| "bad PFREE".to_string()),
                    _ => Ok(Command::Unknown(trimmed.to_string())),
                }
            };
            let cmd = match cmd {
                Ok(c) => c,
                Err(e) => Command::Unknown(format!("__parse__{e}")),
            };
            if tx.send(cmd).is_err() {
                break;
            }
        }
    });
    rx
}

struct ParkedConversation {
    tokens: Vec<i64>,
    snapshot: EngineSnapshot,
    logits: Vec<f32>,
    cvec_on: bool,
    last_used: u64,
}

struct ConversationCache {
    budget: usize,
    slots: usize,
    min_tokens: usize,
    entries: Vec<ParkedConversation>,
    bytes: usize,
    evictions: u64,
    refused: u64,
    restores: u64,
    restored_ms: f64,
    tick: u64,
}

impl ConversationCache {
    fn new(o: &Options) -> Self {
        let budget = if o.conversation_cache_mib > 0 { (o.conversation_cache_mib as usize).saturating_mul(1024 * 1024) } else { 0 };
        let slots = if o.conversation_cache_slots > 0 { o.conversation_cache_slots as usize } else { 4 };
        Self {
            budget,
            slots,
            min_tokens: o.conversation_cache_min_tokens.max(0) as usize,
            entries: Vec::new(),
            bytes: 0,
            evictions: 0,
            refused: 0,
            restores: 0,
            restored_ms: 0.0,
            tick: 0,
        }
    }

    fn enabled(&self) -> bool {
        self.budget > 0 && self.slots > 0
    }

    fn park(&mut self, tokens: Vec<i64>, snapshot: EngineSnapshot, logits: Vec<f32>, cvec_on: bool) -> bool {
        if !self.enabled() || tokens.is_empty() || tokens.len() < self.min_tokens {
            return false;
        }
        let size = snapshot.bytes() + tokens.len() * 8 + logits.len() * 4;
        if size > self.budget {
            self.refused += 1;
            return false;
        }
        while self.entries.len() >= self.slots || self.bytes + size > self.budget {
            let Some((idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) else { break };
            let old = self.entries.remove(idx);
            self.bytes -= old.snapshot.bytes() + old.tokens.len() * 8 + old.logits.len() * 4;
            self.evictions += 1;
        }
        self.tick += 1;
        self.bytes += size;
        self.entries.push(ParkedConversation { tokens, snapshot, logits, cvec_on, last_used: self.tick });
        true
    }

    fn best_prefix(&self, prompt: &[i64], cvec_on: bool) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.cvec_on == cvec_on && e.tokens.len() <= prompt.len() && prompt[..e.tokens.len()] == e.tokens[..] {
                if best.map(|(_, l)| e.tokens.len() > l).unwrap_or(true) {
                    best = Some((i, e.tokens.len()));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    fn take(&mut self, i: usize) -> ParkedConversation {
        let e = self.entries.remove(i);
        self.bytes -= e.snapshot.bytes() + e.tokens.len() * 8 + e.logits.len() * 4;
        e
    }

    fn conv_line(&self) -> String {
        let mut s = format!("CONV parked={} bytes={} evictions={} refused={}", self.entries.len(), self.bytes, self.evictions, self.refused);
        if self.restores > 0 {
            s.push_str(&format!(" restored={} restored_ms={:.1}", self.restores, self.restored_ms));
        }
        s
    }
}

struct Sampling {
    greedy: bool,
    seed: u64,
    top_k: i32,
    top_p: f32,
    temperature: f32,
    min_p: f32,
    penalty_last_n: usize,
    penalty_repeat: f32,
    penalty_freq: f32,
    penalty_present: f32,
    logprobs: i32,
}

impl Sampling {
    fn from_keys(keys: &HashMap<String, String>) -> Result<Self, String> {
        let f = |k: &str, d: f32| -> Result<f32, String> {
            match keys.get(k) {
                Some(v) => v.parse::<f32>().map_err(|_| format!("sampling {k}: bad number")),
                None => Ok(d),
            }
        };
        let n = |k: &str, d: i64| -> Result<i64, String> {
            match keys.get(k) {
                Some(v) => v.parse::<i64>().map_err(|_| format!("sampling {k}: bad integer")),
                None => Ok(d),
            }
        };
        let temperature = f("temperature", 0.0)?;
        if !temperature.is_finite() || temperature < 0.0 {
            return Err("sampling temperature: a number >= 0".into());
        }
        let top_p = f("top_p", 1.0)?;
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err("sampling top_p: 0 < top_p <= 1".into());
        }
        let min_p = f("min_p", 0.0)?;
        if !(0.0..=1.0).contains(&min_p) {
            return Err("sampling min_p: 0 <= min_p <= 1".into());
        }
        let top_k_i = n("top_k", 0)?;
        if top_k_i < -1 {
            return Err("sampling top_k: an integer >= 0".into());
        }
        let top_k = if top_k_i <= 0 { 0 } else { top_k_i as i32 };
        let seed = match keys.get("seed") {
            Some(v) => v.parse::<u64>().map_err(|_| "sampling seed: bad integer".to_string())?,
            None => 0,
        };
        let penalty_repeat = f("penalty_repeat", 1.0)?;
        if !penalty_repeat.is_finite() || penalty_repeat <= 0.0 {
            return Err("sampling penalty_repeat: a number > 0".into());
        }
        let penalty_last_n = n("penalty_last_n", 0)?.max(0) as usize;
        if penalty_last_n > 4096 {
            return Err("sampling penalty_last_n: 0 to 4096".into());
        }
        let logprobs = n("logprobs", -1)? as i32;
        if logprobs < -1 || logprobs > 20 {
            return Err("sampling logprobs: 0 to 20 alternatives".into());
        }
        let greedy = temperature <= 0.0;
        Ok(Self {
            greedy,
            seed,
            top_k,
            top_p,
            temperature,
            min_p,
            penalty_last_n,
            penalty_repeat,
            penalty_freq: f("penalty_freq", 0.0)?,
            penalty_present: f("penalty_present", 0.0)?,
            logprobs,
        })
    }
}

struct ServeState {
    engine: Qwen4CudaEngine<'static>,
    tokenizer: Option<Tokenizer>,
    max_context: usize,
    eos_ids: Vec<i64>,
    active_tokens: Vec<i64>,
    active_logits: Vec<f32>,
    active_cvec_on: bool,
    cache: ConversationCache,
    conv_dirty: bool,
}

impl ServeState {
    fn park_active(&mut self) {
        if self.active_tokens.is_empty() || !self.cache.enabled() {
            return;
        }
        let cvec_on = self.active_cvec_on;
        let snap = match self.engine.snapshot() {
            Ok(s) => s,
            Err(e) => {
                log::warn("basalt serve", &format!("conversation snapshot failed: {e}"));
                return;
            }
        };
        let tokens = std::mem::take(&mut self.active_tokens);
        let logits = std::mem::take(&mut self.active_logits);
        if self.cache.park(tokens.clone(), snap, logits.clone(), cvec_on) {
            self.conv_dirty = true;
        } else {
            // not parked: drop it, reset state will happen by caller
            let _ = (tokens, logits);
        }
    }

    fn acquire_prefix(&mut self, prompt: &[i64], cvec_on: bool) -> Result<usize, String> {
        let active_prefix = self.active_cvec_on == cvec_on
            && self.active_tokens.len() <= prompt.len()
            && prompt[..self.active_tokens.len()] == self.active_tokens[..];
        let best_active = if active_prefix && !self.active_tokens.is_empty() { self.active_tokens.len() } else { 0 };
        let parked_idx = self.cache.best_prefix(prompt, cvec_on);
        let parked_len = parked_idx.map(|i| self.cache.entries[i].tokens.len()).unwrap_or(0);
        if parked_idx.is_some() && parked_len > best_active {
            let entry = self.cache.take(parked_idx.unwrap());
            if !self.active_tokens.is_empty() {
                self.park_active();
            }
            let t0 = Instant::now();
            self.engine.restore(&entry.snapshot)?;
            self.cache.restores += 1;
            self.cache.restored_ms += t0.elapsed().as_secs_f64() * 1000.0;
            self.active_tokens = entry.tokens;
            self.active_logits = entry.logits;
            self.active_cvec_on = entry.cvec_on;
            self.conv_dirty = true;
            Ok(self.active_tokens.len())
        } else if best_active > 0 {
            Ok(best_active)
        } else {
            if !self.active_tokens.is_empty() {
                self.park_active();
            }
            self.engine.reset()?;
            self.active_tokens.clear();
            self.active_logits.clear();
            self.active_cvec_on = cvec_on;
            Ok(0)
        }
    }
}

fn parse_pairs(s: &str, what: &str) -> Result<Vec<(usize, usize)>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        if part.is_empty() {
            continue;
        }
        let (a, b) = part.split_once(':').ok_or_else(|| format!("bad {what} pair"))?;
        out.push((a.parse().map_err(|_| format!("bad {what}"))?, b.parse().map_err(|_| format!("bad {what}"))?));
    }
    Ok(out)
}

fn parse_cuts(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        if part.is_empty() {
            continue;
        }
        out.push(part.parse().map_err(|_| "bad cut".to_string())?);
    }
    Ok(out)
}

fn resolve_gent(
    tokenizer: &mut Option<Tokenizer>,
    state_max_context: usize,
    max_new: usize,
    keys: &HashMap<String, String>,
    nbytes: usize,
    tail: &[String],
    payload: &[u8],
) -> Result<GenRequest, String> {
    let mut plain = Vec::new();
    let mut cuts = Vec::new();
    for t in tail {
        if let Some(v) = t.strip_prefix("plain=") {
            plain = parse_pairs(v, "plain")?;
        } else if let Some(v) = t.strip_prefix("cut=") {
            cuts = parse_cuts(v)?;
        }
    }
    if let Some(v) = keys.get("plain") {
        plain = parse_pairs(v, "plain")?;
    }
    if let Some(v) = keys.get("cut") {
        cuts = parse_cuts(v)?;
    }
    let tok = tokenizer.as_mut().ok_or_else(|| "text tokenizer unavailable; start with a pack tokenizer".to_string())?;
    let text = std::str::from_utf8(payload).map_err(|_| "prompt text is not UTF-8".to_string())?;
    let ids32 = tok.encode(text, true, &plain, &cuts)?;
    if ids32.is_empty() {
        return Err("prompt is empty".into());
    }
    let ids: Vec<i64> = ids32.into_iter().map(|v| v as i64).collect();
    let _ = nbytes;
    let clip = keys.get("clip").map(|v| v == "1").unwrap_or(false);
    let mut max_new = max_new;
    if clip {
        let room = state_max_context.saturating_sub(ids.len() + 8);
        max_new = max_new.min(room.max(1));
    }
    Ok(GenRequest {
        max_new,
        ids,
        keys: keys.clone(),
        from_text: true,
        clip,
        plain,
        cuts,
    })
}

fn poll_control(
    rx: &Receiver<Command>,
    pending: &mut VecDeque<Command>,
    cancel: &mut bool,
    quit: &mut bool,
) {
    loop {
        match rx.try_recv() {
            Ok(Command::Stop) => *cancel = true,
            Ok(Command::Quit) => {
                *cancel = true;
                *quit = true;
            }
            Ok(other) => pending.push_back(other),
            Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
        }
    }
}

fn apply_penalties(logits: &mut [f32], history: &[i64], s: &Sampling) {
    if s.penalty_last_n == 0 || (s.penalty_repeat == 1.0 && s.penalty_freq == 0.0 && s.penalty_present == 0.0) {
        return;
    }
    let start = history.len().saturating_sub(s.penalty_last_n);
    let mut counts: HashMap<i64, i32> = HashMap::new();
    for &t in &history[start..] {
        if t >= 0 && (t as usize) < logits.len() {
            *counts.entry(t).or_insert(0) += 1;
        }
    }
    for (t, c) in counts {
        let i = t as usize;
        let mut v = logits[i];
        if s.penalty_repeat != 1.0 {
            v = if v > 0.0 { v / s.penalty_repeat } else { v * s.penalty_repeat };
        }
        if s.penalty_freq != 0.0 {
            v -= s.penalty_freq * c as f32;
        }
        if s.penalty_present != 0.0 {
            v -= s.penalty_present;
        }
        logits[i] = v;
    }
}

fn logprobs_line(logits: &[f32], pick: u32, k: usize) -> String {
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        sum += ((v as f64) - (max as f64)).exp();
    }
    let lse = max as f64 + sum.ln();
    let lp_of = |id: usize| -> f64 { (logits[id] as f64) - lse };
    // top-k by logit descending, token id ascending on ties
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        let id = i as u32;
        if top.len() < k + 1 {
            top.push((id, v));
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        } else if let Some(&(_, worst)) = top.last() {
            if v > worst {
                top.pop();
                top.push((id, v));
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
            }
        }
    }
    let mut s = format!("P {pick} {:.6}", lp_of(pick as usize));
    for (id, _) in top.iter().take(k) {
        s.push_str(&format!(" {id}:{:.6}", lp_of(*id as usize)));
    }
    s
}

fn run_request(
    state: &mut ServeState,
    req: GenRequest,
    rx: &Receiver<Command>,
    pending: &mut VecDeque<Command>,
    quit: &mut bool,
    batch_slot: Option<usize>,
) -> Result<(), String> {
    let n_prompt = req.ids.len();
    if n_prompt + req.max_new > state.max_context + 1 {
        return Err(format!(
            "bad request: prompt ({n_prompt}) + max_new ({}) exceeds context {}",
            req.max_new, state.max_context
        ));
    }
    let sampling = Sampling::from_keys(&req.keys)?;
    let want_cvec = req.keys.get("cvec").map(|v| v != "0").unwrap_or(true);
    state.engine.set_control_vector_enabled(want_cvec);
    let cvec_on = state.engine.control_vector_active();
    let reuse = state.acquire_prefix(&req.ids, cvec_on)?;
    let prompt_read = n_prompt - reuse;
    if reuse > 0 {
        println!("RESUME {reuse}");
    }
    if req.from_text {
        println!("PT {n_prompt} {}", req.max_new);
    }
    let _ = std::io::stdout().flush();

    // Prefill the new suffix.
    let t_prefill = Instant::now();
    let mut cancel = false;
    let mut prompt_done = reuse;
    for i in reuse..n_prompt {
        match state.engine.forward_token(req.ids[i]) {
            Ok(new_tok) => {
                state.active_tokens.push(req.ids[i]);
                state.active_logits = new_tok;
                prompt_done += 1;
            }
            Err(e) => return Err(format!("prompt forward token {}: {e}", req.ids[i])),
        }
        if prompt_done % 32 == 0 {
            poll_control(rx, pending, &mut cancel, quit);
            if cancel {
                break;
            }
        }
    }
    let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    if prompt_read > 0 {
        let rate = if prompt_ms > 0.0 { 1000.0 * prompt_read as f64 / prompt_ms } else { 0.0 };
        println!("PP {n_prompt} {n_prompt} {prompt_ms:.1} {rate:.1}");
    }
    if reuse > 0 {
        println!("REUSED {reuse}");
    }
    let _ = std::io::stdout().flush();

    let mut sampler = Sampler::new(SamplerParams {
        greedy: sampling.greedy,
        seed: sampling.seed,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        temperature: if sampling.greedy { 0.0 } else { sampling.temperature },
        min_p: sampling.min_p,
        min_keep: 1,
        counter: 0,
    });
    let mut produced: Vec<i64> = Vec::new();
    let mut finish = "length";
    let decode_start = Instant::now();
    let mut error: Option<String> = None;

    for step in 0..req.max_new {
        if cancel {
            finish = "cancel";
            break;
        }
        if state.active_logits.is_empty() {
            error = Some("engine produced no logits".into());
            break;
        }
        let mut logits = state.active_logits.clone();
        let mut hist = Vec::with_capacity(n_prompt + produced.len());
        hist.extend_from_slice(&req.ids);
        hist.extend_from_slice(&produced);
        apply_penalties(&mut logits, &hist, &sampling);
        let tok = sampler.sample(&logits);
        if sampling.logprobs >= 0 {
            println!("{}", logprobs_line(&logits, tok, sampling.logprobs as usize));
        }
        println!("T {tok}");
        let _ = std::io::stdout().flush();
        produced.push(tok as i64);
        let eos = state.eos_ids.contains(&(tok as i64));
        if eos {
            finish = "stop";
            break;
        }
        if step + 1 >= req.max_new {
            finish = "length";
            break;
        }
        // Check STOP/QUIT before feeding the token back.
        poll_control(rx, pending, &mut cancel, quit);
        if cancel {
            finish = "cancel";
            break;
        }
        match state.engine.forward_token(tok as i64) {
            Ok(v) => {
                state.active_tokens.push(tok as i64);
                state.active_logits = v;
            }
            Err(e) => {
                error = Some(format!("forward token {tok}: {e}"));
                break;
            }
        }
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(e) = error {
        println!("ERR {e}");
        let _ = std::io::stdout().flush();
        return Ok(());
    }
    let st = state.engine.stats();
    let line = format!(
        "DONE {} {} {:.1} {:.1} {} 0 0 {} {} {} 0 0 0.0 {} 0 1",
        produced.len(),
        n_prompt,
        prompt_ms,
        decode_ms,
        finish,
        reuse,
        st.vram_hits,
        st.vram_hits + st.ram_hits + st.ssd_reads,
        prompt_done - reuse,
    );
    if let Some(slot) = batch_slot {
        // not advertised in INFO; kept for a future batched engine
        println!("BDONE {slot} {} {} {:.1}", produced.len(), finish, decode_ms);
    } else {
        println!("{line}");
        if state.cache.enabled() || state.conv_dirty {
            println!("{}", state.cache.conv_line());
        }
    }
    let _ = std::io::stdout().flush();
    Ok(())
}

fn load_control_vectors(o: &Options, g: &ModelGeometry) -> Result<Option<ControlVector>, String> {
    if o.cvec_files.is_empty() {
        return Ok(None);
    }
    let l_count = g.n_layers as usize;
    let n = g.n_embd as usize;
    let mut data = vec![0f32; l_count * n];
    let mut have = vec![false; l_count];
    for (path, scale) in &o.cvec_files {
        let f = GgufFile::open(path).map_err(|e| format!("{path}: {e}"))?;
        let arch = f.meta().get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "controlvector" {
            return Err(format!("{path}: not a control vector GGUF (general.architecture is not 'controlvector')"));
        }
        if let Some(hint) = f.meta().get("controlvector.model_hint").and_then(|v| v.as_str()) {
            if hint != "qwen4exp" {
                log::warn("basalt serve", &format!("{path} was made for '{hint}', not qwen4exp"));
            }
        }
        let mut found = 0usize;
        for t in &f.meta().tensors {
            let Some(rest) = t.name.strip_prefix("direction.") else { continue };
            let l = rest.parse::<i64>().unwrap_or(-1);
            if l < 1 || l >= l_count as i64 {
                continue;
            }
            if t.type_id != 0 || t.elements() != n as u64 {
                return Err(format!("{path}: {} must be {n} f32", t.name));
            }
            let bytes = f.tensor_bytes(&t.name).map_err(|e| format!("{path}: {e}"))?;
            if bytes.len() < n * 4 {
                return Err(format!("{path}: {} is short", t.name));
            }
            let row = &mut data[l as usize * n..(l as usize + 1) * n];
            for j in 0..n {
                let v = f32::from_le_bytes(bytes[j * 4..j * 4 + 4].try_into().unwrap());
                row[j] += *scale * v;
            }
            have[l as usize] = true;
            found += 1;
        }
        if found == 0 {
            return Err(format!("{path}: no direction.<layer> tensors"));
        }
    }
    let first = if o.cvec_first <= 0 { 1i64 } else { o.cvec_first as i64 };
    let last = if o.cvec_last <= 0 || o.cvec_last as i64 >= l_count as i64 { l_count as i64 - 1 } else { o.cvec_last as i64 };
    let single = if o.cvec_mode == 0 { o.cvec_single as i64 } else { -1i64 };
    if single >= 0 && (single >= l_count as i64 || !have[single as usize]) {
        return Err(format!("--cvec-dir single:{single}: the vector has no direction for that layer"));
    }
    let mut dir = vec![0f32; l_count * n];
    let mut s = vec![0f32; l_count];
    let mut steered = 0usize;
    for l in first..=last {
        let src = if single >= 0 { single } else { l };
        if src < 0 || !have[src as usize] {
            continue;
        }
        let d = &data[src as usize * n..(src as usize + 1) * n];
        if o.cvec_mode == 0 {
            let nrm = (d.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt();
            if nrm <= 0.0 {
                continue;
            }
            s[l as usize] = nrm as f32;
            for j in 0..n {
                dir[l as usize * n + j] = (d[j] as f64 / nrm) as f32;
            }
        } else {
            s[l as usize] = 1.0;
            dir[l as usize * n..(l as usize + 1) * n].copy_from_slice(d);
        }
        steered += 1;
    }
    if steered == 0 {
        return Err(format!("the control vector has no direction in layers {first}..{last}"));
    }
    log::info(
        "basalt serve",
        &format!(
            "control vector mode = {}, dir = {}, layers {first}..{last} ({steered} steered)",
            if o.cvec_mode == 0 { "project" } else { "add" },
            if single >= 0 { "single" } else { "per-layer" }
        ),
    );
    Ok(Some(ControlVector { dir, s, mode: o.cvec_mode, first, last }))
}

pub fn serve_qwen4(o: &Options) -> i32 {
    let mf = match ModelFile::open_with(&o.model, true) {
        Ok(f) => f,
        Err(e) => {
            log::error("basalt", &format!("--model: {e}"));
            return 2;
        }
    };
    let pw = match PackWeights::open(&mf) {
        Ok(p) => p,
        Err(e) => {
            log::error("basalt", &format!("--model: {e}"));
            return 2;
        }
    };
    if pw.geometry.dense() {
        log::error("basalt serve", "qwen4exp dense serve is not implemented in the Rust CUDA engine");
        return 1;
    }
    let max_context = o.max_context.max(1) as usize;
    // The engine holds a borrowed pack; leak the file handle for the lifetime of this resident
    // serve process (it is one mapping per engine process, exactly like the C++ engine).
    let mf: &'static ModelFile = Box::leak(Box::new(mf));
    let pw = match PackWeights::open(mf) {
        Ok(p) => p,
        Err(e) => {
            log::error("basalt", &format!("--model: {e}"));
            return 2;
        }
    };
    let geometry = pw.geometry.clone();
    let mut engine = match Qwen4CudaEngine::new(pw, max_context) {
        Ok(e) => e,
        Err(e) => {
            log::error("basalt serve", &format!("{e}"));
            return 1;
        }
    };
    match load_control_vectors(o, &geometry) {
        Ok(Some(cv)) => {
            if let Err(e) = engine.set_control_vector(cv) {
                log::error("basalt serve", &e);
                return 1;
            }
        }
        Ok(None) => {}
        Err(e) => {
            log::error("basalt serve", &format!("control vector: {e}"));
            return 1;
        }
    }
    let tokenizer = match Tokenizer::from_pack(mf.path()) {
        Ok(t) => Some(t),
        Err(e) => {
            log::warn("basalt serve", &format!("text tokenizer unavailable ({e}); serving token ids only"));
            None
        }
    };
    let eos_ids = o.eos_ids.clone();
    let vocab = 248320i64;
    let mut state = ServeState {
        engine,
        tokenizer,
        max_context,
        eos_ids,
        active_tokens: Vec::new(),
        active_logits: Vec::new(),
        active_cvec_on: false,
        cache: ConversationCache::new(o),
        conv_dirty: false,
    };

    let eos_list = o.eos_ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    if !eos_list.is_empty() {
        println!("INFO eos_ids={eos_list}");
    }
    if state.tokenizer.is_some() {
        println!("INFO text_prompt=1");
    }
    println!(
        "INFO logit_bias={vocab} context={max_context} spec=0 mtp_max=0 lookup=0 engine=0.1.0-rust batch_slots=0 paused=0"
    );
    if o.conversation_cache_mib > 0 {
        println!("INFO conv_cache_ram_mib={}", o.conversation_cache_mib);
    }
    println!("READY {max_context} stop");
    let _ = std::io::stdout().flush();

    if o.conversation_cache_disk_mib > 0 {
        log::warn("basalt serve", "conversation-cache-disk-mib is accepted; the Rust engine's conversation cache is RAM-only for now");
    }

    let rx = spawn_reader();
    let mut pending: VecDeque<Command> = VecDeque::new();
    let mut quit = false;
    loop {
        let cmd = if let Some(c) = pending.pop_front() {
            c
        } else {
            match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            }
        };
        match cmd {
            Command::Quit => break,
            Command::Stop => {}
            Command::Stats => {
                println!("XSLOT 0 0 {} 0 0 0 0 -", state.active_tokens.len());
                println!("XMAP 0 0 -");
                let _ = std::io::stdout().flush();
            }
            Command::Vram(v) => {
                let reserve = v.or(Some(o.vram_reserve_mib as i64)).unwrap_or(0);
                let free = state.engine.device().mem_info().map(|(f, _)| f >> 20).unwrap_or(0);
                println!("VRAM reserve_mib={reserve} vram_free_mib={free}");
                let _ = std::io::stdout().flush();
            }
            Command::Trim => {
                println!("TRIM before_mib=0 after_mib=0");
                let _ = std::io::stdout().flush();
            }
            Command::Gen(req) => {
                if let Err(e) = run_request(&mut state, req, &rx, &mut pending, &mut quit, None) {
                    println!("ERR {e}");
                    let _ = std::io::stdout().flush();
                }
                if quit {
                    break;
                }
            }
            Command::SlotGen { slot, req } => {
                if slot != 0 {
                    println!("ERR SGEN: no such slot");
                    let _ = std::io::stdout().flush();
                } else if let Err(e) = run_request(&mut state, req, &rx, &mut pending, &mut quit, None) {
                    println!("ERR {e}");
                    let _ = std::io::stdout().flush();
                }
                if quit {
                    break;
                }
            }
            Command::BatchGen { slot, req } => {
                // Minimal solo-compatible BGEN reply for callers that still send batch commands.
                if slot != 0 {
                    println!("ERR BGEN: no such slot");
                    let _ = std::io::stdout().flush();
                    continue;
                }
                println!("BADM {slot} 0");
                let _ = std::io::stdout().flush();
                if let Err(e) = run_request(&mut state, req, &rx, &mut pending, &mut quit, Some(slot)) {
                    println!("ERR {e}");
                    let _ = std::io::stdout().flush();
                }
                if quit {
                    break;
                }
            }
            Command::Gent { max_new, keys, tail, slot: _, payload } => {
                let text_req = resolve_gent(
                    &mut state.tokenizer,
                    state.max_context,
                    max_new,
                    &keys,
                    payload.len(),
                    &tail,
                    &payload,
                );
                match text_req {
                    Ok(req) => {
                        if let Err(e) = run_request(&mut state, req, &rx, &mut pending, &mut quit, None) {
                            println!("ERR {e}");
                            let _ = std::io::stdout().flush();
                        }
                    }
                    Err(e) => {
                        println!("ERR bad request: {e}");
                        let _ = std::io::stdout().flush();
                    }
                }
                if quit {
                    break;
                }
            }
            Command::Prompt { .. } | Command::PromptIds { .. } | Command::PromptMatch(_) | Command::PromptFree(_) => {
                println!("ERR bad request: prompt handles are not supported in solo mode");
                let _ = std::io::stdout().flush();
            }
            Command::Unknown(s) => {
                if let Some(rest) = s.strip_prefix("__parse__") {
                    println!("ERR bad request: {rest}");
                } else {
                    println!("ERR bad request: unknown command '{s}'");
                }
                let _ = std::io::stdout().flush();
            }
        }
    }
    0
}


