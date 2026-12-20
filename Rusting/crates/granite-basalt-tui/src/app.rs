//! Application state, agent worker (SSE + tool loop), local model launcher and rendering.

use crate::config::*;
use crate::tools::{self, Skill};
use base64::Engine as _;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct CliArgs {
    pub model_path: Option<String>,
    pub theme: Option<String>,
    pub base_url: Option<String>,
    pub api_key: String,
    pub model: Option<String>,
    pub engine: Option<String>,
}

pub enum UiEvent {
    AssistantStart { generation: u64 },
    Delta { generation: u64, kind: &'static str, text: String },
    AssistantFinal { generation: u64, content: String, reasoning: String, final_answer: bool },
    ToolStart { generation: u64, name: String, args: String },
    ToolResult { generation: u64, name: String, output: String, ok: bool },
    Info { generation: u64, text: String },
    Error { generation: u64, text: String },
    Done { generation: u64, history: Vec<Value> },
    Usage { generation: u64, prompt: u32, completion: u32, prefill: Option<f64>, decode: Option<f64> },
    Permission { generation: u64, req_id: u64, tool: String, args: String },
    ServerStatus { generation: u64, text: String },
    ServerReady { generation: u64, base: String, model: String, port: u16 },
    ServerFailed { generation: u64, text: String },
}

#[derive(Clone)]
enum EntryRole { User, Assistant, Tool, Info, Error, System }

#[derive(Clone)]
struct Entry {
    role: EntryRole,
    text: String,
    reasoning: String,
    final_answer: bool,
    ok: bool,
}

struct Tab {
    entries: Vec<Entry>,
    input: String,
    cursor: usize,
    history: Vec<Value>,
    input_history: Vec<String>,
    hist_idx: Option<usize>,
    scroll: u16,
    auto_scroll: bool,
    busy: bool,
    generation: u64,
    memory: Vec<String>,
    prompt_tokens: u32,
    completion_tokens: u32,
    prefill_tps: Option<f64>,
    decode_tps: Option<f64>,
}

impl Tab {
    fn new() -> Self {
        Self {
            entries: Vec::new(), input: String::new(), cursor: 0, history: Vec::new(),
            input_history: Vec::new(), hist_idx: None, scroll: 0, auto_scroll: true,
            busy: false, generation: 0, memory: Vec::new(), prompt_tokens: 0,
            completion_tokens: 0, prefill_tps: None, decode_tps: None,
        }
    }
}

#[derive(Clone)]
struct ModelEntry {
    title: String,
    base_url: String,
    api_key: String,
    model: String,
    local_file: Option<String>,
}

enum Modal {
    Help,
    Models { entries: Vec<ModelEntry>, sel: usize },
    Browser { dir: PathBuf, items: Vec<(String, bool)>, sel: usize },
    Agents { sel: usize },
    Permissions { sel: usize },
    Themes { sel: usize },
    Settings { sel: usize },
    Skills { sel: usize },
    Viewer { title: String, text: String, scroll: u16 },
    PermissionPrompt { req_id: u64, tool: String, args: String, allow_selected: bool },
}

struct PendingPerm {
    tx: Sender<bool>,
}

fn perm_table() -> &'static Mutex<HashMap<u64, PendingPerm>> {
    static T: OnceLock<Mutex<HashMap<u64, PendingPerm>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_perm_id() -> u64 {
    static N: OnceLock<Mutex<u64>> = OnceLock::new();
    let m = N.get_or_init(|| Mutex::new(0));
    let mut g = m.lock().unwrap();
    *g += 1;
    *g
}

fn ask_permission(tx: &Sender<UiEvent>, generation: u64, tool: &str, args: &str) -> bool {
    let id = next_perm_id();
    let (ptx, prx) = mpsc::channel();
    perm_table().lock().unwrap().insert(id, PendingPerm { tx: ptx });
    let _ = tx.send(UiEvent::Permission { generation, req_id: id, tool: tool.to_string(), args: args.to_string() });
    let allow = prx.recv().unwrap_or(false);
    perm_table().lock().unwrap().remove(&id);
    allow
}

fn resolve_permission(id: u64, allow: bool) {
    if let Some(p) = perm_table().lock().unwrap().remove(&id) {
        let _ = p.tx.send(allow);
    }
}

pub struct App {
    pub running: bool,
    cfg: AppConfig,
    args: CliArgs,
    tabs: Vec<Tab>,
    active: usize,
    modal: Option<Modal>,
    base_url: String,
    api_key: String,
    model: String,
    cwd: String,
    skills: Vec<Skill>,
    image: Option<PathBuf>,
    tx: Sender<UiEvent>,
    rx: Receiver<UiEvent>,
    server_child: Arc<Mutex<Option<Child>>>,
    server_port: Arc<Mutex<Option<u16>>>,
    server_gen: u64,
    tick: u64,
    last_blink: Instant,
    cursor_on: bool,
}

impl App {
    pub fn new(args: CliArgs) -> Self {
        let mut cfg = load_config();
        if let Some(t) = &args.theme {
            apply_theme(&mut cfg, t);
        }
        let (tx, rx) = mpsc::channel();
        let cwd = std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| ".".into());
        let skills = tools::discover_skills(&cwd);
        let base_url = args
            .base_url
            .clone()
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| "http://127.0.0.1:8080/v1".into());
        let api_key = if !args.api_key.is_empty() {
            args.api_key.clone()
        } else {
            std::env::var("OPENAI_API_KEY").unwrap_or_default()
        };
        let model = args.model.clone().unwrap_or_default();
        let server_child = Arc::new(Mutex::new(None));
        let app = Self {
            running: true,
            cfg,
            args: args.clone(),
            tabs: vec![Tab::new()],
            active: 0,
            modal: None,
            base_url,
            api_key,
            model,
            cwd,
            skills,
            image: None,
            tx,
            rx,
            server_child,
            server_port: Arc::new(Mutex::new(None)),
            server_gen: 0,
            tick: 0,
            last_blink: Instant::now(),
            cursor_on: true,
        };
        app
    }

    pub fn start(&mut self) {
        if let Some(path) = self.args.model_path.clone() {
            self.launch_local_model(path);
        } else {
            // auto-detect an already running local Basalt server and a provider model
            if !self.base_url.is_empty() && self.model.is_empty() {
                if let Ok(ids) = fetch_model_ids(&self.base_url, &self.api_key) {
                    if let Some(first) = ids.first() {
                        self.model = first.clone();
                    }
                }
            }
            let tab = &mut self.tabs[self.active];
            tab.entries.push(Entry {
                role: EntryRole::System,
                text: format!(
                    "{APP_NAME} {} — type a message or /help. Model: {}",
                    APP_VERSION,
                    if self.model.is_empty() { "(none selected — use /models)" } else { &self.model }
                ),
                reasoning: String::new(), final_answer: false, ok: true,
            });
        }
    }

    fn tab(&mut self) -> &mut Tab {
        let i = self.active.min(self.tabs.len().saturating_sub(1));
        &mut self.tabs[i]
    }

    fn tab_ref(&self) -> &Tab {
        &self.tabs[self.active.min(self.tabs.len() - 1)]
    }

    fn palette(&self) -> Palette {
        palette(&self.cfg.theme)
    }

    fn system_prompt(&self) -> String {
        let skill_lines = if self.skills.is_empty() {
            "- (none installed)".to_string()
        } else {
            self.skills.iter().map(|s| format!("- {}: {}", s.name, s.description)).collect::<Vec<_>>().join("\n")
        };
        let agent_rules = match self.cfg.agent.as_str() {
            "plan" => "You are the Plan agent. Plan carefully using read-only tools (read, glob, grep, webfetch, websearch, skill). Do not edit files or run shell commands.",
            "ask" => "You are the Ask agent. Answer directly from your knowledge without using tools.",
            _ => "You are the Build agent. You may inspect files, edit code, run commands, browse the web and load skills.",
        };
        format!(
            "You are {APP_NAME}, a capable terminal coding agent running on the user's machine.\n{agent_rules}\nWorkspace: {}\nPlatform: {}\nUse the provided tools to inspect files, edit code, run commands, fetch web pages and load skills. Prefer reading files before editing them. Be concise and accurate. When you have finished the user's task, give a clear final answer in Markdown; it will be shown in a copyable Final Answer card.\nReasoning mode: {}.\nAvailable skills (use the skill tool to load one):\n{skill_lines}",
            self.cwd,
            std::env::consts::OS,
            self.cfg.reasoning_effort
        )
    }

    pub fn drain_events(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            self.handle_event(ev);
        }
    }

    fn handle_event(&mut self, ev: UiEvent) {
        match ev {
            UiEvent::AssistantStart { generation } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                tab.busy = true;
                tab.entries.push(Entry { role: EntryRole::Assistant, text: String::new(), reasoning: String::new(), final_answer: false, ok: true });
                tab.auto_scroll = true;
            }
            UiEvent::Delta { generation, kind, text } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                if let Some(e) = tab.entries.iter_mut().rev().find(|e| matches!(e.role, EntryRole::Assistant)) {
                    if kind == "reasoning" { e.reasoning.push_str(&text); } else { e.text.push_str(&text); }
                }
                tab.auto_scroll = true;
            }
            UiEvent::AssistantFinal { generation, content, reasoning, final_answer } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                if let Some(e) = tab.entries.iter_mut().rev().find(|e| matches!(e.role, EntryRole::Assistant)) {
                    e.text = content;
                    e.reasoning = reasoning;
                    e.final_answer = final_answer;
                }
            }
            UiEvent::ToolStart { generation, name, args } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                tab.entries.push(Entry {
                    role: EntryRole::Info,
                    text: format!("▶ {name} {}", args.chars().take(400).collect::<String>()),
                    reasoning: String::new(), final_answer: false, ok: true,
                });
                tab.auto_scroll = true;
            }
            UiEvent::ToolResult { generation, name, output, ok } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                let short: String = output.chars().take(1200).collect();
                tab.entries.push(Entry {
                    role: EntryRole::Tool,
                    text: format!("{name}: {short}"),
                    reasoning: String::new(), final_answer: false, ok,
                });
                tab.auto_scroll = true;
            }
            UiEvent::Info { generation, text } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                tab.entries.push(Entry { role: EntryRole::Info, text, reasoning: String::new(), final_answer: false, ok: true });
                tab.auto_scroll = true;
            }
            UiEvent::Error { generation, text } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                tab.entries.push(Entry { role: EntryRole::Error, text, reasoning: String::new(), final_answer: false, ok: false });
                tab.auto_scroll = true;
            }
            UiEvent::Done { generation, history } => {
                if self.tab_ref().generation == generation {
                    let tab = self.tab();
                    tab.busy = false;
                    tab.history = history;
                    tab.entries.push(Entry {
                        role: EntryRole::Info, text: "── turn complete ──".into(),
                        reasoning: String::new(), final_answer: false, ok: true,
                    });
                    tab.auto_scroll = true;
                }
            }
            UiEvent::Usage { generation, prompt, completion, prefill, decode } => {
                if self.tab_ref().generation != generation { return; }
                let tab = self.tab();
                tab.prompt_tokens += prompt;
                tab.completion_tokens += completion;
                if let Some(v) = prefill { tab.prefill_tps = Some(v); }
                if let Some(v) = decode { tab.decode_tps = Some(v); }
            }
            UiEvent::Permission { generation, req_id, tool, args } => {
                if self.tab_ref().generation != generation {
                    resolve_permission(req_id, false);
                    return;
                }
                self.modal = Some(Modal::PermissionPrompt { req_id, tool, args, allow_selected: true });
            }
            UiEvent::ServerStatus { generation, text } => {
                if self.tab_ref().generation == generation {
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::Info, text, reasoning: String::new(), final_answer: false, ok: true });
                    tab.auto_scroll = true;
                }
            }
            UiEvent::ServerReady { generation, base, model, port } => {
                if self.tab_ref().generation == generation {
                    self.base_url = base;
                    self.api_key.clear();
                    self.model = model.clone();
                    *self.server_port.lock().unwrap() = Some(port);
                    let tab = self.tab();
                    tab.entries.push(Entry {
                        role: EntryRole::System,
                        text: format!("Local model ready on :{port} — {model}"),
                        reasoning: String::new(), final_answer: false, ok: true,
                    });
                    tab.auto_scroll = true;
                }
            }
            UiEvent::ServerFailed { generation, text } => {
                if self.tab_ref().generation == generation {
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::Error, text, reasoning: String::new(), final_answer: false, ok: false });
                    tab.auto_scroll = true;
                }
            }
        }
    }

    fn clear_tab(&mut self) {
        let tab = self.tab();
        tab.entries.clear();
        tab.history.clear();
        tab.memory.clear();
        tab.prompt_tokens = 0;
        tab.completion_tokens = 0;
        tab.scroll = 0;
    }

    fn new_tab(&mut self) {
        self.tabs.push(Tab::new());
        self.active = self.tabs.len() - 1;
        let tab = self.tab();
        tab.entries.push(Entry { role: EntryRole::System, text: format!("{APP_NAME} {} — new session", APP_VERSION), reasoning: String::new(), final_answer: false, ok: true });
    }

    pub fn handle_key(&mut self, key: crossterm::event::KeyEvent) {
        use crossterm::event::{KeyCode, KeyModifiers};
        // modal first
        if self.modal.is_some() {
            self.handle_modal_key(key);
            return;
        }
        let mods = key.modifiers;
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let shift = mods.contains(KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.tab_ref().busy {
                    self.tab().generation += 1;
                    self.tab().busy = false;
                    self.tab().entries.push(Entry { role: EntryRole::Info, text: "Generation cancelled.".into(), reasoning: String::new(), final_answer: false, ok: true });
                } else {
                    self.running = false;
                }
            }
            KeyCode::Char('q') if ctrl => self.running = false,
            KeyCode::Char('t') if ctrl => self.new_tab(),
            KeyCode::Char(c) if ctrl && ('1'..='9').contains(&c) => {
                let idx = (c as usize) - ('1' as usize);
                if idx < self.tabs.len() { self.active = idx; }
            }
            KeyCode::Char('y') if ctrl => { self.copy_last_answer(false); }
            KeyCode::Char('v') if ctrl => {
                if let Some(text) = clipboard_text() {
                    let tab = self.tab();
                    if !text.contains('\n') && text.len() < 200 {
                        tab.input.insert_str(tab.cursor.min(tab.input.len()), &text);
                        tab.cursor = (tab.cursor + text.len()).min(tab.input.len());
                    } else {
                        let lines = text.lines().count();
                        let chip = format!("[pasted {} lines: {}]", lines, text.lines().next().unwrap_or("").chars().take(30).collect::<String>());
                        tab.input.insert_str(tab.cursor.min(tab.input.len()), &chip);
                        tab.cursor = (tab.cursor + chip.len()).min(tab.input.len());
                    }
                }
            }
            KeyCode::Enter if shift => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                tab.input.insert(at, '\n');
                tab.cursor = at + 1;
            }
            KeyCode::Enter => self.submit_input(),
            KeyCode::Backspace if ctrl => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                let before = &tab.input[..at];
                let cut = before.trim_end().rfind(|c: char| c.is_whitespace()).map(|i| i + 1).unwrap_or(0);
                tab.input.replace_range(cut..at, "");
                tab.cursor = cut;
            }
            KeyCode::Backspace => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                if at > 0 {
                    let mut prev = at - 1;
                    while !tab.input.is_char_boundary(prev) { prev -= 1; }
                    tab.input.replace_range(prev..at, "");
                    tab.cursor = prev;
                }
            }
            KeyCode::Delete => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                if at < tab.input.len() {
                    let mut next = at + 1;
                    while !tab.input.is_char_boundary(next) { next += 1; }
                    tab.input.replace_range(at..next, "");
                }
            }
            KeyCode::Left if ctrl => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                let before = &tab.input[..at];
                let cut = before.trim_end().rfind(|c: char| c.is_whitespace()).map(|i| i + 1).unwrap_or(0);
                tab.cursor = cut;
            }
            KeyCode::Right if ctrl => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                let s = &tab.input[at..];
                let skip = s.trim_start().find(|c: char| c.is_whitespace()).map(|i| s.len() - s.trim_start().len() + i).unwrap_or(s.len());
                tab.cursor = at + skip;
            }
            KeyCode::Left => {
                let tab = self.tab();
                let mut at = tab.cursor.min(tab.input.len());
                if at > 0 {
                    at -= 1;
                    while !tab.input.is_char_boundary(at) { at -= 1; }
                    tab.cursor = at;
                }
            }
            KeyCode::Right => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                if at < tab.input.len() {
                    let mut n = at + 1;
                    while n < tab.input.len() && !tab.input.is_char_boundary(n) { n += 1; }
                    tab.cursor = n;
                }
            }
            KeyCode::Home => self.tab().cursor = 0,
            KeyCode::End => { let l = self.tab().input.len(); self.tab().cursor = l; }
            KeyCode::Up => {
                let tab = self.tab();
                if !tab.input.is_empty() {
                    // move to previous history
                    let idx = match tab.hist_idx { None => tab.input_history.len().checked_sub(1), Some(0) => Some(0), Some(i) => Some(i - 1) };
                    if let Some(i) = idx {
                        if let Some(h) = tab.input_history.get(i).cloned() {
                            tab.input = h;
                            tab.cursor = tab.input.len();
                            tab.hist_idx = Some(i);
                        }
                    }
                } else {
                    if tab.scroll > 0 { tab.scroll -= 1; }
                }
            }
            KeyCode::Down => {
                let tab = self.tab();
                if tab.hist_idx.is_some() {
                    let next = tab.hist_idx.unwrap() + 1;
                    if next >= tab.input_history.len() {
                        tab.hist_idx = None;
                        tab.input.clear();
                        tab.cursor = 0;
                    } else {
                        tab.input = tab.input_history[next].clone();
                        tab.cursor = tab.input.len();
                        tab.hist_idx = Some(next);
                    }
                } else if !self.tab_ref().input.is_empty() && self.tab_ref().busy {
                    self.tab().scroll = self.tab().scroll.saturating_add(1);
                } else {
                    let tab = self.tab();
                    tab.scroll = tab.scroll.saturating_add(1);
                }
            }
            KeyCode::PageUp => { let t = self.tab(); t.scroll = t.scroll.saturating_sub(10); t.auto_scroll = false; }
            KeyCode::PageDown => { let t = self.tab(); t.scroll = t.scroll.saturating_add(10); }
            KeyCode::Tab => {
                let tab = self.tab();
                let sug = command_suggestions(&tab.input);
                if let Some((name, _, _)) = sug.first() {
                    tab.input = format!("/{name}");
                    tab.cursor = tab.input.len();
                }
            }
            KeyCode::Esc => { self.tab().input.clear(); self.tab().cursor = 0; }
            KeyCode::Char(c) => {
                let tab = self.tab();
                let at = tab.cursor.min(tab.input.len());
                tab.input.insert(at, c);
                tab.cursor = at + c.len_utf8();
                tab.hist_idx = None;
            }
            _ => {}
        }
    }

    fn handle_modal_key(&mut self, key: crossterm::event::KeyEvent) {
        use crossterm::event::{KeyCode, KeyModifiers};
        let Some(modal) = self.modal.take() else { return };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match modal {
            Modal::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q')) {} else { self.modal = Some(Modal::Help); }
            }
            Modal::Models { entries, sel } => {
                match key.code {
                    KeyCode::Esc => {}
                    KeyCode::Up | KeyCode::Char('k') if key.code == KeyCode::Up || key.code == KeyCode::Char('k') => {
                        self.modal = Some(Modal::Models { entries, sel: sel.saturating_sub(1) });
                    }
                    KeyCode::Down | KeyCode::Char('j') if key.code == KeyCode::Down || key.code == KeyCode::Char('j') => {
                        let next = (sel + 1).min(entries.len().saturating_sub(1));
                        self.modal = Some(Modal::Models { entries, sel: next });
                    }
                    KeyCode::Enter => {
                        if let Some(e) = entries.get(sel).cloned() {
                            if let Some(file) = e.local_file {
                                self.launch_local_model(file);
                            } else {
                                self.base_url = e.base_url;
                                self.api_key = e.api_key;
                                self.model = e.model;
                                let model_for_msg = self.model.clone();
                                let base_for_msg = self.base_url.clone();
                                let tab = self.tab();
                                tab.entries.push(Entry {
                                    role: EntryRole::System,
                                    text: format!("Model: {model_for_msg} @ {base_for_msg}"),
                                    reasoning: String::new(), final_answer: false, ok: true,
                                });
                                tab.auto_scroll = true;
                            }
                        }
                    }
                    _ => self.modal = Some(Modal::Models { entries, sel }),
                }
            }
            Modal::Browser { dir, items, sel } => match key.code {
                KeyCode::Esc => { self.modal = self.open_models_modal(); }
                KeyCode::Up => self.modal = Some(Modal::Browser { dir, items, sel: sel.saturating_sub(1) }),
                KeyCode::Down => {
                    let next = (sel + 1).min(items.len().saturating_sub(1));
                    self.modal = Some(Modal::Browser { dir, items, sel: next });
                }
                KeyCode::Backspace => {
                    let parent = dir.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| dir.clone());
                    self.modal = Some(self.browser_modal(parent));
                }
                KeyCode::Enter => {
                    if let Some((name, is_dir)) = items.get(sel).cloned() {
                        if name == ".." {
                            let parent = dir.parent().map(|p| p.to_path_buf()).unwrap_or(dir);
                            self.modal = Some(self.browser_modal(parent));
                        } else if is_dir {
                            self.modal = Some(self.browser_modal(dir.join(name)));
                        } else {
                            let file = dir.join(name);
                            self.launch_local_model(file.to_string_lossy().into_owned());
                        }
                    }
                }
                _ => self.modal = Some(Modal::Browser { dir, items, sel }),
            },
            Modal::Agents { mut sel } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => { sel = sel.saturating_sub(1); self.modal = Some(Modal::Agents { sel }); }
                KeyCode::Down => { sel = (sel + 1).min(2); self.modal = Some(Modal::Agents { sel }); }
                KeyCode::Enter => {
                    self.cfg.agent = ["build", "plan", "ask"][sel.min(2)].into();
                    save_config(&self.cfg);
                }
                _ => self.modal = Some(Modal::Agents { sel }),
            },
            Modal::Permissions { mut sel } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => { sel = sel.saturating_sub(1); self.modal = Some(Modal::Permissions { sel }); }
                KeyCode::Down => { sel = (sel + 1).min(3); self.modal = Some(Modal::Permissions { sel }); }
                KeyCode::Enter => {
                    self.cfg.permission_mode = ["ask", "approve", "auto", "full"][sel.min(3)].into();
                    save_config(&self.cfg);
                }
                _ => self.modal = Some(Modal::Permissions { sel }),
            },
            Modal::Themes { mut sel } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => { sel = sel.saturating_sub(1); self.modal = Some(Modal::Themes { sel }); }
                KeyCode::Down => { sel = (sel + 1).min(THEME_NAMES.len() - 1); self.modal = Some(Modal::Themes { sel }); }
                KeyCode::Enter => {
                    self.cfg.theme = THEME_NAMES[sel.min(THEME_NAMES.len() - 1)].to_string();
                    save_config(&self.cfg);
                }
                _ => self.modal = Some(Modal::Themes { sel }),
            },
            Modal::Settings { sel } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => self.modal = Some(Modal::Settings { sel: sel.saturating_sub(1) }),
                KeyCode::Down => self.modal = Some(Modal::Settings { sel: (sel + 1).min(2) }),
                KeyCode::Enter => {
                    match sel {
                        0 => self.modal = Some(Modal::Themes { sel: 0 }),
                        1 => self.modal = Some(Modal::Agents { sel: 0 }),
                        _ => self.modal = Some(Modal::Permissions { sel: 1 }),
                    }
                }
                _ => self.modal = Some(Modal::Settings { sel }),
            },
            Modal::Skills { mut sel } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Up => { sel = sel.saturating_sub(1); self.modal = Some(Modal::Skills { sel }); }
                KeyCode::Down => { sel = (sel + 1).min(self.skills.len().saturating_sub(1)); self.modal = Some(Modal::Skills { sel }); }
                KeyCode::Enter => {
                    if let Some(sk) = self.skills.get(sel) {
                        self.modal = Some(Modal::Viewer { title: sk.name.clone(), text: sk.body.clone(), scroll: 0 });
                    }
                }
                _ => self.modal = Some(Modal::Skills { sel }),
            },
            Modal::Viewer { title, text, mut scroll } => match key.code {
                KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') => {}
                KeyCode::Up => { scroll = scroll.saturating_sub(1); self.modal = Some(Modal::Viewer { title, text, scroll }); }
                KeyCode::Down => { scroll = scroll.saturating_add(1); self.modal = Some(Modal::Viewer { title, text, scroll }); }
                KeyCode::PageUp => { scroll = scroll.saturating_sub(15); self.modal = Some(Modal::Viewer { title, text, scroll }); }
                KeyCode::PageDown => { scroll = scroll.saturating_add(15); self.modal = Some(Modal::Viewer { title, text, scroll }); }
                _ => self.modal = Some(Modal::Viewer { title, text, scroll }),
            },
            Modal::PermissionPrompt { req_id, tool, args, mut allow_selected } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => { resolve_permission(req_id, true); }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => { resolve_permission(req_id, false); }
                KeyCode::Left | KeyCode::Right | KeyCode::Tab => {
                    allow_selected = !allow_selected;
                    self.modal = Some(Modal::PermissionPrompt { req_id, tool, args, allow_selected });
                }
                KeyCode::Enter => { resolve_permission(req_id, allow_selected); }
                _ => self.modal = Some(Modal::PermissionPrompt { req_id, tool, args, allow_selected }),
            },
        }
        let _ = ctrl;
    }

    fn open_models_modal(&mut self) -> Option<Modal> {
        let mut entries: Vec<ModelEntry> = Vec::new();
        // existing local Basalt server
        if let Ok(health) = http_get_json(&self.health_url()) {
            if health.get("loaded").and_then(|v| v.as_bool()).unwrap_or(false)
                || health.get("model").and_then(|v| v.as_str()).is_some()
            {
                let base = self.base_url.clone();
                let model = health.get("model").and_then(|v| v.as_str()).map(|s| s.to_string())
                    .or_else(|| fetch_model_ids(&base, "").ok().and_then(|v| v.first().cloned()))
                    .unwrap_or_else(|| "basalt".into());
                entries.push(ModelEntry {
                    title: format!("Local server {base} ({model})"),
                    base_url: base, api_key: String::new(), model, local_file: None,
                });
            }
        }
        for p in self.cfg.providers.clone() {
            let base = normalize_base(&p.base_url);
            if let Ok(ids) = fetch_model_ids(&base, &p.api_key) {
                for id in ids.into_iter().take(20) {
                    entries.push(ModelEntry {
                        title: format!("{} — {}", p.name, id),
                        base_url: base.clone(), api_key: p.api_key.clone(), model: id, local_file: None,
                    });
                }
            } else {
                entries.push(ModelEntry {
                    title: format!("{} — {}", p.name, base),
                    base_url: base, api_key: p.api_key.clone(), model: String::new(), local_file: None,
                });
            }
        }
        entries.push(ModelEntry {
            title: "Browse local .basalt files...".into(),
            base_url: String::new(), api_key: String::new(), model: String::new(), local_file: Some(String::new()),
        });
        Some(Modal::Models { entries, sel: 0 })
    }

    fn browser_modal(&self, dir: PathBuf) -> Modal {
        let mut items: Vec<(String, bool)> = Vec::new();
        if dir.parent().is_some() {
            items.push(("..".into(), true));
        }
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut dirs = Vec::new();
            let mut files = Vec::new();
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue;
                }
                let p = ent.path();
                if p.is_dir() {
                    dirs.push(name);
                } else if name.to_lowercase().ends_with(".basalt") {
                    files.push(name);
                }
            }
            dirs.sort();
            files.sort();
            for d in dirs { items.push((d, true)); }
            for f in files { items.push((f, false)); }
        }
        Modal::Browser { dir, items, sel: 0 }
    }

    fn health_url(&self) -> String {
        let b = normalize_base(&self.base_url);
        if let Some(root) = b.strip_suffix("/v1") {
            format!("{root}/health")
        } else {
            format!("{b}/health")
        }
    }

    fn submit_input(&mut self) {
        let tab = self.tab();
        let input = std::mem::take(&mut tab.input).trim().to_string();
        tab.cursor = 0;
        tab.hist_idx = None;
        if input.is_empty() {
            return;
        }
        tab.input_history.push(input.clone());
        if input.starts_with('/') {
            self.handle_command(&input);
            return;
        }
        self.send_message(input);
    }

    fn send_message(&mut self, text: String) {
        if self.tab_ref().busy {
            let tab = self.tab();
            tab.entries.push(Entry { role: EntryRole::Info, text: "Still generating — wait or press Ctrl+C.".into(), reasoning: String::new(), final_answer: false, ok: true });
            return;
        }
        if self.model.is_empty() {
            let tab = self.tab();
            tab.entries.push(Entry { role: EntryRole::Error, text: "No model selected. Use /models to choose a local .basalt model or provider.".into(), reasoning: String::new(), final_answer: false, ok: false });
            tab.auto_scroll = true;
            return;
        }
        let image = self.image.take();
        let message = if let Some(img) = image {
            let mime = if img.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg")).unwrap_or(false) {
                "image/jpeg"
            } else { "image/png" };
            match std::fs::read(&img) {
                Ok(bytes) => {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                    json!({"role": "user", "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{b64}")}}
                    ]})
                }
                Err(e) => {
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::Error, text: format!("Image read failed: {e}"), reasoning: String::new(), final_answer: false, ok: false });
                    json!({"role": "user", "content": text})
                }
            }
        } else {
            json!({"role": "user", "content": text.clone()})
        };
        {
            let tab = self.tab();
            tab.entries.push(Entry { role: EntryRole::User, text: text.clone(), reasoning: String::new(), final_answer: false, ok: true });
            tab.auto_scroll = true;
            tab.history.push(message);
            tab.busy = true;
            tab.generation += 1;
        }
        let generation = self.tab_ref().generation;
        let history = self.tab_ref().history.clone();
        let system = self.system_prompt();
        let model = self.model.clone();
        let base = self.base_url.clone();
        let key = self.api_key.clone();
        let cfg = self.cfg.clone();
        let cwd = self.cwd.clone();
        let skills = self.skills.clone();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            if let Err(e) = agent_worker(tx.clone(), generation, history, system, model, base, key, cfg, skills, cwd) {
                let _ = tx.send(UiEvent::Error { generation, text: e });
            }
        });
    }

    fn handle_command(&mut self, input: &str) {
        let (cmd, rest) = match input[1..].split_once(' ') {
            Some((c, r)) => (c.to_lowercase(), r.trim().to_string()),
            None => (input[1..].to_lowercase(), String::new()),
        };
        match cmd.as_str() {
            "help" => self.modal = Some(Modal::Help),
            "quit" | "exit" | "q" => self.running = false,
            "new" | "clear" => { self.clear_tab(); }
            "models" => { self.modal = self.open_models_modal(); }
            "model" => {
                if rest.is_empty() {
                    self.modal = self.open_models_modal();
                } else {
                    self.model = rest;
                    let model_msg = self.model.clone();
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::System, text: format!("Model: {model_msg}"), reasoning: String::new(), final_answer: false, ok: true });
                }
            }
            "agents" | "agent" => {
                let sel = ["build", "plan", "ask"].iter().position(|a| *a == self.cfg.agent).unwrap_or(0);
                self.modal = Some(Modal::Agents { sel });
            }
            "permissions" | "permission" => {
                let sel = ["ask", "approve", "auto", "full"].iter().position(|a| *a == self.cfg.permission_mode).unwrap_or(1);
                self.modal = Some(Modal::Permissions { sel });
            }
            "settings" => self.modal = Some(Modal::Settings { sel: 0 }),
            "theme" => {
                if rest.is_empty() {
                    let sel = THEME_NAMES.iter().position(|t| *t == self.cfg.theme).unwrap_or(0);
                    self.modal = Some(Modal::Themes { sel });
                } else {
                    apply_theme(&mut self.cfg, &rest);
                    save_config(&self.cfg);
                    let name = self.cfg.theme.clone();
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::System, text: format!("Theme: {name}"), reasoning: String::new(), final_answer: false, ok: true });
                }
            }
            "think" => {
                if ["none", "low", "medium", "high"].contains(&rest.as_str()) {
                    self.cfg.reasoning_effort = rest;
                    save_config(&self.cfg);
                }
                let effort_msg = self.cfg.reasoning_effort.clone();
                let tab = self.tab();
                tab.entries.push(Entry { role: EntryRole::System, text: format!("Reasoning effort: {effort_msg}"), reasoning: String::new(), final_answer: false, ok: true });
            }
            "max-tokens" | "max" => {
                if let Ok(n) = rest.parse::<u32>() {
                    self.cfg.max_tokens = n.max(1);
                    save_config(&self.cfg);
                }
                let max_tokens_msg = self.cfg.max_tokens;
                let tab = self.tab();
                tab.entries.push(Entry { role: EntryRole::System, text: format!("Max tokens: {max_tokens_msg}"), reasoning: String::new(), final_answer: false, ok: true });
            }
            "provider" => self.handle_provider_command(&rest),
            "connect" => {
                let tab = self.tab();
                tab.entries.push(Entry {
                    role: EntryRole::System,
                    text: "Presets: OpenAI https://api.openai.com/v1 | OpenRouter https://openrouter.ai/api/v1 | DeepSeek https://api.deepseek.com/v1 | Ollama http://127.0.0.1:11434/v1 | LM Studio http://127.0.0.1:1234/v1. Use /provider add <name> <base_url> [api_key]".into(),
                    reasoning: String::new(), final_answer: false, ok: true,
                });
            }
            "cd" => {
                let dir = if PathBuf::from(&rest).is_absolute() { PathBuf::from(&rest) } else { PathBuf::from(&self.cwd).join(&rest) };
                match std::fs::canonicalize(&dir) {
                    Ok(p) if p.is_dir() => {
                        self.cwd = p.to_string_lossy().into_owned();
                        self.skills = tools::discover_skills(&self.cwd);
                        let cwd = self.cwd.clone();
                        let tab = self.tab();
                        tab.entries.push(Entry { role: EntryRole::System, text: format!("cwd: {cwd}"), reasoning: String::new(), final_answer: false, ok: true });
                    }
                    _ => {
                        let tab = self.tab();
                        tab.entries.push(Entry { role: EntryRole::Error, text: format!("cd: cannot enter {rest}"), reasoning: String::new(), final_answer: false, ok: false });
                    }
                }
            }
            "image" => {
                if rest == "clear" {
                    self.image = None;
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::System, text: "Image cleared".into(), reasoning: String::new(), final_answer: false, ok: true });
                } else if !rest.is_empty() && PathBuf::from(&rest).is_file() {
                    self.image = Some(PathBuf::from(&rest));
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::System, text: format!("Image attached: {rest}"), reasoning: String::new(), final_answer: false, ok: true });
                } else {
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::Error, text: format!("image not found: {rest}"), reasoning: String::new(), final_answer: false, ok: false });
                }
            }
            "skills" => {
                if self.skills.is_empty() {
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::System, text: "No skills installed.".into(), reasoning: String::new(), final_answer: false, ok: true });
                } else {
                    self.modal = Some(Modal::Skills { sel: 0 });
                }
            }
            "skill" => {
                if let Some(sk) = self.skills.iter().find(|s| s.name == rest) {
                    self.modal = Some(Modal::Viewer { title: sk.name.clone(), text: sk.body.clone(), scroll: 0 });
                } else {
                    let tab = self.tab();
                    tab.entries.push(Entry { role: EntryRole::Error, text: format!("skill not found: {rest}"), reasoning: String::new(), final_answer: false, ok: false });
                }
            }
            "copy" => self.copy_last_answer(false),
            "copy-fence" => self.copy_last_answer(true),
            "compact" => {
                let keep = self.cfg.preserve_recent_messages as usize * 2;
                let tab = self.tab();
                let n = tab.history.len();
                if n > keep {
                    let removed = n - keep;
                    tab.history.drain(0..removed);
                    tab.entries.push(Entry { role: EntryRole::Info, text: format!("Compacted {removed} old messages."), reasoning: String::new(), final_answer: false, ok: true });
                } else {
                    tab.entries.push(Entry { role: EntryRole::Info, text: "Nothing to compact.".into(), reasoning: String::new(), final_answer: false, ok: true });
                }
            }
            "stats" => {
                let tab = self.tab();
                let (p, c, pr, de) = (tab.prompt_tokens, tab.completion_tokens, tab.prefill_tps, tab.decode_tps);
                let (pin, pout) = model_prices(&self.cfg, &self.model, &self.base_url);
                let cost = (p as f64 / 1_000_000.0) * pin + (c as f64 / 1_000_000.0) * pout;
                let text = format!(
                    "Model: {} @ {}\nAgent: {} | Permission: {} | Theme: {}\nTokens: prompt {} completion {} | prefill {} t/s | decode {} t/s | cost ${:.4}",
                    if self.model.is_empty() { "(none)" } else { &self.model }, self.base_url,
                    self.cfg.agent, self.cfg.permission_mode, self.cfg.theme, p, c,
                    pr.map(|v| format!("{v:.1}")).unwrap_or_else(|| "-".into()),
                    de.map(|v| format!("{v:.1}")).unwrap_or_else(|| "-".into()), cost
                );
                self.tab().entries.push(Entry { role: EntryRole::System, text, reasoning: String::new(), final_answer: false, ok: true });
            }
            "context" => {
                let max_active = self.cfg.max_active_tokens;
                let preserve = self.cfg.preserve_recent_messages;
                let auto_compact = self.cfg.auto_compact;
                let tab = self.tab();
                let text = format!(
                    "Active messages: {} | max_active_tokens: {} | preserve_recent_messages: {} | auto_compact: {} | memory entries: {}",
                    tab.history.len(), max_active, preserve, auto_compact, tab.memory.len()
                );
                self.tab().entries.push(Entry { role: EntryRole::System, text, reasoning: String::new(), final_answer: false, ok: true });
            }
            "memory" | "memories" => {
                let tab = self.tab();
                if rest.is_empty() {
                    let text = if tab.memory.is_empty() { "(memory is empty)".into() } else { tab.memory.iter().enumerate().map(|(i, m)| format!("{}. {}", i + 1, m.chars().take(160).collect::<String>())).collect::<Vec<_>>().join("\n") };
                    tab.entries.push(Entry { role: EntryRole::System, text, reasoning: String::new(), final_answer: false, ok: true });
                } else {
                    let hits: Vec<String> = tab.memory.iter().filter(|m| m.to_lowercase().contains(&rest.to_lowercase())).cloned().collect();
                    let text = if hits.is_empty() { "(no matches)".into() } else { hits.join("\n---\n") };
                    tab.entries.push(Entry { role: EntryRole::System, text, reasoning: String::new(), final_answer: false, ok: true });
                }
            }
            "init" => { self.send_message("Create an AGENTS.md guide for this project, documenting the structure, build/test commands, and coding conventions.".into()); }
            "review" => {
                let target = if rest.is_empty() { "current changes" } else { rest.as_str() };
                self.send_message(format!("Review {target} in this repository and report issues and suggestions."));
            }
            other => {
                let tab = self.tab();
                tab.entries.push(Entry { role: EntryRole::Error, text: format!("Unknown command: /{other} (try /help)"), reasoning: String::new(), final_answer: false, ok: false });
            }
        }
    }

    fn handle_provider_command(&mut self, rest: &str) {
        let parts: Vec<&str> = rest.split_whitespace().collect();
        match parts.first().copied() {
            Some("list") | None => {
                let text = if self.cfg.providers.is_empty() { "No providers configured.".into() } else {
                    self.cfg.providers.iter().map(|p| format!("- {}: {} (key {})", p.name, p.base_url, if p.api_key.is_empty() { "none" } else { "set" })).collect::<Vec<_>>().join("\n")
                };
                self.tab().entries.push(Entry { role: EntryRole::System, text, reasoning: String::new(), final_answer: false, ok: true });
            }
            Some("add") => {
                if parts.len() < 3 {
                    self.tab().entries.push(Entry { role: EntryRole::Error, text: "usage: /provider add <name> <base_url> [api_key] [input$ output$]".into(), reasoning: String::new(), final_answer: false, ok: false });
                    return;
                }
                let mut prov = Provider { name: parts[1].into(), base_url: normalize_base(parts[2]), api_key: parts.get(3).map(|s| s.to_string()).unwrap_or_default(), input_price: None, output_price: None };
                if let Some(ip) = parts.get(4).and_then(|s| s.trim_end_matches('$').parse::<f64>().ok()) {
                    prov.input_price = Some(ip);
                    prov.output_price = parts.get(5).and_then(|s| s.trim_end_matches('$').parse::<f64>().ok());
                }
                self.cfg.providers.retain(|p| !p.name.eq_ignore_ascii_case(&prov.name));
                self.cfg.providers.push(prov.clone());
                save_config(&self.cfg);
                self.tab().entries.push(Entry { role: EntryRole::System, text: format!("Provider added: {} {}", prov.name, prov.base_url), reasoning: String::new(), final_answer: false, ok: true });
            }
            Some("remove") | Some("rm") => {
                if let Some(name) = parts.get(1) {
                    self.cfg.providers.retain(|p| !p.name.eq_ignore_ascii_case(name));
                    save_config(&self.cfg);
                    self.tab().entries.push(Entry { role: EntryRole::System, text: format!("Provider removed: {name}"), reasoning: String::new(), final_answer: false, ok: true });
                }
            }
            Some(_) => {
                self.tab().entries.push(Entry { role: EntryRole::Error, text: "usage: /provider <add|list|remove ...>".into(), reasoning: String::new(), final_answer: false, ok: false });
            }
        }
    }

    fn copy_last_answer(&mut self, fence: bool) {
        let answer = self.tab_ref().entries.iter().rev().find(|e| matches!(e.role, EntryRole::Assistant) && e.final_answer && !e.text.trim().is_empty())
            .map(|e| e.text.clone());
        match answer {
            Some(text) => {
                let payload = if fence { format!("```\n{text}\n```") } else { text };
                let ok = copy_to_clipboard(&payload);
                self.tab().entries.push(Entry {
                    role: EntryRole::Info,
                    text: if ok { "Copied last answer to clipboard.".into() } else { "Copy failed: no clipboard tool available.".into() },
                    reasoning: String::new(), final_answer: false, ok,
                });
            }
            None => self.tab().entries.push(Entry { role: EntryRole::Info, text: "No final answer to copy yet.".into(), reasoning: String::new(), final_answer: false, ok: true }),
        }
    }

    fn launch_local_model(&mut self, path: String) {
        let engine = find_engine(self.args.engine.as_deref());
        let Some(engine) = engine else {
            self.tab().entries.push(Entry { role: EntryRole::Error, text: "Cannot find basalt engine (set GRANITE_BASALT_ENGINE or --engine).".into(), reasoning: String::new(), final_answer: false, ok: false });
            return;
        };
        let path_abs = std::fs::canonicalize(&path).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| path.clone());
        if !path_abs.to_lowercase().ends_with(".basalt") || !PathBuf::from(&path_abs).is_file() {
            self.tab().entries.push(Entry { role: EntryRole::Error, text: format!("model file not found or not .basalt: {path}"), reasoning: String::new(), final_answer: false, ok: false });
            return;
        }
        self.server_gen += 1;
        let generation = self.tab().generation.max(self.server_gen);
        self.tab().generation = generation;
        // stop old server
        if let Some(mut child) = self.server_child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let port = free_port().unwrap_or(8080);
        let cfg = self.cfg.clone();
        let args = local_model_args(&path_abs, &cfg);
        let log_dir = cache_dir().join("logs");
        let _ = std::fs::create_dir_all(&log_dir);
        let log_path = log_dir.join(format!("server-{port}.log"));
        let _ = self.tx.send(UiEvent::ServerStatus { generation, text: format!("Starting Basalt server on :{port} for {}...", PathBuf::from(&path_abs).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()) });
        let log_file = OpenOptions::new().create(true).write(true).truncate(true).open(&log_path).ok();
        let mut cmd = Command::new(&engine);
        cmd.arg("serve").arg(&path_abs).arg("--host").arg("127.0.0.1").arg("--port").arg(port.to_string());
        for a in &args { cmd.arg(a); }
        cmd.stdin(Stdio::null());
        if let Some(f) = log_file {
            if let Ok(f2) = f.try_clone() {
                cmd.stdout(Stdio::from(f)).stderr(Stdio::from(f2));
            }
        }
        match cmd.spawn() {
            Ok(child) => {
                *self.server_child.lock().unwrap() = Some(child);
                let child_arc = self.server_child.clone();
                let tx = self.tx.clone();
                let log_path2 = log_path.clone();
                std::thread::spawn(move || {
                    let start = Instant::now();
                    loop {
                        if start.elapsed().as_secs() > 300 {
                            let _ = tx.send(UiEvent::ServerFailed { generation, text: "Timed out waiting for the local Basalt server".into() });
                            return;
                        }
                        let exited = {
                            let mut g = child_arc.lock().unwrap();
                            match g.as_mut() {
                                Some(ch) => matches!(ch.try_wait(), Ok(Some(_))),
                                None => true,
                            }
                        };
                        if exited {
                            let tail = std::fs::read_to_string(&log_path2).unwrap_or_default();
                            let tail: String = tail.chars().rev().take(500).collect::<String>().chars().rev().collect();
                            let _ = tx.send(UiEvent::ServerFailed { generation, text: format!("Basalt server exited. {tail}") });
                            return;
                        }
                        if let Ok(h) = http_get_json(&format!("http://127.0.0.1:{port}/health")) {
                            if h.get("loaded").and_then(|v| v.as_bool()).unwrap_or(false) {
                                let base = format!("http://127.0.0.1:{port}/v1");
                                let mid = fetch_model_ids(&base, "").ok().and_then(|v| v.first().cloned())
                                    .or_else(|| h.get("model").and_then(|v| v.as_str()).map(|s| s.to_string()))
                                    .unwrap_or_else(|| PathBuf::from(&path_abs).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "basalt".into()));
                                let _ = tx.send(UiEvent::ServerReady { generation, base, model: mid, port });
                                return;
                            }
                            if h.get("loading").and_then(|v| v.as_bool()).unwrap_or(false) {
                                let pct = h.get("percent").and_then(|v| v.as_f64()).map(|v| format!(" {v}%")).unwrap_or_default();
                                let _ = tx.send(UiEvent::ServerStatus { generation, text: format!("Loading {}... ({}s{pct})", PathBuf::from(&path_abs).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), start.elapsed().as_secs()) });
                            }
                        }
                        std::thread::sleep(Duration::from_millis(600));
                    }
                });
            }
            Err(e) => {
                let _ = self.tx.send(UiEvent::ServerFailed { generation, text: format!("cannot start server: {e}") });
            }
        }
    }

    pub fn shutdown(&mut self) {
        if let Some(mut child) = self.server_child.lock().unwrap().take() {
            #[cfg(windows)]
            {
                let _ = Command::new("taskkill").args(["/PID", &child.id().to_string(), "/T", "/F"]).output();
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        // release any pending permission waiter
        let ids: Vec<u64> = perm_table().lock().unwrap().keys().copied().collect();
        for id in ids { resolve_permission(id, false); }
    }

    pub fn is_busy(&self) -> bool {
        self.tab_ref().busy
    }

    pub fn tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if self.last_blink.elapsed() >= Duration::from_millis(450) {
            self.cursor_on = !self.cursor_on;
            self.last_blink = Instant::now();
        }
    }

    pub fn render(&mut self, f: &mut Frame) {
        let p = self.palette();
        let area = f.area();
        let bg = Style::default().bg(Color::Rgb(p.bg.0, p.bg.1, p.bg.2)).fg(Color::Rgb(p.assistant.0, p.assistant.1, p.assistant.2));
        f.render_widget(Block::default().style(bg), area);
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1), // tabs
                Constraint::Length(1), // header
                Constraint::Min(3),    // transcript
                Constraint::Length(1), // suggestions
                Constraint::Length(3), // input
                Constraint::Length(1), // status
            ])
            .split(area);
        // tabs
        let mut tabs: Vec<Span> = Vec::new();
        for i in 0..self.tabs.len() {
            if i > 0 { tabs.push(Span::styled(" | ", bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2)))); }
            let label = format!("{} Session {}", if i == self.active { "●" } else { "○" }, i + 1);
            let style = if i == self.active { bg.fg(Color::Rgb(p.primary.0, p.primary.1, p.primary.2)).add_modifier(Modifier::BOLD) } else { bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2)) };
            tabs.push(Span::styled(label, style));
        }
        tabs.push(Span::styled("  + New tab (Ctrl+T)", bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2))));
        f.render_widget(Paragraph::new(Line::from(tabs)).style(bg), chunks[0]);
        // header
        let state = if self.is_busy() { "Busy" } else { "Ready" };
        let header = format!("  {APP_NAME} · {state}   {}   [{}]   Model: {}", self.cfg.theme, self.cfg.agent, if self.model.is_empty() { "(none)" } else { &self.model });
        f.render_widget(Paragraph::new(Line::from(Span::styled(header, bg.fg(Color::Rgb(p.primary.0, p.primary.1, p.primary.2)).add_modifier(Modifier::BOLD)))), chunks[1]);
        // transcript
        let tab = &self.tabs[self.active.min(self.tabs.len() - 1)];
        let mut lines: Vec<Line> = Vec::new();
        for e in &tab.entries {
            let (prefix, color) = match e.role {
                EntryRole::User => ("You  ", p.user),
                EntryRole::Assistant => ("", p.assistant),
                EntryRole::Tool => ("Tool ", p.tool),
                EntryRole::Info => ("• ", p.secondary),
                EntryRole::Error => ("Error ", p.error),
                EntryRole::System => ("• ", p.dim),
            };
            let col = Color::Rgb(color.0, color.1, color.2);
            if !e.reasoning.is_empty() {
                for (i, l) in e.reasoning.lines().enumerate() {
                    lines.push(Line::from(Span::styled(
                        format!("{}{}", if i == 0 { "Thinking: " } else { "  " }, l),
                        bg.fg(Color::Rgb(p.thinking.0, p.thinking.1, p.thinking.2)).add_modifier(Modifier::ITALIC),
                    )));
                }
            }
            if matches!(e.role, EntryRole::Assistant) && e.final_answer && !e.text.is_empty() {
                lines.push(Line::from(Span::styled("── Final Answer ─────────────────────────────────────────", bg.fg(Color::Rgb(p.border.0, p.border.1, p.border.2)))));
            }
            for (i, l) in e.text.lines().enumerate() {
                let pre = if i == 0 && !prefix.is_empty() { prefix } else if !prefix.is_empty() { "     " } else { "" };
                let style = bg.fg(col).add_modifier(if matches!(e.role, EntryRole::User) { Modifier::BOLD } else { Modifier::empty() });
                lines.push(Line::from(Span::styled(format!("{pre}{l}"), style)));
            }
            if e.text.is_empty() && matches!(e.role, EntryRole::Assistant) && tab.busy {
                lines.push(Line::from(Span::styled("… generating", bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2)))));
            }
            lines.push(Line::from(""));
        }
        let width = chunks[2].width.max(10);
        let total: u16 = lines
            .iter()
            .map(|l| {
                let n: usize = l.spans.iter().map(|s| s.content.chars().count()).sum();
                if n == 0 { 1 } else { ((n + width as usize - 1) / width as usize) as u16 }
            })
            .sum();
        let para = Paragraph::new(lines).style(bg).wrap(Wrap { trim: false });
        let h = chunks[2].height;
        let max_scroll = total.saturating_sub(h);
        let scroll = if tab.auto_scroll { max_scroll } else { tab.scroll.min(max_scroll) };
        let para = para.scroll((scroll, 0));
        f.render_widget(para, chunks[2]);
        // suggestions
        let sug_text = if tab.input.starts_with('/') && !tab.input.contains(' ') {
            let sug = command_suggestions(&tab.input);
            sug.iter().take(3).map(|(n, a, d)| format!("/{n} {a} — {d}")).collect::<Vec<_>>().join("   ")
        } else {
            String::new()
        };
        f.render_widget(Paragraph::new(Line::from(Span::styled(sug_text, bg.fg(Color::Rgb(p.accent.0, p.accent.1, p.accent.2))))), chunks[3]);
        // input
        let input_block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().bg(Color::Rgb(p.bg.0, p.bg.1, p.bg.2)).fg(Color::Rgb(p.primary.0, p.primary.1, p.primary.2)))
            .title(Span::styled(" ❯ Prompt ", Style::default().bg(Color::Rgb(p.bg.0, p.bg.1, p.bg.2)).fg(Color::Rgb(p.ok.0, p.ok.1, p.ok.2))));
        let inner_w = chunks[4].width.saturating_sub(2).max(4) as usize;
        let mut display = tab.input.clone();
        if self.cursor_on {
            let at = tab.cursor.min(display.len());
            display.insert(at, '▌');
        }
        let placeholder = if tab.input.is_empty() { "Type a message or / for commands" } else { "" };
        let input_para = if tab.input.is_empty() {
            Paragraph::new(Line::from(Span::styled(format!(" {placeholder}"), bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2)))))
        } else {
            Paragraph::new(display).style(bg.fg(Color::Rgb(p.assistant.0, p.assistant.1, p.assistant.2))).wrap(Wrap { trim: false })
        };
        f.render_widget(input_para.block(input_block), chunks[4]);
        let _ = inner_w;
        // status
        let mode = match self.cfg.permission_mode.as_str() {
            "ask" => "Ask for approval",
            "auto" => "Run automatically",
            "full" => "Full access",
            _ => "Approve for me",
        };
        let (pin, pout) = model_prices(&self.cfg, &self.model, &self.base_url);
        let cost = (tab.prompt_tokens as f64 / 1_000_000.0) * pin + (tab.completion_tokens as f64 / 1_000_000.0) * pout;
        let status = format!(
            " {} · {} │ tok {}/{} │ prefill {} │ decode {} │ ${:.4} │ {}",
            self.cfg.agent, mode, tab.prompt_tokens, tab.completion_tokens,
            tab.prefill_tps.map(|v| format!("{v:.1} t/s")).unwrap_or_else(|| "-".into()),
            tab.decode_tps.map(|v| format!("{v:.1} t/s")).unwrap_or_else(|| "-".into()),
            cost, self.cwd
        );
        f.render_widget(Paragraph::new(Line::from(Span::styled(status, bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2))))), chunks[5]);
        // modal overlay
        if let Some(modal) = &self.modal {
            self.render_modal(f, modal, area, &p);
        }
    }

    fn render_modal(&self, f: &mut Frame, modal: &Modal, area: Rect, p: &Palette) {
        let bg = Style::default().bg(Color::Rgb(p.bg.0, p.bg.1, p.bg.2)).fg(Color::Rgb(p.assistant.0, p.assistant.1, p.assistant.2));
        let dim = bg.fg(Color::Rgb(p.dim.0, p.dim.1, p.dim.2));
        let primary = bg.fg(Color::Rgb(p.primary.0, p.primary.1, p.primary.2)).add_modifier(Modifier::BOLD);
        let popup = centered(area, area.width.min(92), area.height.min(26));
        f.render_widget(Clear, popup);
        let block = Block::default().borders(Borders::ALL).style(bg).border_style(Style::default().fg(Color::Rgb(p.primary.0, p.primary.1, p.primary.2)));
        let (title, lines, scroll): (String, Vec<Line>, u16) = match modal {
            Modal::Help => {
                let mut l = vec![Line::from(Span::styled("Commands", primary))];
                for &(name, args, desc) in COMMANDS {
                    l.push(Line::from(vec![Span::styled(format!("/{name} {args}"), primary), Span::styled(format!(" — {desc}"), dim)]));
                }
                l.push(Line::from(""));
                l.push(Line::from(Span::styled("Keys: Enter send · Shift+Enter newline · Ctrl+C cancel/quit · Ctrl+T new tab · Ctrl+V paste · Ctrl+Y copy last answer · PgUp/PgDn scroll · /models choose model", dim)));
                (" Help ".into(), l, 0)
            }
            Modal::Models { entries, sel } => {
                let mut l = Vec::new();
                for (i, e) in entries.iter().enumerate() {
                    let st = if i == *sel { primary } else { bg };
                    l.push(Line::from(Span::styled(format!("{}{}", if i == *sel { "▶ " } else { "  " }, e.title), st)));
                }
                (" /models — select a model or browse local .basalt files ".into(), l, 0)
            }
            Modal::Browser { dir, items, sel } => {
                let mut l = vec![Line::from(Span::styled(dir.display().to_string(), dim))];
                for (i, (name, is_dir)) in items.iter().enumerate() {
                    let st = if i == *sel { primary } else if *is_dir { bg.fg(Color::Rgb(p.secondary.0, p.secondary.1, p.secondary.2)) } else { bg };
                    l.push(Line::from(Span::styled(format!("{}{}{}", if i == *sel { "▶ " } else { "  " }, name, if *is_dir { "/" } else { "" }), st)));
                }
                (" Local .basalt browser — Enter open, Backspace parent, Esc back ".into(), l, 0)
            }
            Modal::Agents { sel } => {
                let items = [
                    ("Build", "Default coding agent: read, edit, run commands, browse the web and use skills"),
                    ("Plan", "Read-only planning agent: inspect files, search, browse and load skills (no edits or shell)"),
                    ("Ask", "Answer questions directly without using tools"),
                ];
                let l = items.iter().enumerate().map(|(i, (n, d))| Line::from(vec![
                    Span::styled(format!("{}{} — ", if i == *sel { "▶ " } else { "  " }, n), if i == *sel { primary } else { bg }),
                    Span::styled(*d, dim),
                ])).collect();
                (" Select agent ".into(), l, 0)
            }
            Modal::Permissions { sel } => {
                let items = [
                    ("Ask for approval", "Ask before using tools or the internet"),
                    ("Approve for me", "Only ask for actions that look risky (file edits and shell commands)"),
                    ("Run automatically", "Never ask; tools run automatically inside the workspace"),
                    ("Full access", "Never ask; full access to your computer (no sandbox, any path or command)"),
                ];
                let l = items.iter().enumerate().map(|(i, (n, d))| Line::from(vec![
                    Span::styled(format!("{}{} — ", if i == *sel { "▶ " } else { "  " }, n), if i == *sel { primary } else { bg }),
                    Span::styled(*d, dim),
                ])).collect();
                (" Select permission mode ".into(), l, 0)
            }
            Modal::Themes { sel } => {
                let l = THEME_NAMES.iter().enumerate().map(|(i, n)| Line::from(Span::styled(
                    format!("{}{}", if i == *sel { "▶ " } else { "  " }, n), if i == *sel { primary } else { bg },
                ))).collect();
                (" Select theme ".into(), l, 0)
            }
            Modal::Settings { sel } => {
                let items = ["Theme", "Agent", "Permission mode"];
                let l = items.iter().enumerate().map(|(i, n)| Line::from(Span::styled(
                    format!("{}{}", if i == *sel { "▶ " } else { "  " }, n), if i == *sel { primary } else { bg },
                ))).collect();
                (" Settings ".into(), l, 0)
            }
            Modal::Skills { sel } => {
                let l = self.skills.iter().enumerate().map(|(i, s)| Line::from(vec![
                    Span::styled(format!("{}{}", if i == *sel { "▶ " } else { "  " }, s.name), if i == *sel { primary } else { bg }),
                    Span::styled(format!(" — {}", s.description), dim),
                ])).collect();
                (" Skills ".into(), l, 0)
            }
            Modal::Viewer { title, text, scroll } => {
                let l = text.lines().map(|line| Line::from(Span::styled(line.to_string(), bg))).collect();
                (format!(" {title} "), l, *scroll)
            }
            Modal::PermissionPrompt { tool, args, allow_selected, .. } => {
                let mut l = vec![
                    Line::from(Span::styled(format!("Tool: {tool}"), primary)),
                    Line::from(Span::styled(args.chars().take(1200).collect::<String>(), dim)),
                    Line::from(""),
                    Line::from(vec![
                        Span::styled(format!("{}Allow", if *allow_selected { "▶ " } else { "  " }), if *allow_selected { primary } else { bg }),
                        Span::styled("    ", bg),
                        Span::styled(format!("{}Deny", if !*allow_selected { "▶ " } else { "  " }), if !*allow_selected { primary } else { bg }),
                    ]),
                ];
                l.push(Line::from(Span::styled("y allow · n deny · ←/→ choose · Enter confirm · Esc deny", dim)));
                (" Permission required ".into(), l, 0)
            }
        };
        let para = Paragraph::new(lines).block(block.title(Span::styled(title, primary))).style(bg).wrap(Wrap { trim: false }).scroll((scroll, 0));
        f.render_widget(para, popup);
    }
}

fn apply_theme(cfg: &mut AppConfig, t: &str) {
    if t.eq_ignore_ascii_case("random") {
        let idx = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() as usize).unwrap_or(0)) % THEME_NAMES.len();
        cfg.theme = THEME_NAMES[idx].to_string();
    } else if let Some(name) = THEME_NAMES.iter().find(|n| n.eq_ignore_ascii_case(t)) {
        cfg.theme = name.to_string();
    }
}

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let x = area.x + area.width.saturating_sub(w) / 2;
    let y = area.y + area.height.saturating_sub(h) / 2;
    Rect { x, y, width: w.min(area.width), height: h.min(area.height) }
}

fn fetch_model_ids(base: &str, api_key: &str) -> Result<Vec<String>, String> {
    let url = format!("{}/models", normalize_base(base));
    let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(3))).build().new_agent();
    let mut req = agent.get(&url);
    if !api_key.is_empty() {
        req = req.header("Authorization", &format!("Bearer {api_key}"));
    }
    let resp = req.call().map_err(|e| e.to_string())?;
    let mut r = resp;
    let text = r.body_mut().read_to_string().map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let ids = v.get("data").and_then(|d| d.as_array()).map(|a| {
        a.iter().filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(|s| s.to_string())).collect()
    }).unwrap_or_default();
    Ok(ids)
}

fn http_get_json(url: &str) -> Result<Value, String> {
    let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(2))).build().new_agent();
    let mut resp = agent.get(url).call().map_err(|e| e.to_string())?;
    let text = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

fn copy_to_clipboard(text: &str) -> bool {
    #[cfg(windows)]
    {
        if let Ok(mut child) = Command::new("powershell.exe")
            .args(["-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"])
            .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if let Ok(st) = child.wait() {
                if st.success() { return true; }
            }
        }
        if let Ok(mut child) = Command::new("clip").stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if let Ok(st) = child.wait() { return st.success(); }
        }
        false
    }
    #[cfg(not(windows))]
    {
        if let Ok(mut child) = Command::new("xclip").args(["-selection", "clipboard"]).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
            if let Some(mut stdin) = child.stdin.take() { let _ = stdin.write_all(text.as_bytes()); }
            if let Ok(st) = child.wait() { return st.success(); }
        }
        false
    }
}

fn clipboard_text() -> Option<String> {
    #[cfg(windows)]
    {
        let out = Command::new("powershell.exe")
            .args(["-NoProfile", "-Sta", "-Command", "Add-Type -AssemblyName System.Windows.Forms; [Console]::Out.Write([System.Windows.Forms.Clipboard]::GetText())"])
            .output().ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).into_owned();
            if !s.is_empty() { return Some(s); }
        }
        None
    }
    #[cfg(not(windows))]
    {
        for cmd in [("wl-paste", vec!["--no-newline"]), ("xclip", vec!["-selection", "clipboard", "-o"])] {
            if let Ok(out) = Command::new(cmd.0).args(cmd.1).output() {
                if out.status.success() && !out.stdout.is_empty() {
                    return Some(String::from_utf8_lossy(&out.stdout).into_owned());
                }
            }
        }
        None
    }
}

fn free_port() -> Option<u16> {
    for port in 8080..8120u16 {
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Some(port);
        }
    }
    None
}

fn find_engine(explicit: Option<&str>) -> Option<String> {
    if let Some(e) = explicit {
        if PathBuf::from(e).is_file() { return Some(e.to_string()); }
    }
    if let Ok(env) = std::env::var("GRANITE_BASALT_ENGINE") {
        if PathBuf::from(&env).is_file() { return Some(env); }
    }
    let cwd = std::env::current_dir().ok()?;
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()))?;
    for root in [cwd.clone(), exe_dir.clone(), exe_dir.parent().map(|p| p.to_path_buf()).unwrap_or_default(), exe_dir.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf()).unwrap_or_default(), exe_dir.parent().and_then(|p| p.parent()).and_then(|p| p.parent()).map(|p| p.to_path_buf()).unwrap_or_default()] {
        for name in ["basalt.exe", "basalt"] {
            for cand in [root.join("bin").join(name), root.join(name)] {
                if cand.is_file() { return Some(cand.to_string_lossy().into_owned()); }
            }
        }
        // sibling Rust CLI bridge
        for name in ["basalt-rust.exe", "basalt-rust"] {
            for cand in [root.join("bin").join(name), root.join(name), root.join("target").join("debug").join(name), root.join("target").join("release").join(name)] {
                if cand.is_file() { return Some(cand.to_string_lossy().into_owned()); }
            }
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["basalt.exe", "basalt", "basalt-rust.exe", "basalt-rust"] {
            let cand = dir.join(name);
            if cand.is_file() { return Some(cand.to_string_lossy().into_owned()); }
        }
    }
    None
}

fn local_model_args(model_path: &str, cfg: &AppConfig) -> Vec<String> {
    if !cfg.local_model_args.is_empty() {
        return cfg.local_model_args.clone();
    }
    let name = PathBuf::from(model_path).file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    if name.contains("qwen4") || name.contains("qwen-4") {
        return vec![
            "--vision", "dynamic", "--max-context", "131072", "--kv", "int8",
            "--kv-resident", "20480", "--fit-max-tokens", "--short-read", "4096",
            "--expert-cache", "auto", "--vram-reserve-mib", "512", "--ram-reserve-mib", "4096",
            "--resident-experts", "--ple-io", "direct", "--ple-row-cache", "1048576",
            "--pool-affinity", "auto", "--prefill-cpu-share", "1.0", "--checkpoint-pool-mib", "4096",
            "--prompt-cache", "6", "--release-vram-commit", "--drafter", "mtp",
        ].into_iter().map(String::from).collect();
    }
    vec!["--fit-max-tokens".into(), "--vision".into(), "dynamic".into()]
}

fn agent_worker(
    tx: Sender<UiEvent>, generation: u64, mut history: Vec<Value>, system: String, model: String,
    base_url: String, api_key: String, cfg: AppConfig, skills: Vec<Skill>, cwd: String,
) -> Result<(), String> {
    let tools = tools::tool_specs(&cfg.agent);
    let url = format!("{}/chat/completions", normalize_base(&base_url));
    let max_steps = 24;
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(900)))
        .http_status_as_error(false)
        .build()
        .new_agent();
    for step in 0..max_steps {
        let mut messages = vec![json!({"role": "system", "content": system})];
        messages.extend(history.clone());
        let mut payload = json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        });
        if !tools.is_empty() {
            payload["tools"] = Value::Array(tools.clone());
            payload["tool_choice"] = json!("auto");
        }
        if !cfg.reasoning_effort.is_empty() && cfg.reasoning_effort != "default" {
            payload["reasoning_effort"] = json!(cfg.reasoning_effort);
        }
        payload["chat_template_kwargs"] = json!({"enable_thinking": !matches!(cfg.reasoning_effort.as_str(), "none" | "off" | "")});
        if is_local_base(&base_url) {
            payload["return_progress"] = json!(true);
        }
        let _ = tx.send(UiEvent::AssistantStart { generation });
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: HashMap<u64, (String, String, String)> = HashMap::new();
        let mut usage_prompt = 0u32;
        let mut usage_completion = 0u32;
        let mut prefill = None;
        let mut decode = None;
        let mut resp = {
            let mut req = agent.post(&url)
                .header("Content-Type", "application/json")
                .header("Accept", "text/event-stream");
            if !api_key.is_empty() {
                req = req.header("Authorization", &format!("Bearer {api_key}"));
            }
            req.send(payload.to_string()).map_err(|e| format!("Cannot reach {url}: {e}"))?
        };
        let status = resp.status().as_u16();
        let content_type = resp.headers().get("content-type").map(|v| v.to_str().unwrap_or("").to_lowercase()).unwrap_or_default();
        if status >= 400 {
            let mut body = String::new();
            let _ = resp.body_mut().read_to_string().map(|s| body = s);
            return Err(format!("HTTP {status}: {}", body.chars().take(500).collect::<String>()));
        }
        if !content_type.contains("text/event-stream") {
            let text = resp.body_mut().read_to_string().map_err(|e| format!("read error: {e}"))?;
            let data: Value = serde_json::from_str(&text).map_err(|_| format!("server returned non-JSON response: {}", text.chars().take(300).collect::<String>()))?;
            if let Some(err) = data.get("error") {
                return Err(err.get("message").and_then(|m| m.as_str()).map(|s| s.to_string()).unwrap_or_else(|| err.to_string()));
            }
            ingest_meta(&data, &mut usage_prompt, &mut usage_completion, &mut prefill, &mut decode);
            if let Some(msg) = data.pointer("/choices/0/message") {
                if let Some(r) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
                    reasoning.push_str(r);
                    let _ = tx.send(UiEvent::Delta { generation, kind: "reasoning", text: r.to_string() });
                }
                if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                    content.push_str(c);
                    let _ = tx.send(UiEvent::Delta { generation, kind: "content", text: c.to_string() });
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (i, tc) in tcs.iter().enumerate() {
                        let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let fnv = tc.get("function");
                        let name = fnv.and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let args = fnv.and_then(|f| f.get("arguments")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                        tool_calls.insert(i as u64, (id, name, args));
                    }
                }
            }
        } else {
            let reader = BufReader::new(resp.body_mut().as_reader());
            for line in reader.lines() {
                let Ok(raw) = line else { break };
                let line = raw.trim();
                if !line.starts_with("data:") { continue; }
                let payload = line[5..].trim();
                if payload == "[DONE]" { break; }
                let Ok(data) = serde_json::from_str::<Value>(payload) else { continue };
                if let Some(err) = data.get("error") {
                    return Err(err.get("message").and_then(|m| m.as_str()).map(|s| s.to_string()).unwrap_or_else(|| err.to_string()));
                }
                ingest_meta(&data, &mut usage_prompt, &mut usage_completion, &mut prefill, &mut decode);
                if let Some(ch) = data.pointer("/choices/0") {
                    if let Some(delta) = ch.get("delta") {
                        let rc = delta.get("reasoning_content").or_else(|| delta.get("reasoning"));
                        if let Some(r) = rc.and_then(|v| v.as_str()) {
                            if !r.is_empty() {
                                reasoning.push_str(r);
                                let _ = tx.send(UiEvent::Delta { generation, kind: "reasoning", text: r.to_string() });
                            }
                        }
                        match delta.get("content") {
                            Some(Value::String(c)) if !c.is_empty() => {
                                content.push_str(c);
                                let _ = tx.send(UiEvent::Delta { generation, kind: "content", text: c.clone() });
                            }
                            Some(Value::Array(parts)) => {
                                for part in parts {
                                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                        content.push_str(t);
                                        let _ = tx.send(UiEvent::Delta { generation, kind: "content", text: t.to_string() });
                                    }
                                }
                            }
                            _ => {}
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                                let entry = tool_calls.entry(idx).or_insert_with(|| (String::new(), String::new(), String::new()));
                                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) { if entry.0.is_empty() { entry.0 = id.to_string(); } }
                                if let Some(fnv) = tc.get("function") {
                                    if let Some(n) = fnv.get("name").and_then(|v| v.as_str()) { entry.1.push_str(n); }
                                    if let Some(a) = fnv.get("arguments").and_then(|v| v.as_str()) { entry.2.push_str(a); }
                                }
                            }
                        }
                    }
                }
            }
        }
        if usage_prompt > 0 || usage_completion > 0 {
            let _ = tx.send(UiEvent::Usage { generation, prompt: usage_prompt, completion: usage_completion, prefill, decode });
        }
        if !tool_calls.is_empty() {
            let mut ordered: Vec<(u64, (String, String, String))> = tool_calls.into_iter().collect();
            ordered.sort_by_key(|(i, _)| *i);
            let tc_json: Vec<Value> = ordered.iter().enumerate().map(|(pos, (_, (id, name, args)))| {
                let id = if id.is_empty() { format!("call_{step}_{pos}") } else { id.clone() };
                json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})
            }).collect();
            let mut assistant_msg = json!({"role": "assistant", "content": if content.is_empty() { Value::Null } else { json!(content) }, "tool_calls": tc_json});
            if !reasoning.is_empty() { assistant_msg["reasoning_content"] = json!(reasoning); }
            history.push(assistant_msg);
            let _ = tx.send(UiEvent::AssistantFinal { generation, content: content.clone(), reasoning: reasoning.clone(), final_answer: false });
            for (pos, (_, (id, name, raw_args))) in ordered.into_iter().enumerate() {
                let id = if id.is_empty() { format!("call_{step}_{pos}") } else { id };
                let _ = tx.send(UiEvent::ToolStart { generation, name: name.clone(), args: raw_args.clone() });
                let parsed: Result<Value, String> = if raw_args.trim().is_empty() { Ok(json!({})) } else { serde_json::from_str(&raw_args).map_err(|e| format!("ERROR: invalid JSON arguments: {e}")) };
                let output = match parsed {
                    Err(e) => (e, false),
                    Ok(args) => {
                        if tools::needs_permission(&cfg.permission_mode, &name) {
                            if !ask_permission(&tx, generation, &name, &raw_args) {
                                ("Permission denied by the user.".to_string(), false)
                            } else {
                                tools::execute_tool(&cwd, &name, &args, &skills)
                            }
                        } else {
                            tools::execute_tool(&cwd, &name, &args, &skills)
                        }
                    }
                };
                let _ = tx.send(UiEvent::ToolResult { generation, name: name.clone(), output: output.0.clone(), ok: output.1 });
                history.push(json!({"role": "tool", "tool_call_id": id, "content": output.0}));
            }
            continue;
        }
        history.push(json!({"role": "assistant", "content": content}));
        let _ = tx.send(UiEvent::AssistantFinal { generation, content, reasoning, final_answer: true });
        let _ = tx.send(UiEvent::Done { generation, history });
        return Ok(());
    }
    Err("tool loop reached maximum steps".into())
}

fn ingest_meta(data: &Value, prompt: &mut u32, completion: &mut u32, prefill: &mut Option<f64>, decode: &mut Option<f64>) {
    if let Some(u) = data.get("usage") {
        if let Some(v) = u.get("prompt_tokens").and_then(|v| v.as_u64()) { *prompt = v as u32; }
        if let Some(v) = u.get("completion_tokens").and_then(|v| v.as_u64()) { *completion = v as u32; }
    }
    if let Some(t) = data.get("timings") {
        if let Some(v) = t.get("prompt_per_second").and_then(|v| v.as_f64()) { *prefill = Some(v); }
        if let Some(v) = t.get("predicted_per_second").and_then(|v| v.as_f64()) { *decode = Some(v); }
    }
}
