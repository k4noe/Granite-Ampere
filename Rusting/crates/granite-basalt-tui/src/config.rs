//! Config, paths and themes compatible with `tui/granite_basalt_tui.py`.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const APP_NAME: &str = "Granite-Basalt";
pub const APP_VERSION: &str = "0.1.0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provider {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_price: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_price: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub theme: String,
    pub providers: Vec<Provider>,
    pub reasoning_effort: String,
    pub max_tokens: u32,
    pub temperature: f64,
    pub last_model_dir: String,
    pub local_model_args: Vec<String>,
    pub permission_mode: String,
    pub agent: String,
    pub pricing: serde_json::Value,
    pub max_active_tokens: u32,
    pub preserve_recent_messages: u32,
    pub memory_inject: bool,
    pub memory_results: u32,
    pub auto_compact: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            theme: String::new(),
            providers: Vec::new(),
            reasoning_effort: "none".into(),
            max_tokens: 8192,
            temperature: 0.6,
            last_model_dir: String::new(),
            local_model_args: Vec::new(),
            permission_mode: "approve".into(),
            agent: "build".into(),
            pricing: serde_json::json!({}),
            max_active_tokens: 24000,
            preserve_recent_messages: 10,
            memory_inject: true,
            memory_results: 6,
            auto_compact: true,
        }
    }
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn config_dir() -> PathBuf {
    let dir = if let Some(h) = std::env::var_os("GRANITE_BASALT_HOME") {
        PathBuf::from(h)
    } else if cfg!(windows) {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join("AppData").join("Roaming"))
            .join("granite-basalt")
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join(".config"))
            .join("granite-basalt")
    };
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub fn cache_dir() -> PathBuf {
    let dir = if let Some(h) = std::env::var_os("GRANITE_BASALT_HOME") {
        PathBuf::from(h).join("cache")
    } else if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join("AppData").join("Local"))
            .join("granite-basalt")
            .join("cache")
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join(".cache"))
            .join("granite-basalt")
    };
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub const THEME_NAMES: [&str; 5] = [
    "Basalt Ember",
    "Magma Dusk",
    "Granite Tide",
    "Obsidian Moss",
    "Cobalt Quarry",
];

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: (u8, u8, u8),
    pub primary: (u8, u8, u8),
    pub secondary: (u8, u8, u8),
    pub accent: (u8, u8, u8),
    pub dim: (u8, u8, u8),
    pub border: (u8, u8, u8),
    pub user: (u8, u8, u8),
    pub assistant: (u8, u8, u8),
    pub tool: (u8, u8, u8),
    pub code: (u8, u8, u8),
    pub ok: (u8, u8, u8),
    pub warn: (u8, u8, u8),
    pub error: (u8, u8, u8),
    pub thinking: (u8, u8, u8),
}

pub fn palette(name: &str) -> Palette {
    match name {
        "Magma Dusk" => Palette {
            bg: (20, 14, 28), primary: (255, 112, 160), secondary: (255, 178, 92),
            accent: (202, 160, 255), dim: (146, 132, 158), border: (168, 80, 140),
            user: (255, 214, 228), assistant: (238, 230, 242), tool: (255, 190, 124),
            code: (255, 212, 168), ok: (152, 224, 166), warn: (255, 208, 110),
            error: (255, 118, 126), thinking: (176, 154, 188),
        },
        "Granite Tide" => Palette {
            bg: (14, 22, 28), primary: (84, 214, 255), secondary: (255, 158, 112),
            accent: (140, 238, 204), dim: (132, 150, 162), border: (64, 146, 178),
            user: (210, 240, 255), assistant: (230, 238, 242), tool: (255, 206, 146),
            code: (176, 236, 255), ok: (150, 232, 170), warn: (255, 212, 120),
            error: (255, 122, 132), thinking: (148, 172, 182),
        },
        "Obsidian Moss" => Palette {
            bg: (16, 22, 18), primary: (184, 232, 112), secondary: (255, 142, 178),
            accent: (240, 220, 132), dim: (136, 150, 138), border: (112, 156, 86),
            user: (230, 248, 206), assistant: (232, 238, 230), tool: (146, 220, 255),
            code: (224, 240, 170), ok: (158, 234, 150), warn: (255, 212, 120),
            error: (255, 126, 138), thinking: (150, 170, 150),
        },
        "Cobalt Quarry" => Palette {
            bg: (15, 18, 30), primary: (126, 164, 255), secondary: (255, 148, 210),
            accent: (112, 232, 222), dim: (140, 148, 176), border: (96, 116, 198),
            user: (218, 228, 255), assistant: (232, 236, 246), tool: (255, 204, 136),
            code: (178, 208, 255), ok: (146, 230, 178), warn: (255, 212, 120),
            error: (255, 124, 138), thinking: (158, 166, 196),
        },
        // Basalt Ember and fallback
        _ => Palette {
            bg: (24, 18, 18), primary: (255, 138, 76), secondary: (86, 214, 199),
            accent: (255, 196, 112), dim: (150, 132, 124), border: (194, 96, 58),
            user: (255, 224, 178), assistant: (236, 232, 226), tool: (134, 214, 255),
            code: (245, 196, 138), ok: (140, 220, 140), warn: (255, 205, 100),
            error: (255, 110, 110), thinking: (170, 150, 140),
        },
    }
}

pub fn load_config() -> AppConfig {
    let path = config_dir().join("config.json");
    let mut cfg = AppConfig::default();
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            let mut base = serde_json::to_value(&cfg).unwrap_or(serde_json::Value::Null);
            if let (Some(b), Some(o)) = (base.as_object_mut(), v.as_object()) {
                for (k, val) in o {
                    if b.contains_key(k) {
                        b.insert(k.clone(), val.clone());
                    }
                }
            }
            if let Ok(parsed) = serde_json::from_value::<AppConfig>(base) {
                cfg = parsed;
            }
        }
    }
    if !THEME_NAMES.contains(&cfg.theme.as_str()) {
        let idx = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as usize)
            .unwrap_or(0)
            % THEME_NAMES.len();
        cfg.theme = THEME_NAMES[idx].to_string();
        save_config(&cfg);
    }
    if !["ask", "approve", "auto", "full"].contains(&cfg.permission_mode.as_str()) {
        cfg.permission_mode = "approve".into();
    }
    if !["build", "plan", "ask"].contains(&cfg.agent.as_str()) {
        cfg.agent = "build".into();
    }
    cfg
}

pub fn save_config(cfg: &AppConfig) {
    let path = config_dir().join("config.json");
    let tmp = config_dir().join("config.tmp");
    if let Ok(text) = serde_json::to_string_pretty(cfg) {
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(tmp, path);
        }
    }
}

pub fn normalize_base(url: &str) -> String {
    let mut s = url.trim().trim_end_matches('/').to_string();
    if !s.is_empty() && !s.ends_with("/v1") && !s.contains("/v1/") {
        // leave custom paths alone when they look like an API root, else append /v1 only when no path
        if let Some(scheme) = s.find("://") {
            let rest = &s[scheme + 3..];
            if !rest.contains('/') {
                s.push_str("/v1");
            }
        }
    }
    s
}

pub fn is_local_base(base: &str) -> bool {
    let low = base.to_lowercase();
    low.starts_with("http://127.0.0.1")
        || low.starts_with("http://localhost")
        || low.starts_with("http://[::1]")
}

pub fn model_prices(cfg: &AppConfig, model: &str, base: &str) -> (f64, f64) {
    if model.is_empty() || is_local_base(base) {
        return (0.0, 0.0);
    }
    let m = model.to_lowercase();
    let target = normalize_base(base);
    for p in &cfg.providers {
        if let Some(i) = p.input_price {
            if normalize_base(&p.base_url) == target {
                return (i, p.output_price.unwrap_or(0.0));
            }
        }
    }
    if let Some(obj) = cfg.pricing.as_object() {
        for (key, val) in obj {
            if m.starts_with(&key.to_lowercase()) || m.contains(&key.to_lowercase()) {
                if let Some(a) = val.as_array() {
                    if a.len() >= 2 {
                        return (a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0));
                    }
                }
                if let Some(o) = val.as_object() {
                    return (
                        o.get("input").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        o.get("output").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    );
                }
            }
        }
    }
    for (prefix, pin, pout) in [
        ("gpt-4o-mini", 0.15, 0.60), ("gpt-4o", 2.50, 10.0), ("gpt-4.1-mini", 0.40, 1.60),
        ("gpt-4.1", 2.00, 8.00), ("gpt-5-mini", 0.25, 2.00), ("gpt-5", 1.25, 10.0),
        ("o4-mini", 1.10, 4.40), ("o3", 2.00, 8.00), ("o1", 15.0, 60.0),
        ("deepseek-chat", 0.27, 1.10), ("deepseek-reasoner", 0.55, 2.19), ("deepseek", 0.27, 1.10),
        ("claude-3-5-haiku", 0.80, 4.00), ("claude-haiku", 0.80, 4.00),
        ("claude-sonnet", 3.00, 15.0), ("claude-opus", 15.0, 75.0), ("claude", 3.00, 15.0),
        ("gemini-2.5-flash-lite", 0.10, 0.40), ("gemini-2.5-flash", 0.30, 2.50), ("gemini", 0.30, 2.50),
        ("qwen", 0.20, 0.60), ("llama", 0.20, 0.20), ("mistral", 0.20, 0.60), ("grok", 2.00, 10.0),
    ] {
        if m.contains(prefix) {
            return (pin, pout);
        }
    }
    (0.50, 1.50)
}

pub const COMMANDS: &[(&str, &str, &str)] = &[
    ("models", "", "Switch model: browse local .basalt, auto local server, or online providers"),
    ("agents", "", "Switch agent (Build, Plan, Ask)"),
    ("connect", "", "Connect an integration (OpenAI, OpenRouter, DeepSeek, Ollama, LM Studio, custom URL)"),
    ("permissions", "", "Permission mode: Ask for approval, Approve for me, Run automatically, Full access"),
    ("cd", "<path>", "Change working directory"),
    ("provider", "<add|list|remove ...>", "Manage online OpenAI-compatible providers"),
    ("theme", "[name|random]", "Change the Granite-Basalt color theme"),
    ("think", "<none|low|medium|high>", "Set reasoning effort"),
    ("max-tokens", "<N>", "Set maximum output tokens"),
    ("image", "<path|clear>", "Attach an image to the next message"),
    ("skills", "", "List available skills"),
    ("skill", "<name>", "Load and show a skill's instructions"),
    ("copy", "", "Copy the last final answer as raw Markdown"),
    ("copy-fence", "", "Copy the last final answer inside a fenced code block"),
    ("new", "", "Start a new conversation in this tab"),
    ("clear", "", "Clear the conversation and screen"),
    ("compact", "", "Compact the conversation context"),
    ("memory", "[query]", "Inspect or search session memory"),
    ("context", "", "Inspect active context usage"),
    ("init", "", "Ask the agent to create an AGENTS.md guide for this project"),
    ("review", "[commit|branch|pr]", "Ask the agent to review current git changes"),
    ("stats", "", "Show session tokens, speed, cost, model, agent and permission mode"),
    ("settings", "", "Open settings: theme, agent, permission mode"),
    ("help", "", "Show all commands and keyboard shortcuts"),
    ("quit", "", "Exit Granite-Basalt"),
];

pub fn command_suggestions(text: &str) -> Vec<(&'static str, &'static str, &'static str)> {
    if !text.starts_with('/') || text.contains(' ') {
        return Vec::new();
    }
    let q = text[1..].to_lowercase();
    let mut ranked: Vec<(u8, &'static str, &'static str, &'static str)> = Vec::new();
    for &(name, args, desc) in COMMANDS {
        let score = if q.is_empty() {
            0
        } else if name.starts_with(&q) {
            1
        } else if name.contains(&q) {
            3
        } else if desc.to_lowercase().contains(&q) {
            4
        } else {
            continue;
        };
        ranked.push((score, name, args, desc));
    }
    ranked.sort_by_key(|r| (r.0, r.1));
    ranked.into_iter().map(|r| (r.1, r.2, r.3)).collect()
}
