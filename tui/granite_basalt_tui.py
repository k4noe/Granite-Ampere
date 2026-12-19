#!/usr/bin/env python3
"""Granite-Basalt TUI - a modern terminal coding agent for Granite-Ampere.

Standard library only (no third-party Python packages, no Node.js).
The Rust port lives in Phase A2; this file implements the complete Phase A
interface so `basalt.exe --ui` works on a stock Python 3.10+ installation.
"""
from __future__ import annotations

import argparse
import base64
import fnmatch
import glob as globlib
import html
import ipaddress
import json
import mimetypes
import os
import queue
import random
import re
import select
import shutil
import socket
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "Granite-Basalt"
APP_VERSION = "0.1.0"
IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0
RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
ITALIC = "\x1b[3m"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# ---------------------------------------------------------------------------
# Themes: random palette per install, persisted in config. Different family
# from OpenCode's default blue/gray: warm basalt/magma/copper/teal palettes.
# ---------------------------------------------------------------------------
THEMES = {
    "Basalt Ember": {
        "bg": (24, 18, 18), "primary": (255, 138, 76), "secondary": (86, 214, 199),
        "accent": (255, 196, 112), "dim": (150, 132, 124), "border": (194, 96, 58),
        "user": (255, 224, 178), "assistant": (236, 232, 226), "tool": (134, 214, 255),
        "code": (245, 196, 138), "ok": (140, 220, 140), "warn": (255, 205, 100),
        "error": (255, 110, 110), "thinking": (170, 150, 140),
    },
    "Magma Dusk": {
        "bg": (20, 14, 28), "primary": (255, 112, 160), "secondary": (255, 178, 92),
        "accent": (202, 160, 255), "dim": (146, 132, 158), "border": (168, 80, 140),
        "user": (255, 214, 228), "assistant": (238, 230, 242), "tool": (255, 190, 124),
        "code": (255, 212, 168), "ok": (152, 224, 166), "warn": (255, 208, 110),
        "error": (255, 118, 126), "thinking": (176, 154, 188),
    },
    "Granite Tide": {
        "bg": (14, 22, 28), "primary": (84, 214, 255), "secondary": (255, 158, 112),
        "accent": (140, 238, 204), "dim": (132, 150, 162), "border": (64, 146, 178),
        "user": (210, 240, 255), "assistant": (230, 238, 242), "tool": (255, 206, 146),
        "code": (176, 236, 255), "ok": (150, 232, 170), "warn": (255, 212, 120),
        "error": (255, 122, 132), "thinking": (148, 172, 182),
    },
    "Obsidian Moss": {
        "bg": (16, 22, 18), "primary": (184, 232, 112), "secondary": (255, 142, 178),
        "accent": (240, 220, 132), "dim": (136, 150, 138), "border": (112, 156, 86),
        "user": (230, 248, 206), "assistant": (232, 238, 230), "tool": (146, 220, 255),
        "code": (224, 240, 170), "ok": (158, 234, 150), "warn": (255, 212, 120),
        "error": (255, 126, 138), "thinking": (150, 170, 150),
    },
    "Cobalt Quarry": {
        "bg": (15, 18, 30), "primary": (126, 164, 255), "secondary": (255, 148, 210),
        "accent": (112, 232, 222), "dim": (140, 148, 176), "border": (96, 116, 198),
        "user": (218, 228, 255), "assistant": (232, 236, 246), "tool": (255, 204, 136),
        "code": (178, 208, 255), "ok": (146, 230, 178), "warn": (255, 212, 120),
        "error": (255, 124, 138), "thinking": (158, 166, 196),
    },
}
THEME_NAMES = list(THEMES)


def rgb_fg(rgb) -> str:
    return f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m"


def rgb_bg(rgb) -> str:
    return f"\x1b[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m"


def contrast_fg(bg) -> tuple[int, int, int]:
    lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
    return (18, 16, 16) if lum > 150 else (244, 240, 236)


class Theme:
    def __init__(self, name: str | None = None):
        self.name = name if name in THEMES else random.choice(THEME_NAMES)
        self.c = THEMES[self.name]
        self.primary = rgb_fg(self.c["primary"])
        self.secondary = rgb_fg(self.c["secondary"])
        self.accent = rgb_fg(self.c["accent"])
        self.dim = rgb_fg(self.c["dim"])
        self.border = rgb_fg(self.c["border"])
        self.user = rgb_fg(self.c["user"])
        self.assistant = rgb_fg(self.c["assistant"])
        self.tool = rgb_fg(self.c["tool"])
        self.code = rgb_fg(self.c["code"])
        self.ok = rgb_fg(self.c["ok"])
        self.warn = rgb_fg(self.c["warn"])
        self.error = rgb_fg(self.c["error"])
        self.thinking = rgb_fg(self.c["thinking"])
        self.bar = rgb_bg(self.c["bg"]) + rgb_fg(contrast_fg(self.c["bg"]))
        self.bar_dim = rgb_bg(self.c["bg"]) + rgb_fg(self.c["dim"])
        # Prompt input box: a noticeably lighter surface than the transcript background.
        ib = tuple(min(255, c + 26) for c in self.c["bg"])
        self.input_bg = rgb_bg(ib)
        self.input_fg = rgb_fg(contrast_fg(ib))
        self.input_dim = rgb_bg(ib) + rgb_fg(self.c["dim"])
        self.input_border = rgb_fg(self.c["primary"])
        self.input_marker = rgb_bg(ib) + BOLD + rgb_fg(self.c["ok"])
        self.input_reset = RESET + rgb_fg(contrast_fg(ib))
        # Command palette / dropdown surface: brighter than the transcript with a visible border.
        mn = tuple(min(255, c + 24) for c in self.c["bg"])
        self.menu_bg = rgb_bg(mn)
        self.menu_fg = rgb_fg(contrast_fg(mn))
        self.menu_dim = rgb_bg(mn) + rgb_fg(self.c["dim"])
        self.menu_border = rgb_fg(self.c["primary"])
        sel = tuple(int(0.42 * p + 0.58 * b + 14) for p, b in zip(self.c["primary"], self.c["bg"]))
        sel = tuple(min(255, x) for x in sel)
        self.menu_sel_bg = rgb_bg(sel)
        self.menu_sel_fg = BOLD + rgb_fg(contrast_fg(sel))
        self.menu_sel_dim = rgb_bg(sel) + rgb_fg(contrast_fg(sel))
        # Markdown/assistant content surface: slightly different from the transcript background.
        mb = tuple(min(255, c + 9) for c in self.c["bg"])
        mb = (mb[0], min(255, mb[1] + 4), min(255, mb[2] + 10))
        self.md_bg = rgb_bg(mb)
        self.md_fg = rgb_fg(contrast_fg(mb))
        self.md_dim = rgb_fg(self.c["dim"])
        self.md_accent = rgb_fg(self.c["accent"])
        self.md_code = rgb_fg(self.c["code"])
        self.md_ok = rgb_fg(self.c["ok"])
        # Blinking thick blue block cursor drawn inside the input box.
        self.cursor_bg = rgb_bg((46, 132, 235))
        self.cursor_fg = BOLD + rgb_fg((255, 255, 255))
        # Inline paste chips (long clipboard text / pasted images): orange box with dark text.
        self.paste_bg = rgb_bg((236, 140, 48))
        self.paste_fg = BOLD + rgb_fg((30, 18, 8))
        self.paste_sel_bg = rgb_bg((255, 176, 92))
        self.paste_sel_fg = BOLD + rgb_fg((26, 14, 6))


# ---------------------------------------------------------------------------
# Config / paths
# ---------------------------------------------------------------------------
def home_dir() -> Path:
    return Path(os.path.expanduser("~"))


def config_dir() -> Path:
    env = os.environ.get("GRANITE_BASALT_HOME")
    if env:
        p = Path(env)
    elif IS_WINDOWS:
        p = Path(os.environ.get("APPDATA") or (home_dir() / "AppData" / "Roaming")) / "granite-basalt"
    else:
        p = Path(os.environ.get("XDG_CONFIG_HOME") or (home_dir() / ".config")) / "granite-basalt"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    env = os.environ.get("GRANITE_BASALT_HOME")
    if env:
        p = Path(env) / "cache"
    elif IS_WINDOWS:
        p = Path(os.environ.get("LOCALAPPDATA") or (home_dir() / "AppData" / "Local")) / "granite-basalt" / "cache"
    else:
        p = Path(os.environ.get("XDG_CACHE_HOME") or (home_dir() / ".cache")) / "granite-basalt"
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_config() -> dict:
    return {
        "theme": None,
        "providers": [],
        "reasoning_effort": "none",
        "max_tokens": 8192,
        "temperature": 0.6,
        "last_model_dir": "",
        "local_model_args": [],
        "permission_mode": "approve",
        "agent": "build",
        "pricing": {},
        # Infinite context (host-side active context + session-scoped in-memory store)
        "max_active_tokens": 24000,
        "preserve_recent_messages": 10,
        "memory_inject": True,
        "memory_results": 6,
        "auto_compact": True,
    }


AGENTS = [
    {"id": "build", "name": "Build", "description": "Default coding agent: read, edit, run commands, browse the web and use skills"},
    {"id": "plan", "name": "Plan", "description": "Read-only planning agent: inspect files, search, browse and load skills (no edits or shell)"},
    {"id": "ask", "name": "Ask", "description": "Answer questions directly without using tools"},
]

PERMISSION_MODES = [
    {"id": "ask", "name": "Ask for approval", "description": "Ask before using tools or the internet"},
    {"id": "approve", "name": "Approve for me", "description": "Only ask for actions that look risky (file edits and shell commands)"},
    {"id": "auto", "name": "Run automatically", "description": "Never ask; tools run automatically inside the workspace"},
    {"id": "full", "name": "Full access", "description": "Never ask; full access to your computer (no sandbox, any path or command)"},
]

CONNECT_PRESETS = [
    {"name": "OpenAI", "base_url": "https://api.openai.com/v1", "needs_key": True},
    {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "needs_key": True},
    {"name": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "needs_key": True},
    {"name": "Ollama (local)", "base_url": "http://127.0.0.1:11434/v1", "needs_key": False},
    {"name": "LM Studio (local)", "base_url": "http://127.0.0.1:1234/v1", "needs_key": False},
    {"name": "Custom OpenAI-compatible...", "base_url": "", "needs_key": False, "custom": True},
]

# Slash commands shown in the "/" autocomplete dropdown.  Names and intent follow
# OpenCode's command set where they apply to this local TUI.
COMMANDS = [
    {"name": "models", "aliases": ["model"], "args": "", "desc": "Switch model: browse local .basalt, auto local server, or online providers"},
    {"name": "agents", "aliases": ["agent"], "args": "", "desc": "Switch agent (Build, Plan, Ask)"},
    {"name": "connect", "aliases": [], "args": "", "desc": "Connect an integration (OpenAI, OpenRouter, DeepSeek, Ollama, LM Studio, custom URL)"},
    {"name": "permissions", "aliases": ["permission"], "args": "", "desc": "Permission mode: Ask for approval, Approve for me, or Run automatically"},
    {"name": "cd", "aliases": [], "args": "<path>", "desc": "Change working directory"},
    {"name": "provider", "aliases": [], "args": "<add|list|remove ...>", "desc": "Manage online OpenAI-compatible providers"},
    {"name": "theme", "aliases": [], "args": "[name|random]", "desc": "Change the Granite-Basalt color theme"},
    {"name": "think", "aliases": [], "args": "<none|low|medium|high>", "desc": "Set reasoning effort"},
    {"name": "max-tokens", "aliases": ["max"], "args": "<N>", "desc": "Set maximum output tokens"},
    {"name": "image", "aliases": [], "args": "<path|clear>", "desc": "Attach an image to the next message"},
    {"name": "skills", "aliases": [], "args": "", "desc": "List available skills"},
    {"name": "skill", "aliases": [], "args": "<name>", "desc": "Load and show a skill's instructions"},
    {"name": "copy", "aliases": [], "args": "", "desc": "Copy the last final answer as raw Markdown"},
    {"name": "copy-fence", "aliases": [], "args": "", "desc": "Copy the last final answer inside a fenced code block"},
    {"name": "new", "aliases": [], "args": "", "desc": "Start a new conversation in this tab"},
    {"name": "clear", "aliases": [], "args": "", "desc": "Clear the conversation and screen"},
    {"name": "compact", "aliases": [], "args": "", "desc": "Compact the conversation context (keep recent turns; originals stay in session memory)"},
    {"name": "memory", "aliases": ["memories"], "args": "[query]", "desc": "Inspect or search session memory (SQLite/FTS5, cleared on close)"},
    {"name": "context", "aliases": [], "args": "", "desc": "Inspect active context usage, memory DB and compaction status"},
    {"name": "init", "aliases": [], "args": "", "desc": "Ask the agent to create an AGENTS.md guide for this project"},
    {"name": "review", "aliases": [], "args": "[commit|branch|pr]", "desc": "Ask the agent to review current git changes"},
    {"name": "stats", "aliases": [], "args": "", "desc": "Show session tokens, speed, cost, model, agent and permission mode"},
    {"name": "settings", "aliases": [], "args": "", "desc": "Open settings: theme, agent, permission mode"},
    {"name": "help", "aliases": [], "args": "", "desc": "Show all commands and keyboard shortcuts"},
    {"name": "quit", "aliases": ["exit", "q"], "args": "", "desc": "Exit Granite-Basalt"},
]

COMMAND_BY_NAME: dict[str, dict] = {}
for _cmd in COMMANDS:
    COMMAND_BY_NAME[_cmd["name"]] = _cmd
    for _alias in _cmd.get("aliases") or []:
        COMMAND_BY_NAME[_alias] = _cmd

# Built-in rough USD-per-million-token prices for online models.  Local endpoints
# and models with a provider `input_price`/`output_price` override are exact.
DEFAULT_PRICES = [
    ("gpt-4o-mini", 0.15, 0.60), ("gpt-4o", 2.50, 10.0), ("gpt-4.1-mini", 0.40, 1.60),
    ("gpt-4.1", 2.00, 8.00), ("gpt-5-mini", 0.25, 2.00), ("gpt-5", 1.25, 10.0),
    ("o4-mini", 1.10, 4.40), ("o3", 2.00, 8.00), ("o1", 15.0, 60.0),
    ("deepseek-chat", 0.27, 1.10), ("deepseek-reasoner", 0.55, 2.19), ("deepseek", 0.27, 1.10),
    ("claude-3-5-haiku", 0.80, 4.00), ("claude-haiku", 0.80, 4.00),
    ("claude-sonnet", 3.00, 15.0), ("claude-opus", 15.0, 75.0), ("claude", 3.00, 15.0),
    ("gemini-2.5-flash-lite", 0.10, 0.40), ("gemini-2.5-flash", 0.30, 2.50), ("gemini", 0.30, 2.50),
    ("qwen", 0.20, 0.60), ("llama", 0.20, 0.20), ("mistral", 0.20, 0.60), ("grok", 2.00, 10.0),
]


def load_config() -> dict:
    path = config_dir() / "config.json"
    cfg = default_config()
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
    except Exception:
        pass
    if cfg.get("theme") not in THEMES:
        cfg["theme"] = random.choice(THEME_NAMES)
        save_config(cfg)
    if not isinstance(cfg.get("providers"), list):
        cfg["providers"] = []
    if cfg.get("permission_mode") not in ("ask", "approve", "auto", "full"):
        cfg["permission_mode"] = "approve"
    if cfg.get("agent") not in ("build", "plan", "ask"):
        cfg["agent"] = "build"
    return cfg


def save_config(cfg: dict) -> None:
    try:
        path = config_dir() / "config.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def sessions_dir() -> Path:
    p = config_dir() / "sessions"
    p.mkdir(parents=True, exist_ok=True)
    return p


def find_engine() -> str | None:
    env = os.environ.get("GRANITE_BASALT_ENGINE")
    if env and Path(env).is_file():
        return env
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "bin" / "basalt.exe",
        here.parent / "bin" / "basalt",
        here / "basalt.exe",
        here / "basalt",
        Path.cwd() / "bin" / "basalt.exe",
        Path.cwd() / "bin" / "basalt",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return shutil.which("basalt.exe") or shutil.which("basalt")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def vis_len(s: str) -> int:
    return len(strip_ansi(s))


def clip_plain(s: str, width: int) -> str:
    if width <= 0:
        return ""
    return s if len(s) <= width else s[: max(0, width - 1)] + "…"


def hard_wrap(line: str, width: int) -> list[str]:
    if width <= 0:
        return [line]
    line = line.expandtabs(4)
    if line == "":
        return [""]
    return [line[i : i + width] for i in range(0, len(line), width)]


def word_wrap(text: str, width: int, prefix: str = "", subsequent: str | None = None) -> list[str]:
    if width <= 0:
        return [text]
    if subsequent is None:
        subsequent = prefix
    out: list[str] = []
    for raw in text.split("\n"):
        if raw == "":
            out.append("")
            continue
        if raw[:1].isspace():
            out.extend(subsequent + x for x in hard_wrap(raw, max(4, width - len(subsequent))))
            continue
        wrapped = textwrap.wrap(
            raw, width=max(4, width - len(prefix)), replace_whitespace=False,
            drop_whitespace=False, break_long_words=True, break_on_hyphens=False,
        ) or [""]
        out.append(prefix + wrapped[0])
        for cont in wrapped[1:]:
            out.append(subsequent + cont)
    return out


def word_left_index(text: str, cursor: int) -> int:
    i = max(0, min(cursor, len(text)))
    while i > 0 and text[i - 1].isspace():
        i -= 1
    while i > 0 and not text[i - 1].isspace():
        i -= 1
    return i


def word_right_index(text: str, cursor: int) -> int:
    i = max(0, min(cursor, len(text)))
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    while i < n and not text[i].isspace():
        i += 1
    return i


def wrap_input_with_cursor(text: str, width: int, cursor: int) -> tuple[list[str], int, int]:
    """Wrap the multi-line prompt into display lines and return the cursor's (line, col)."""
    width = max(4, width)
    cursor = max(0, min(cursor, len(text)))
    lines: list[str] = [""]
    line = 0
    col = 0
    cur_line = cur_col = None
    for idx, ch in enumerate(text):
        if idx == cursor:
            cur_line, cur_col = line, col
        if ch == "\n":
            line += 1
            lines.append("")
            col = 0
            continue
        if col >= width:
            line += 1
            lines.append("")
            col = 0
        lines[line] += ch
        col += 1
    if cursor >= len(text):
        if col >= width:
            line += 1
            lines.append("")
            col = 0
        cur_line, cur_col = line, col
    if cur_line is None:
        cur_line, cur_col = line, col
    return lines, cur_line, cur_col


def layout_input(text: str, width: int, cursor: int, tok_width=None) -> tuple[list[dict], int, int]:
    """Lay out the prompt in fixed-width cells.

    Inline paste chips are single characters in `text` whose display width is
    returned by `tok_width(ch)` (> 1).  Each row records its entries
    (char index, char, x column, cell width), so a mouse click at (row, col) can
    be mapped back to the exact character index in `text`.
    """
    width = max(4, width)
    cursor = max(0, min(cursor, len(text)))
    rows: list[dict] = [{"entries": [], "newline_idx": None, "start_idx": 0}]
    line = 0
    col = 0
    pos: dict[int, tuple[int, int, int]] = {}
    for idx, ch in enumerate(text):
        if ch == "\n":
            rows[line]["newline_idx"] = idx
            pos[idx] = (line, col, 0)
            line += 1
            rows.append({"entries": [], "newline_idx": None, "start_idx": idx + 1})
            col = 0
            continue
        w = int(tok_width(ch)) if tok_width is not None else 1
        w = max(1, w)
        if col + w > width and col > 0:
            line += 1
            rows.append({"entries": [], "newline_idx": None, "start_idx": idx})
            col = 0
        rows[line]["entries"].append((idx, ch, col, w))
        pos[idx] = (line, col, w)
        col += w
    if cursor >= len(text):
        if col >= width:
            line += 1
            rows.append({"entries": [], "newline_idx": None, "start_idx": len(text)})
            col = 0
        cur_line, cur_col = line, col
    else:
        cur_line, cur_col, _ = pos.get(cursor, (line, col, 1))
        cur_line = max(0, min(cur_line, len(rows) - 1))
        cur_col = max(0, min(cur_col, width - 1))
    return rows, cur_line, cur_col


def row_end_index(row: dict) -> int:
    """Character index where the cursor lands when clicking past the end of a row."""
    if row.get("newline_idx") is not None:
        return int(row["newline_idx"])
    entries = row.get("entries") or []
    if entries:
        return int(entries[-1][0]) + 1
    return int(row.get("start_idx", 0))


# ---------------------------------------------------------------------------
# Transcript items
# ---------------------------------------------------------------------------
@dataclass
class Item:
    kind: str  # user, assistant, tool, info, error, system
    title: str = ""
    content: str = ""
    reasoning: str = ""
    final: bool = False
    tool_name: str = ""
    tool_ok: bool = True
    pending: bool = False
    meta: str = ""


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
@dataclass
class Skill:
    name: str
    description: str
    path: Path
    content: str


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            meta = {}
            for line in parts[1].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"').strip("'")
            return meta, parts[2].lstrip("\n")
    return {}, text


def discover_skills(cwd: Path) -> list[Skill]:
    roots = [
        cwd / ".granite-basalt" / "skills",
        cwd / ".granite" / "skills",
        cwd / ".claude" / "skills",
        cwd / ".opencode" / "skills",
        config_dir() / "skills",
        home_dir() / ".config" / "granite-basalt" / "skills",
        home_dir() / ".claude" / "skills",
    ]
    found: dict[str, Skill] = {}
    for root in roots:
        try:
            if not root.is_dir():
                continue
            for md in sorted(root.glob("*/SKILL.md")) + sorted(root.glob("*.md")):
                try:
                    raw = md.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                meta, body = parse_frontmatter(raw)
                name = meta.get("name") or (md.parent.name if md.name == "SKILL.md" else md.stem)
                if name in found:
                    continue
                found[name] = Skill(name=name, description=meta.get("description", ""), path=md, content=body)
        except Exception:
            continue
    return list(found.values())


# ---------------------------------------------------------------------------
# Session-scoped memory (host-side infinite context): in-memory SQLite + FTS5, stdlib only
# ---------------------------------------------------------------------------
class MemoryStore:
    """Stores original messages and compaction summaries forever; retrieval uses FTS5
    (fallback LIKE).  KV cache / model attention stays the inference engine's job."""

    def __init__(self, path: Path | str | None = None):
        # Session-only memory: each TUI window/tab gets its own in-memory SQLite database, and closing it
        # (or the whole UI) discards all memory.  Nothing is restored from a previous launch.
        self.path = ":memory:"
        self.lock = threading.Lock()
        self.fts = False
        try:
            self.conn = sqlite3.connect(":memory:", timeout=5.0, check_same_thread=False)
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS memories ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, conversation TEXT, role TEXT, content TEXT, created REAL)")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_conv ON memories(conversation)")
            try:
                self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(content)")
                self.fts = True
            except Exception:
                self.fts = False
            self.conn.commit()
        except Exception:
            self.conn = None

    def add(self, conversation: str, role: str, content: str):
        content = (content or "").strip()
        if not content or self.conn is None:
            return
        if len(content) > 20000:
            content = content[:20000] + "\n...[truncated]"
        try:
            with self.lock:
                cur = self.conn.execute(
                    "INSERT INTO memories(conversation, role, content, created) VALUES(?,?,?,?)",
                    (conversation or "", role, content, time.time()))
                if self.fts:
                    self.conn.execute("INSERT INTO memories_fts(rowid, content) VALUES(?,?)", (cur.lastrowid, content))
                self.conn.commit()
        except Exception:
            pass

    def _tokens(self, query: str) -> list[str]:
        words = re.findall(r"[\w\u00c0-\u024f]{3,}", (query or "").lower(), flags=re.UNICODE)
        seen, out = set(), []
        for w in words:
            if w not in seen:
                seen.add(w)
                out.append(w)
            if len(out) >= 12:
                break
        return out

    def search(self, query: str, limit: int = 6) -> list[dict]:
        if self.conn is None:
            return []
        toks = self._tokens(query)
        if not toks:
            return []
        rows = []
        try:
            with self.lock:
                if self.fts:
                    fts_q = " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)
                    cur = self.conn.execute(
                        "SELECT m.role, m.content, m.created, m.conversation FROM memories_fts f "
                        "JOIN memories m ON m.id = f.rowid WHERE memories_fts MATCH ? "
                        "ORDER BY bm25(memories_fts) LIMIT ?", (fts_q, int(limit)))
                    rows = cur.fetchall()
                if not rows:
                    like = " OR ".join(["lower(content) LIKE ?"] * len(toks))
                    cur = self.conn.execute(
                        f"SELECT role, content, created, conversation FROM memories WHERE {like} "
                        "ORDER BY created DESC LIMIT ?", [f"%{t}%" for t in toks] + [int(limit)])
                    rows = cur.fetchall()
        except Exception:
            try:
                with self.lock:
                    like = " OR ".join(["lower(content) LIKE ?"] * len(toks))
                    rows = self.conn.execute(
                        f"SELECT role, content, created, conversation FROM memories WHERE {like} "
                        "ORDER BY created DESC LIMIT ?", [f"%{t}%" for t in toks] + [int(limit)]).fetchall()
            except Exception:
                rows = []
        return [{"role": r[0], "content": r[1], "created": r[2], "conversation": r[3]} for r in rows]

    def latest(self, limit: int = 10) -> list[dict]:
        if self.conn is None:
            return []
        try:
            with self.lock:
                rows = self.conn.execute(
                    "SELECT role, content, created FROM memories ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [{"role": r[0], "content": r[1], "created": r[2]} for r in rows]
        except Exception:
            return []

    def stats(self) -> dict:
        if self.conn is None:
            return {"count": 0, "conversations": 0, "fts": False, "path": "session memory (in-memory; cleared on close)"}
        try:
            with self.lock:
                count = self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                convs = self.conn.execute("SELECT COUNT(DISTINCT conversation) FROM memories").fetchone()[0]
            return {"count": int(count), "conversations": int(convs), "fts": self.fts, "path": "session memory (in-memory; cleared on close)"}
        except Exception:
            return {"count": 0, "conversations": 0, "fts": self.fts, "path": "session memory (in-memory; cleared on close)"}

    def format_context_block(self, hits: list[dict]) -> str:
        if not hits:
            return ""
        lines = ["Relevant long-term memory from previous conversations "
                 "(retrieved by keyword search; use only if relevant, and prefer current workspace files):"]
        for h in hits:
            content = " ".join(str(h["content"]).split())
            if len(content) > 420:
                content = content[:420] + "…"
            age = time.strftime("%Y-%m-%d", time.localtime(h.get("created") or time.time()))
            lines.append(f"- [{h.get('role', '?')} · {age}] {content}")
        return "\n".join(lines) + "\n"

    def context_block(self, query: str, limit: int = 6) -> str:
        return self.format_context_block(self.search(query, limit))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def normalize_base(url: str) -> str:
    url = url.strip().rstrip("/")
    if not re.match(r"^https?://", url, re.I):
        url = "http://" + url
    if not url.endswith("/v1"):
        parsed = urllib.parse.urlsplit(url)
        if parsed.path in ("", "/"):
            url = url + "/v1"
    return url


def http_headers(api_key: str = "", accept: str = "application/json") -> dict:
    h = {"Accept": accept, "User-Agent": f"{APP_NAME}/{APP_VERSION}"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def http_json(url: str, method: str = "GET", obj=None, api_key: str = "", timeout: float = 10.0):
    data = None if obj is None else json.dumps(obj).encode("utf-8")
    h = http_headers(api_key)
    if data is not None:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8", "replace"))


def fetch_model_ids(base_url: str, api_key: str = "", timeout: float = 4.0) -> list[str]:
    data = http_json(base_url.rstrip("/") + "/models", api_key=api_key, timeout=timeout)
    out = []
    for entry in data.get("data") or data.get("models") or []:
        if isinstance(entry, dict) and entry.get("id"):
            out.append(str(entry["id"]))
        elif isinstance(entry, str):
            out.append(entry)
    # preserve order, remove duplicates
    seen = set()
    uniq = []
    for m in out:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def read_sse_response(resp, cancel_event, on_delta, on_tool_delta, on_finish_reason, on_meta=None, on_progress=None):
    """Read an OpenAI chat/completions SSE response.  Returns nothing; mutates
    tool call fragments via callbacks and forwards usage/timings via on_meta."""
    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "text/event-stream" not in content_type:
        raw = resp.read().decode("utf-8", "replace")
        try:
            data = json.loads(raw)
        except Exception:
            raise RuntimeError(f"server returned non-JSON response: {raw[:300]}")
        if data.get("error"):
            raise RuntimeError(str(data["error"].get("message") if isinstance(data["error"], dict) else data["error"]))
        if on_meta is not None:
            on_meta(data.get("usage"), data.get("timings"))
        for ch in data.get("choices") or []:
            msg = ch.get("message") or {}
            if msg.get("reasoning_content"):
                on_delta("reasoning", msg["reasoning_content"])
            if msg.get("content"):
                on_delta("content", msg["content"] if isinstance(msg["content"], str) else json.dumps(msg["content"]))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                on_tool_delta(tc.get("index", 0), tc.get("id") or "", fn.get("name") or "", fn.get("arguments") or "")
            on_finish_reason(ch.get("finish_reason") or "stop")
        return
    for raw_line in resp:
        if cancel_event is not None and cancel_event.is_set():
            break
        line = raw_line.decode("utf-8", "replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            data = json.loads(payload)
        except Exception:
            continue
        if data.get("error"):
            err = data["error"]
            raise RuntimeError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
        if on_meta is not None and (data.get("usage") is not None or data.get("timings") is not None):
            on_meta(data.get("usage"), data.get("timings"))
        if on_progress is not None and isinstance(data.get("prompt_progress"), dict):
            on_progress(data["prompt_progress"])
        for ch in data.get("choices") or []:
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content")
            if rc is None:
                rc = delta.get("reasoning")
            if isinstance(rc, str) and rc:
                on_delta("reasoning", rc)
            c = delta.get("content")
            if isinstance(c, str) and c:
                on_delta("content", c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        on_delta("content", part.get("text", ""))
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                fn = tc.get("function") or {}
                on_tool_delta(idx, tc.get("id") or "", fn.get("name") or "", fn.get("arguments") or "")
            if ch.get("finish_reason"):
                on_finish_reason(ch["finish_reason"])


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
MUTATING_TOOLS = {"write", "edit", "patch", "bash", "shell"}
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a text file. Returns numbered lines; optional offset/limit are line numbers.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
                "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file with the given content.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace the first occurrence of old_text with new_text in a file.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
                "required": ["path", "old_text", "new_text"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch",
            "description": "Apply a list of old_text/new_text replacements to one file.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "edits": {"type": "array", "items": {"type": "object", "properties": {
                    "old_text": {"type": "string"}, "new_text": {"type": "string"}},
                    "required": ["old_text", "new_text"]}}}, "required": ["path", "edits"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files by glob pattern, e.g. '**/*.py'. Returns paths sorted.",
            "parameters": {"type": "object", "properties": {
                "pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents with a regular expression, recursively.",
            "parameters": {"type": "object", "properties": {
                "pattern": {"type": "string"}, "path": {"type": "string"},
                "include": {"type": "string"}}, "required": ["pattern"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace and return stdout+stderr and exit code.",
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "webfetch",
            "description": "Fetch a URL (http/https) and return its text content (HTML converted to text).",
            "parameters": {"type": "object", "properties": {
                "url": {"type": "string"}, "format": {"type": "string"}}, "required": ["url"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "websearch",
            "description": "Search the web and return top results with titles, URLs and snippets.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Load a skill's full instructions by name. With no name, lists available skills.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
        },
    },
]


def resolve_path(cwd: str, p: str) -> Path:
    path = Path(os.path.expanduser(p))
    if not path.is_absolute():
        path = Path(cwd) / path
    return path


def tool_read(cwd: str, args: dict, skills: list[Skill]) -> str:
    path = resolve_path(cwd, str(args.get("path", "")))
    if not path.is_file():
        return f"ERROR: file not found: {path}"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as e:
        return f"ERROR: {e}"
    offset = max(1, int(args.get("offset") or 1))
    limit = int(args.get("limit") or 400)
    chunk = lines[offset - 1 : offset - 1 + limit]
    out = [f"{i + offset:6d}  {line}" for i, line in enumerate(chunk)]
    if len(lines) > offset - 1 + limit:
        out.append(f"... ({len(lines) - (offset - 1 + limit)} more lines)")
    return "\n".join(out)[:24000]


def tool_write(cwd: str, args: dict, skills: list[Skill]) -> str:
    path = resolve_path(cwd, str(args.get("path", "")))
    content = str(args.get("content", ""))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_edit(cwd: str, args: dict, skills: list[Skill]) -> str:
    path = resolve_path(cwd, str(args.get("path", "")))
    old = str(args.get("old_text", ""))
    new = str(args.get("new_text", ""))
    if not path.is_file():
        return f"ERROR: file not found: {path}"
    if not old:
        return "ERROR: old_text is empty"
    text = path.read_text(encoding="utf-8")
    if old not in text:
        return "ERROR: old_text not found in file"
    count = text.count(old)
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return f"Replaced 1 occurrence in {path} ({count} match(es) found)"


def tool_patch(cwd: str, args: dict, skills: list[Skill]) -> str:
    path = resolve_path(cwd, str(args.get("path", "")))
    edits = args.get("edits") or []
    if not path.is_file():
        return f"ERROR: file not found: {path}"
    text = path.read_text(encoding="utf-8")
    done = 0
    for i, ed in enumerate(edits):
        if not isinstance(ed, dict):
            return f"ERROR: edit {i} is not an object"
        old = str(ed.get("old_text", ""))
        new = str(ed.get("new_text", ""))
        if not old or old not in text:
            return f"ERROR: edit {i}: old_text not found (aborted); {done} edit(s) applied before failure not saved"
        text = text.replace(old, new, 1)
        done += 1
    path.write_text(text, encoding="utf-8")
    return f"Applied {done} edit(s) to {path}"


def tool_glob(cwd: str, args: dict, skills: list[Skill]) -> str:
    pattern = str(args.get("pattern", ""))
    base = Path(args.get("path") or cwd)
    if not base.is_absolute():
        base = Path(cwd) / base
    try:
        matches = sorted(globlib.glob(str(base / pattern), recursive=True))
    except Exception as e:
        return f"ERROR: {e}"
    files = [m for m in matches if os.path.isfile(m)]
    shown = files[:250]
    out = "\n".join(os.path.relpath(f, cwd) for f in shown)
    if len(files) > len(shown):
        out += f"\n... ({len(files) - len(shown)} more)"
    return out or "(no matches)"


def tool_grep(cwd: str, args: dict, skills: list[Skill]) -> str:
    pattern = str(args.get("pattern", ""))
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return f"ERROR: invalid regex: {e}"
    base = Path(args.get("path") or ".")
    if not base.is_absolute():
        base = Path(cwd) / base
    include = args.get("include")
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "target", ".idea", ".vscode"}
    results: list[str] = []
    files_scanned = 0
    if base.is_file():
        candidates = [base]
    else:
        candidates = []
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            for f in files:
                if include and not fnmatch.fnmatch(f, include):
                    continue
                candidates.append(Path(root) / f)
    for fp in candidates:
        files_scanned += 1
        if files_scanned > 4000 or len(results) >= 200:
            break
        try:
            raw = fp.read_bytes()
            if b"\x00" in raw[:1024]:
                continue
            for ln, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                if rx.search(line):
                    results.append(f"{os.path.relpath(fp, cwd)}:{ln}: {line[:240]}")
                    if len(results) >= 200:
                        break
        except Exception:
            continue
    out = "\n".join(results)
    if len(results) >= 200:
        out += "\n... (limit reached)"
    return out or "(no matches)"


def tool_bash(cwd: str, args: dict, skills: list[Skill]) -> str:
    command = str(args.get("command", ""))
    timeout = max(1, min(300, int(args.get("timeout") or 120)))
    try:
        proc = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
        out = (proc.stdout or "") + (("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or ""))
        out = out.strip()
        if len(out) > 24000:
            out = out[:24000] + "\n... (truncated)"
        return f"exit_code: {proc.returncode}\n{out}" if out else f"exit_code: {proc.returncode}"
    except subprocess.TimeoutExpired:
        return f"ERROR: command timed out after {timeout}s"
    except Exception as e:
        return f"ERROR: {e}"


def _block_private_url(url: str) -> str | None:
    try:
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https"):
            return "only http/https URLs are allowed"
        host = u.hostname or ""
        if not host:
            return "missing host"
        if host.lower() in ("localhost", "localhost.localdomain"):
            return "localhost URLs are blocked"
        try:
            infos = socket.getaddrinfo(host, u.port or (443 if u.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except Exception:
            return None
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return "private/local network URLs are blocked"
        return None
    except Exception:
        return None


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?i)</(p|div|li|h[1-6]|tr|section|article)>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def tool_webfetch(cwd: str, args: dict, skills: list[Skill]) -> str:
    url = str(args.get("url", "")).strip()
    if not url:
        return "ERROR: url is required"
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    err = _block_private_url(url)
    if err:
        return f"ERROR: {err}"
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Granite-Basalt/0.1",
            "Accept": "text/html,application/xhtml+xml,text/plain,*/*",
        })
        with urllib.request.urlopen(req, timeout=25) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read(2_000_000)
            charset = "utf-8"
            m = re.search(r"charset=([\w\-]+)", ctype)
            if m:
                charset = m.group(1)
            text = raw.decode(charset, "replace")
            if "html" in ctype or "<html" in text[:500].lower():
                text = html_to_text(text)
            return text[:24000] if text.strip() else "(empty response)"
    except urllib.error.HTTPError as e:
        return f"ERROR: HTTP {e.code} {e.reason}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_websearch(cwd: str, args: dict, skills: list[Skill]) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        return "ERROR: query is required"
    try:
        data = urllib.parse.urlencode({"q": query}).encode("utf-8")
        req = urllib.request.Request("https://html.duckduckgo.com/html/", data=data, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Granite-Basalt/0.1",
            "Content-Type": "application/x-www-form-urlencoded",
        })
        with urllib.request.urlopen(req, timeout=25) as resp:
            page = resp.read(2_000_000).decode("utf-8", "replace")
        results = []
        pattern = re.compile(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'(?:<a[^>]+class="result__snippet"[^>]*>(.*?)</a>)?', re.S | re.I)
        for m in pattern.finditer(page):
            href, title, snippet = m.groups()
            href = html.unescape(href)
            if href.startswith("//duckduckgo.com/l/"):
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit("https:" + href).query)
                href = qs.get("uddg", [href])[0]
            title = html_to_text(title)
            snippet = html_to_text(snippet or "")
            results.append(f"{len(results) + 1}. {title}\n   {href}\n   {snippet}")
            if len(results) >= 8:
                break
        return "\n".join(results) if results else "(no search results)"
    except Exception as e:
        return f"ERROR: {e}"


def tool_skill(cwd: str, args: dict, skills: list[Skill]) -> str:
    name = str(args.get("name") or "").strip()
    if not name:
        if not skills:
            return "(no skills installed)"
        return "\n".join(f"- {s.name}: {s.description}" for s in skills)
    for s in skills:
        if s.name.lower() == name.lower():
            return f"# Skill: {s.name}\n\n{s.content}"
    names = ", ".join(s.name for s in skills) or "(none)"
    return f"ERROR: skill '{name}' not found. Available: {names}"


def execute_tool(cwd: str, name: str, args: dict, skills: list[Skill]) -> tuple[str, bool]:
    fn = {
        "read": tool_read, "write": tool_write, "edit": tool_edit, "patch": tool_patch,
        "glob": tool_glob, "grep": tool_grep, "bash": tool_bash, "shell": tool_bash,
        "webfetch": tool_webfetch, "websearch": tool_websearch, "skill": tool_skill,
    }.get(name)
    if fn is None:
        return (f"ERROR: unknown tool '{name}'", False)
    try:
        out = fn(cwd, args, skills)
        return (out, not out.startswith("ERROR:"))
    except Exception as e:
        return (f"ERROR: {e}", False)


RISKY_TOOLS = {"write", "edit", "patch", "bash", "shell"}


def needs_permission(mode: str, tool_name: str) -> bool:
    if mode in ("auto", "full"):
        return False
    if mode == "ask":
        return True
    # "approve": only actions that look risky (file modifications and shell commands)
    return tool_name in RISKY_TOOLS


def tools_for_agent(agent_id: str) -> list[dict]:
    if agent_id == "ask":
        return []
    if agent_id == "plan":
        allowed = {"read", "glob", "grep", "webfetch", "websearch", "skill"}
        return [t for t in TOOL_SPECS if t["function"]["name"] in allowed]
    return TOOL_SPECS


def is_local_base(base_url: str | None) -> bool:
    if not base_url:
        return False
    host = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def model_prices(cfg: dict, model: str | None, base_url: str | None) -> tuple[float, float]:
    """USD per million input/output tokens.  Local endpoints are always free."""
    if not model or is_local_base(base_url):
        return (0.0, 0.0)
    m = model.lower()
    # Explicit per-provider prices (from /provider add ... input$ output$)
    try:
        target = normalize_base(base_url or "")
        for prov in cfg.get("providers") or []:
            if (isinstance(prov, dict) and prov.get("input_price") is not None
                    and normalize_base(str(prov.get("base_url") or "")) == target):
                return (float(prov["input_price"]), float(prov.get("output_price", 0.0)))
    except Exception:
        pass
    pricing = cfg.get("pricing") or {}
    if isinstance(pricing, dict):
        for key, val in pricing.items():
            if m.startswith(str(key).lower()) or str(key).lower() in m:
                try:
                    if isinstance(val, dict):
                        return (float(val.get("input", 0.0)), float(val.get("output", 0.0)))
                    if isinstance(val, (list, tuple)) and len(val) >= 2:
                        return (float(val[0]), float(val[1]))
                except Exception:
                    pass
    for prefix, pin, pout in DEFAULT_PRICES:
        if prefix in m:
            return (pin, pout)
    return (0.50, 1.50)  # conservative generic online estimate


def estimate_cost_usd(cfg: dict, model: str | None, base_url: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = model_prices(cfg, model, base_url)
    if pin == 0.0 and pout == 0.0:
        return 0.0
    return (prompt_tokens / 1_000_000.0) * pin + (completion_tokens / 1_000_000.0) * pout


def command_suggestions(text: str) -> list[dict]:
    """OpenCode-style slash completion: active while typing a command name ('/' ... no space)."""
    if not text.startswith("/") or " " in text:
        return []
    q = text[1:].lower()
    ranked: list[tuple[int, str, dict]] = []
    for cmd in COMMANDS:
        name = cmd["name"].lower()
        aliases = [a.lower() for a in cmd.get("aliases") or []]
        desc = cmd["desc"].lower()
        if q == "":
            score = 0
        elif name.startswith(q):
            score = 1
        elif any(a.startswith(q) for a in aliases):
            score = 2
        elif q in name or any(q in a for a in aliases):
            score = 3
        elif q in desc:
            score = 4
        else:
            continue
        ranked.append((score, name, cmd))
    ranked.sort(key=lambda x: (x[0], x[1]))
    return [c for _, _, c in ranked]


def clipboard_image_png() -> bytes | None:
    if not IS_WINDOWS:
        for cmd in (["wl-paste", "-t", "image/png"], ["xclip", "-selection", "clipboard", "-t", "image/png", "-o"]):
            try:
                if not shutil.which(cmd[0]):
                    continue
                p = subprocess.run(cmd, capture_output=True, timeout=10)
                if p.returncode == 0 and p.stdout:
                    return p.stdout
            except Exception:
                continue
        return None
    script = (
        "Add-Type -AssemblyName System.Windows.Forms; Add-Type -AssemblyName System.Drawing; "
        "$img=[System.Windows.Forms.Clipboard]::GetImage(); if ($img -eq $null) { exit 1 }; "
        "$ms=New-Object System.IO.MemoryStream; $img.Save($ms,[System.Drawing.Imaging.ImageFormat]::Png); "
        "[Console]::Out.Write([Convert]::ToBase64String($ms.ToArray()))"
    )
    try:
        p = subprocess.run(["powershell.exe", "-NoProfile", "-Sta", "-Command", script],
                           capture_output=True, text=True, timeout=20,
                           creationflags=CREATE_NO_WINDOW)
        if p.returncode == 0 and p.stdout.strip():
            return base64.b64decode(p.stdout.strip())
    except Exception:
        pass
    return None


def clipboard_text() -> str | None:
    if not IS_WINDOWS:
        for cmd in (["wl-paste", "--no-newline"], ["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"], ["pbpaste"]):
            try:
                if not shutil.which(cmd[0]):
                    continue
                p = subprocess.run(cmd, capture_output=True, timeout=10)
                if p.returncode == 0 and p.stdout:
                    return p.stdout.decode("utf-8", "replace")
            except Exception:
                continue
        return None
    script = "Add-Type -AssemblyName System.Windows.Forms; [Console]::Out.Write([System.Windows.Forms.Clipboard]::GetText())"
    try:
        p = subprocess.run(["powershell.exe", "-NoProfile", "-Sta", "-Command", script],
                           capture_output=True, text=True, timeout=20,
                           creationflags=CREATE_NO_WINDOW)
        if p.returncode == 0 and p.stdout:
            return p.stdout
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Server manager for locally started `.basalt` models
# ---------------------------------------------------------------------------
class ServerManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.path: str | None = None

    def stop(self):
        with self.lock:
            proc, port = self.proc, self.port
            self.proc = None
            self.port = None
            self.path = None
        if proc is None:
            return
        try:
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def free_port(start: int = 8080, end: int = 8120) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free local port in 8080-8120")


def local_model_args(model_path: str, cfg: dict) -> list[str]:
    custom = cfg.get("local_model_args") or []
    if isinstance(custom, list) and custom:
        return [str(x) for x in custom]
    name = Path(model_path).name.lower()
    if "qwen4" in name or "qwen-4" in name:
        return [
            "--vision", "dynamic", "--max-context", "131072", "--kv", "int8",
            "--kv-resident", "20480", "--fit-max-tokens", "--short-read", "4096",
            "--expert-cache", "auto", "--vram-reserve-mib", "512", "--ram-reserve-mib", "4096",
            "--resident-experts", "--ple-io", "direct", "--ple-row-cache", "1048576",
            "--pool-affinity", "auto", "--prefill-cpu-share", "1.0", "--checkpoint-pool-mib", "4096",
            "--prompt-cache", "6", "--release-vram-commit", "--drafter", "mtp",
        ]
    return ["--fit-max-tokens", "--vision", "dynamic"]


def launch_local_model(ui_queue: queue.Queue, mgr: ServerManager, engine: str, model_path: str, cfg: dict, gen: int):
    try:
        path = str(Path(model_path).resolve())
        if not path.lower().endswith(".basalt"):
            ui_queue.put(("server_failed", gen, "Only .basalt files can be launched"))
            return
        if not Path(path).is_file():
            ui_queue.put(("server_failed", gen, f"model file not found: {path}"))
            return
        mgr.stop()
        port = free_port()
        log_dir = cache_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"server-{port}.log"
        args = [engine, "serve", path, "--host", "127.0.0.1", "--port", str(port)] + local_model_args(path, cfg)
        ui_queue.put(("server_status", gen, f"Starting Basalt server on :{port} for {Path(path).name}..."))
        logf = open(log_path, "wb")
        kwargs = dict(stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, cwd=str(Path(engine).parent.parent))
        if IS_WINDOWS:
            kwargs["creationflags"] = CREATE_NO_WINDOW
        proc = subprocess.Popen(args, **kwargs)
        logf.close()
        with mgr.lock:
            mgr.proc = proc
            mgr.port = port
            mgr.path = path
        base = f"http://127.0.0.1:{port}/v1"
        start = time.time()
        while time.time() - start < 300:
            if proc.poll() is not None:
                tail = ""
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:].strip()
                except Exception:
                    pass
                with mgr.lock:
                    if mgr.proc is proc:
                        mgr.proc = None
                        mgr.port = None
                        mgr.path = None
                ui_queue.put(("server_failed", gen, f"Basalt server exited (code {proc.returncode}). {tail[-400:]}"))
                return
            # cancelled/superseded by another launch?
            with mgr.lock:
                if mgr.proc is not proc:
                    return
            try:
                h = http_json(f"http://127.0.0.1:{port}/health", timeout=1.5)
                if h.get("loaded"):
                    mid = None
                    try:
                        ids = fetch_model_ids(base, timeout=3)
                        mid = ids[0] if ids else None
                    except Exception:
                        pass
                    mid = mid or h.get("model") or Path(path).stem
                    ui_queue.put(("server_ready", gen, base, mid, path, port))
                    return
                if h.get("loading") or h.get("status") in ("loading", "starting"):
                    pct = h.get("percent")
                    extra = f" {pct}%" if isinstance(pct, (int, float)) else ""
                    ui_queue.put(("server_status", gen, f"Loading {Path(path).name}... ({int(time.time() - start)}s{extra})"))
            except Exception:
                pass
            time.sleep(0.6)
        ui_queue.put(("server_failed", gen, "Timed out waiting for the local Basalt server"))
    except Exception as e:
        ui_queue.put(("server_failed", gen, str(e)))


def kill_process_tree(proc: subprocess.Popen | None):
    if proc is None:
        return
    try:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Agent worker
# ---------------------------------------------------------------------------
def build_system_prompt(cwd: str, skills: list[Skill], effort: str, agent_id: str = "build",
                        memory_block: str = "") -> str:
    skill_lines = "\n".join(f"- {s.name}: {s.description}" for s in skills) or "- (none installed)"
    agent_rules = {
        "build": "You are the Build agent. You may inspect files, edit code, run commands, browse the web and load skills.",
        "plan": "You are the Plan agent. Plan carefully using read-only tools (read, glob, grep, webfetch, websearch, skill). Do not edit files or run shell commands.",
        "ask": "You are the Ask agent. Answer directly from your knowledge without using tools.",
    }.get(agent_id, "")
    return (
        f"You are {APP_NAME}, a capable terminal coding agent running on the user's machine.\n"
        f"{agent_rules}\nWorkspace: {cwd}\nPlatform: {sys.platform}\n"
        "Use the provided tools to inspect files, edit code, run commands, fetch web pages and load skills. "
        "Prefer reading files before editing them. Be concise and accurate. When you have finished the user's task, "
        "give a clear final answer in Markdown; it will be shown in a copyable Final Answer card.\n"
        f"Reasoning mode: {effort}.\n"
        f"Available skills (use the skill tool to load one):\n{skill_lines}\n"
        + (("\n" + memory_block) if memory_block else "")
    )


def agent_worker(ui_queue: queue.Queue, gen: int, history: list[dict], system_prompt: str, model: str,
                 base_url: str, api_key: str, cfg: dict, cancel_event: threading.Event, skills: list[Skill],
                 cwd: str, memory_block: str = ""):
    history = json.loads(json.dumps(history))  # copy
    if memory_block and history:
        # Insert before the newest user turn and keep it in the returned history so the next request's
        # prefix (system + old memory + old turns) stays identical for the engine's prompt cache.
        idx = len(history) - 1
        while idx > 0 and history[idx].get("role") != "user":
            idx -= 1
        history.insert(idx, {"role": "system", "content": memory_block})
    effort = cfg.get("reasoning_effort", "none")
    perm_mode = cfg.get("permission_mode", "approve")
    agent_id = cfg.get("agent", "build")
    tools = tools_for_agent(agent_id)
    max_tokens = int(cfg.get("max_tokens") or 8192)
    temperature = float(cfg.get("temperature") if cfg.get("temperature") is not None else 0.6)
    url = base_url.rstrip("/") + "/chat/completions"
    max_steps = 24
    try:
        for step in range(max_steps):
            if cancel_event.is_set():
                ui_queue.put(("info", gen, "Generation cancelled."))
                ui_queue.put(("agent_done", gen, history))
                return
            messages = [{"role": "system", "content": system_prompt}] + history
            payload = {
                "model": model, "messages": messages, "stream": True,
                "temperature": temperature, "max_tokens": max_tokens,
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if effort and effort != "default":
                payload["reasoning_effort"] = effort
            payload["chat_template_kwargs"] = {"enable_thinking": effort not in ("none", "off", "")}
            if is_local_base(base_url):
                payload["return_progress"] = True
            data = json.dumps(payload).encode("utf-8")
            headers = http_headers(api_key, "text/event-stream")
            headers["Content-Type"] = "application/json"
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")

            ui_queue.put(("assistant_start", gen))
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: dict[int, dict] = {}
            finish = {"reason": None}
            meta: dict = {}
            req_t0 = time.time()
            first_tok = {"t": None}
            live = {"last": 0.0, "chars": 0, "prefill": None}

            def emit_live(now, decode_tps=None, approx_completion=0):
                if now - live["last"] < 0.35:
                    return
                live["last"] = now
                ui_queue.put(("live_metrics", gen, live["prefill"], decode_tps, approx_completion))

            def live_decode(now):
                if first_tok["t"] is None or live["chars"] <= 0:
                    return None
                dt = now - first_tok["t"]
                if dt < 0.15:
                    return None
                return (live["chars"] / 4.0) / dt

            def on_progress(p):
                try:
                    processed = int(p.get("processed") or 0)
                    cache = int(p.get("cache") or 0)
                    ms = float(p.get("time_ms") or 0)
                except Exception:
                    return
                if ms > 0:
                    read = max(0, processed - cache)
                    rate = (read if read > 0 else processed) / (ms / 1000.0)
                    if rate > 0:
                        live["prefill"] = rate
                        emit_live(time.time(), None, 0)

            def on_delta(kind, text):
                now = time.time()
                if first_tok["t"] is None and text:
                    first_tok["t"] = now
                live["chars"] += len(text or "")
                if kind == "content":
                    content_parts.append(text)
                else:
                    reasoning_parts.append(text)
                ui_queue.put(("delta", gen, kind, text))
                emit_live(now, live_decode(now), max(1, int(live["chars"] / 4)))

            def on_tool_delta(idx, tcid, name, args):
                now = time.time()
                if first_tok["t"] is None and (name or args):
                    first_tok["t"] = now
                live["chars"] += len(name or "") + len(args or "")
                tc = tool_calls.setdefault(int(idx), {"id": "", "name": "", "arguments": ""})
                if tcid and not tc["id"]:
                    tc["id"] = tcid
                if name:
                    tc["name"] += name
                if args:
                    tc["arguments"] += args
                emit_live(now, live_decode(now), max(1, int(live["chars"] / 4)))

            def on_finish_reason(r):
                finish["reason"] = r

            def on_meta(usage, timings):
                if isinstance(usage, dict):
                    meta["usage"] = dict(meta.get("usage") or {}, **usage)
                if isinstance(timings, dict):
                    meta["timings"] = dict(meta.get("timings") or {}, **timings)

            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    read_sse_response(resp, cancel_event, on_delta, on_tool_delta, on_finish_reason, on_meta, on_progress)
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", "replace")[:500]
                except Exception:
                    pass
                raise RuntimeError(f"HTTP {e.code} {e.reason}: {body}")
            except urllib.error.URLError as e:
                raise RuntimeError(f"Cannot reach {url}: {e.reason}")
            except (ConnectionResetError, ConnectionAbortedError) as e:
                # Basalt closes the SSE socket with Connection: close; Windows can surface the close as a
                # reset after the last chunk.  Keep the answer if any content/usage arrived.
                if not content_parts and not reasoning_parts and not tool_calls and not meta:
                    raise RuntimeError(f"Connection reset by server: {e}")

            req_end = time.time()
            usage = meta.get("usage") or {}
            timings = meta.get("timings") or {}
            prompt_tok = int(usage.get("prompt_tokens") or 0)
            completion_tok = int(usage.get("completion_tokens") or 0)
            prefill_tps = timings.get("prompt_per_second")
            decode_tps = timings.get("predicted_per_second")
            if prefill_tps is None and prompt_tok > 0 and first_tok["t"] is not None:
                dt = first_tok["t"] - req_t0
                if dt > 0:
                    prefill_tps = prompt_tok / dt
            if decode_tps is None and completion_tok > 0 and first_tok["t"] is not None:
                dt = req_end - first_tok["t"]
                if dt > 0:
                    decode_tps = completion_tok / dt
            if prompt_tok or completion_tok:
                ui_queue.put(("usage", gen, prompt_tok, completion_tok,
                              float(prefill_tps) if prefill_tps is not None else None,
                              float(decode_tps) if decode_tps is not None else None))

            if cancel_event.is_set():
                ui_queue.put(("info", gen, "Generation cancelled."))
                ui_queue.put(("agent_done", gen, history))
                return

            content = "".join(content_parts)
            reasoning = "".join(reasoning_parts)
            if tool_calls:
                ordered = [tool_calls[k] for k in sorted(tool_calls)]
                for i, tc in enumerate(ordered):
                    if not tc["id"]:
                        tc["id"] = f"call_{step}_{i}"
                assistant_msg = {"role": "assistant", "content": content if content else None,
                                 "tool_calls": [{"id": tc["id"], "type": "function",
                                                 "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                                                for tc in ordered]}
                if reasoning:
                    assistant_msg["reasoning_content"] = reasoning
                history.append(assistant_msg)
                ui_queue.put(("assistant_final", gen, content, reasoning, False))
                for tc in ordered:
                    name = tc["name"]
                    raw_args = tc["arguments"] or "{}"
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                        if not isinstance(args, dict):
                            args = {"value": args}
                    except Exception as e:
                        args = {}
                        raw_args_err = f"ERROR: invalid JSON arguments: {e}"
                    else:
                        raw_args_err = None
                    ui_queue.put(("tool_start", gen, name, raw_args))
                    if needs_permission(perm_mode, name):
                        allow = ask_permission(ui_queue, gen, name, raw_args)
                        if not allow:
                            output, ok = "Permission denied by the user.", False
                            ui_queue.put(("tool_result", gen, name, output, ok))
                            history.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
                            continue
                    if raw_args_err:
                        output, ok = raw_args_err, False
                    else:
                        output, ok = execute_tool(cwd, name, args, skills)
                    ui_queue.put(("tool_result", gen, name, output, ok))
                    history.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
                    if cancel_event.is_set():
                        ui_queue.put(("info", gen, "Generation cancelled."))
                        ui_queue.put(("agent_done", gen, history))
                        return
                continue  # next model call after tool results

            # no tool calls -> final answer
            history.append({"role": "assistant", "content": content})
            ui_queue.put(("assistant_final", gen, content, reasoning, True))
            ui_queue.put(("agent_done", gen, history))
            return
        raise RuntimeError("tool loop reached maximum steps")

    except Exception as e:
        ui_queue.put(("error", gen, str(e)))
        ui_queue.put(("agent_done", gen, history))


_permission_lock = threading.Lock()
_permission_waiters: dict[int, tuple[threading.Event, dict]] = {}
_permission_seq = 0


def ask_permission(ui_queue: queue.Queue, gen: int, tool: str, args: dict) -> bool:
    global _permission_seq
    with _permission_lock:
        _permission_seq += 1
        req_id = _permission_seq
        ev = threading.Event()
        holder: dict = {}
        _permission_waiters[req_id] = (ev, holder)
    ui_queue.put(("permission", gen, req_id, tool, json.dumps(args, ensure_ascii=False)[:1200]))
    while not ev.wait(0.2):
        pass
    with _permission_lock:
        _permission_waiters.pop(req_id, None)
    return bool(holder.get("allow"))


def resolve_permission(req_id: int, allow: bool):
    with _permission_lock:
        item = _permission_waiters.get(req_id)
        if item:
            ev, holder = item
            holder["allow"] = allow
            ev.set()


# ---------------------------------------------------------------------------
# Model refresh worker
# ---------------------------------------------------------------------------
def collect_model_entries(cfg: dict) -> tuple[list[dict], list[str]]:
    entries: list[dict] = []
    notes: list[str] = []
    # 1) local Basalt server auto-detected on default port
    try:
        h = http_json("http://127.0.0.1:8080/health", timeout=1.5)
        if h.get("service") == "basalt" or "model" in h:
            base = "http://127.0.0.1:8080/v1"
            try:
                ids = fetch_model_ids(base, timeout=2.5)
            except Exception:
                ids = []
            if not ids:
                m = h.get("model")
                ids = [m] if m else []
            anchor = "loaded" if h.get("loaded") else ("loading" if h.get("loading") else "offline")
            for mid in ids:
                entries.append({
                    "label": f"Local Basalt :8080 [{anchor}] · {mid}", "kind": "local_server",
                    "base_url": base, "api_key": "", "model": mid, "provider": "Local Basalt :8080",
                })
    except Exception:
        pass

    # 2) configured providers + env implicit OpenAI-compatible provider
    providers = []
    for p in cfg.get("providers") or []:
        if isinstance(p, dict) and p.get("base_url"):
            providers.append({"name": p.get("name") or "Provider", "base_url": normalize_base(str(p["base_url"])),
                              "api_key": str(p.get("api_key") or "")})
    env_url = os.environ.get("GRANITE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    env_key = os.environ.get("GRANITE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if env_url and not any(p["base_url"] == normalize_base(env_url) for p in providers):
        providers.append({"name": os.environ.get("GRANITE_PROVIDER_NAME") or "Online", "base_url": normalize_base(env_url),
                          "api_key": env_key or ""})
    for prov in providers:
        try:
            ids = fetch_model_ids(prov["base_url"], prov["api_key"], timeout=4.0)
            if not ids:
                notes.append(f"{prov['name']}: no models returned")
            for mid in ids[:300]:
                entries.append({
                    "label": f"{prov['name']} · {mid}", "kind": "online",
                    "base_url": prov["base_url"], "api_key": prov["api_key"], "model": mid, "provider": prov["name"],
                })
        except Exception as e:
            notes.append(f"{prov['name']}: {e}")
    return entries, notes


def refresh_models_worker(ui_queue: queue.Queue, cfg: dict, gen: int):
    try:
        entries, notes = collect_model_entries(cfg)
        ui_queue.put(("models_refreshed", gen, entries, notes))
    except Exception as e:
        ui_queue.put(("models_refreshed", gen, [], [str(e)]))


# ---------------------------------------------------------------------------
# CLI / key input helpers
# ---------------------------------------------------------------------------
def enable_windows_ansi():
    if not IS_WINDOWS:
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        for std in (-11, -12):
            h = k32.GetStdHandle(std)
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)
        # Input handle: enable VT input (so mouse/arrow keys arrive as VT sequences) and turn off
        # QuickEdit so selecting with the mouse does not freeze the TUI or paste on right-click.
        h = k32.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            new_mode = (mode.value | 0x0200 | 0x0080) & ~0x0040
            k32.SetConsoleMode(h, new_mode)
    except Exception:
        pass


def parse_vt_sequence(seq: str):
    """Parse a VT sequence (without the leading ESC) into a (kind, value) event, or None."""
    if not seq:
        return None
    if seq.startswith("[<") and seq[-1:] in ("M", "m"):
        try:
            b_s, x_s, y_s = seq[2:-1].split(";")
            code = int(b_s)
            x, y = int(x_s), int(y_s)
        except Exception:
            return None
        if code & 32:  # mouse motion, not a click
            return None
        if code & 64:
            name = "wheel_up" if (code & 3) == 0 else ("wheel_down" if (code & 3) == 1 else "other")
            return ("mouse", (name, x, y, True))
        base = code & 3
        name = {0: "left", 1: "middle", 2: "right"}.get(base, "other")
        return ("mouse", (name, x, y, seq[-1] == "M"))
    if seq.startswith("[M") and len(seq) >= 6:
        # X10 mouse encoding: ESC [ M Cb Cx Cy
        try:
            code = ord(seq[2]) - 32
            x = ord(seq[3]) - 32
            y = ord(seq[4]) - 32
        except Exception:
            return None
        if code & 64:
            return ("mouse", ("wheel_up" if (code & 3) == 0 else "wheel_down", x, y, True))
        name = {0: "left", 1: "middle", 2: "right"}.get(code & 3, "other")
        return ("mouse", (name, x, y, True))
    body = seq[1:] if seq[:1] in ("[", "O") else seq
    final = body[-1:] if body else ""
    params = body[:-1]
    plist = params.split(";") if params else []
    # Tab / modified tab
    if final == "Z" and not params.startswith("27"):
        return ("key", "shift_tab")
    if final in ("I", "i") and params and "5" in plist:
        return ("key", "ctrl_tab")
    # Arrow / home / end keys (CSI or SS3)
    simple = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end"}
    if final in simple:
        base = simple[final]
        ctrl = "5" in plist or "5" in params
        if ctrl and base in ("left", "right"):
            base = "ctrl_" + base
        return ("key", base)
    if final == "~":
        try:
            num = int(plist[0]) if plist and plist[0] else 0
        except Exception:
            num = 0
        ctrl = any(p == "5" for p in plist[1:])
        if num == 200 or num == 201:  # bracketed paste markers: ignore
            return None
        if num in (1, 7):
            return ("key", "home")
        if num in (4, 8):
            return ("key", "end")
        if num == 3:
            return ("key", "ctrl_delete" if ctrl else "delete")
        if num == 5:
            return ("key", "pgup")
        if num == 6:
            return ("key", "pgdn")
        if num in (9, 27):
            return ("key", "shift_tab" if "2" in plist[1:] else "tab")
    if final == "u" and plist:
        try:
            code = int(plist[0])
        except Exception:
            code = 0
        mods = plist[1] if len(plist) > 1 else ""
        if code == 9:
            if "5" in mods:
                return ("key", "ctrl_tab")
            if "2" in mods:
                return ("key", "shift_tab")
            return ("char", "\t")
    return None


def open_image_viewer(path: str | None) -> bool:
    """Open an image in the operating system's default image viewer."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file():
        return False
    try:
        if IS_WINDOWS:
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


class KeyReader:
    def __init__(self):
        self.is_windows = IS_WINDOWS
        self.posix_fd = None
        self.posix_old = None
        if not self.is_windows:
            try:
                import termios
                import tty
                self.posix_fd = sys.stdin.fileno()
                self.posix_old = termios.tcgetattr(self.posix_fd)
                tty.setraw(self.posix_fd)
            except Exception:
                self.posix_fd = None

    def restore(self):
        if not self.is_windows and self.posix_old is not None:
            try:
                import termios
                termios.tcsetattr(self.posix_fd, termios.TCSADRAIN, self.posix_old)
            except Exception:
                pass

    @staticmethod
    def _win_mods() -> dict:
        mods = {"shift": False, "ctrl": False, "alt": False}
        if not IS_WINDOWS:
            return mods
        try:
            import ctypes
            u32 = ctypes.windll.user32
            mods["shift"] = bool(u32.GetAsyncKeyState(0x10) & 0x8000)
            mods["ctrl"] = bool(u32.GetAsyncKeyState(0x11) & 0x8000)
            mods["alt"] = bool(u32.GetAsyncKeyState(0x12) & 0x8000)
        except Exception:
            pass
        return mods

    @staticmethod
    def _csi_complete(s: str) -> bool:
        if not s:
            return False
        if s.startswith("[M"):
            return len(s) >= 6
        if s.startswith("[<"):
            return len(s) > 3 and s[-1] in ("M", "m")
        return s[-1].isalpha() or s[-1] == "~"

    def poll(self):
        """Return available key/mouse events; each is (kind, value)."""
        events: list = []
        if self.is_windows:
            import msvcrt
            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                mods = self._win_mods()
                if ch in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    mods = self._win_mods()
                    base = {
                        "H": "up", "P": "down", "K": "left", "M": "right", "I": "pgup", "Q": "pgdn",
                        "G": "home", "O": "end", "S": "delete",
                    }.get(code, "unknown")
                    if mods["ctrl"] and base in ("left", "right"):
                        base = "ctrl_" + base
                    elif mods["ctrl"] and base == "delete":
                        base = "ctrl_delete"
                    events.append(("key", base))
                elif ch == "\x1b":
                    seq = ""
                    deadline = time.time() + 0.035
                    while True:
                        if msvcrt.kbhit():
                            seq += msvcrt.getwch()
                            if self._csi_complete(seq):
                                break
                            deadline = time.time() + 0.012
                        elif time.time() > deadline:
                            break
                        else:
                            time.sleep(0.002)
                    if not seq:
                        events.append(("key", "esc"))
                    else:
                        ev = parse_vt_sequence(seq)
                        if ev:
                            events.append(ev)
                        elif seq in ("\r", "\n"):
                            events.append(("key", "shift_enter"))
                else:
                    events.append(self._map_char(ch, mods))
            return events
        # POSIX raw mode with select
        if self.posix_fd is None:
            return events
        try:
            import select as sel
            while sel.select([self.posix_fd], [], [], 0)[0]:
                b = os.read(self.posix_fd, 1)
                if not b:
                    break
                if b == b"\x1b":
                    seq = b""
                    while True:
                        wait = 0.03 if not seq else 0.012
                        if not sel.select([self.posix_fd], [], [], wait)[0]:
                            break
                        nb = os.read(self.posix_fd, 1)
                        if not nb:
                            break
                        seq += nb
                        if self._csi_complete(seq.decode("ascii", "ignore")):
                            break
                    s = seq.decode("ascii", "ignore")
                    if not s:
                        events.append(("key", "esc"))
                    else:
                        ev = parse_vt_sequence(s)
                        if ev:
                            events.append(ev)
                        elif s in ("\r", "\n"):
                            events.append(("key", "shift_enter"))
                else:
                    data = b
                    if b[0] >= 0xC0:
                        need = 1 if b[0] < 0xE0 else (2 if b[0] < 0xF0 else 3)
                        for _ in range(need):
                            if sel.select([self.posix_fd], [], [], 0.01)[0]:
                                data += os.read(self.posix_fd, 1)
                    ch = data.decode("utf-8", "replace")
                    events.append(self._map_char(ch, {}))
        except Exception:
            pass
        return events

    @staticmethod
    def _map_char(ch: str, mods: dict | None = None) -> tuple[str, str]:
        mods = mods or {}
        shift = bool(mods.get("shift"))
        ctrl = bool(mods.get("ctrl"))
        if ch in ("\r", "\n"):
            if ch == "\n":
                return ("key", "enter")
            return ("key", "shift_enter" if shift else "enter")
        if ch in ("\x08", "\x7f"):
            return ("key", "ctrl_backspace" if ctrl else "backspace")
        if ch == "\x03":
            return ("key", "ctrl_c")
        if ch == "\x19":
            return ("key", "ctrl_y")
        if ch == "\x16":
            return ("key", "ctrl_v")
        if ch == "\x11":
            return ("key", "ctrl_q")
        if ch == "\x14":
            return ("key", "ctrl_t")
        if ch == "\x1b":
            return ("key", "esc")
        if ch == "\t":
            if ctrl:
                return ("key", "ctrl_tab")
            if shift:
                return ("key", "shift_tab")
            return ("char", "\t")
        if ch == "\x0c":
            return ("key", "ctrl_l")
        if ctrl and ch.lower() in ("v", "y", "q", "c"):
            return ("key", "ctrl_" + ch.lower())
        if ctrl and ch.lower() in ("a", "e", "u", "k"):
            return ("key", "ctrl_" + ch.lower())
        if ord(ch) >= 32:
            return ("char", ch)
        return ("key", "unknown")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
# Per-tab state.  A tab is a complete, isolated UI session: transcript, history,
# input, attachments, stats and its own in-memory MemoryStore.  Closing the TUI
# (or the tab's window) discards all of it.
TAB_FIELDS = [
    "items", "history", "input", "cursor", "scroll", "status", "modal",
    "attachments", "next_token_id", "image_counter",
    "last_final_raw", "conversation_id",
    "total_prompt_tokens", "total_completion_tokens", "last_prefill_tps", "last_decode_tps",
    "total_cost_usd", "ac_index", "live_completion_est", "last_retrieved_count", "memory",
    "model", "base_url", "api_key", "provider_name", "cwd", "skills",
    "permission_mode", "agent", "gen", "busy", "worker_busy_gen", "stream_item", "cancel_event",
]


class App:
    def __init__(self, args, fresh_tab: bool = False):
        self.args = args
        self.cfg = load_config()
        self.theme = Theme(args.theme if getattr(args, "theme", None) else self.cfg.get("theme"))
        self.cfg["theme"] = self.theme.name
        save_config(self.cfg)
        self.cwd = os.getcwd()
        self.skills = discover_skills(Path(self.cwd))
        self.items: list[Item] = []
        self.history: list[dict] = []
        self.input = ""
        self.cursor = 0
        self.scroll = 0
        self.status = "Ready · /models to choose a model · /help for commands"
        self.model: str | None = None
        self.base_url: str | None = None
        self.api_key: str = ""
        self.provider_name: str = ""
        self.busy = False
        self.cancel_event: threading.Event | None = None
        self.gen = 0
        self.worker_busy_gen: int | None = None
        self.stream_item: Item | None = None
        self.modal: dict | None = None
        self.model_entries: list[dict] = []
        self.model_notes: list[str] = []
        self.model_refresh_gen = 0
        # Inline paste chips: token char (private-use chr(0xE000+n)) -> attachment dict.
        self.attachments: dict[str, dict] = {}
        self.next_token_id = 0
        self.image_counter = 0
        self.popup: dict | None = None
        self.input_hit: dict | None = None
        self.chip_hits: list[dict] = []
        self.tab_hits: list[dict] = []
        self.plus_hit: dict | None = None
        self.tabs: list[dict] = []
        self.active_tab = 0
        self.last_final_raw: str = ""
        self.ui_queue: queue.Queue = queue.Queue()
        self.server_mgr = ServerManager()
        self.engine = getattr(args, "engine", None) or find_engine()
        self.running = True
        self.dirty = True
        self.last_render = 0.0
        self.spinner_i = 0
        self.server_launch_gen = 0
        self.last_ctrl_c = 0.0
        self.initials_done = False
        self.permission_mode = self.cfg.get("permission_mode", "approve")
        self.agent = self.cfg.get("agent", "build")
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_prefill_tps: float | None = None
        self.last_decode_tps: float | None = None
        self.total_cost_usd = 0.0
        self.ac_index = 0
        self.live_completion_est = 0
        self.last_retrieved_count = 0
        self.memory = MemoryStore()
        self.conversation_id = uuid.uuid4().hex[:12]
        self.cursor_blink_on = True
        self.last_blink = time.time()

        # args: optional initial server / model
        if getattr(args, "base_url", None):
            self.base_url = normalize_base(args.base_url)
            self.api_key = getattr(args, "api_key", "") or ""
            self.model = getattr(args, "model", None)
            if not self.model:
                # The launcher opens the TUI as soon as /health says loaded; /v1/models may still be
                # warming up for a fraction of a second.  Retry briefly and fall back to /health.model.
                for _ in range(6):
                    try:
                        ids = fetch_model_ids(self.base_url, self.api_key, timeout=2.5)
                        if ids:
                            self.model = ids[0]
                            break
                    except Exception:
                        pass
                    try:
                        root = self.base_url.rsplit("/v1", 1)[0]
                        h = http_json(root + "/health", timeout=1.5)
                        if h.get("model"):
                            self.model = str(h["model"])
                            break
                    except Exception:
                        pass
                    time.sleep(0.35)
            if self.model:
                netloc = urllib.parse.urlsplit(self.base_url).netloc
                if netloc.startswith("127.0.0.1") or netloc.startswith("localhost"):
                    self.provider_name = f"Local Basalt :{urllib.parse.urlsplit(self.base_url).port or 80}"
                else:
                    self.provider_name = netloc
                self.status = f"Model: {self.model} · {self.provider_name} · /models · /help"
        # Sessions are never restored: every launch/window starts clean.  Remove the legacy
        # last-session file so old transcripts cannot resurface.
        try:
            (sessions_dir() / "last.json").unlink(missing_ok=True)
        except Exception:
            pass
        if fresh_tab:
            self.status = "New tab"
            return
        self.add_info(f"{APP_NAME} {APP_VERSION} · workspace: {self.cwd} · theme: {self.theme.name}")
        if getattr(args, "model_path", None):
            self.launch_model_path(args.model_path)
        else:
            self.refresh_models()

    # ---- transcript helpers ----
    def add_info(self, text: str):
        self.items.append(Item(kind="info", content=text))
        self.scroll = 0
        self.dirty = True

    def add_error(self, text: str):
        self.items.append(Item(kind="error", content=text))
        self.scroll = 0
        self.dirty = True

    def restart_models_refresh(self):
        self.model_refresh_gen += 1
        g = self.model_refresh_gen
        cfg_copy = json.loads(json.dumps(self.cfg))
        threading.Thread(target=refresh_models_worker, args=(self.ui_queue, cfg_copy, g), daemon=True).start()

    def refresh_models(self):
        self.restart_models_refresh()

    # ---- session (never restored from disk; memory is per-tab and dies on close) ----
    def save_session(self):
        """Intentionally a no-op: transcripts/memory are not persisted between launches."""
        return

    def restore_last_session(self):
        """Intentionally a no-op: every launch / new tab starts from a clean window."""
        return

    def new_session(self):
        if self.busy:
            self.add_info("Cancel the current generation first (Ctrl+C).")
            return
        self.history = []
        self.items = []
        self.input = ""
        self.cursor = 0
        self.attachments = {}
        self.next_token_id = 0
        self.image_counter = 0
        self.popup = None
        self.modal = None
        self.last_final_raw = ""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_prefill_tps = None
        self.last_decode_tps = None
        self.total_cost_usd = 0.0
        self.ac_index = 0
        self.live_completion_est = 0
        self.conversation_id = uuid.uuid4().hex[:12]
        self.add_info("New conversation. /models to choose a model.")
        self.dirty = True

    # ---- tabs: each tab is a fresh, isolated UI session ----
    @staticmethod
    def _snapshot_of(app) -> dict:
        return {f: getattr(app, f) for f in TAB_FIELDS}

    def _load_tab_state(self, state: dict):
        for f in TAB_FIELDS:
            if f in state:
                setattr(self, f, state[f])

    def tab_title_for(self, items: list[Item], idx: int) -> str:
        for it in items:
            if it.kind == "user":
                first = str(it.content).replace("\n", " ").strip()
                if first:
                    return clip_plain(first[:22], 22) if len(first) > 22 else first
                break
        return f"Session {idx + 1}"

    def open_new_tab(self):
        if self.busy:
            self.status = "Cancel generation (Ctrl+C) before opening a new tab"
            self.dirty = True
            return
        if not self.tabs:
            self.tabs = [self._snapshot_of(self)]
            self.active_tab = 0
        else:
            self.tabs[self.active_tab] = self._snapshot_of(self)
        args2 = argparse.Namespace(**vars(self.args))
        args2.fresh = True
        args2.base_url = None
        args2.model = None
        args2.model_path = None
        args2.api_key = ""
        fresh = App(args2, fresh_tab=True)
        # Shared application services/configuration; per-tab state lives in TAB_FIELDS.
        for name in ("cfg", "theme", "engine", "server_mgr", "ui_queue", "model_entries", "model_notes",
                     "model_refresh_gen", "running", "dirty", "spinner_i", "server_launch_gen", "last_ctrl_c",
                     "args"):
            setattr(fresh, name, getattr(self, name))
        fresh.base_url = self.base_url
        fresh.api_key = self.api_key
        fresh.model = self.model
        fresh.provider_name = self.provider_name
        fresh.cwd = self.cwd
        fresh.skills = list(self.skills)
        fresh.permission_mode = self.permission_mode
        fresh.agent = self.agent
        fresh.status = (f"{self.model} \u00b7 /models \u00b7 /help" if self.model
                        else "New tab \u00b7 /models to choose a model")
        self.tabs.append(self._snapshot_of(fresh))
        self.active_tab = len(self.tabs) - 1
        self._load_tab_state(self.tabs[self.active_tab])
        self.popup = None
        self.input_hit = None
        self.chip_hits = []
        self.cursor_blink_on = True
        self.last_blink = time.time()
        self.dirty = True

    def switch_tab(self, idx: int):
        if idx == self.active_tab:
            return
        if self.busy:
            self.status = "Cancel generation (Ctrl+C) before switching tabs"
            self.dirty = True
            return
        if not self.tabs or idx < 0 or idx >= len(self.tabs):
            return
        self.tabs[self.active_tab] = self._snapshot_of(self)
        self.active_tab = idx
        self._load_tab_state(self.tabs[idx])
        self.popup = None
        self.input_hit = None
        self.chip_hits = []
        self.cursor_blink_on = True
        self.last_blink = time.time()
        self.dirty = True

    # ---- model selection ----
    def set_endpoint(self, base_url: str, api_key: str, model: str, provider: str, note: str = ""):
        self.base_url = normalize_base(base_url)
        self.api_key = api_key or ""
        self.model = model
        self.provider_name = provider
        self.status = f"Model: {model} · {provider}" + (f" · {note}" if note else "")
        self.add_info(f"Selected model: {model} ({provider})")
        self.dirty = True

    def launch_model_path(self, path: str):
        if not self.engine:
            self.add_error("basalt.exe not found; set GRANITE_BASALT_ENGINE or place basalt.exe beside the TUI")
            return
        if self.busy:
            self.add_info("Cancel the current generation first (Ctrl+C).")
            return
        self.server_launch_gen += 1
        g = self.server_launch_gen
        cfg_copy = json.loads(json.dumps(self.cfg))
        self.status = f"Starting local model: {Path(path).name}..."
        self.add_info(f"Starting local model: {path}")
        self.dirty = True
        threading.Thread(target=launch_local_model,
                         args=(self.ui_queue, self.server_mgr, self.engine, path, cfg_copy, g), daemon=True).start()

    # ---- model modal ----
    def open_models_modal(self):
        self.modal = {"type": "models", "index": 0, "loading": True}
        self.refresh_models()
        self.dirty = True

    def modal_model_entries(self) -> list[dict]:
        entries = [{"label": "Browse local model (.basalt only)...", "kind": "browse"}]
        entries.extend(self.model_entries)
        return entries

    def open_browser_modal(self, start_dir: str | None = None):
        if start_dir is None:
            cand = self.cfg.get("last_model_dir") or ""
            dirs = [cand, r"C:\AI\Model\basalt", self.cwd, str(home_dir())]
            for d in dirs:
                if d and Path(d).is_dir():
                    start_dir = d
                    break
        if not start_dir or not Path(start_dir).is_dir():
            start_dir = self.cwd
        self.modal = {"type": "browser", "dir": str(Path(start_dir)), "index": 0, "entries": []}
        self.browser_refresh()
        self.dirty = True

    def browser_refresh(self):
        m = self.modal
        if not m or m.get("type") != "browser":
            return
        d = Path(m["dir"])
        entries = []
        try:
            if d.parent != d:
                entries.append({"name": "..", "is_dir": True, "path": str(d.parent)})
            dirs, files = [], []
            for child in d.iterdir():
                try:
                    if child.is_dir():
                        if not child.name.startswith("."):
                            dirs.append({"name": child.name, "is_dir": True, "path": str(child)})
                    elif child.is_file() and child.name.lower().endswith(".basalt"):
                        files.append({"name": child.name, "is_dir": False, "path": str(child)})
                except OSError:
                    continue
            dirs.sort(key=lambda e: e["name"].lower())
            files.sort(key=lambda e: e["name"].lower())
            entries.extend(dirs)
            entries.extend(files)
            m["error"] = None
        except Exception as e:
            m["error"] = str(e)
        m["entries"] = entries
        m["index"] = max(0, min(m.get("index", 0), max(0, len(entries) - 1)))
        self.dirty = True

    # ---- input actions ----
    def submit_input(self):
        raw = self.input
        stripped = raw.strip()
        if not stripped:
            return
        if stripped.startswith("/") and not any(ch in self.attachments for ch in stripped):
            self.input = ""
            self.cursor = 0
            self.ac_index = 0
            self.popup = None
            self.handle_command(stripped)
            return
        text, images = self.expand_tokens(raw)
        text = text.strip()
        if not text and not images:
            return
        if not self.base_url or not self.model:
            self.add_info("No model selected. Use /models to choose a local .basalt model or an online provider.")
            self.status = "No model selected · /models"
            return
        if self.busy:
            self.add_info("Still generating; press Ctrl+C to cancel.")
            return
        self.auto_compact_if_needed()
        self.live_completion_est = 0
        self.memory.add(self.conversation_id, "user", text)
        self.input = ""
        self.cursor = 0
        self.ac_index = 0
        self.attachments = {}
        self.next_token_id = 0
        self.image_counter = 0
        self.popup = None
        self.scroll = 0
        self.items.append(Item(kind="user", content=text))
        if images:
            parts = [{"type": "text", "text": text}]
            for img in images:
                parts.append({"type": "image_url", "image_url": {"url": img["data_uri"]}})
            user_msg = {"role": "user", "content": parts}
        else:
            user_msg = {"role": "user", "content": text}
        self.history.append(user_msg)
        self.start_agent()

    def start_agent(self):
        self.busy = True
        self.gen += 1
        gen = self.gen
        self.worker_busy_gen = gen
        self.cancel_event = threading.Event()
        self.status = f"Thinking... · {self.model}"
        self.live_completion_est = 0
        self.dirty = True
        query = ""
        for m in reversed(self.history):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, list):
                    query = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
                else:
                    query = str(c or "")
                break
        memory_block = ""
        self.last_retrieved_count = 0
        if self.cfg.get("memory_inject", True) and query:
            limit = int(self.cfg.get("memory_results") or 6)
            hits = self.memory.search(query, limit)
            # Do not inject the just-stored current user message back into the prompt.
            hits = [h for h in hits if not (h.get("role") == "user" and " ".join(str(h.get("content", "")).split()) == " ".join(query.split()))]
            self.last_retrieved_count = len(hits)
            memory_block = self.memory.format_context_block(hits)
        # Keep the system prompt stable and append retrieved memory as a system message just before the
        # current user turn (persisted in history), so Basalt's prompt cache keeps the old prefix valid.
        sys_prompt = build_system_prompt(self.cwd, self.skills, self.cfg.get("reasoning_effort", "none"), self.agent)
        cfg_copy = json.loads(json.dumps(self.cfg))
        threading.Thread(
            target=agent_worker,
            args=(self.ui_queue, gen, self.history, sys_prompt, self.model, self.base_url, self.api_key,
                  cfg_copy, self.cancel_event, self.skills, self.cwd),
            kwargs={"memory_block": memory_block},
            daemon=True,
        ).start()

    def copy_last(self, fenced: bool = False):
        raw = self.last_final_raw
        if not raw:
            self.status = "Nothing to copy yet"
            self.dirty = True
            return
        if fenced:
            raw = "```\n" + raw + "\n```\n"
        ok = copy_to_clipboard(raw)
        self.status = "Copied final answer to clipboard" if ok else "Clipboard copy failed"
        self.add_info(self.status + ("" if ok else " (install clip/xclip/pbcopy)"))
        self.dirty = True

    def send_prompt_text(self, prompt: str):
        if not self.base_url or not self.model:
            self.add_info("No model selected. Use /models to choose a local .basalt model or an online provider.")
            return
        if self.busy:
            self.add_info("Still generating; press Ctrl+C to cancel.")
            return
        self.input = prompt
        self.cursor = len(prompt)
        self.submit_input()

    def change_directory(self, rest: str):
        p = rest.strip().strip('"').strip("'")
        if not p:
            self.add_info("Usage: /cd <path>  (current: " + self.cwd + ")")
            return
        path = Path(os.path.expanduser(p))
        if not path.is_absolute():
            path = Path(self.cwd) / path
        try:
            path = path.resolve()
            if not path.is_dir():
                self.add_error(f"Not a directory: {path}")
                return
            self.cwd = str(path)
            self.skills = discover_skills(path)
            self.status = f"Working directory: {self.cwd}"
            self.add_info(f"Working directory changed to {self.cwd}")
            self.dirty = True
        except Exception as e:
            self.add_error(f"Cannot change directory: {e}")

    @staticmethod
    def estimate_content_tokens(content) -> int:
        if isinstance(content, list):
            text = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            text = str(content or "")
        return max(1, len(text) // 4)

    def active_context_tokens(self) -> int:
        return sum(self.estimate_content_tokens(m.get("content")) for m in self.history
                   if m.get("role") in ("user", "assistant"))

    def compact_history(self, auto: bool = False):
        if self.busy and not auto:
            self.add_info("Cancel the current generation first (Ctrl+C).")
            return False
        keep_n = max(2, int(self.cfg.get("preserve_recent_messages") or 10))
        if len(self.history) <= keep_n + 1:
            if not auto:
                self.add_info("Conversation is already compact.")
            return False
        keep = self.history[-keep_n:]
        while keep and keep[0].get("role") != "user":
            keep = keep[1:]
        if not keep:
            keep = self.history[-2:]
        dropped = self.history[: len(self.history) - len(keep)]
        removed = len(dropped)
        # Preserve the dropped turns in session memory as a compaction summary and keep originals in the in-memory DB.
        pieces = []
        for m in dropped:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
            c = " ".join(str(c or "").split())
            if c:
                pieces.append(f"{m.get('role')}: {c[:600]}")
        if pieces:
            summary = "[compacted conversation summary] " + " | ".join(pieces)
            self.memory.add(self.conversation_id, "summary", summary[:12000])
        self.history = keep
        self.save_session()
        msg = f"Compacted conversation context: kept the latest {len(keep)} messages (removed {removed}); originals remain in this tab's session memory."
        if auto:
            self.status = "Context auto-compacted · originals saved to memory"
        else:
            self.add_info(msg)
            self.status = "Context compacted"
        self.dirty = True
        return True

    def auto_compact_if_needed(self):
        if not self.cfg.get("auto_compact", True):
            return
        budget = int(self.cfg.get("max_active_tokens") or 24000)
        if self.active_context_tokens() > budget:
            self.compact_history(auto=True)

    def show_memory(self, query: str = ""):
        st = self.memory.stats()
        if query.strip():
            hits = self.memory.search(query, limit=12)
            if not hits:
                self.add_info(f"No memories matched '{query}'. ({st['count']} stored)")
                return
            lines = [f"Memory search '{query}' — {len(hits)} result(s):"]
            for i, h in enumerate(hits, 1):
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(h.get("created") or time.time()))
                snippet = " ".join(str(h["content"]).split())[:240]
                lines.append(f"  {i}. [{h['role']} · {when}] {snippet}")
            self.add_info("\n".join(lines))
        else:
            lines = [f"Session memory: {st['count']} entries from {st['conversations']} conversation(s)",
                     f"Storage: {st['path']} (FTS5: {'on' if st['fts'] else 'fallback LIKE'})"]
            latest = self.memory.latest(8)
            if latest:
                lines.append("Latest entries:")
                for h in latest:
                    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(h.get("created") or time.time()))
                    snippet = " ".join(str(h["content"]).split())[:180]
                    lines.append(f"  [{h['role']} · {when}] {snippet}")
            self.add_info("\n".join(lines))

    def show_context(self):
        budget = int(self.cfg.get("max_active_tokens") or 24000)
        active = self.active_context_tokens()
        st = self.memory.stats()
        agent = next((a for a in AGENTS if a["id"] == self.agent), AGENTS[0])
        pin, pout = model_prices(self.cfg, self.model, self.base_url)
        lines = [
            f"Active context : {active:,} / {budget:,} estimated tokens ({len(self.history)} messages)",
            f"Working dir    : {self.cwd}",
            f"Model / agent  : {self.model or '(none)'} · {agent['name']} · permission {self.permission_mode}",
            f"Session memory : {st['count']:,} entries, {st['conversations']} conversation(s), FTS5={'on' if st['fts'] else 'off'} (cleared on close)",
            f"Memory inject  : {'on' if self.cfg.get('memory_inject', True) else 'off'} · last retrieval: {self.last_retrieved_count} entries",
            f"Auto compact   : {'on' if self.cfg.get('auto_compact', True) else 'off'} at {budget:,} tokens, keep last {self.cfg.get('preserve_recent_messages', 10)} messages",
            f"Estimated cost : ${self.total_cost_usd:.4f} ({'local/free' if is_local_base(self.base_url) else f'~${pin:g}/${pout:g} per Mtok'})",
        ]
        self.add_info("\n".join(lines))

    def usage_metrics_text(self, compact: bool = False) -> str:
        total = self.total_prompt_tokens + self.total_completion_tokens + self.live_completion_est
        pp = f"{self.last_prefill_tps:.0f}" if self.last_prefill_tps is not None else "—"
        tg = f"{self.last_decode_tps:.1f}" if self.last_decode_tps is not None else "—"
        cost = f"${self.total_cost_usd:.4f}"
        if compact:
            if total >= 10000:
                tok_s = f"{total / 1000:.1f}k"
            elif total >= 1000:
                tok_s = f"{total / 1000:.2f}k"
            else:
                tok_s = str(total)
            return f"tok {tok_s} · P {pp} t/s · D {tg} t/s · {cost}"
        return f"tok {total:,} · prefill {pp} t/s · decode {tg} t/s · {cost}"

    def show_stats(self):
        agent = next((a for a in AGENTS if a["id"] == self.agent), AGENTS[0])
        perm = next((p for p in PERMISSION_MODES if p["id"] == self.permission_mode), PERMISSION_MODES[1])
        pin, pout = model_prices(self.cfg, self.model, self.base_url)
        price_note = "local / free" if is_local_base(self.base_url) else f"~${pin:g}/M input, ${pout:g}/M output (estimate)"
        pp_txt = f"{self.last_prefill_tps:.1f} t/s" if self.last_prefill_tps is not None else "—"
        tg_txt = f"{self.last_decode_tps:.1f} t/s" if self.last_decode_tps is not None else "—"
        lines = [
            f"Model      : {self.model or '(none)'} @ {self.base_url or '(none)'}",
            f"Workspace  : {self.cwd}",
            f"Agent      : {agent['name']} ({agent['id']})",
            f"Permission : {perm['name']} — {perm['description']}",
            f"Reasoning  : {self.cfg.get('reasoning_effort', 'none')} · Max tokens: {self.cfg.get('max_tokens', 8192)}",
            f"Tokens     : {self.total_prompt_tokens:,} prompt + {self.total_completion_tokens:,} completion = {self.total_prompt_tokens + self.total_completion_tokens:,} total",
            f"Speed      : prefill {pp_txt} · decode {tg_txt}",
            f"Cost       : ${self.total_cost_usd:.4f} ({price_note})",
        ]
        self.add_info("\n".join(lines))

    def open_text_input_modal(self, title: str, hint: str, callback: tuple, mask: bool = False, value: str = ""):
        self.modal = {"type": "input", "title": title, "hint": hint, "callback": callback,
                      "mask": mask, "value": value, "cursor": len(value)}
        self.dirty = True

    def open_agents_modal(self):
        idx = next((i for i, a in enumerate(AGENTS) if a["id"] == self.agent), 0)
        self.modal = {"type": "agents", "index": idx}
        self.dirty = True

    def open_permissions_modal(self):
        idx = next((i for i, p in enumerate(PERMISSION_MODES) if p["id"] == self.permission_mode), 1)
        self.modal = {"type": "permissions", "index": idx}
        self.dirty = True

    def open_connect_modal(self):
        self.modal = {"type": "connect", "index": 0}
        self.dirty = True

    def open_settings_modal(self):
        self.modal = {"type": "settings", "index": 0}
        self.dirty = True

    def select_agent(self, agent_id: str):
        self.agent = agent_id
        self.cfg["agent"] = agent_id
        save_config(self.cfg)
        a = next((x for x in AGENTS if x["id"] == agent_id), AGENTS[0])
        self.status = f"Agent: {a['name']}"
        self.add_info(f"Agent switched to {a['name']}: {a['description']}")
        self.dirty = True

    def toggle_plan_mode(self):
        # Shift+Tab toggles Build <-> Plan (Plan badge is green in the status bar).
        new_agent = "build" if self.agent == "plan" else "plan"
        self.agent = new_agent
        self.cfg["agent"] = new_agent
        save_config(self.cfg)
        self.status = f"Agent: {'Plan' if new_agent == 'plan' else 'Build'} (Shift+Tab to toggle)"
        self.dirty = True

    def cycle_permission_mode(self):
        order = [m["id"] for m in PERMISSION_MODES]
        cur = self.permission_mode if self.permission_mode in order else "approve"
        nxt = order[(order.index(cur) + 1) % len(order)]
        self.select_permission_mode(nxt, silent=True)

    def select_permission_mode(self, mode_id: str, silent: bool = False):
        self.permission_mode = mode_id
        self.cfg["permission_mode"] = mode_id
        save_config(self.cfg)
        p = next((x for x in PERMISSION_MODES if x["id"] == mode_id), PERMISSION_MODES[1])
        self.status = f"Permission: {p['name']}"
        if not silent:
            self.add_info(f"Permission mode: {p['name']} — {p['description']}")
        self.dirty = True

    def add_provider(self, name: str, base_url: str, api_key: str = "", input_price: float | None = None,
                     output_price: float | None = None):
        url = normalize_base(base_url)
        provs = [p for p in (self.cfg.get("providers") or []) if str(p.get("name", "")).lower() != name.lower()]
        entry = {"name": name, "base_url": url, "api_key": api_key or ""}
        if input_price is not None and output_price is not None:
            entry["input_price"] = float(input_price)
            entry["output_price"] = float(output_price)
        provs.append(entry)
        self.cfg["providers"] = provs
        save_config(self.cfg)
        self.add_info(f"Provider connected: {name} ({url}). Refreshing models...")
        self.refresh_models()

    def do_modal_input_submit(self):
        m = self.modal
        if not m or m.get("type") != "input":
            return
        value = str(m.get("value", "")).strip()
        cb = m.get("callback") or ()
        kind = cb[0] if cb else ""
        if kind == "connect_key":
            preset = cb[1]
            key = value
            url = preset.get("base_url") or ""
            if preset.get("custom"):
                if not key:
                    self.add_info("Usage: enter a base URL first, or use /provider add <name> <url> [key]")
                    return
                # custom flow: first field is URL, then ask for API key in a second input
                self.open_text_input_modal("Connect custom endpoint — API key", "API key (optional, Enter to skip)", ("connect_custom_key", key), mask=True)
                return
            if preset.get("needs_key") and not key:
                self.add_info(f"API key is required to connect {preset['name']}. (Esc to cancel)")
                return
            self.modal = None
            self.add_provider(preset["name"], url, key)
            self.open_models_modal()
        elif kind == "connect_custom_key":
            url = str(cb[1])
            self.modal = None
            self.add_provider("Custom", url, value)
            self.open_models_modal()
        elif kind == "custom_url":
            if not value:
                return
            self.modal = None
            self.add_provider("Custom", value, "")
            self.open_models_modal()
        elif kind == "provider_key":
            # not used by presets, kept for future OAuth-style flows
            self.modal = None

    def handle_command(self, text: str):
        parts = text.split()
        cmd = parts[0].lower()
        canon = COMMAND_BY_NAME.get(cmd.lstrip("/"), {}).get("name", cmd.lstrip("/"))
        rest = text[len(parts[0]):].strip()
        args = parts[1:]
        if canon in ("quit", "exit", "q"):
            self.running = False
        elif canon == "help":
            lines = ["Commands (type / for the autocomplete list):"]
            for c in COMMANDS:
                arg = (" " + c["args"]) if c.get("args") else ""
                lines.append(f"  /{c['name']}{arg} — {c['desc']}")
            lines.append("")
            lines.append("Keys: Enter send · / opens command search · ↑/↓ pick in lists · PgUp/PgDn scroll · "
                         "Ctrl+V paste text/image · Ctrl+Y copy final answer · Ctrl+C cancel/quit")
            lines.append("Mouse: click tabs or + (Ctrl+T) for a fresh tab · click a chip to view pasted text/image · "
                         "click in the input box to move the cursor · right-click opens a context menu (no auto-paste)")
            self.add_info("\n".join(lines))
        elif canon == "models":
            self.open_models_modal()
        elif canon == "agents":
            self.open_agents_modal()
        elif canon == "permissions":
            self.open_permissions_modal()
        elif canon == "connect":
            self.open_connect_modal()
        elif canon == "settings":
            self.open_settings_modal()
        elif canon == "cd":
            self.change_directory(rest)
        elif canon == "provider":
            self.cmd_provider(rest)
        elif canon == "theme":
            self.cmd_theme(rest)
        elif canon == "think":
            val = (rest or "").lower().strip()
            if val not in ("none", "low", "medium", "high", "default"):
                self.add_info("Usage: /think none|low|medium|high")
            else:
                self.cfg["reasoning_effort"] = val
                save_config(self.cfg)
                self.status = f"Reasoning effort: {val}"
                self.dirty = True
        elif canon == "max-tokens":
            try:
                n = int(rest)
                if not (64 <= n <= 131072):
                    raise ValueError
                self.cfg["max_tokens"] = n
                save_config(self.cfg)
                self.status = f"Max tokens: {n}"
                self.dirty = True
            except Exception:
                self.add_info(f"Usage: /max-tokens N (current {self.cfg.get('max_tokens')})")
        elif canon == "image":
            self.cmd_image(rest)
        elif canon == "skills":
            if not self.skills:
                self.add_info("No skills found. Add SKILL.md under .granite-basalt/skills/<name>/SKILL.md")
            else:
                self.add_info("Skills:\n" + "\n".join(f"  • {s.name}: {s.description}" for s in self.skills))
        elif canon == "skill":
            name = rest.strip()
            if not name:
                self.add_info("Usage: /skill <name> (see /skills)")
            else:
                out = tool_skill(self.cwd, {"name": name}, self.skills)
                self.add_info(out)
        elif canon == "copy":
            self.copy_last(False)
        elif canon == "copy-fence":
            self.copy_last(True)
        elif canon in ("new", "clear"):
            self.new_session()
        elif canon == "compact":
            self.compact_history()
        elif canon == "memory":
            self.show_memory(rest)
        elif canon == "context":
            self.show_context()
        elif canon == "stats":
            self.show_stats()
        elif canon == "init":
            self.send_prompt_text(
                "Inspect this repository and create or update a concise AGENTS.md file at the project root. "
                "Include build/test commands, architecture, coding conventions and important gotchas. "
                "Read existing files first; do not invent commands."
            )
        elif canon == "review":
            scope = rest.strip() or "uncommitted changes"
            self.send_prompt_text(
                f"Review the current git changes ({scope}). Inspect the diff and affected files, then report "
                "bugs, risks, regressions and missing tests with file/line references. Do not modify files unless asked."
            )
        else:
            self.add_info(f"Unknown command /{cmd.lstrip('/')}. Type / for the command list or /help.")

    def cmd_provider(self, rest: str):
        parts = rest.split()
        sub = (parts[0].lower() if parts else "list")
        if sub == "list":
            provs = self.cfg.get("providers") or []
            if not provs:
                self.add_info("No providers configured. Use /provider add <name> <base_url> [api_key]")
            else:
                self.add_info("Providers:\n" + "\n".join(
                    f"  • {p.get('name')}: {p.get('base_url')} (key {'set' if p.get('api_key') else 'none'}"
                    + (f", ${p.get('input_price')}/${p.get('output_price')} per Mtok" if p.get('input_price') is not None else "")
                    + ")" for p in provs))
        elif sub == "add":
            if len(parts) < 3:
                self.add_info("Usage: /provider add <name> <base_url> [api_key] [input_usd_per_mtok output_usd_per_mtok]")
                return
            name, url = parts[1], normalize_base(parts[2])
            key = parts[3] if len(parts) > 3 else ""
            pin = pout = None
            try:
                if len(parts) >= 6:
                    pin, pout = float(parts[4]), float(parts[5])
            except ValueError:
                self.add_info("Harga harus berupa angka USD per 1 juta token.")
                return
            self.add_provider(name, url, key, pin, pout)
        elif sub == "remove":
            if len(parts) < 2:
                self.add_info("Usage: /provider remove <name>")
                return
            name = parts[1].lower()
            self.cfg["providers"] = [p for p in (self.cfg.get("providers") or []) if str(p.get("name", "")).lower() != name]
            save_config(self.cfg)
            self.add_info(f"Provider removed: {name}")
            self.refresh_models()
        else:
            self.add_info("Usage: /provider add|list|remove ...")

    def cmd_theme(self, rest: str):
        name = rest.strip()
        if not name or name.lower() == "random":
            choices = [n for n in THEME_NAMES if n != self.theme.name] or THEME_NAMES
            name = random.choice(choices)
        match = next((n for n in THEME_NAMES if n.lower() == name.lower()), None)
        if not match:
            self.add_info("Themes: " + ", ".join(THEME_NAMES) + " (or /theme random)")
            return
        self.theme = Theme(match)
        self.cfg["theme"] = match
        save_config(self.cfg)
        self.status = f"Theme: {match}"
        self.add_info(f"Theme changed to {match}")
        self.dirty = True

    # ---- inline paste chips (long text / images) ----
    def new_attachment_token(self, att: dict) -> str:
        token = chr(0xE000 + self.next_token_id)
        self.next_token_id += 1
        att["token"] = token
        self.attachments[token] = att
        return token

    def token_label(self, ch: str) -> str | None:
        att = self.attachments.get(ch)
        return str(att.get("label", "")) if att else None

    def token_width(self, ch: str) -> int:
        att = self.attachments.get(ch)
        if not att:
            return 1
        return len(str(att.get("label", ""))) + 2  # one space padding on each side

    def image_attachments(self) -> list[dict]:
        out = []
        for ch in self.input:
            att = self.attachments.get(ch)
            if att and att.get("kind") == "image":
                out.append(att)
        return out

    def insert_at_cursor(self, text: str):
        self.input = self.input[: self.cursor] + text + self.input[self.cursor:]
        self.cursor += len(text)
        self.ac_index = 0
        self.cursor_blink_on = True
        self.last_blink = time.time()
        self.dirty = True

    def prune_attachments(self):
        if self.attachments:
            present = set(self.input)
            self.attachments = {k: v for k, v in self.attachments.items() if k in present}

    def expand_tokens(self, raw: str) -> tuple[str, list[dict]]:
        out: list[str] = []
        images: list[dict] = []
        for ch in raw:
            att = self.attachments.get(ch)
            if att:
                if att.get("kind") == "text":
                    out.append(str(att.get("text", "")))
                else:
                    images.append(att)
                    out.append(str(att.get("label", "image")))
            else:
                out.append(ch)
        return "".join(out), images

    def insert_pasted_text(self, txt: str) -> bool:
        txt_norm = txt.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
        if not txt_norm.strip():
            self.status = "Clipboard text is empty"
            self.dirty = True
            return False
        # Long/multi-line clipboard text becomes a compact orange chip.  Clicking the chip opens the full text.
        if "\n" in txt_norm.rstrip("\n") or len(txt_norm) > 80:
            body = txt_norm[:-1] if txt_norm.endswith("\n") and len(txt_norm) > 1 else txt_norm
            nlines = len(body.splitlines()) or 1
            label = f"{nlines} line" + ("" if nlines == 1 else "s")
            token = self.new_attachment_token({"kind": "text", "text": body, "label": label})
            self.insert_at_cursor(token)
            self.status = f"Pasted text as {label} chip - click the chip to view full text"
            return True
        txt_one = txt_norm.replace("\n", " ")
        self.insert_at_cursor(txt_one)
        self.status = f"Pasted {len(txt_one)} characters from clipboard"
        return True

    def open_chip(self, token: str) -> bool:
        att = self.attachments.get(token)
        if not att:
            return False
        if att.get("kind") == "text":
            self.modal = {"type": "viewtext", "title": f"Pasted text - {att.get('label', '')}",
                          "text": str(att.get("text", "")), "scroll": 0}
            self.dirty = True
            return True
        path = str(att.get("path", ""))
        ok = open_image_viewer(path)
        self.status = (f"Opened {att.get('label', 'image')} in image viewer" if ok
                       else f"Cannot open image viewer for {path or att.get('label', 'image')}")
        self.dirty = True
        return ok

    def remove_image_tokens(self) -> bool:
        removed = False
        new_chars = []
        for ch in self.input:
            att = self.attachments.get(ch)
            if att and att.get("kind") == "image":
                removed = True
                continue
            new_chars.append(ch)
        if removed:
            new_input = "".join(new_chars)
            self.input = new_input
            self.cursor = min(self.cursor, len(self.input))
            self.prune_attachments()
        return removed

    def attach_image_bytes(self, raw: bytes, mime: str, path_label: str):
        if len(raw) > 24 * 1024 * 1024:
            self.add_error("Image is larger than 24 MiB")
            return False
        b64 = base64.b64encode(raw).decode("ascii")
        self.image_counter += 1
        label = f"image_{self.image_counter}"
        att = {"kind": "image", "label": label, "path": path_label, "mime": mime,
               "data_uri": f"data:{mime};base64,{b64}", "size": len(raw)}
        token = self.new_attachment_token(att)
        self.insert_at_cursor(token)
        self.status = f"Attached {label}: {Path(path_label).name} ({len(raw) // 1024} KiB) - click chip to view"
        self.dirty = True
        return True

    def attach_image_file(self, path: Path) -> bool:
        if not path.is_file():
            self.add_error(f"Image not found: {path}")
            return False
        ext = path.suffix.lower()
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                ".gif": "image/gif", ".bmp": "image/bmp"}.get(ext)
        if not mime:
            mime = mimetypes.guess_type(str(path))[0] or ""
            if not mime.startswith("image/"):
                self.add_error("Unsupported image type (use png/jpg/jpeg/webp/gif/bmp)")
                return False
        try:
            return self.attach_image_bytes(path.read_bytes(), mime, str(path))
        except Exception as e:
            self.add_error(f"Cannot read image: {e}")
            return False

    def cmd_image(self, rest: str):
        if rest.strip().lower() in ("clear", "none"):
            if self.remove_image_tokens():
                self.status = "Image attachments removed"
            else:
                self.status = "No image attachments"
            self.dirty = True
            return
        p = rest.strip().strip('"').strip("'")
        if not p:
            self.add_info("Usage: /image <path to image> (or /image clear, or Ctrl+V to paste from clipboard)")
            return
        path = Path(os.path.expanduser(p))
        if not path.is_absolute():
            path = Path(self.cwd) / path
        self.attach_image_file(path)

    def paste_clipboard(self):
        """Ctrl+V / context-menu Paste: image if the clipboard has one, otherwise text."""
        self.popup = None
        img = clipboard_image_png()
        if img:
            d = cache_dir() / "pasted"
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"paste-{int(time.time() * 1000)}.png"
            try:
                path.write_bytes(img)
            except Exception:
                pass
            self.attach_image_bytes(img, "image/png", str(path))
            return
        txt = clipboard_text()
        if txt is None:
            self.status = "Nothing to paste (clipboard has no image or text)"
            self.dirty = True
            return
        self.insert_pasted_text(txt)

    # ---- right-click context menu ----
    def open_context_menu(self, x: int, y: int, token: str | None = None):
        if token and token in self.attachments:
            att = self.attachments[token]
            items = [
                {"id": "open_chip", "label": "Open image" if att.get("kind") == "image" else "View full text"},
                {"id": "remove_chip", "label": "Remove"},
                {"id": "close", "label": "Close menu"},
            ]
        else:
            items = [
                {"id": "paste", "label": "Paste from clipboard"},
                {"id": "clear_input", "label": "Clear input"},
                {"id": "copy_answer", "label": "Copy last answer"},
                {"id": "close", "label": "Close menu"},
            ]
        self.popup = {"x": int(x), "y": int(y), "index": 0, "items": items, "token": token}
        self.dirty = True

    def run_popup_action(self, item_id: str, token: str | None = None):
        self.popup = None
        if item_id == "paste":
            self.paste_clipboard()
        elif item_id == "clear_input":
            self.input = ""
            self.cursor = 0
            self.attachments = {}
            self.next_token_id = 0
            self.image_counter = 0
            self.ac_index = 0
            self.status = "Input cleared"
        elif item_id == "copy_answer":
            self.copy_last(False)
        elif item_id == "open_chip" and token:
            self.open_chip(token)
        elif item_id == "remove_chip" and token and token in self.attachments:
            self.input = self.input.replace(token, "")
            self.cursor = min(self.cursor, len(self.input))
            self.prune_attachments()
            self.status = "Attachment removed"
        self.dirty = True

    # ---- modal key handling ----
    def handle_modal_key(self, ev: tuple[str, str]):
        kind, val = ev
        m = self.modal
        if not m or kind != "key":
            return
        t = m.get("type")
        if t == "viewtext":
            if val == "esc":
                self.modal = None
            elif val == "up":
                m["scroll"] = max(0, int(m.get("scroll", 0)) - 1)
            elif val == "down":
                m["scroll"] = int(m.get("scroll", 0)) + 1
            elif val == "pgup":
                m["scroll"] = max(0, int(m.get("scroll", 0)) - 8)
            elif val == "pgdn":
                m["scroll"] = int(m.get("scroll", 0)) + 8
            elif val == "home":
                m["scroll"] = 0
            elif val == "end":
                m["scroll"] = 10 ** 9
            self.dirty = True
            return
        if t == "models":
            entries = self.modal_model_entries()
            if val == "esc":
                self.modal = None
            elif val == "up" and entries:
                m["index"] = max(0, m.get("index", 0) - 1)
            elif val == "down" and entries:
                m["index"] = min(len(entries) - 1, m.get("index", 0) + 1)
            elif val == "pgup" and entries:
                m["index"] = max(0, m.get("index", 0) - 8)
            elif val == "pgdn" and entries:
                m["index"] = min(len(entries) - 1, m.get("index", 0) + 8)
            elif val == "home":
                m["index"] = 0
            elif val == "end" and entries:
                m["index"] = len(entries) - 1
            elif val == "enter" and entries:
                sel = entries[m.get("index", 0)]
                if sel.get("kind") == "browse":
                    self.open_browser_modal()
                elif sel.get("kind") in ("online", "local_server"):
                    self.modal = None
                    self.set_endpoint(sel["base_url"], sel.get("api_key", ""), sel["model"], sel.get("provider", ""))
                else:
                    self.add_info("This entry is not selectable")
            elif val == "ctrl_q":
                self.running = False
            self.dirty = True
        elif t == "browser":
            entries = m.get("entries") or []
            if val == "esc":
                self.modal = {"type": "models", "index": 0, "loading": False}
            elif val in ("backspace", "left"):
                d = Path(m["dir"])
                if d.parent != d:
                    m["dir"] = str(d.parent)
                    m["index"] = 0
                    self.browser_refresh()
            elif val == "up" and entries:
                m["index"] = max(0, m.get("index", 0) - 1)
            elif val == "down" and entries:
                m["index"] = min(len(entries) - 1, m.get("index", 0) + 1)
            elif val == "pgup" and entries:
                m["index"] = max(0, m.get("index", 0) - 10)
            elif val == "pgdn" and entries:
                m["index"] = min(len(entries) - 1, m.get("index", 0) + 10)
            elif val == "home":
                m["index"] = 0
            elif val == "end" and entries:
                m["index"] = len(entries) - 1
            elif val == "enter" and entries:
                sel = entries[m.get("index", 0)]
                if sel.get("is_dir"):
                    m["dir"] = sel["path"]
                    m["index"] = 0
                    self.browser_refresh()
                else:
                    self.cfg["last_model_dir"] = m["dir"]
                    save_config(self.cfg)
                    self.modal = None
                    self.launch_model_path(sel["path"])
            self.dirty = True
        elif t in ("agents", "permissions", "connect", "settings"):
            entries = self.modal_list_entries()
            if val == "esc":
                self.modal = None
            elif val == "up" and entries:
                m["index"] = max(0, m.get("index", 0) - 1)
            elif val == "down" and entries:
                m["index"] = min(len(entries) - 1, m.get("index", 0) + 1)
            elif val == "home":
                m["index"] = 0
            elif val == "end" and entries:
                m["index"] = len(entries) - 1
            elif val == "enter" and entries:
                idx = m.get("index", 0)
                if t == "agents":
                    self.modal = None
                    self.select_agent(entries[idx]["id"])
                elif t == "permissions":
                    self.modal = None
                    self.select_permission_mode(entries[idx]["id"])
                elif t == "connect":
                    preset = entries[idx]
                    self.modal = None
                    if preset.get("custom"):
                        self.open_text_input_modal("Connect custom endpoint — Base URL",
                                                   "https://host/v1 (OpenAI-compatible)", ("connect_key", preset))
                    elif preset.get("needs_key"):
                        self.open_text_input_modal(f"Connect {preset['name']} — API key",
                                                   "Paste API key (stored locally in config.json, masked)",
                                                   ("connect_key", preset), mask=True)
                    else:
                        self.add_provider(preset["name"], preset["base_url"], "")
                        self.open_models_modal()
                elif t == "settings":
                    action = entries[idx]["id"]
                    if action == "theme":
                        self.modal = None
                        self.cmd_theme("random")
                    elif action == "agent":
                        self.open_agents_modal()
                    elif action == "permissions":
                        self.open_permissions_modal()
                    elif action == "think":
                        order = ["none", "low", "medium", "high"]
                        cur = self.cfg.get("reasoning_effort", "none")
                        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "none"
                        self.cfg["reasoning_effort"] = nxt
                        save_config(self.cfg)
                        self.modal = None
                        self.status = f"Reasoning effort: {nxt}"
                        self.add_info(f"Reasoning effort set to {nxt}")
            self.dirty = True
        elif t == "input":
            if val == "enter":
                self.do_modal_input_submit()
            elif val == "esc":
                self.modal = None
            elif val == "backspace" and m.get("cursor", 0) > 0:
                v = m.get("value", "")
                c = m["cursor"]
                m["value"] = v[: c - 1] + v[c:]
                m["cursor"] = c - 1
            elif val == "delete":
                v = m.get("value", "")
                c = m.get("cursor", 0)
                if c < len(v):
                    m["value"] = v[:c] + v[c + 1 :]
            elif val == "left":
                m["cursor"] = max(0, m.get("cursor", 0) - 1)
            elif val == "right":
                m["cursor"] = min(len(m.get("value", "")), m.get("cursor", 0) + 1)
            elif val == "home":
                m["cursor"] = 0
            elif val == "end":
                m["cursor"] = len(m.get("value", ""))
            elif val == "ctrl_u":
                m["value"] = ""
                m["cursor"] = 0
            elif val == "ctrl_v":
                txt = clipboard_text()
                if txt:
                    txt = txt.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
                    v = m.get("value", "")
                    c = m.get("cursor", 0)
                    m["value"] = v[:c] + txt + v[c:]
                    m["cursor"] = c + len(txt)
            self.dirty = True
        elif t == "permission":
            if val in ("y", "Y", "enter"):
                resolve_permission(m["req_id"], True)
                self.modal = None
            elif val in ("n", "N", "esc"):
                resolve_permission(m["req_id"], False)
                self.modal = None
            self.dirty = True

    def modal_list_entries(self) -> list[dict]:
        m = self.modal or {}
        t = m.get("type")
        if t == "agents":
            return AGENTS
        if t == "permissions":
            return PERMISSION_MODES
        if t == "connect":
            return CONNECT_PRESETS
        if t == "settings":
            return [
                {"id": "permissions", "name": "Permission mode",
                 "description": "Ask for approval, Approve for me, or Run automatically (current: "
                                + next((p["name"] for p in PERMISSION_MODES if p["id"] == self.permission_mode), self.permission_mode) + ")"},
                {"id": "agent", "name": "Agent",
                 "description": "Switch agent (current: " + next((a["name"] for a in AGENTS if a["id"] == self.agent), self.agent) + ")"},
                {"id": "theme", "name": "Theme",
                 "description": "Change color theme (current: " + self.theme.name + "; picks a random different theme)"},
                {"id": "think", "name": "Reasoning effort",
                 "description": "Cycle none → low → medium → high (current: " + str(self.cfg.get("reasoning_effort", "none")) + ")"},
            ]
        return []

    def apply_command_suggestion(self, cmd: dict):
        if cmd.get("args"):
            self.input = "/" + cmd["name"] + " "
            self.cursor = len(self.input)
            self.ac_index = 0
            self.status = f"/{cmd['name']} {cmd['args']} — {cmd['desc']}"
            self.dirty = True
        else:
            self.input = ""
            self.cursor = 0
            self.ac_index = 0
            self.handle_command("/" + cmd["name"])

    # ---- main key handling ----
    def handle_key(self, ev: tuple[str, str]):
        kind, val = ev
        if kind == "mouse":
            self.handle_mouse(*val)
            return
        if kind == "key" and self.popup:
            items = self.popup.get("items") or []
            if val == "esc":
                self.popup = None
                self.dirty = True
                return
            if val == "up":
                self.popup["index"] = max(0, int(self.popup.get("index", 0)) - 1)
                self.dirty = True
                return
            if val == "down":
                self.popup["index"] = min(max(0, len(items) - 1), int(self.popup.get("index", 0)) + 1)
                self.dirty = True
                return
            if val == "enter":
                idx = max(0, min(int(self.popup.get("index", 0)), max(0, len(items) - 1)))
                if items:
                    self.run_popup_action(items[idx]["id"], self.popup.get("token"))
                return
            self.popup = None
            self.dirty = True
        if self.modal:
            t = self.modal.get("type")
            if t == "permission":
                if kind == "char":
                    if val.lower() == "y":
                        resolve_permission(self.modal["req_id"], True)
                        self.modal = None
                        self.dirty = True
                    elif val.lower() == "n":
                        resolve_permission(self.modal["req_id"], False)
                        self.modal = None
                        self.dirty = True
                    return
                self.handle_modal_key(ev)
                return
            if t == "input":
                if kind == "char" and val != "\t":
                    m = self.modal
                    v = m.get("value", "")
                    c = m.get("cursor", len(v))
                    m["value"] = v[:c] + val + v[c:]
                    m["cursor"] = c + 1
                    self.dirty = True
                    return
                if kind == "char" and val == "\t":
                    return
                self.handle_modal_key(ev)
                return
            if kind == "char":
                # numeric shortcuts for pickers: 1..9 select, y/n on permission handled above
                if val.isdigit() and self.modal.get("type") in ("agents", "permissions", "connect", "settings"):
                    entries = self.modal_list_entries()
                    idx = int(val) - 1
                    if 0 <= idx < len(entries):
                        self.modal["index"] = idx
                        self.handle_modal_key(("key", "enter"))
                return
            self.handle_modal_key(ev)
            return
        sugs = command_suggestions(self.input)
        if kind == "char":
            if val == "\t":
                if sugs:
                    self.ac_index = max(0, min(self.ac_index, len(sugs) - 1))
                    self.apply_command_suggestion(sugs[self.ac_index])
                return
            self.input = self.input[: self.cursor] + val + self.input[self.cursor :]
            self.cursor += 1
            self.ac_index = 0
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
            return
        if val == "enter":
            if sugs:
                self.ac_index = max(0, min(self.ac_index, len(sugs) - 1))
                self.apply_command_suggestion(sugs[self.ac_index])
            else:
                self.submit_input()
        elif val == "shift_enter":
            self.input = self.input[: self.cursor] + "\n" + self.input[self.cursor :]
            self.cursor += 1
            self.ac_index = 0
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "shift_tab":
            self.toggle_plan_mode()
        elif val == "ctrl_tab":
            self.cycle_permission_mode()
        elif val == "ctrl_t":
            self.open_new_tab()
        elif val == "backspace":
            if self.cursor > 0:
                self.input = self.input[: self.cursor - 1] + self.input[self.cursor :]
                self.cursor -= 1
                self.prune_attachments()
                self.ac_index = 0
                self.cursor_blink_on = True
                self.last_blink = time.time()
                self.dirty = True
        elif val == "ctrl_backspace":
            if self.cursor > 0:
                cut = word_left_index(self.input, self.cursor)
                self.input = self.input[:cut] + self.input[self.cursor :]
                self.cursor = cut
                self.prune_attachments()
                self.ac_index = 0
                self.cursor_blink_on = True
                self.last_blink = time.time()
                self.dirty = True
        elif val == "delete":
            if self.cursor < len(self.input):
                self.input = self.input[: self.cursor] + self.input[self.cursor + 1 :]
                self.prune_attachments()
                self.ac_index = 0
                self.dirty = True
        elif val == "ctrl_delete":
            if self.cursor < len(self.input):
                cut = word_right_index(self.input, self.cursor)
                self.input = self.input[: self.cursor] + self.input[cut:]
                self.prune_attachments()
                self.ac_index = 0
                self.dirty = True
        elif val == "left":
            self.cursor = max(0, self.cursor - 1)
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "right":
            self.cursor = min(len(self.input), self.cursor + 1)
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "ctrl_left":
            self.cursor = word_left_index(self.input, self.cursor)
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "ctrl_right":
            self.cursor = word_right_index(self.input, self.cursor)
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "ctrl_a":
            self.cursor = 0
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "ctrl_e":
            self.cursor = len(self.input)
            self.cursor_blink_on = True
            self.last_blink = time.time()
            self.dirty = True
        elif val == "ctrl_u":
            self.input = self.input[self.cursor:]
            self.cursor = 0
            self.prune_attachments()
            self.ac_index = 0
            self.dirty = True
        elif val == "home":
            if sugs:
                self.ac_index = 0
            else:
                self.cursor = 0
            self.dirty = True
        elif val == "end":
            if sugs:
                self.ac_index = len(sugs) - 1
            else:
                self.cursor = len(self.input)
            self.dirty = True
        elif val == "up":
            if sugs:
                self.ac_index = max(0, min(self.ac_index, len(sugs) - 1) - 1)
                self.dirty = True
            else:
                self.scroll += 3
                self.dirty = True
        elif val == "down":
            if sugs:
                self.ac_index = min(len(sugs) - 1, max(0, self.ac_index) + 1)
                self.dirty = True
            else:
                self.scroll = max(0, self.scroll - 3)
                self.dirty = True
        elif val == "pgup":
            if sugs:
                self.ac_index = max(0, min(self.ac_index, len(sugs) - 1) - 8)
            else:
                self.scroll += 10
            self.dirty = True
        elif val == "pgdn":
            if sugs:
                self.ac_index = min(len(sugs) - 1, max(0, self.ac_index) + 8)
            else:
                self.scroll = max(0, self.scroll - 10)
            self.dirty = True
        elif val == "esc":
            if self.busy and self.cancel_event:
                self.cancel_event.set()
                self.status = "Cancelling..."
                self.dirty = True
            elif self.input:
                self.input = ""
                self.cursor = 0
                self.attachments = {}
                self.next_token_id = 0
                self.image_counter = 0
                self.ac_index = 0
                self.dirty = True
        elif val == "ctrl_v":
            self.paste_clipboard()
        elif val == "ctrl_y":
            self.copy_last(False)
        elif val == "ctrl_l":
            self.dirty = True
        elif val == "ctrl_c":
            now = time.time()
            if self.busy and self.cancel_event:
                self.cancel_event.set()
                self.status = "Cancelling..."
                self.dirty = True
            elif self.input:
                self.input = ""
                self.cursor = 0
                self.attachments = {}
                self.next_token_id = 0
                self.image_counter = 0
                self.ac_index = 0
                self.dirty = True
            elif now - self.last_ctrl_c < 2.0:
                self.running = False
            else:
                self.last_ctrl_c = now
                self.status = "Press Ctrl+C again to quit (or /quit)"
                self.dirty = True
        elif val == "ctrl_q":
            self.running = False


    # ---- mouse handling (click tabs/+, click chips, click input to move cursor, right-click menu) ----
    def input_click_index(self, x: int, y: int) -> int | None:
        hit = self.input_hit
        if not hit:
            return None
        top = int(hit["top"])
        inner_h = int(hit["inner_h"])
        if not (top <= y < top + inner_h):
            return None
        if not (4 <= x <= 3 + int(hit["cw"])):
            return None
        row_in_view = y - top
        li = int(hit["view_start"]) + row_in_view
        rows = hit["rows"]
        text = self.input
        if li < 0 or li >= len(rows):
            return len(text)
        row = rows[li]
        col = max(0, x - 4)
        for idx, ch, cx, w in row.get("entries") or []:
            if col < cx:
                return int(idx)
            if col < cx + w:
                return int(idx)
        return row_end_index(row)

    def handle_mouse(self, btn: str, x: int, y: int, pressed: bool):
        if btn == "wheel_up":
            if self.modal and self.modal.get("type") == "viewtext":
                self.modal["scroll"] = max(0, int(self.modal.get("scroll", 0)) - 3)
            elif not self.modal:
                self.scroll += 3
            self.dirty = True
            return
        if btn == "wheel_down":
            if self.modal and self.modal.get("type") == "viewtext":
                self.modal["scroll"] = int(self.modal.get("scroll", 0)) + 3
            elif not self.modal:
                self.scroll = max(0, self.scroll - 3)
            self.dirty = True
            return
        if not pressed:
            return  # release events are ignored

        def chip_at(px: int, py: int) -> str | None:
            for h in self.chip_hits:
                if py == h["y"] and h["x0"] <= px <= h["x1"]:
                    return h["token"]
            return None

        if btn == "right":
            tok = chip_at(x, y)
            self.open_context_menu(x, y, tok)
            return

        # Left click: open popup menu first
        if btn == "left" and self.popup:
            ph = getattr(self, "popup_hits", None)
            items = self.popup.get("items") or []
            if ph and ph["left"] <= x < ph["left"] + ph["width"] and ph["top"] <= y <= ph["inner_top"] + len(items):
                idx = y - ph["inner_top"]
                if 0 <= idx < len(items):
                    self.run_popup_action(items[idx]["id"], self.popup.get("token"))
                    return
            self.popup = None
            self.dirty = True
            return

        if self.modal:
            return

        # Tab bar (row 1): click a tab or the "+" button
        if btn == "left" and y == 1:
            ph = self.plus_hit
            if ph and ph["x0"] <= x <= ph["x1"]:
                self.open_new_tab()
                return
            for h in self.tab_hits:
                if h["y"] == 1 and h["x0"] <= x <= h["x1"]:
                    self.switch_tab(h["index"])
                    return
            return

        if btn == "left":
            tok = chip_at(x, y)
            if tok:
                self.open_chip(tok)
                return
            idx = self.input_click_index(x, y)
            if idx is not None:
                self.cursor = max(0, min(idx, len(self.input)))
                self.cursor_blink_on = True
                self.last_blink = time.time()
                self.ac_index = 0
                self.dirty = True

    # ---- event queue ----
    def drain_events(self):
        while True:
            try:
                ev = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            tag = ev[0]
            if tag == "usage":
                _, gen, ptok, ctok, prefill_tps, decode_tps = ev
                if gen == self.gen:
                    self.live_completion_est = 0
                    self.total_prompt_tokens += int(ptok or 0)
                    self.total_completion_tokens += int(ctok or 0)
                    if prefill_tps is not None:
                        self.last_prefill_tps = float(prefill_tps)
                    if decode_tps is not None:
                        self.last_decode_tps = float(decode_tps)
                    self.total_cost_usd += estimate_cost_usd(self.cfg, self.model, self.base_url,
                                                             int(ptok or 0), int(ctok or 0))
                    self.dirty = True
            elif tag == "live_metrics":
                _, gen, prefill_tps, decode_tps, approx_completion = ev
                if gen == self.gen:
                    if prefill_tps is not None:
                        self.last_prefill_tps = float(prefill_tps)
                    if decode_tps is not None:
                        self.last_decode_tps = float(decode_tps)
                    self.live_completion_est = int(approx_completion or 0)
                    self.dirty = True
            elif tag == "delta":
                _, gen, kind, text = ev
                if not self.busy or gen != self.gen:
                    continue
                if self.stream_item is None:
                    self.stream_item = Item(kind="assistant", content="", reasoning="", pending=True)
                    self.items.append(self.stream_item)
                if kind == "content":
                    self.stream_item.content += text
                else:
                    self.stream_item.reasoning += text
                self.scroll = 0
                self.dirty = True
            elif tag == "assistant_start":
                _, gen = ev
                if not self.busy or gen != self.gen:
                    continue
                self.stream_item = Item(kind="assistant", content="", reasoning="", pending=True)
                self.items.append(self.stream_item)
                self.scroll = 0
                self.dirty = True
            elif tag == "assistant_final":
                _, gen, content, reasoning, final = ev
                if not self.busy or gen != self.gen:
                    continue
                if self.stream_item is None:
                    self.stream_item = Item(kind="assistant", content="", reasoning="", pending=True)
                    self.items.append(self.stream_item)
                if content:
                    self.stream_item.content = content
                if reasoning:
                    self.stream_item.reasoning = reasoning
                self.stream_item.final = bool(final)
                self.stream_item.pending = False
                if final and content:
                    self.last_final_raw = content
                    self.memory.add(self.conversation_id, "assistant", content)
                self.stream_item = None
                self.dirty = True
            elif tag == "tool_start":
                _, gen, name, raw_args = ev
                if not self.busy or gen != self.gen:
                    continue
                self.items.append(Item(kind="tool", tool_name=name, content=raw_args, pending=True, title="running"))
                self.scroll = 0
                self.dirty = True
            elif tag == "tool_result":
                _, gen, name, output, ok = ev
                if not self.busy or gen != self.gen:
                    continue
                for it in reversed(self.items):
                    if it.kind == "tool" and it.tool_name == name and it.pending:
                        it.content = output
                        it.tool_ok = ok
                        it.pending = False
                        break
                self.scroll = 0
                self.dirty = True
            elif tag == "permission":
                _, gen, req_id, tool, arg_preview = ev
                if not self.busy or gen != self.gen:
                    resolve_permission(req_id, False)
                    continue
                self.modal = {"type": "permission", "req_id": req_id, "tool": tool, "args": arg_preview}
                self.dirty = True
            elif tag == "info":
                _, gen, text = ev
                if gen == self.gen:
                    self.add_info(text)
            elif tag == "error":
                _, gen, text = ev
                if gen == self.gen:
                    self.add_error(text)
            elif tag == "agent_done":
                _, gen, history = ev
                if gen == self.gen:
                    self.history = history
                    self.busy = False
                    self.worker_busy_gen = None
                    self.stream_item = None
                    self.cancel_event = None
                    self.live_completion_est = 0
                    self.save_session()
                    self.status = f"Ready · {self.model or 'no model'} · /models · /help"
                    self.scroll = 0
                    self.dirty = True
            elif tag == "models_refreshed":
                _, g, entries, notes = ev
                if g == self.model_refresh_gen:
                    self.model_entries = entries
                    self.model_notes = notes
                    if self.modal and self.modal.get("type") == "models":
                        self.modal["loading"] = False
                        entries_now = self.modal_model_entries()
                        self.modal["index"] = max(0, min(self.modal.get("index", 0), max(0, len(entries_now) - 1)))
                    self.dirty = True
            elif tag == "server_status":
                _, g, text = ev
                if g == self.server_launch_gen:
                    self.status = text
                    self.dirty = True
            elif tag == "server_ready":
                _, g, base, mid, path, port = ev
                if g == self.server_launch_gen:
                    self.set_endpoint(base, "", mid, f"Local Basalt :{port}", Path(path).name)
                    self.add_info(f"Local model loaded: {path} → {mid} on port {port}")
                    self.refresh_models()
            elif tag == "server_failed":
                _, g, msg = ev
                if g == self.server_launch_gen:
                    self.add_error(f"Local model failed: {msg}")
                    self.status = "Local model failed · /models"

    # ---- transcript rendering ----
    def render_markdown(self, text: str, width: int, base_color: str, code_color: str, bg: bool = True) -> list[str]:
        c = self.theme
        bg_on = c.md_bg if bg else ""
        out: list[str] = []

        def styled(txt: str, color: str | None = None, bold: bool = False) -> str:
            if len(txt) > width:
                txt = txt[:width]
            pad = max(0, width - len(txt))
            col = color or base_color
            line = bg_on + (BOLD if bold else "") + col + txt + (" " * pad if bg else "") + RESET
            return line

        in_code = False
        for raw in text.split("\n"):
            stripped = raw.strip()
            if stripped.startswith("```"):
                if not in_code:
                    in_code = True
                    lang = stripped[3:].strip() or "code"
                    txt = "  ┌─ " + lang + " " + "─" * max(0, width - len(lang) - 7)
                    out.append(styled(txt, c.md_dim))
                else:
                    in_code = False
                    txt = "  └" + "─" * max(0, width - 3)
                    out.append(styled(txt, c.md_dim))
                continue
            if in_code:
                for chunk in hard_wrap(raw, max(4, width - 3)):
                    out.append(styled("  │ " + chunk, code_color))
                continue
            if not raw:
                out.append(styled("", base_color))
                continue
            if raw.startswith("#"):
                title = raw.lstrip("#").strip()
                for chunk in word_wrap(title, width, prefix="  "):
                    out.append(styled(chunk, c.md_accent, bold=True))
            elif raw.lstrip().startswith(("- ", "* ")):
                for chunk in word_wrap(raw.strip(), width, prefix="  • "):
                    out.append(styled(chunk, base_color))
            else:
                for chunk in word_wrap(raw, width, prefix="  "):
                    out.append(styled(chunk, base_color))
        return out

    def build_transcript(self, width: int) -> list[str]:
        lines: list[str] = []
        c = self.theme
        for idx, it in enumerate(self.items):
            if idx > 0:
                lines.append("")
            if it.kind == "info":
                for ln in word_wrap(it.content, width, prefix="· ", subsequent="  "):
                    lines.append(c.dim + ln + RESET)
            elif it.kind == "error":
                for ln in word_wrap(it.content, width, prefix="✖ ", subsequent="  "):
                    lines.append(c.error + ln + RESET)
            elif it.kind == "system":
                for ln in word_wrap(it.content, width, prefix="  "):
                    lines.append(c.dim + ln + RESET)
            elif it.kind == "user":
                lines.append(c.primary + BOLD + "▌ You" + RESET)
                for ln in word_wrap(it.content, width, prefix="  "):
                    lines.append(c.user + ln + RESET)
            elif it.kind == "tool":
                spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self.spinner_i % 10] if it.pending else ("✔" if it.tool_ok else "✖")
                col = c.warn if it.pending else (c.ok if it.tool_ok else c.error)
                arg_preview = " ".join(str(it.content).split())
                lines.append(col + f"  {spin} {it.tool_name} " + RESET + c.dim + clip_plain(arg_preview, max(10, width - len(it.tool_name) - 6)) + RESET)
                if not it.pending:
                    res_lines = str(it.content).splitlines() or [""]
                    shown = res_lines[:6]
                    if len(res_lines) > 6:
                        shown.append(f"… ({len(res_lines) - 6} more lines)")
                    for rl in shown:
                        for chunk in hard_wrap(rl, max(4, width - 6))[:3]:
                            lines.append((c.dim if it.tool_ok else c.error) + "    " + chunk + RESET)
            elif it.kind == "assistant":
                label = "◆ " + APP_NAME
                if it.pending:
                    label += "  " + "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self.spinner_i % 10]
                lines.append(c.accent + BOLD + label + RESET)
                if it.reasoning:
                    rl = it.reasoning.splitlines()
                    shown = rl[:12]
                    for chunk in shown:
                        for part in hard_wrap(chunk, max(4, width - 6))[:3]:
                            lines.append(c.thinking + ITALIC + "  thinking │ " + part + RESET)
                    if len(rl) > 12:
                        lines.append(c.thinking + f"  thinking │ … ({len(rl) - 12} more lines)" + RESET)
                if it.final:
                    box_w = max(24, width - 2)
                    head = "─ FINAL ANSWER "
                    top = c.border + "╭" + head + "─" * max(0, box_w - len(head) - 2) + "╮" + RESET
                    lines.append(top)
                    inner_w = box_w - 4
                    if it.content:
                        md = self.render_markdown(it.content, inner_w, c.assistant, c.code, bg=True)
                    else:
                        md = [c.md_bg + " " * inner_w + RESET]
                    for ln in md:
                        lines.append(c.border + "│ " + RESET + ln + c.border + " │" + RESET)
                    hint = " Ctrl+Y or /copy copies raw Markdown "
                    bot = c.border + "╰" + hint + "─" * max(0, box_w - len(hint) - 2) + "╯" + RESET
                    lines.append(bot)
                else:
                    if it.content:
                        lines.extend(self.render_markdown(it.content, width, c.assistant, c.code, bg=True))
                    elif it.pending:
                        lines.append(c.dim + "  …" + RESET)

        return lines

    def build_modal_lines(self, width: int, height: int) -> list[str]:
        c = self.theme
        m = self.modal or {}
        t = m.get("type")
        out: list[str] = []
        inner_w = max(20, width - 4)

        if t == "models":
            out.append(c.accent + BOLD + "  Select model" + RESET)
            out.append(c.dim + "  ↑/↓ move · Enter select · Esc close · /provider add <name> <url> [key]" + RESET)
            if m.get("loading") and not self.model_entries:
                out.append("")
                out.append(c.dim + "  Loading models from local server and online providers..." + RESET)
            entries = self.modal_model_entries()
            if not entries:
                entries = [{"label": "Browse local model (.basalt only)...", "kind": "browse"}]
            max_rows = max(5, height - 6)
            idx = m.get("index", 0)
            start = max(0, min(idx - max_rows // 2, max(0, len(entries) - max_rows)))
            for i in range(start, min(len(entries), start + max_rows)):
                e = entries[i]
                selected = i == idx
                mark = "❯ " if selected else "  "
                label = e.get("label", "")
                if e.get("kind") == "browse":
                    label = "📁 " + label
                elif e.get("kind") == "local_server":
                    label = "● " + label
                elif e.get("kind") == "online":
                    label = "☁ " + label
                txt = clip_plain(label, inner_w - 4)
                if selected:
                    out.append(c.primary + BOLD + "  " + mark + txt + RESET)
                else:
                    out.append("  " + mark + c.assistant + txt + RESET)
            if self.model_notes:
                out.append("")
                for n in self.model_notes[:3]:
                    out.append(c.dim + "  ! " + clip_plain(n, inner_w - 4) + RESET)
            if not self.base_url:
                out.append("")
                out.append(c.dim + "  No active model yet. Local server :8080 is auto-detected." + RESET)
        elif t == "browser":
            out.append(c.accent + BOLD + "  Browse local model — .basalt files only" + RESET)
            out.append(c.dim + "  Directory: " + clip_plain(str(m.get("dir", "")), inner_w - 14) + RESET)
            out.append(c.dim + "  ↑/↓ move · Enter open/select · Backspace/← parent · Esc back" + RESET)
            entries = m.get("entries") or []
            if m.get("error"):
                out.append(c.error + "  " + str(m["error"]) + RESET)
            max_rows = max(5, height - 7)
            idx = m.get("index", 0)
            start = max(0, min(idx - max_rows // 2, max(0, len(entries) - max_rows)))
            if not entries:
                out.append("")
                out.append(c.dim + "  (no .basalt files or subdirectories here)" + RESET)
            for i in range(start, min(len(entries), start + max_rows)):
                e = entries[i]
                selected = i == idx
                is_dir = e.get("is_dir")
                prefix = "📁 " if is_dir else "🧱 "
                if e.get("name") == "..":
                    prefix = "↰ "
                label = prefix + e["name"]
                txt = clip_plain(label, inner_w - 4)
                if selected:
                    out.append(c.primary + BOLD + "  ❯ " + txt + RESET)
                else:
                    out.append("    " + (c.secondary if is_dir else c.assistant) + txt + RESET)
        elif t in ("agents", "permissions", "connect", "settings"):
            titles = {
                "agents": "Switch agent",
                "permissions": "Permission mode",
                "connect": "Connect an integration",
                "settings": "Settings",
            }
            hints = {
                "agents": "↑/↓ move · Enter select · 1-3 quick pick · Esc close",
                "permissions": "↑/↓ move · Enter select · 1-3 quick pick · Esc close",
                "connect": "Choose a provider/integration · Enter connect · Esc close",
                "settings": "↑/↓ move · Enter open · Esc close",
            }
            out.append(c.accent + BOLD + "  " + titles[t] + RESET)
            out.append(c.dim + "  " + hints[t] + RESET)
            out.append("")
            entries = self.modal_list_entries()
            idx = m.get("index", 0)
            max_rows = max(5, height - 7)
            start = max(0, min(idx - max_rows // 2, max(0, len(entries) - max_rows)))
            for i in range(start, min(len(entries), start + max_rows)):
                e = entries[i]
                selected = i == idx
                if t == "connect":
                    name = e.get("name", "")
                    detail = e.get("base_url") or "Enter a custom OpenAI-compatible base URL"
                else:
                    name = e.get("name") or e.get("label") or e.get("id", "")
                    detail = e.get("description", "")
                    if t == "permissions" and e.get("id") == self.permission_mode:
                        name = "● " + name
                    if t == "agents" and e.get("id") == self.agent:
                        name = "● " + name
                head = f"  {'❯ ' if selected else '  '}{i + 1}. {name}"
                out.append((c.primary + BOLD if selected else c.assistant) + head + RESET)
                if detail:
                    for ln in word_wrap(detail, inner_w - 8, prefix="       "):
                        out.append((c.accent if selected else c.dim) + ln + RESET)
            out.append("")
            if t == "permissions":
                cur = next((x for x in PERMISSION_MODES if x["id"] == self.permission_mode), None)
                if cur:
                    out.append(c.dim + "  Current: " + cur["name"] + " — " + cur["description"] + RESET)
            elif t == "agents":
                cur = next((x for x in AGENTS if x["id"] == self.agent), None)
                if cur:
                    out.append(c.dim + "  Current: " + cur["name"] + " — " + cur["description"] + RESET)
            elif t == "connect":
                out.append(c.dim + "  Keys are stored locally in %APPDATA%\\granite-basalt\\config.json" + RESET)
                out.append(c.dim + "  For custom pricing: /provider add <name> <url> [key] [input$ output$] per Mtok" + RESET)
        elif t == "permission":
            cur = next((x for x in PERMISSION_MODES if x["id"] == self.permission_mode), None)
            out.append(c.warn + BOLD + f"  Permission required: {m.get('tool')}" + RESET)
            out.append(c.dim + f"  Mode: {cur['name'] if cur else self.permission_mode} — {cur['description'] if cur else ''}" + RESET)
            out.append(c.dim + "  Review the arguments:" + RESET)
            out.append("")
            for ln in str(m.get("args", "")).splitlines():
                for chunk in hard_wrap(ln, inner_w - 4)[:6]:
                    out.append(c.code + "    " + chunk + RESET)
            out.append("")
            out.append(c.accent + "  [Y] Allow once     [N] Deny     (Enter = Allow, Esc = Deny)" + RESET)
            out.append(c.dim + "  Tip: /permissions changes the mode (Ask for approval · Approve for me · Run automatically)" + RESET)
        elif t == "viewtext":
            out.append(c.accent + BOLD + "  " + str(m.get("title", "Pasted text")) + RESET)
            out.append(c.dim + "  \u2191/\u2193 scroll \u00b7 PgUp/PgDn page \u00b7 Home/End \u00b7 Esc close" + RESET)
            out.append("")
            avail = max(10, inner_w - 4)
            wrapped: list[str] = []
            for raw in str(m.get("text", "")).split("\\n"):
                wrapped.extend(hard_wrap(raw, avail) if raw else [""])
            view_h = max(3, height - 5)
            max_scroll = max(0, len(wrapped) - view_h)
            scroll = max(0, min(int(m.get("scroll", 0)), max_scroll))
            m["scroll"] = scroll
            for ln in wrapped[scroll:scroll + view_h]:
                out.append(c.input_bg + c.input_fg + "  " + ln.ljust(avail) + "  " + RESET)
            if len(wrapped) > view_h:
                out.append(c.dim + f"  {scroll + 1}-{min(len(wrapped), scroll + view_h)} of {len(wrapped)} lines" + RESET)
        elif t == "input":
            out.append(c.accent + BOLD + "  " + str(m.get("title", "Input")) + RESET)
            out.append(c.dim + "  " + str(m.get("hint", "")) + RESET)
            out.append(c.dim + "  Enter submit · Esc cancel · Ctrl+V paste text" + RESET)
            out.append("")
            val = str(m.get("value", ""))
            if m.get("mask"):
                shown = "•" * len(val)
            else:
                shown = val
            # wrap input value into a visible field with a subtle background
            avail = max(10, inner_w - 4)
            chunks = hard_wrap(shown, avail) if shown else [""]
            for chunk in chunks[-4:]:
                pad = max(0, inner_w - 4 - len(chunk))
                out.append(c.input_bg + c.input_fg + "  " + chunk + " " * pad + "  " + RESET)
        return out

    def build_suggestion_lines(self, width: int, max_rows: int, sugs: list[dict], idx: int) -> list[str]:
        c = self.theme
        idx = max(0, min(idx, len(sugs) - 1))
        panel_h = max(3, min(max_rows, 11))
        rows = max(1, min(len(sugs), panel_h - 2))
        start = max(0, min(idx - rows // 2, max(0, len(sugs) - rows)))
        end = min(len(sugs), start + rows)
        inner_w = width - 4
        out: list[str] = []

        title = f" Commands  {start + 1}-{end}/{len(sugs)}  (/ search · ↑↓ scroll · PgUp/PgDn page · Tab/Enter select · Esc clear) "
        title_c = clip_plain(title, inner_w)
        pad_n = max(0, inner_w - len(title_c))
        out.append(c.menu_border + "╭─" + c.menu_bg + c.menu_sel_fg + title_c + c.menu_border + c.menu_bg
                   + "─" * pad_n + c.menu_border + "╮" + RESET)
        for i in range(start, end):
            cmd = sugs[i]
            selected = i == idx
            arg = (" " + cmd["args"]) if cmd.get("args") else ""
            name = f"/{cmd['name']}{arg}"
            avail_desc = max(0, inner_w - 2 - len(name) - 2)
            desc = clip_plain(cmd["desc"], avail_desc) if avail_desc > 2 else ""
            content = ("❯ " if selected else "  ") + name + (("  " + desc) if desc else "")
            content = clip_plain(content, inner_w)
            pad = max(0, inner_w - len(content))
            if selected:
                bg, fg = c.menu_sel_bg, c.menu_sel_fg
            else:
                bg, fg = c.menu_bg, c.menu_fg
            out.append(c.menu_border + "│" + RESET + bg + fg + content + " " * pad + RESET
                       + c.menu_border + "│" + RESET)
        hint = " ↑↓ scroll · PgUp/PgDn page · Tab/Enter select · Esc clear "
        hint_c = clip_plain(hint, inner_w)
        pad_b = max(0, inner_w - len(hint_c))
        out.append(c.menu_border + "╰─" + c.menu_bg + c.menu_dim + hint_c + c.menu_border + c.menu_bg
                   + "─" * pad_b + c.menu_border + "╯" + RESET)
        return out[:max_rows]

    def build_tab_bar(self, width: int) -> tuple[str, list[dict], dict | None]:
        c = self.theme
        n = max(1, len(self.tabs))
        labels: list[str] = []
        for i in range(n):
            if i == self.active_tab:
                items = self.items
            else:
                items = self.tabs[i].get("items") if i < len(self.tabs) else []
            labels.append(self.tab_title_for(items or [], i))
        plus_label = " + New tab "
        budget = max(8, width - len(plus_label) - 2)
        max_title = 20
        while n > 1 and sum(min(len(t), max_title) + 4 for t in labels) > budget and max_title > 6:
            max_title -= 1
        parts: list[str] = []
        hits: list[dict] = []
        cur = 1
        for i, title in enumerate(labels):
            t = title if len(title) <= max_title else title[:max_title - 1] + "."
            text = f" {i + 1} {t} "
            if i != self.active_tab and cur + len(text) > max(1, width - len(plus_label)):
                continue
            if i == self.active_tab:
                style = c.menu_sel_bg + c.menu_sel_fg
            else:
                style = c.bar_dim
            parts.append(style + text + RESET)
            hits.append({"x0": cur, "x1": cur + len(text) - 1, "y": 1, "index": i})
            cur += len(text)
            parts.append(c.bar_dim + "│" + RESET)
            cur += 1
        plus_hit = None
        if cur + len(plus_label) - 1 <= width:
            parts.append(c.bar + c.ok + BOLD + plus_label + RESET)
            plus_hit = {"x0": cur, "x1": cur + len(plus_label) - 1, "y": 1}
            cur += len(plus_label)
        fill = max(0, width - (cur - 1))
        line = "".join(parts) + c.bar + " " * fill + RESET
        return line, hits, plus_hit

    def overlay_popup(self, lines: list[str], width: int, height: int):
        c = self.theme
        p = self.popup or {}
        items = p.get("items") or []
        if not items:
            self.popup = None
            self.popup_hits = None
            return
        rows = len(items)
        pw = max(len(str(it.get("label", ""))) for it in items) + 6
        pw = max(12, min(pw, max(10, width - 2)))
        total = rows + 2
        left = max(1, min(int(p.get("x", 1)), max(1, width - pw)))
        top = max(1, min(int(p.get("y", 1)), max(1, height - total + 1)))
        prefix_n = left - 1
        rest = max(0, width - prefix_n - pw)

        def put(row: int, middle: str):
            if 1 <= row <= len(lines):
                lines[row - 1] = (c.bar + " " * prefix_n + c.menu_border + middle[0] + RESET
                                  + middle[1] + RESET + c.menu_border + middle[2] + RESET
                                  + c.bar + " " * rest + RESET)

        put(top, ("╭", c.menu_border + "─" * (pw - 2), "╮"))
        for i, it in enumerate(items):
            selected = i == int(p.get("index", 0))
            label = ("❯ " if selected else "  ") + str(it.get("label", ""))
            if len(label) > pw - 2:
                label = label[: pw - 3] + "."
            content = label.ljust(pw - 2)
            if selected:
                inner = c.menu_sel_bg + c.menu_sel_fg + content
            else:
                inner = c.menu_bg + c.menu_fg + content
            put(top + 1 + i, ("│", inner, "│"))
        put(top + 1 + rows, ("╰", c.menu_border + "─" * (pw - 2), "╯"))
        self.popup_hits = {"left": left, "top": top, "inner_top": top + 1, "width": pw, "rows": rows}

    def render(self, width: int, height: int):
        c = self.theme
        width = max(40, width)
        height = max(12, height)
        lines: list[str] = []

        # Row 1: tab bar with + New tab button
        tab_line, self.tab_hits, self.plus_hit = self.build_tab_bar(width)
        lines.append(tab_line)

        # Row 2: header - "Granite-Basalt · Ready" (Ready moved right after the brand)
        model_txt = self.model or "no model"
        ep = ""
        if self.base_url:
            ep = urllib.parse.urlsplit(self.base_url).netloc
        agent_name = next((a["name"] for a in AGENTS if a["id"] == self.agent), self.agent)
        perm_name = next((p["name"] for p in PERMISSION_MODES if p["id"] == self.permission_mode), self.permission_mode)
        spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self.spinner_i % 10] if self.busy else "◆"
        state_txt = "Busy" if self.busy else "Ready"
        left_plain = f" {spinner} {APP_NAME} · {state_txt} "
        left_styled = (c.bar + " " + spinner + " " + c.primary + BOLD + APP_NAME + RESET + c.bar + " · "
                       + c.ok + BOLD + state_txt + RESET + c.bar + " ")
        right_full = f"{model_txt} · {self.provider_name or ep or 'blank'} · {agent_name} · {perm_name} "
        right = right_full
        if len(left_plain) + len(right) + 2 > width:
            right = clip_plain(f"{model_txt} · {self.provider_name or ep or 'blank'} · {agent_name} ", max(8, width - len(left_plain) - 2))
        gap = max(0, width - len(left_plain) - len(right))
        lines.append(left_styled + c.bar + " " * gap + right + " " + RESET)
        lines.append(c.border + "─" * width + RESET)

        # Layout: tab bar(1) + header(2) + body + input box(5) + status(1)
        inner_h = 3
        body_h = max(2, height - 9)
        if self.modal:
            body = self.build_modal_lines(width, body_h)[:body_h]
            while len(body) < body_h:
                body.append("")
            lines.extend(body)
        else:
            tr = self.build_transcript(width)
            if not tr:
                tr = [c.dim + "  Fresh session. Type a prompt to start, or /models to choose a model." + RESET,
                      c.dim + "  Type / for the command list. Ctrl+V pastes text or an image from the clipboard." + RESET]
            self.scroll = max(0, min(self.scroll, max(0, len(tr) - body_h)))
            end = len(tr) - self.scroll
            start = max(0, end - body_h)
            body = tr[start:end]
            while len(body) < body_h:
                body.append("")
            if self.scroll > 0:
                body[-1] = c.warn + f"  ↑ scrolled {self.scroll} lines (PgDn to return) " + RESET
            sugs = command_suggestions(self.input)
            if sugs and body_h >= 4:
                self.ac_index = max(0, min(self.ac_index, len(sugs) - 1))
                drop = self.build_suggestion_lines(width, min(11, body_h), sugs, self.ac_index)
                body = body[: body_h - len(drop)] + drop
            lines.extend(body)

        # Input box: bright surface, colored border, green marker, 3 rows, blinking blue cursor and orange paste chips
        box_w = width
        cw = max(10, box_w - 4)
        cursor = max(0, min(self.cursor, len(self.input)))
        rows, cur_line, cur_col = layout_input(self.input, cw, cursor, self.token_width)
        view_start = max(0, min(cur_line - inner_h + 1, max(0, len(rows) - inner_h)))
        img_count = len(self.image_attachments())
        label = " Input" + (f" · {img_count} image(s)" if img_count else "") + " "
        top = (c.border + "╭─" + c.primary + BOLD + label + RESET + c.border
               + "─" * max(0, box_w - 3 - len(label)) + "╮" + RESET)
        lines.append(top)
        inner_top_y = len(lines) + 1  # 1-based screen row of first input inner line
        show_cursor = self.cursor_blink_on
        self.chip_hits = []

        def cell_style(st: str) -> str:
            if st == "placeholder":
                return c.input_dim
            if st == "cursor":
                return c.cursor_bg + c.cursor_fg
            if st == "paste":
                return c.paste_bg + c.paste_fg
            if st == "cursor_token":
                return c.cursor_bg + c.cursor_fg
            return c.input_bg + c.input_fg

        for row in range(inner_h):
            li = view_start + row
            y = inner_top_y + row
            placeholder_row = (not self.input and row == 0)
            cells: list[tuple[str, str] | None] = [None] * cw
            if placeholder_row:
                placeholder = "Type a message or / for commands"
                for j, ch in enumerate(placeholder[: max(0, cw - 1)]):
                    cells[1 + j] = (ch, "placeholder")
            else:
                if li < len(rows):
                    for idx, ch, cx, w in rows[li].get("entries") or []:
                        att = self.attachments.get(ch)
                        if att:
                            chip_txt = " " + str(att.get("label", "")) + " "
                            is_cur_tok = (li == cur_line and idx == cursor and show_cursor)
                            st = "cursor_token" if is_cur_tok else "paste"
                            vis_w = min(w, cw - cx)
                            if vis_w > 0:
                                self.chip_hits.append({"x0": 4 + cx, "x1": 4 + cx + vis_w - 1, "y": y, "token": ch})
                            for k in range(max(0, vis_w)):
                                if 0 <= cx + k < cw:
                                    cells[cx + k] = (chip_txt[k] if k < len(chip_txt) else " ", st)
                        else:
                            if 0 <= cx < cw:
                                cells[cx] = (ch, "text")
            for j in range(cw):
                if cells[j] is None:
                    cells[j] = (" ", "placeholder" if placeholder_row else "text")
            cur_is_token = False
            if self.input and cursor < len(self.input) and self.input[cursor] in self.attachments:
                cur_is_token = True
            if show_cursor and li == cur_line and not cur_is_token and 0 <= cur_col < cw:
                ch_c = cells[cur_col][0] if cells[cur_col] else " "
                cells[cur_col] = (ch_c, "cursor")
            # Compose styled runs over the fixed-width cell grid
            run_parts: list[str] = []
            j = 0
            while j < cw:
                st = cells[j][1] if cells[j] else "text"
                k = j
                txt = ""
                while k < cw and (cells[k][1] if cells[k] else "text") == st:
                    txt += cells[k][0] if cells[k] else " "
                    k += 1
                run_parts.append(cell_style(st) + txt + RESET)
                j = k
            content = "".join(run_parts)
            inner_line = (c.input_border + "│" + RESET + c.input_bg + c.input_marker + "▌" + RESET
                          + c.input_bg + " " + content + c.input_border + "│" + RESET)
            lines.append(inner_line)
        self.input_hit = {"top": inner_top_y, "inner_h": inner_h, "view_start": view_start, "cw": cw, "rows": rows}
        # Bottom border of the input box shows the working directory (where the agent runs).
        cwd_txt = str(self.cwd)
        cwd_max = max(4, box_w - 6)
        if len(cwd_txt) > cwd_max:
            cwd_txt = "…" + cwd_txt[-(cwd_max - 1):]
        hint = " " + cwd_txt + " "
        if len(hint) + 4 <= box_w:
            bottom = c.border + "╰─" + c.dim + hint + c.border + "─" * max(0, box_w - 3 - len(hint)) + "╯" + RESET
        else:
            bottom = c.border + "╰" + "─" * max(0, box_w - 2) + "╯" + RESET
        lines.append(bottom)

        # Status bar: "Build/Plan · access mode · detail"; tokens / speeds / cost right.
        right = self.usage_metrics_text(False)
        left_w = width - len(right) - 3
        if left_w < 30:
            right = self.usage_metrics_text(True)
            left_w = width - len(right) - 3
        if left_w < 12:
            right = right[: max(0, width - 14)]
            left_w = max(0, width - len(right) - 3)

        if self.busy:
            plain_left = f"{spinner} {self.status} · Ctrl+C cancel"
            plain_left = clip_plain(plain_left, max(0, left_w))
            left_styled = c.bar + " " + plain_left
            left_len = 1 + len(plain_left)
        else:
            rest = self.status
            if rest.startswith("Ready"):
                rest = rest[5:].strip(" ·")
            agent_label = "Plan" if self.agent == "plan" else "Build"
            agent_style = (c.warn + BOLD) if self.agent == "plan" else (c.accent + BOLD)
            perm_label = next((p["name"] for p in PERMISSION_MODES if p["id"] == self.permission_mode), self.permission_mode)
            perm_style = c.secondary + BOLD
            prefix_plain = agent_label + " · " + perm_label
            rest_txt = (" · " + rest) if rest else ""
            allowed_rest = max(0, left_w - 1 - len(prefix_plain) - 3)
            if rest and len(rest_txt) - 3 > allowed_rest:
                rest_txt = " · " + clip_plain(rest, allowed_rest)
            left_styled = (c.bar + " " + agent_style + agent_label + c.bar + " · " + perm_style + perm_label
                           + c.bar + rest_txt)
            left_len = 1 + len(prefix_plain) + len(rest_txt)
        pad = max(0, width - left_len - len(right) - 1)
        status_line = left_styled + " " * pad + c.accent + right + " " + RESET
        lines.append(status_line)

        if self.popup:
            self.overlay_popup(lines, width, height)
        else:
            self.popup_hits = None

        out = ["\x1b[H\x1b[?25l"]
        for i, line in enumerate(lines[:height]):
            out.append(f"\x1b[{i + 1};1H" + line + "\x1b[0m\x1b[K")
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self.last_render = time.time()

    # ---- cleanup ----
    def shutdown(self):
        try:
            self.server_mgr.stop()
        except Exception:
            pass
        # Launcher-managed local server/engine: kill the whole process tree as soon as the TUI closes.
        env_pid = (os.environ.get("GRANITE_BASALT_SERVER_PID") or "").strip()
        if env_pid.isdigit():
            try:
                if IS_WINDOWS:
                    subprocess.run(["taskkill", "/PID", env_pid, "/T", "/F"], capture_output=True, timeout=15,
                                   creationflags=CREATE_NO_WINDOW)
                else:
                    os.kill(int(env_pid), 15)
            except Exception:
                pass
        # Session memory is in-memory only: closing the connection discards it for good.
        seen: set[int] = set()
        mems = [getattr(self, "memory", None)] + [t.get("memory") for t in getattr(self, "tabs", [])]
        for mem in mems:
            if mem is None or id(mem) in seen:
                continue
            seen.add(id(mem))
            try:
                mem.conn.close()
            except Exception:
                pass
        self.save_session()


def copy_to_clipboard(text: str) -> bool:
    cmds = []
    if IS_WINDOWS:
        cmds = [["clip"]]
    elif sys.platform == "darwin":
        cmds = [["pbcopy"]]
    else:
        cmds = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    for cmd in cmds:
        try:
            if not shutil.which(cmd[0]):
                continue
            p = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, timeout=10)
            if p.returncode == 0:
                return True
        except Exception:
            continue
    return False


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="granite-basalt-tui", add_help=True)
    parser.add_argument("model_path", nargs="?", help="optional local .basalt model to launch")
    parser.add_argument("--theme", help="theme name or random")
    parser.add_argument("--base-url", help="initial OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="", help="API key for --base-url")
    parser.add_argument("--model", help="initial model id")
    parser.add_argument("--engine", help="path to basalt.exe")
    parser.add_argument("--fresh", action="store_true", help="start with a clean window (always on; kept for compatibility)")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    enable_windows_ansi()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    key_reader = KeyReader()
    app = App(args)
    # Ctrl+C in a Windows console arrives as SIGINT, not as a key byte: turn it into the same
    # cancel/quit handling as the key path instead of letting Python unwind the whole TUI.
    import signal
    sigint_flag = {"hit": False}

    def _on_sigint(signum, frame):
        sigint_flag["hit"] = True

    try:
        signal.signal(signal.SIGINT, _on_sigint)
    except Exception:
        pass
    # Alternate screen + hide cursor + enable mouse click reporting (SGR) so tabs, +, chips and
    # input clicks work, and right-click reaches the TUI instead of the terminal's built-in paste.
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h\x1b[2J\x1b[H")
    sys.stdout.flush()
    last_spin = 0.0
    try:
        while app.running:
            if sigint_flag["hit"]:
                sigint_flag["hit"] = False
                app.handle_key(("key", "ctrl_c"))
            # poll keys
            for ev in key_reader.poll():
                app.handle_key(ev)
                if not app.running:
                    break
            app.drain_events()
            now = time.time()
            if now - app.last_blink > 0.45:
                app.cursor_blink_on = not app.cursor_blink_on
                app.last_blink = now
                app.dirty = True
            if app.busy and now - last_spin > 0.12:
                app.spinner_i = (app.spinner_i + 1) % 10
                last_spin = now
                app.dirty = True
            if app.dirty or now - app.last_render > 0.5:
                size = shutil.get_terminal_size((110, 32))
                app.render(size.columns, size.lines)
                app.dirty = False
            time.sleep(0.015)
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        key_reader.restore()
        try:
            sys.stdout.write(RESET + "\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
