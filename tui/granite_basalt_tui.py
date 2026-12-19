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
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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
    }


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


def read_sse_response(resp, cancel_event, on_delta, on_tool_delta, on_finish_reason):
    """Read an OpenAI chat/completions SSE response.  Returns nothing; mutates
    tool call fragments via callbacks."""
    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "text/event-stream" not in content_type:
        raw = resp.read().decode("utf-8", "replace")
        try:
            data = json.loads(raw)
        except Exception:
            raise RuntimeError(f"server returned non-JSON response: {raw[:300]}")
        if data.get("error"):
            raise RuntimeError(str(data["error"].get("message") if isinstance(data["error"], dict) else data["error"]))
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
def build_system_prompt(cwd: str, skills: list[Skill], effort: str) -> str:
    skill_lines = "\n".join(f"- {s.name}: {s.description}" for s in skills) or "- (none installed)"
    return (
        f"You are {APP_NAME}, a capable terminal coding agent running on the user's machine.\n"
        f"Workspace: {cwd}\nPlatform: {sys.platform}\n"
        "Use the provided tools to inspect files, edit code, run commands, fetch web pages and load skills. "
        "Prefer reading files before editing them. Be concise and accurate. When you have finished the user's task, "
        "give a clear final answer in Markdown; it will be shown in a copyable Final Answer card.\n"
        f"Reasoning mode: {effort}.\n"
        f"Available skills (use the skill tool to load one):\n{skill_lines}\n"
    )


def agent_worker(ui_queue: queue.Queue, gen: int, history: list[dict], system_prompt: str, model: str,
                 base_url: str, api_key: str, cfg: dict, cancel_event: threading.Event, skills: list[Skill],
                 cwd: str):
    history = json.loads(json.dumps(history))  # copy
    effort = cfg.get("reasoning_effort", "none")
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
                "tools": TOOL_SPECS, "tool_choice": "auto",
            }
            if effort and effort != "default":
                payload["reasoning_effort"] = effort
            payload["chat_template_kwargs"] = {"enable_thinking": effort not in ("none", "off", "")}
            data = json.dumps(payload).encode("utf-8")
            headers = http_headers(api_key, "text/event-stream")
            headers["Content-Type"] = "application/json"
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")

            ui_queue.put(("assistant_start", gen))
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: dict[int, dict] = {}
            finish = {"reason": None}

            def on_delta(kind, text):
                if kind == "content":
                    content_parts.append(text)
                else:
                    reasoning_parts.append(text)
                ui_queue.put(("delta", gen, kind, text))

            def on_tool_delta(idx, tcid, name, args):
                tc = tool_calls.setdefault(int(idx), {"id": "", "name": "", "arguments": ""})
                if tcid and not tc["id"]:
                    tc["id"] = tcid
                if name:
                    tc["name"] += name
                if args:
                    tc["arguments"] += args

            def on_finish_reason(r):
                finish["reason"] = r

            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    read_sse_response(resp, cancel_event, on_delta, on_tool_delta, on_finish_reason)
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", "replace")[:500]
                except Exception:
                    pass
                raise RuntimeError(f"HTTP {e.code} {e.reason}: {body}")
            except urllib.error.URLError as e:
                raise RuntimeError(f"Cannot reach {url}: {e.reason}")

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
                    if name in MUTATING_TOOLS:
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
    except Exception:
        pass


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

    def poll(self) -> list[tuple[str, str]]:
        """Return available key events; each is (kind, value)."""
        events: list[tuple[str, str]] = []
        if self.is_windows:
            import msvcrt
            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    events.append(("key", {
                        "H": "up", "P": "down", "K": "left", "M": "right", "I": "pgup", "Q": "pgdn",
                        "G": "home", "O": "end", "S": "delete",
                    }.get(code, "unknown")))
                else:
                    events.append(self._map_char(ch))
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
                    while sel.select([self.posix_fd], [], [], 0.01)[0] and len(seq) < 5:
                        seq += os.read(self.posix_fd, 1)
                    if seq.startswith(b"[") or seq.startswith(b"O"):
                        code = seq[-1:]
                        events.append(("key", {b"A": "up", b"B": "down", b"C": "right", b"D": "left",
                                               b"5": "pgup", b"6": "pgdn", b"H": "home", b"F": "end",
                                               b"3": "delete"}.get(code, "unknown")))
                    else:
                        events.append(("key", "esc"))
                else:
                    try:
                        ch = b.decode("utf-8")
                    except Exception:
                        continue
                    events.append(self._map_char(ch))
        except Exception:
            pass
        return events

    @staticmethod
    def _map_char(ch: str) -> tuple[str, str]:
        if ch in ("\r", "\n"):
            return ("key", "enter")
        if ch == "\x08":
            return ("key", "backspace")
        if ch == "\x7f":
            return ("key", "backspace")
        if ch == "\x03":
            return ("key", "ctrl_c")
        if ch == "\x19":
            return ("key", "ctrl_y")
        if ch == "\x11":
            return ("key", "ctrl_q")
        if ch == "\x1b":
            return ("key", "esc")
        if ch == "\t":
            return ("char", "\t")
        if ch == "\x0c":
            return ("key", "ctrl_l")
        if ord(ch) >= 32:
            return ("char", ch)
        return ("key", "unknown")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class App:
    def __init__(self, args):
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
        self.pending_images: list[dict] = []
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

        # args: optional initial server / model
        if getattr(args, "base_url", None):
            self.base_url = normalize_base(args.base_url)
            self.api_key = getattr(args, "api_key", "") or ""
            self.model = getattr(args, "model", None)
            if not self.model:
                try:
                    ids = fetch_model_ids(self.base_url, self.api_key, timeout=2.5)
                    self.model = ids[0] if ids else None
                except Exception:
                    self.model = None
            if self.model:
                netloc = urllib.parse.urlsplit(self.base_url).netloc
                if netloc.startswith("127.0.0.1") or netloc.startswith("localhost"):
                    self.provider_name = f"Local Basalt :{urllib.parse.urlsplit(self.base_url).port or 80}"
                else:
                    self.provider_name = netloc
                self.status = f"Model: {self.model} · {self.provider_name} · /models · /help"
        self.restore_last_session()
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

    # ---- session ----
    def session_path(self) -> Path:
        return sessions_dir() / "last.json"

    def save_session(self):
        try:
            tmp = self.session_path().with_suffix(".tmp")
            tmp.write_text(json.dumps({"history": self.history}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.session_path())
        except Exception:
            pass

    def restore_last_session(self):
        if getattr(self.args, "fresh", False):
            return
        try:
            p = self.session_path()
            if not p.exists():
                return
            data = json.loads(p.read_text(encoding="utf-8"))
            hist = data.get("history")
            if not isinstance(hist, list) or not hist:
                return
            self.history = hist
            self.add_info("Restored previous session (use /new to start fresh).")
            for m in hist:
                role = m.get("role")
                if role == "user":
                    c = m.get("content")
                    if isinstance(c, list):
                        txt = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                        imgs = sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_url")
                        if imgs:
                            txt += f"  [{imgs} image(s)]"
                    else:
                        txt = str(c or "")
                    self.items.append(Item(kind="user", content=txt))
                elif role == "assistant" and m.get("content"):
                    self.items.append(Item(kind="assistant", content=str(m["content"]), final=True))
            if hist and hist[-1].get("role") == "assistant":
                self.last_final_raw = str(hist[-1].get("content") or "")
        except Exception:
            pass

    def new_session(self):
        if self.busy:
            self.add_info("Cancel the current generation first (Ctrl+C).")
            return
        self.history = []
        self.items = []
        self.last_final_raw = ""
        self.save_session()
        self.add_info("New conversation. /models to choose a model.")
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
        text = self.input.strip()
        if not text:
            return
        self.input = ""
        self.cursor = 0
        if text.startswith("/"):
            self.handle_command(text)
            return
        if not self.base_url or not self.model:
            self.add_info("No model selected. Use /models to choose a local .basalt model or an online provider.")
            self.status = "No model selected · /models"
            return
        if self.busy:
            self.add_info("Still generating; press Ctrl+C to cancel.")
            return
        has_images = bool(self.pending_images)
        display = text + (f"  [{len(self.pending_images)} image(s)]" if has_images else "")
        self.items.append(Item(kind="user", content=display))
        if has_images:
            parts = [{"type": "text", "text": text}]
            for img in self.pending_images:
                parts.append({"type": "image_url", "image_url": {"url": img["data_uri"]}})
            user_msg = {"role": "user", "content": parts}
        else:
            user_msg = {"role": "user", "content": text}
        self.history.append(user_msg)
        self.pending_images = []
        self.scroll = 0
        self.start_agent()

    def start_agent(self):
        self.busy = True
        self.gen += 1
        gen = self.gen
        self.worker_busy_gen = gen
        self.cancel_event = threading.Event()
        self.status = f"Thinking... · {self.model}"
        self.dirty = True
        sys_prompt = build_system_prompt(self.cwd, self.skills, self.cfg.get("reasoning_effort", "none"))
        cfg_copy = json.loads(json.dumps(self.cfg))
        threading.Thread(
            target=agent_worker,
            args=(self.ui_queue, gen, self.history, sys_prompt, self.model, self.base_url, self.api_key,
                  cfg_copy, self.cancel_event, self.skills, self.cwd),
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

    def handle_command(self, text: str):
        parts = text.split()
        cmd = parts[0].lower()
        rest = text[len(parts[0]):].strip()
        args = parts[1:]
        if cmd in ("/quit", "/exit", "/q"):
            self.running = False
        elif cmd == "/help":
            self.add_info(
                "Commands: /models  /model  /provider add <name> <base_url> [api_key] | list | remove <name> | "
                "/theme [name|random]  /think <none|low|medium|high>  /max-tokens <N>  /image <path>|clear  "
                "/skills  /copy  /copy-fence  /new  /clear  /quit\n"
                "Keys: Enter send · PgUp/PgDn scroll · Ctrl+C cancel/quit · Ctrl+Y copy final answer"
            )
        elif cmd in ("/models", "/model"):
            self.open_models_modal()
        elif cmd == "/provider":
            self.cmd_provider(rest)
        elif cmd == "/theme":
            self.cmd_theme(rest)
        elif cmd == "/think":
            val = (rest or "").lower().strip()
            if val not in ("none", "low", "medium", "high", "default"):
                self.add_info("Usage: /think none|low|medium|high")
            else:
                self.cfg["reasoning_effort"] = val
                save_config(self.cfg)
                self.status = f"Reasoning effort: {val}"
                self.dirty = True
        elif cmd in ("/max-tokens", "/max"):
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
        elif cmd == "/image":
            self.cmd_image(rest)
        elif cmd == "/skills":
            if not self.skills:
                self.add_info("No skills found. Add SKILL.md under .granite-basalt/skills/<name>/SKILL.md")
            else:
                self.add_info("Skills:\n" + "\n".join(f"  • {s.name}: {s.description}" for s in self.skills))
        elif cmd == "/copy":
            self.copy_last(False)
        elif cmd == "/copy-fence":
            self.copy_last(True)
        elif cmd in ("/new", "/clear"):
            self.new_session()
        else:
            self.add_info(f"Unknown command {cmd}. Try /help")

    def cmd_provider(self, rest: str):
        parts = rest.split()
        sub = (parts[0].lower() if parts else "list")
        if sub == "list":
            provs = self.cfg.get("providers") or []
            if not provs:
                self.add_info("No providers configured. Use /provider add <name> <base_url> [api_key]")
            else:
                self.add_info("Providers:\n" + "\n".join(
                    f"  • {p.get('name')}: {p.get('base_url')} (key {'set' if p.get('api_key') else 'none'})" for p in provs))
        elif sub == "add":
            if len(parts) < 3:
                self.add_info("Usage: /provider add <name> <base_url> [api_key]")
                return
            name, url = parts[1], normalize_base(parts[2])
            key = parts[3] if len(parts) > 3 else ""
            provs = [p for p in (self.cfg.get("providers") or []) if str(p.get("name", "")).lower() != name.lower()]
            provs.append({"name": name, "base_url": url, "api_key": key})
            self.cfg["providers"] = provs
            save_config(self.cfg)
            self.add_info(f"Provider added: {name} ({url}). Refreshing models...")
            self.refresh_models()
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

    def cmd_image(self, rest: str):
        if rest.strip().lower() in ("clear", "none"):
            self.pending_images = []
            self.status = "Image attachments cleared"
            self.dirty = True
            return
        p = rest.strip().strip('"').strip("'")
        if not p:
            self.add_info("Usage: /image <path to image> (or /image clear)")
            return
        path = Path(os.path.expanduser(p))
        if not path.is_absolute():
            path = Path(self.cwd) / path
        if not path.is_file():
            self.add_error(f"Image not found: {path}")
            return
        ext = path.suffix.lower()
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                ".gif": "image/gif", ".bmp": "image/bmp"}.get(ext)
        if not mime:
            mime = mimetypes.guess_type(str(path))[0] or ""
            if not mime.startswith("image/"):
                self.add_error("Unsupported image type (use png/jpg/jpeg/webp/gif/bmp)")
                return
        try:
            raw = path.read_bytes()
            if len(raw) > 24 * 1024 * 1024:
                self.add_error("Image is larger than 24 MiB")
                return
            b64 = base64.b64encode(raw).decode("ascii")
            self.pending_images.append({"path": str(path), "mime": mime,
                                        "data_uri": f"data:{mime};base64,{b64}", "size": len(raw)})
            self.status = f"Attached image: {path.name} ({len(raw) // 1024} KiB) · /image clear to remove"
            self.add_info(f"Image attached to next message: {path} ({mime}, {len(raw) // 1024} KiB)")
            self.dirty = True
        except Exception as e:
            self.add_error(f"Cannot read image: {e}")

    # ---- modal key handling ----
    def handle_modal_key(self, ev: tuple[str, str]):
        kind, val = ev
        m = self.modal
        if not m or kind != "key":
            return
        t = m.get("type")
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
        elif t == "permission":
            if val in ("y", "Y", "enter"):
                resolve_permission(m["req_id"], True)
                self.modal = None
            elif val in ("n", "N", "esc"):
                resolve_permission(m["req_id"], False)
                self.modal = None
            self.dirty = True

    # ---- main key handling ----
    def handle_key(self, ev: tuple[str, str]):
        kind, val = ev
        if self.modal:
            if self.modal.get("type") != "permission" and kind == "char":
                # ignore text while pickers open
                return
            if self.modal.get("type") == "permission" and kind == "char":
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
        if kind == "char":
            if val == "\t":
                return
            self.input = self.input[: self.cursor] + val + self.input[self.cursor :]
            self.cursor += 1
            self.dirty = True
            return
        if val == "enter":
            self.submit_input()
        elif val == "backspace":
            if self.cursor > 0:
                self.input = self.input[: self.cursor - 1] + self.input[self.cursor :]
                self.cursor -= 1
                self.dirty = True
        elif val == "delete":
            if self.cursor < len(self.input):
                self.input = self.input[: self.cursor] + self.input[self.cursor + 1 :]
                self.dirty = True
        elif val == "left":
            self.cursor = max(0, self.cursor - 1)
            self.dirty = True
        elif val == "right":
            self.cursor = min(len(self.input), self.cursor + 1)
            self.dirty = True
        elif val == "home":
            self.cursor = 0
            self.dirty = True
        elif val == "end":
            self.cursor = len(self.input)
            self.dirty = True
        elif val == "pgup":
            self.scroll += 10
            self.dirty = True
        elif val == "pgdn":
            self.scroll = max(0, self.scroll - 10)
            self.dirty = True
        elif val == "up":
            self.scroll += 3
            self.dirty = True
        elif val == "down":
            self.scroll = max(0, self.scroll - 3)
            self.dirty = True
        elif val == "esc":
            if self.busy and self.cancel_event:
                self.cancel_event.set()
                self.status = "Cancelling..."
                self.dirty = True
            elif self.input:
                self.input = ""
                self.cursor = 0
                self.dirty = True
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
                self.dirty = True
            elif now - self.last_ctrl_c < 2.0:
                self.running = False
            else:
                self.last_ctrl_c = now
                self.status = "Press Ctrl+C again to quit (or /quit)"
                self.dirty = True
        elif val == "ctrl_q":
            self.running = False

    # ---- event queue ----
    def drain_events(self):
        while True:
            try:
                ev = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            tag = ev[0]
            if tag == "delta":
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
    def render_markdown(self, text: str, width: int, base_color: str, code_color: str) -> list[str]:
        out: list[str] = []
        in_code = False
        for raw in text.split("\n"):
            stripped = raw.strip()
            if stripped.startswith("```"):
                if not in_code:
                    in_code = True
                    lang = stripped[3:].strip() or "code"
                    out.append(self.theme.dim + f"  ┌─ {lang} " + "─" * max(0, width - len(lang) - 6) + RESET)
                else:
                    in_code = False
                    out.append(self.theme.dim + "  └" + "─" * max(0, width - 3) + RESET)
                continue
            if in_code:
                for chunk in hard_wrap(raw, max(4, width - 3)):
                    out.append(code_color + "  │ " + chunk + RESET)
                continue
            if not raw:
                out.append("")
                continue
            if raw.startswith("#"):
                title = raw.lstrip("#").strip()
                for chunk in word_wrap(title, width, prefix="  "):
                    out.append(self.theme.accent + BOLD + chunk + RESET)
            elif raw.lstrip().startswith(("- ", "* ")):
                for chunk in word_wrap(raw.strip(), width, prefix="  "):
                    out.append(base_color + chunk + RESET)
            else:
                for chunk in word_wrap(raw, width, prefix="  "):
                    out.append(base_color + chunk + RESET)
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
                    if it.content:
                        md = self.render_markdown(it.content, box_w - 4, c.assistant, c.code)
                    else:
                        md = [c.dim + "(empty)" + RESET]
                    for ln in md:
                        pad = max(0, box_w - 4 - vis_len(ln))
                        lines.append(c.border + "│ " + RESET + ln + " " * pad + c.border + " │" + RESET)
                    hint = " Ctrl+Y or /copy copies raw Markdown "
                    bot = c.border + "╰" + hint + "─" * max(0, box_w - len(hint) - 2) + "╯" + RESET
                    lines.append(bot)
                else:
                    if it.content:
                        lines.extend(self.render_markdown(it.content, width, c.assistant, c.code))
                    elif it.pending:
                        lines.append(c.dim + "  …" + RESET)
        return lines

    def build_modal_lines(self, width: int, height: int) -> list[str]:
        c = self.theme
        m = self.modal or {}
        out: list[str] = []
        inner_w = max(20, width - 4)
        if m.get("type") == "models":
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
        elif m.get("type") == "browser":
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
        elif m.get("type") == "permission":
            out.append(c.warn + BOLD + f"  Permission required: {m.get('tool')}" + RESET)
            out.append(c.dim + "  The model wants to run a mutating tool. Review the arguments:" + RESET)
            out.append("")
            for ln in str(m.get("args", "")).splitlines():
                for chunk in hard_wrap(ln, inner_w - 4)[:6]:
                    out.append(c.code + "    " + chunk + RESET)
            out.append("")
            out.append(c.accent + "  [Y] Allow once     [N] Deny     (Enter = Allow, Esc = Deny)" + RESET)
        return out

    def render(self, width: int, height: int):
        c = self.theme
        width = max(40, width)
        height = max(12, height)
        lines: list[str] = []
        # header
        model_txt = self.model or "no model"
        ep = ""
        if self.base_url:
            ep = urllib.parse.urlsplit(self.base_url).netloc
        spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self.spinner_i % 10] if self.busy else "◆"
        left = f" {spinner} {APP_NAME} "
        right = f"{model_txt} · {self.provider_name or ep or 'blank'} "
        gap = max(0, width - len(left) - len(right) - 2)
        lines.append(c.bar + BOLD + left + " " * gap + right + RESET)
        lines.append(c.border + "─" * width + RESET)
        body_h = height - 4
        if self.modal:
            body = self.build_modal_lines(width, height)[:body_h]
            while len(body) < body_h:
                body.append("")
            lines.extend(body)
        else:
            tr = self.build_transcript(width)
            if not tr:
                tr = [c.dim + "  Start a conversation. Type a prompt, or /models to choose a model." + RESET,
                      c.dim + "  Commands: /models  /provider  /image <path>  /theme  /skills  /copy  /help" + RESET]
            self.scroll = max(0, min(self.scroll, max(0, len(tr) - body_h)))
            end = len(tr) - self.scroll
            start = max(0, end - body_h)
            body = tr[start:end]
            while len(body) < body_h:
                body.append("")
            # add scroll indicator if scrolled
            if self.scroll > 0:
                ind = c.warn + f" ↓ scrolled {self.scroll} lines (PgDn to return) " + RESET
                body[-1] = ind
            lines.extend(body)
        # input row
        prompt = "› "
        avail = max(10, width - len(prompt) - 1)
        cursor = max(0, min(self.cursor, len(self.input)))
        view_start = 0
        if cursor > avail:
            view_start = cursor - avail
        view = self.input[view_start : view_start + avail]
        img_tag = f" [{len(self.pending_images)} image(s)]" if self.pending_images else ""
        input_line = c.primary + BOLD + prompt + RESET + c.assistant + view + RESET + c.secondary + img_tag
        lines.append(input_line)
        # status row
        status = self.status
        if self.busy:
            status = f"{spinner} {status} · Ctrl+C cancel"
        status_line = c.bar_dim + " " + clip_plain(status, width - 2) + RESET
        lines.append(status_line)

        out = ["\x1b[H"]
        for i, line in enumerate(lines[:height]):
            out.append(f"\x1b[{i + 1};1H" + line + "\x1b[0m\x1b[K")
        cursor_col = len(prompt) + (cursor - view_start) + 1
        out.append(f"\x1b[{height - 1};{max(1, min(width, cursor_col))}H\x1b[?25h")
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self.last_render = time.time()

    # ---- cleanup ----
    def shutdown(self):
        try:
            self.server_mgr.stop()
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
    parser.add_argument("--fresh", action="store_true", help="do not restore last session")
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
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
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
            sys.stdout.write(RESET + "\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
