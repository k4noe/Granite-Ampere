# Granite-Basalt — Plan & Checklist

Status: **Plan A MVP + Phase A2 Rust TUI + Rusting R0-R7 (available packs) implemented** (2026-12-20). Rusting engine phases R0/R1/R2/R3/R4/R5/R6 complete; Phase R7 completed for all packs currently on disk: Qwen4-Exp, Gemma 4 26B-A4B and Inkling 2 Mini each have an independent Rust model crate and native SM86 CUDA engine, with greedy token parity against the C++ engine. Remaining architectures (GLM-5.3-Flash, ERNIE-5.5, DeepSeek-V4.1, Hy4-flash, Qwen3.5/Hybrid, Mistral 5, Muse Glimmer) stay pending until their packs are available. Old Plan B is merged into R2-R7 below.

## PLAN A — Granite-Basalt TUI + `basalt.exe --ui`

### Goals

- `basalt.exe --ui` opens the Granite-Basalt TUI directly, with **no model loaded by default**.
- `/models` lets the user choose:
  - an online / OpenAI-compatible provider model (configured with `/provider add ...` or env),
  - an existing local Basalt server (auto-detected on `127.0.0.1:8080`),
  - a **local `.basalt` model** through a built-in file browser that filters to `.basalt` files and starts the server automatically.
- TUI title/branding/paths/theme are **Granite-Basalt**, not OpenCode.
- Random colored theme, persisted per install, different style from OpenCode.
- Keep agent tools: read, write, edit, patch, glob, grep, bash/shell, webfetch, websearch, skill.
- Keep skills: `SKILL.md` discovery from `.granite-basalt/skills`, `.granite/skills`, `.claude/skills`, `.opencode/skills`, and config dir.
- Image input: `/image <path>` attaches an image to the next message; sends OpenAI `image_url` data URI so Basalt vision works.
- Browsing: `websearch` + `webfetch` tools.
- Final answers are wrapped in a bordered “Final Answer” card; raw Markdown is copyable with `Ctrl+Y` / `/copy`.

### Implementation checklist

#### Plan & docs
- [x] Create `PLAN.MD` checklist (this file)
- [x] Update `CHANGELOG.md` before commit/push
- [x] Update `README.md` with `basalt.exe --ui` usage and `/models`, `/provider`, `/image`, `/copy`, `/theme`, `/skill`

#### Launcher / entrypoint
- [x] Add `basalt.exe --ui` (also `--UI`, `-ui`, `ui`) dispatch in C++ startup
- [x] Add `src/program/cli/ui.cpp` / `ui.hpp`: locate `tui/granite_basalt_tui.py`, locate Python interpreter, forward args, keep user CWD, pass engine path via `GRANITE_BASALT_ENGINE`
- [x] Add `ui.cpp` to CMake `basalt` target
- [x] Rebuild `basalt.exe` and sync to `C:\AI\Inference_engine\Basalt_ampere\bin`
- [x] Sync `tui/` to `C:\AI\Inference_engine\Basalt_ampere\tui`
- [x] Add Rust binary packaging/build integration (done in Phase A2 below: `build.bat` builds `granite-basalt-tui.exe` into `bin/`)

#### TUI (Phase A MVP — Python stdlib fallback)
- [x] ANSI full-screen TUI using Python stdlib only (Rust toolchain missing and rustup/crates network unavailable in this environment; see Notes)
- [x] Windows virtual-terminal + keyboard input (arrows, PgUp/PgDn, Backspace, Delete, Home/End, Ctrl+C/Ctrl+Y, POSIX raw fallback)
- [x] Granite-Basalt header/logo/status/input/transcript layout
- [x] Random theme palette, persisted in config; `/theme [name|random]`; 5 built-in themes (Basalt Ember, Magma Dusk, Granite Tide, Obsidian Moss, Cobalt Quarry)
- [x] Streaming SSE chat against OpenAI-compatible `/v1/chat/completions`
- [x] Reasoning content display + `/think none|low|medium|high`
- [x] Final answer card + `Ctrl+Y` / `/copy` raw Markdown via clipboard (`clip`/pbcopy/xclip/wl-copy); `/copy-fence`
- [x] `/models` modal:
  - [x] Browse local `.basalt` files UI (directories + `.basalt` files only; case-insensitive extension filter; parent navigation)
  - [x] Auto-detect local Basalt server at `http://127.0.0.1:8080/v1`
  - [x] Online providers from config/env (`/provider add <name> <base_url> [api_key]`, `/provider list`, `/provider remove <name>`)
  - [x] Model list refresh, select model
- [x] Local model launch: spawn `basalt.exe serve <file>` on a free port 8080-8119, redirect logs to cache, poll `/health`, auto-select loaded model, stop server on exit/switch (`taskkill /T /F` on Windows)
- [x] Qwen4 tuned auto-launch args (same as launcher incl. `--drafter mtp`, 131072 ctx, int8 KV, vision dynamic); other models use safe default `--fit-max-tokens --vision dynamic`; override via config `local_model_args`
- [x] Agent tool loop with OpenAI function calling and permission prompt for mutating/shell tools (write/edit/patch/bash)
- [x] Tools: read, write, edit, patch, glob, grep, bash (alias shell), webfetch, websearch, skill
- [x] Skills discovery + `/skills` + `skill` tool
- [x] Image attachment `/image <path>` and `/image clear`, MIME detection, base64 data URI
- [x] Commands: `/help`, `/models`, `/model`, `/provider`, `/theme`, `/think`, `/max-tokens`, `/image`, `/copy`, `/copy-fence`, `/skills`, `/new`, `/clear`, `/quit`
- [x] Session history saved locally (`%APPDATA%\granite-basalt\sessions\last.json` / config dir) and restored on next launch (`--fresh` to skip) — **superseded by Follow-up 4: every launch now starts clean, no session restore**
- [x] Graceful cleanup: restore terminal, stop spawned model server
- [x] `basalt.exe --ui --version` / `--help` verified through installed runtime
- [x] Headless integration test: local `.basalt` launch → server ready (22s) → streaming chat "OK" → shutdown
- [x] Mock SSE test: tool_call parse → `read` tool execute → tool result → final answer (2 API calls, no errors)
- [x] Browser extension filter unit test: only `.basalt` / `.BASALT` files listed, other files excluded

#### Acceptance for Phase A MVP
- [x] `basalt.exe --ui` opens Granite-Basalt TUI standalone with blank model (entrypoint verified; fullscreen interactive recommended in a real terminal)
- [x] `/models` shows local `.basalt` browser that only lists `.basalt` files
- [x] Selecting a local `.basalt` file starts server, waits for loaded, and chats with it (headless integration passed)
- [x] Selecting an online/OpenAI-compatible model works (implemented; live online endpoint not reachable from this environment, tested via mock SSE server)
- [x] Streaming response, tool calls, skills, image attach, browsing tools implemented (network-dependent websearch/webfetch unverified live due no outbound network)
- [x] Final answer wrapped and copyable with `Ctrl+Y` / `/copy` (clipboard tested: returns True and reads back)
- [x] Operation without Node.js and without third-party Python packages

### Known limitations / Phase A follow-ups
- `basalt.exe serve MODEL --ui` not added yet; use `basalt.exe --ui` then `/models` (or `basalt.exe --ui MODEL.basalt` to auto-launch).
- ~~TUI is currently Python stdlib fallback; port to Rust (Phase A2) once toolchain/crates are available.~~ **Done in Phase A2 (2026-12-20): Rust `granite-basalt-tui` is preferred; Python TUI is fallback.**
- Online providers were validated with a local mock SSE server because `static.rust-lang.org` / external HTTPS is unreachable in this environment; websearch/webfetch likewise implemented but not live-tested.
- Images require a vision-capable model (e.g. Qwen4 with `--vision dynamic`); attachment path only (no clipboard image paste yet).

### Plan A follow-up enhancements (2026-12-19, implemented)
- [x] Bottom-right status bar metrics: cumulative prompt+completion tokens, last prefill t/s, last decode t/s, estimated USD cost (Basalt `timings`/`usage`; local endpoints `$0.0000`; online built-in table or per-provider prices via `/provider add ... input$ output$`)
- [x] Taller 3-row input box with brighter background, colored border and left `▌` marker; placeholder + key hints
- [x] `Ctrl+V` pastes text or clipboard image (Windows PowerShell STA `System.Windows.Forms.Clipboard::GetImage`; image saved as PNG attachment; text fallback via Clipboard::GetText; POSIX fallback wl-paste/xclip)
- [x] `/` live command autocomplete/search dropdown above the prompt with `↑/↓`, `Tab`/`Enter`, matches OpenCode-style command list: `/models`, `/agents`, `/connect`, `/permissions`, `/cd`, `/provider`, `/theme`, `/think`, `/max-tokens`, `/image`, `/skills`, `/skill`, `/copy`, `/copy-fence`, `/new`, `/clear`, `/compact`, `/init`, `/review`, `/stats`, `/settings`, `/help`, `/quit`
- [x] `/agents` modal (Build / Plan / Ask; tool set filtered per agent and system prompt updated; Plan read-only; Ask no tools)
- [x] `/connect` integration modal (OpenAI, OpenRouter, DeepSeek, Ollama, LM Studio, custom base URL + API key input modal)
- [x] `/permissions` + `/settings` dropdown with 3 modes: Ask for approval (all tools + internet), Approve for me (only risky edits/shell), Run automatically (never ask; full access); header shows active agent + mode
- [x] `/cd` changes working directory and reloads skills; `/compact` trims old history; `/stats` shows full session stats; `/init` and `/review` send guided agent prompts
- [x] Verified: autocomplete matches, render layout, agents/permissions/cd/connect modals, clipboard text paste, clipboard image paste (PNG attach), mock SSE usage/timings events, real Qwen4 local-launch chat with metrics (tok/prefill/decode/cost) populated

### Plan A follow-up 2 (2026-12-19, implemented)
- [x] `Shift+Enter` = newline in prompt input
- [x] `Ctrl+Backspace` = delete previous word; `Ctrl+Delete` = delete next word; `Ctrl+Left/Right` = move by word
- [x] Blinking thick blue block cursor drawn inside the input box (custom cell highlight, terminal caret hidden)
- [x] Assistant Markdown rendered on a slightly different background surface (including Final Answer card)
- [x] Periodic prefill/decode speed updates during generation (`return_progress`/`prompt_progress` on local Basalt + streaming-delta estimate live events), exact usage/timings settle at finish
- [x] Status bar `Ready · Build` / `Ready · Plan`; `Shift+Tab` toggles Build ↔ Plan; Plan badge green
- [x] Read `context.txt` and implemented host-side infinite context: SQLite + FTS5 persistent memory (`memory.db`), memory injection via relevance search (as a history message before the current turn so the prompt-cache prefix stays stable), auto-compaction summary preservation, `/memory [query]`, `/context`, config `max_active_tokens` / `preserve_recent_messages` / `memory_inject` / `memory_results` / `auto_compact`
- [x] Engine-side note: Basalt already provides native 131K–1M context, prefix/prompt cache, KV quantization/streaming and `--fit-max-tokens`; unlimited logical history belongs in the TUI memory layer, not by changing KV cache semantics. Verified live-metrics event flow via mock SSE (prefill 300/318 t/s, decode estimate, exact final usage), memory search/compaction, new input keys, render layout.
- [x] Verified: py_compile, headless memory/FTS search + compaction, mock SSE live metrics (4 live events before final usage), render layout with Plan green + blue blinking cursor style + Markdown background.

### Plan A follow-up 3 (2026-12-19, implemented)
- [x] `/` command palette: bordered panel, brighter background, highlighted row, scroll indicator, ↑/↓ scroll, PgUp/PgDn page, Home/End
- [x] Blinking blue block cursor uses a fixed-width cell grid (overlays cell, never inserts/removes a character; text does not shift)
- [x] Plan badge yellow; input box left marker green
- [x] Four access modes: Ask for approval, Approve for me, Run automatically, Full access; `/permissions`, `/settings`, `Ctrl+Tab`; shown in status bar; auto/full never prompt, approve only risky actions
- [x] `Run_basalt.bat`: stops any stale Basalt server on port 8080 before starting the selected model; on TUI close kills server+engine (PID tree, port-owner/engine fallback, `GRANITE_BASALT_SERVER_PID` in TUI shutdown)
- [x] Verified stale-Qwen4-on-8080 fake server → launcher choice 2 loads `Gemma 4`; closing TUI leaves port 8080 free and zero Gemma server/engine processes

### Plan A follow-up 4 (2026-12-19, implemented)
- [x] Every launch starts a clean window: legacy `sessions/last.json` removed, `restore_last_session`/`save_session` are no-ops; transcript, input, history and stats start empty
- [x] Memory is session-scoped: `MemoryStore` uses SQLite `:memory:` per tab; closing a tab/UI closes the connection and discards all memory; nothing written to `memory.db`
- [x] Top tab bar (`1 Session ... | + New tab`); clicking `+` or `Ctrl+T` opens a fresh clean tab with its own transcript/input/history/memory/endpoint; clicking tabs switches sessions (deferred while generating)
- [x] Input rendering: only the blue cursor blinks; placeholder (`Type a message or / for commands`) and typed text stay static; `Shift+Enter newline` hint removed from placeholder and bottom hint
- [x] Header shows `Granite-Basalt · Ready` (or `Busy`); status bar starts with `Build`/`Plan` (Plan yellow) + access mode
- [x] Inline orange paste chips: long/multi-line clipboard text -> `N lines` chip (click opens full text in scrollable modal); images -> `image_<number>` chip inline at cursor (click opens default OS image viewer); short single-line text pastes inline; `/image` and `/image clear` use chips
- [x] Mouse reporting (SGR + X10) with Windows VT input: left-click tabs/`+`/chips/input cells (click-to-place cursor across wrapped and multi-line text), wheel scroll, right-click context menu (Paste/Clear input/Copy last answer/Close; chip: Open/View, Remove, Close) - right-click never auto-pastes
- [x] Verified with headless TUI tests: fresh launch ignores/clears last.json, in-memory memory closed on shutdown, placeholder/typed lines identical across blink phases, chip creation/render/click/view/expand/submit, cursor click mapping (single/wrapped lines), right-click menu + Paste action, tab plus/switch/clean state, VT mouse/key parsing; TUI subprocess startup renders tab bar and enables mouse mode

### Phase A2 - Rust port (done 2026-12-20)
- [x] Port TUI to Rust (`Rusting/crates/granite-basalt-tui`, Ratatui 0.30 / Crossterm 0.29)
  - [x] Config compatibility (`%APPDATA%/granite-basalt/config.json`, 5 themes, providers, pricing, reasoning, max tokens, permissions, agent)
  - [x] Fullscreen transcript/input/status UI, slash-command suggestions, multi-line input, history, tabs (`Ctrl+T`, `Ctrl+1..9`), scrolling
  - [x] OpenAI-compatible streaming SSE chat, reasoning display, live token/speed/cost metrics, cancel with `Ctrl+C`
  - [x] Model picker: local Basalt `/health` auto-detect, provider `/models`, recursive `.basalt` browser, local server launch on free port 8080–8119 with Qwen4 tuned args and generic fallback, log capture, `taskkill` cleanup
  - [x] Agent tool loop with Build/Plan/Ask agents, four permission modes + y/n permission modal, tools: read, write, edit, patch, glob, grep, bash/shell, webfetch, websearch, skill
  - [x] Skills discovery (`SKILL.md` under `.granite-basalt`, `.granite`, `.claude`, `.opencode`, config dirs), `/skills`, `/skill`, skill modal/viewer
  - [x] Commands: `/help`, `/models`, `/model`, `/agents`, `/connect`, `/permissions`, `/cd`, `/provider`, `/theme`, `/think`, `/max-tokens`, `/image`, `/skills`, `/skill`, `/copy`, `/copy-fence`, `/new`, `/clear`, `/compact`, `/memory`, `/context`, `/init`, `/review`, `/stats`, `/settings`, `/quit`
  - [x] Image attachment via `/image PATH` → OpenAI `image_url` data URI; clipboard text paste (`Ctrl+V`), copy answer (`Ctrl+Y`)
  - [x] CLI compatibility (`model_path`, `--theme`, `--base-url`, `--api-key`, `--model`, `--engine`, `--fresh`, `--version`, `--help`)
  - [x] Session-scoped memory/search (`/memory`, `/context`), compaction (`/compact`)
  - [x] Limitation: mouse clicks/right-click menus and clipboard-image paste remain Python-TUI-only; keyboard interaction and all core commands/tools are implemented in Rust
  - [ ] Optional future parity polish: mouse reporting/clickable tabs/chips, clipboard image paste (single checklist item; moved here from the old duplicate R8 section)
- [x] Build script integration (`Rusting/scripts/build_tui.bat` and root `build.bat`: `cargo build --release -p granite-basalt-tui`, copy `granite-basalt-tui.exe` to `bin/`)
- [x] `basalt.exe --ui` prefers Rust binary (`bin/granite-basalt-tui.exe` / beside `basalt.exe` / dev `target/{release,debug}`) then Python fallback; verified `bin\basalt.exe --ui --version` → `Granite-Basalt 0.1.0` and `bin\basalt.exe --ui --help` through the Rust TUI
- [x] Rust `basalt-rust --ui` also prefers the Rust TUI binary then Python fallback
- [x] Rebuilt `bin/basalt.exe` and copied release `bin/granite-basalt-tui.exe` (3.46 MB)
- [x] Verified `build.bat 86 all` builds and bundles the Rust TUI; `cargo test --workspace` passes; synced installed `C:\AI\Inference_engine\Basalt_ampere\bin` (basalt.exe + granite-basalt-tui.exe)

## PLAN B — Engine / server to Rust (merged into Phase R2–R7)

**Status: merged, not tracked separately.** The earlier B0–B6 checklist is folded into the Rusting port phases below to avoid duplicate/clashing plans:

- B0 audit → Phase R2/R3/R6 parity fixtures & protocol audit
- B1 `granite-serve` Rust server + engine child manager → Phase R6
- B2 switch `basalt.exe serve` wrapper → Phase R6
- B3 Python server features → Phase R6
- B4 in-process IPC/C ABI → optional backend path in Phase R2/R5
- B5 merge `--ui` into Rust binary → **done as Phase A2** (Rust TUI preferred by `basalt.exe --ui` and `basalt-rust --ui`, Python fallback kept)
- B6 host helpers/tokenizer in Rust → Phase R3

## Rusting port — realistic phases (2026-12-20)

Scope decision: UI is now the **Phase A2 Rust TUI** (`granite-basalt-tui`, Ratatui/Crossterm) with the bundled Python TUI as fallback; skills/tools are implemented in Rust and remain compatible with bundled Python server assets. The Rust port focuses on the engine host, session runtime and inference path. Old Plan B checkboxes are merged into R2–R7.

### Phase R0 — Rust CLI, GPU plan, engine bridge, bundled UI (done)
- [x] Port `basalt.exe` top-level dispatch (`--version`, `--list-flags`, `--help`, `serve`, `ui`, generation)
- [x] Port common flags, per-model adapters, model registry, `--gpu-plan`, logging format and exit codes
- [x] Embed reference `help.txt` and `flags.txt`
- [x] Add `BASALT_CPP_ENGINE` / sibling / ancestor discovery for the reference `basalt.exe`
- [x] Forward generation/session argv unchanged to the reference engine (interim CUDA/SM86 runtime bridge)
- [x] Keep native Rust CLI path available through `BASALT_RUST_NATIVE_CLI_ONLY=1`
- [x] Copy TUI + server assets into `Rusting/tui`, `Rusting/serve`, `Rusting/data`
- [x] Add development-tree root fallback so `basalt-rust serve` finds the tree with `.venv` and `serve/server.py`
- [x] Add development-tree fallback so `basalt-rust --ui` finds the bundled `granite_basalt_tui.py`
- [x] Verify `--version`, `--list-flags`, `--help`, `--gpu-plan`, `serve -x`, `--ui --help`, and real model startup through the Rust binary

### Phase R1 — Bridge and UI integration hardening (done 2026-12-20)
- [x] Detect and reject accidental self-bridge (`BASALT_CPP_ENGINE` or discovered file resolving to `basalt-rust` itself)
- [x] Add `BASALT_RUST_NO_BRIDGE=1` opt-out for testing the native Rust CLI path
- [x] Preserve stdio, environment, current directory and exit code when launching the reference engine
- [x] Verify bundled UI answers `--help` (exit 0, 18 lines) / `--version` (`Granite-Basalt 0.1.0`)
- [x] Verify bundled server starts over the Rust `serve` path and reports the expected server errors (`serve -x` → `[server] error: --config: unexpected '-x'`, exit 2)
- [x] Verify self-bridge guard with `BASALT_CPP_ENGINE=<basalt-rust.exe>` falls back to native path without recursion
- [x] Verify `BASALT_RUST_NO_BRIDGE=1` uses the native Rust CLI path
- [x] Run `cargo test --workspace` (all tests pass)
- [x] Document the temporary bridge clearly in the Rusting tree (`Rusting/README.md`)

### Phase R2 — Native Rust runtime crate scaffold (done 2026-12-20)
- [x] Add `basalt-runtime` crate with `EngineSession`, `SessionConfig`, `TokenEvent`, `EngineError`
  - `EngineSession<B: EngineBackend>` owns lifecycle (new → prefill → decode_step → logits → shutdown/drop), validates config, enforces prefill-before-decode, caches logits
  - `SessionConfig`: model/tokens/max_new/max_context/greedy/seed/top_k/top_p/temperature/stop_eos/eos_ids/diag_logits/extra_args with validation and `to_cli_args()`
  - `TokenEvent`: `Token { id }` / `Done { generated, reason }`
  - `EngineError`: InvalidConfig/NotFound/Lifecycle/Backend/Io/Unsupported
- [x] Define backend trait `EngineBackend`: `load_model`, `create_session`, `prefill`, `decode_step`, `logits`, `shutdown`
- [x] Implement `ReferenceBackend` subprocess backend behind the trait (`basalt.exe` discovery, `--model/--tokens/...` arg building, `T <id>`/`DONE` output parsing, logits temp-file read, error tail propagation)
- [x] Add structured session config conversion from CLI `Options` (`basalt-cli/src/runtime_config.rs`, includes core sampling/session fields and mapped GPU/KV/spec/cache/rope/route flags)
- [x] Add Rust integration tests for session lifecycle and error propagation (`crates/basalt-runtime/tests/lifecycle.rs`: lifecycle order/events/caching, invalid config, load/create/prefill/logits errors, reference backend missing model/engine, config arg round-trip)
- [x] Verify `cargo test -p basalt-runtime -p basalt-cli`: runtime 2 unit + 4 integration tests pass; CLI conversion test + 13 e2e tests pass
- [x] Wire `basalt-runtime` into workspace and `basalt-cli` dependencies

### Phase R3 — Tokenizer, sampling and output assembly in Rust (done 2026-12-20)
- [x] Read tokenizer metadata/files from `.basalt` sections (`Tokenizer::from_pack` reads `tokenizer/vocab.json`, `tokenizer/merges.txt`, `tokenizer/token_type.json`)
- [x] Implement Qwen tokenizer pre-tokenization/merging needed by Qwen4 packs
  - byte-level BPE (byte alphabet unspell, merge rank table, special type 3/4 literals, plain spans/cuts, piece memo, optional ignore_merges)
  - exact `qwen35` pre-tokenizer port + generated Unicode category range table from C++ `unicode_flags.cpp`
  - `decode` / `decode_bytes` / `token_bytes` / `is_special`
- [x] Port greedy + sampler parameters (`--seed`, `--top-k`, `--top-p`, `--temperature`, `--stop-eos`, `--eos-ids`)
  - `SamplerParams`/`Sampler::from_session_config`, greedy argmax (lowest id tie), top-k selection order (`logit desc, id asc`), pre-temperature top-p cut, min_p, temperature stage, Philox 4x32-10 uniform + deterministic draw counter, `--stop-eos`/`--eos-ids` stop checking
- [x] Emit token events and decode text for CLI/server consumers (`OutputAssembler`, `TextChunk` with `TokenEvent`, incremental UTF-8 deltas, stop/`Done(generated, reason)` events, `finish`)
- [x] Add fixtures and parity tests against reference tokenization/sampling
  - `tests/data/tokenizer_synthetic.json` (Python synthetic BPE fixture, 22 encode/round-trip cases)
  - `tests/data/tokenizer_qwen4_real_cases.json` (28 real Qwen4 pack cases verified against `tools/tokenizer.py` with `.venv`)
  - Philox reference vectors and sampler sequences for 3 parameter sets
- [x] Verify `cargo test -p basalt-runtime`: 4 unit + 4 lifecycle + 3 tokenizer/sampler integration tests pass (including real Qwen4 pack tokenizer parity)

### Phase R4 - `.basalt` weight provider for Qwen4-Exp (done 2026-12-20)
- [x] Map `gguf`, `dense`, `dense.index`, `dense_i8`, `hc_fp8`, `experts`/`experts.layout`, `mtp`, `dflash2` into one typed Rust weight view
  - `basalt-model-qwen4exp::provider::PackWeights` validates every source at open: dense-pool rows and shape-only rows, `dense_i8` row-int8 codes + FP32 scales, `hc_fp8` E4M3 codes + BF16 row scales (including MTP entries), GGUF tensor table (embeddings/PLE table with row gather), `head_i8` output head, `experts`/`experts.layout` (uniform v6 and per-expert v8 offsets), `mtp/dense` simple index + `mtp/experts` Q2_0 + draft vocabulary, and `dflash2` config/tensor table
  - `ResolvedWeight` / `WeightStorage` resolve names across sources and decode dense F32/BF16/F16, row-int8, FP8-row, GGUF Q8_0/IQ4_NL/Q2_0/MXFP4/MXFP8/NVFP4 blocks, MTP Q8_0/BF16/F32/F16 and DFlash 2 F32/BF16/Q8_0/NVFP4_PLANES to row-major `f32`
  - resolution prefers a real dense-pool row over a duplicate `dense_i8` copy (the real pack's QSA indexer projections), matching the C++ decode path
- [x] Implement exact row-int8, FP8-row and NVFP4 expert-tail decoding in Rust
  - row-int8: `(code as i8 as f32) * f32_le(scale[row])`
  - FP8-row: `decode_e4m3(code) * bf16_to_f32(scale[row])`
  - NVFP4 expert: verified blob length, FP32 `{s_gate, s_up, s_down, 0}` tail, context-gate/up/down decode fixed to count both gate and up matrices (the previous `decode_nvfp4_blob` omitted the factor 2 and read `down` from inside gate's data); regression test added in `basalt-quant::fp4`
- [x] Add a weight-view validation test over the real Qwen4 pack
  - `crates/basalt-model-qwen4exp/tests/provider_real_pack.rs` validates the real `Qwen4-35B-A3B-NVFP4.basalt`: K_A3B geometry, 270 `dense_i8` rows, 168 `hc_fp8` rows, 2 GGUF tensors, 40-layer experts layout (18,119,557,120 B), 23 MTP dense tensors / Q2_0 expert size, 81 DFlash 2 tensors, and decodes representative dense, row-int8, FP8-row, GGUF, MTP, DFlash 2 and full NVFP4 expert values (path from `BASALT_QWEN4_PACK` or the machine default; skips only when the pack is absent)
- [x] Add a CPU reference forward path for a small synthetic Qwen4 fixture
  - `basalt-model-qwen4exp::reference`: generic FP32 single-token forward with hyper-connections, GDN recurrence/convolution/norms, QSA partial NEOX RoPE/GQA/output gate, MoE routing + SwiGLU routed/shared experts, PLE n-gram gather/norms/gate/conv/history, final read and output head; QSA indexer selection is exact while context is below the identity selection width and returns an explicit error beyond it
  - `crates/basalt-model-qwen4exp/tests/reference_forward.rs`: tiny 4-layer (3 GDN + 1 QSA), 4-stream, 4-expert top-2 + shared, PLE-on-layer-1 fixture; checks finite logits, determinism, causal prefix independence, history dependence, state/cache growth and n-gram cut rules

### Phase R5 - CUDA/NVRTC kernels for Qwen4-Exp (done 2026-12-20)
- [x] Add CUDA dynamic loader and NVRTC kernel compilation/cache for SM86
  - new `basalt-cuda` crate: loads `nvcuda.dll` + toolkit `nvrtc64_*.dll`/`nvrtc-builtins*.dll` dynamically at run time (no CUDA import-library link), compiles kernel source to PTX with `--gpu-architecture=compute_86`, caches PTX by source/arch/options hash under `%TEMP%/granite-ampere-rusting/nvrtc`, loads modules through the driver API (`cuModuleLoadDataEx`/`cuLaunchKernel`), and exposes RAII device buffers; tested with an NVRTC compile/launch/cache test
  - selects NVRTC from `BASALT_NVRTC_DLL`, `CUDA_PATH`, or the default NVIDIA toolkit directory; device from `BASALT_CUDA_DEVICE` (default 0)
- [x] Port matvec/GEMM, RMSNorm, RoPE/M-RoPE, QSA indexer/attention, GDN, hyper-connections, PLE and MoE kernels
  - `basalt-model-qwen4exp/src/cuda/qwen4_kernels.cu`: `matvec_i8`, `matvec_fp8`, `matvec_bf16`, `matvec_f32`, `matvec_nvfp4` (expert gate/up/down from compressed blobs + FP32 tail), `rms_norm_weighted`, `l2_norm_rows`, `rope_neox_rows` (partial NEOX text I-MRoPE plus optional `[cells][3]` M-RoPE table), `kv_append`, `qsa_attention` (GQA + selectable cell ids + sigmoid output gate), `qsa_index_scores`, `gdn_conv`, `gdn_step` (delta rule + gated RMSNorm), `hc_mix`, `hc_write`, `ple_gate_norm`, `ple_conv`; router softmax/top-k/renorm and expert combine are host-side (small per token)
  - `cuda::Qwen4CudaEngine` keeps dense weights on the GPU in compressed forms (`dense_i8` 1.3 GiB, `hc_fp8` 337 MiB, small dense pool, `head_i8` 486 MiB); GGUF token embedding and PLE rows are decoded on the CPU per token so the 11.5 GiB PLE table stays out of VRAM; QSA K/V caches and GDN state/conv history live on the GPU
  - ported as single-token decode kernels (batched/prefill GEMM, multimodal vision M-RoPE wiring and speculative decoding are not yet wired; token-by-token prompt processing is used)
- [x] Add expert residency cache (VRAM/RAM/SSD tiers) with bounded memory and prefetch
  - `ExpertCache` in `cuda/engine.rs`: bounded VRAM slot pool (LRU eviction, slot stride aligned to 256 B, budget `BASALT_RUST_EXPERT_VRAM_MB` default 3072 MiB, clamped to free VRAM minus reserve), bounded RAM tier (`BASALT_RUST_EXPERT_RAM_MB` default 1024 MiB), SSD/mmap fallback for misses, and per-layer `prefetch` warming the routed experts into VRAM before projection
- [x] Validate logits/token parity against `basalt.exe` on the real Qwen4 pack
  - greedy token parity vs `basalt.exe` on `Qwen4-35B-A3B-NVFP4.basalt`: prompt `1` -> token `198`; prompt `1,2` -> token `16`; prompt `1,2,3` `--max-new 4` -> `4 5 6 363`; routing ids of the first layers match the reference routing dump after the FP8-row scale fix
  - layer-by-layer FP32 parity of CUDA vs the R4 CPU reference over real pack layers 0-3 (GDN, PLE, MoE, QSA): max absolute residual difference `1e-6`; ignored tests `cuda_engine`, `cuda_cpu_parity`, `cuda_reference_parity` cover these on a machine with the pack/GPU
- [x] Route generation through the native Rust backend and remove the subprocess bridge for Qwen4
  - `basalt-cli/src/native_qwen4.rs` runs `basalt-rust --model <qwen4 pack> ... --tokens ...` directly through `Qwen4CudaEngine` (prompt tokens, greedy/sampled selection from R3 sampler, `--stop-eos`/`--eos-ids`, `--diag-logits`, `--dump-residual`, qwen4-style `prompt`/`output` report) instead of launching `basalt.exe`
  - Qwen4 native generation is the default path; `BASALT_RUST_NO_NATIVE_QWEN4=1` remains an explicit A/B escape hatch. `--serve` stays on the reference bridge until the R6 stdin/stdout serve protocol is implemented; non-Qwen4 packages still bridge until R7

### Phase R6 — Rust session/serve runtime (done 2026-12-20)
- [x] Implement the engine stdin/stdout serve protocol in Rust (`crates/basalt-cli/src/serve_qwen4.rs`)
  - `INFO`/`READY` handshake, `GEN`/`GENT` (tokenizer via R3 `Tokenizer`), `SGEN`/`BGEN` slot commands, streaming `T`/`P`/`PP`/`PT`, `RESUME`/`REUSED` prompt-cache prefix reuse, `DONE`, `STOP`/`QUIT`, `VRAM`, `TRIM`, `STATS` (`XSLOT`/`XMAP`), sampling keys/penalties/logprobs and `cvec` request key
  - `Qwen4CudaEngine::snapshot()`/`restore()` capture and restore recurrent GDN/L3/conv/QSA KV/PLE/indexer state on the GPU; conversation cache parks/restores snapshots in a bounded LRU RAM tier (`--conversation-cache-mib`, `-slots`, `-min-tokens`) and emits `CONV` facts
  - control-vector flags load GGUF `direction.<layer>` tables and apply add/project steering per residual stream on steered layers (`--control-vector`, `--control-vector-scaled`, `--cvec-dir`, `--cvec-mode`, `--cvec-first/-last`)
  - current scope notes: `INFO` advertises `batch_slots=0`, so the Python server serializes requests through the solo path (true concurrent slot batching and the Python `PROMPT`/`PMATCH`/`PFREE` protocol are not wired yet); the conversation cache has a RAM tier only (`--conversation-cache-disk-mib` is accepted without a disk tier); LoRA adapters are not applied
- [x] Switch the bundled `serve` server to use the Rust engine binary for Qwen4
  - `basalt-rust --serve` routes Qwen4 packs to `serve_qwen4`; `basalt-rust serve <pack>` launches the bundled Python server with `--engine-bin basalt-rust.exe`, which spawns `basalt-rust --serve` as the resident engine. Non-Qwen4 packs still bridge to `basalt.exe`
- [x] Add end-to-end streaming chat test through TUI → server → Rust engine
  - ignored `basalt-cli/tests/serve_stream_e2e.rs` starts `basalt-rust serve` on a Qwen4 pack, waits for `/health` `loaded=true`, streams a `/v1/chat/completions` SSE request and validates content chunks + `[DONE]`; also verified manually with `curl` and multi-turn prompt-cache reuse (`RESUME`/`pp=...c`), plus the `cuda_engine` snapshot restore test

### Phase R7 - Remaining model packages (available packs done 2026-12-20)
- [x] Port Gemma 4 26B-A4B package and kernels; validate with real pack
  - new independent crate `basalt-model-gemma4`: own pack/geometry parser (`pack.rs`), own SM86 CUDA kernels (`cuda/kernels.cu`: FP8 scalar/row-scale matvec, NVFP4 expert GELU/down) and `Gemma4CudaEngine` (FP8 dense projections, BF16 token embedding, hybrid SWA/full attention with partial RoPE, FP16-rounded KV rings/cells, FP8 dense MLP, 128-expert top-8 NVFP4 experts, logit softcap, VRAM/RAM expert cache)
  - native CLI generation in `basalt-cli/src/native_gemma4.rs`; greedy tokens on real pack match the C++ engine's prompt path (`2 -> 1852 236786 17993 1852`; C++ decode itself can flip close position-1 logits under its CPU-expert timing)
  - Gemma 4 tokenizer mode added to `basalt-runtime::tokenizer` (SentencePiece byte-fallback BPE with one-span pre-tokenizer); parity checked against `tools/tokenizer.py` on the real pack vocabulary
- [x] Port Inkling 2 Mini package and kernels; validate with real pack
  - new independent crate `basalt-model-inkling2`: own pack/geometry/walk parser (`pack.rs`), own Q8_0 dense matvec and NVFP4/MXFP8 expert kernels (`cuda/kernels.cu`), and `Inkling2CudaEngine` (looped prelude/loop/coda walk with block residuals and loop controllers, Q8_0 fused projections, short convolutions, clipped queries/relative bias/sink attention with FP16-rounded KV rings/cells and gates, per-visit recurrent state, routed experts with softcapped SwiGLU, logit softcap)
  - native CLI generation in `basalt-cli/src/native_inkling2.rs`; greedy tokens on real pack match C++ (`2 -> 220 146971 12 68128`) and the 16-token text-prompt probe matches C++ token for token
  - Inkling 2 tokenizer mode added (GPT4O-style cased split + `ignore_merges`); parity checked against `tools/tokenizer.py` on the real pack vocabulary
- [x] Add `Rusting/build.bat`: builds the Rust workspace in release with fat LTO + strip (uses UPX `--best --lzma` when installed), copies CUDA/cuBLAS/NVRTC DLLs beside `target\release\basalt-rust.exe`, and accepts `--with-cpp` to build the copied C++ source in `Rusting/cpp` and copy its binaries beside the Rust exe
  - copied C++ engine sources (`src/`, `include/`, `cmake/`, `tools/vision/`, `CMakeLists.txt`) to `Rusting/cpp/`
  - `basalt-cuda` now looks for `nvrtc64*.dll` beside the executable first, then `BASALT_NVRTC_DLL`/`CUDA_PATH`/toolkit
- [x] Measure native Rust vs C++ on the 3 packs available locally (RTX 3060 12GB, SM86, greedy, `--max-context 8192`, token-ID prompt for "The quick brown fox jumps over the lazy dog.", 16 decode tokens, C++ `--spec 1`; Qwen4 C++ requires `--spec 2 --prefill 128`): Qwen4 5.74 vs 61.85 tok/s, Gemma4 5.78 vs 49.4 tok/s, Inkling2 4.22 vs 43.6 tok/s. Rust outputs match C++ for all 3; no speed improvement yet (Rust path has no speculative decoding, batched prefill, or CPU-expert tier and streams missed experts over PCIe)
- [ ] Port GLM-5.3-Flash, ERNIE-5.5, DeepSeek-V4.1, Hy4-flash, Qwen3.5/Hybrid, Mistral 5 and Muse Glimmer packages independently once their packs are available

### Phase R8 — Native Rust TUI (merged into Phase A2)

No separate checklist: delivered under **Phase A2** above (`granite-basalt-tui` crate, build integration, `--ui` preference, Python fallback). Optional parity polish is tracked once in Phase A2.

## Notes / decisions log

- 2026-12-20: Rusting port status: CLI/dispatch/adapter/GPU-plan parity complete; generation currently bridges to reference `basalt.exe` for CUDA/SM86 kernels. **Update (same day): Phase A2 delivered Rust TUI `granite-basalt-tui`, preferred by `basalt.exe --ui` / `basalt-rust --ui`, Python TUI remains fallback.** Plan B merged into R2–R7; no separate B checklist.
- 2026-12-20: Root fallback added for dev-tree `serve`/`ui` so `Rusting/target/<profile>/basalt-rust.exe` finds the bundled assets without installing into `bin/`.
- 2026-12-20: PLAN.MD consolidated to remove duplicate/clashing plans: Plan B folded into Rusting R2–R7; duplicate Phase R8 folded into completed Phase A2; stale "Phase A2 pending"/"Python-only TUI"/session-restore items annotated as superseded.
- 2026-12-20: **Phase R2 complete:** `basalt-runtime` crate added with `EngineSession`/`SessionConfig`/`TokenEvent`/`EngineError`/`EngineBackend`, `ReferenceBackend` subprocess backend and `Options -> SessionConfig` conversion in `basalt-cli`; all runtime/cli tests pass.
- 2026-12-20: **Phase R3 complete:** `basalt-runtime::tokenizer` (`.basalt` section loader, byte-level BPE, exact qwen35 pretokenizer + Unicode ranges, `OutputAssembler`) and `sampler` (greedy, seed/top-k/top-p/temperature, Philox 4x32-10, stop ids); parity fixtures pass against Python reference on synthetic vocabulary and real Qwen4-35B-A3B pack.
- 2026-12-20: **Phase R4 complete:** `basalt-model-qwen4exp::provider::PackWeights` typed view over gguf/dense/dense.index/dense_i8/hc_fp8/experts/mtp/dflash2 with exact row-int8, FP8-row and NVFP4 expert-tail decoding (fixed `decode_nvfp4_blob` gate/up block count in `basalt-quant`); real Qwen4 pack validation passes; `reference` CPU forward covers GDN/QSA/hyper-connections/PLE/MoE on a tiny synthetic fixture with determinism/state tests.
- 2026-12-20: **Phase R7 complete for available packs:** added independent `basalt-model-gemma4` and `basalt-model-inkling2` crates with their own pack parsers, CUDA kernels and native engines; `basalt-rust` now generates Qwen4, Gemma 4 and Inkling 2 natively and matches C++ greedy token ids on the 3 local packs; added SentencePiece/Gemma4 and GPT4O/ignore_merges/Inkling2 tokenizer modes (parity with `tools/tokenizer.py`); added `Rusting/build.bat` (release fat LTO + strip, optional UPX, DLLs beside exe, `--with-cpp` builds copied `Rusting/cpp` source and copies C++ binaries). Measured 16-token greedy decode on RTX 3060: Rust Qwen4 5.74, Gemma4 5.78, Inkling2 4.22 tok/s vs C++ 61.85, 49.4, 43.6 tok/s; remaining model architectures wait for packs. Serve for Gemma4/Inkling2 still bridges to the reference engine (native serve is Qwen4-only).
- 2026-12-20: **Phase R6 complete:** native Rust Qwen4 serve runtime (`serve_qwen4.rs`) with engine protocol (`GEN`/`GENT`, solo-compatible slots, streaming `T`/`P`/`PP`, prompt-cache `RESUME`/`REUSED`, `DONE`/`STOP`/`QUIT`, `VRAM`/`TRIM`/`STATS`), GPU `EngineSnapshot` capture/restore for a bounded RAM conversation cache (`CONV` facts), and GGUF control-vector add/project steering; `basalt-rust --serve` now serves Qwen4 natively and `basalt-rust serve` drives it through the bundled Python server. Verified streaming SSE chat (`serve_stream_e2e`, manual curl) and prompt-cache reuse. Limits: `batch_slots=0` (no concurrent slot batching/prompt-handle protocol yet), RAM-only conversation cache (no disk tier), no LoRA application. Next phase: R7 (remaining model packages; push deferred until R7 per instruction).
- 2026-12-20: **Phase R5 complete:** `basalt-cuda` dynamic CUDA/NVRTC loader + PTX cache; `basalt-model-qwen4exp::cuda` SM86 kernels and `Qwen4CudaEngine` with compressed dense weights on GPU, GPU GDN/QSA/PLE/attention state and bounded VRAM/RAM/SSD expert cache; fixed E4M3 scaling in the FP8-row kernel and the CPU reference's stale-residual PLE input; real pack greedy tokens match `basalt.exe` (`1 -> 198`, `1,2 -> 16`, `1,2,3 --max-new 4 -> 4 5 6 363`) and CUDA vs CPU reference layer-0..3 residual parity is `1e-6`; `basalt-rust` routes Qwen4 generation through the native engine. Next phase: R6 (serve protocol/session runtime; `--serve` still bridges).

- 2026-12-19: Rust toolchain (`stable-x86_64-pc-windows-msvc`) was incomplete (missing manifest); `rustup` reinstall cannot download `static.rust-lang.org` from this environment (timeout). Cargo registry cache is empty. Therefore Phase A MVP is implemented in **Python stdlib only** as a working fallback, structured to port to Rust later (Phase A2) without changing CLI/behavior.
- Local `.basalt` browser filters strictly to `.basalt` extension (case-insensitive).
- `basalt.exe --ui` starts blank (no model); model selection lives in `/models`.
- Local model auto-launch uses `basalt.exe` resolved via `GRANITE_BASALT_ENGINE` (set by C++ wrapper) or sibling lookup; config `%APPDATA%\granite-basalt\config.json` stores theme/providers/reasoning/max_tokens/last_model_dir/local_model_args.
- 2026-12-19: `build.bat` / `build.sh` updated to bundle `tui/granite_basalt_tui.py` into `bin/tui/` and print `basalt --ui`; `ui.cpp` now resolves TUI beside `basalt.exe` first (`bin/tui`), then `<root>/tui`. Rebuilt installed `basalt.exe` after this change.
- 2026-12-19: Installed `basalt.exe` rebuilt with `BASALT_MODELS="qwen4exp;gemma4;inkling2"` because the prior binary only contained `qwen4exp` (launcher choices 2/3 failed with "architecture is 'gemma4', a Basalt model this build left out"). Verified launcher choice 2 → `Gemma 4` loaded (~14s), choice 3 → `Inkling 2 Mini` loaded (~16s), both auto-selected in TUI. TUI now retries `/v1/models` and falls back to `/health.model`; launcher passes `--model` (handles model names with spaces).
- 2026-12-19: Installed `Run_basalt.bat` rewritten to start the server hidden, wait for `/health` `loaded=true`, then launch the TUI attached to `http://127.0.0.1:8080/v1` (auto-selecting the loaded model). It attaches to a pre-existing Basalt server without stopping it; a server started by the launcher is stopped when the TUI exits. Verified end-to-end: Qwen4 loaded on :8080 and TUI auto-selected `Qwen4-35B-A3B` from the launcher. TUI now auto-fetches `/v1/models` when `--base-url` is given without `--model`.

