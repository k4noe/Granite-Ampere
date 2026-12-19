# Changelog

All notable changes to **Granite-Ampere** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows the version line of its upstream base (`Basalt` / `Basalt-Ada` / `Basalt-Ampere`, currently `v0.7.2`).

**Workflow rule:** every change pushed to `origin` (`https://github.com/k4noe/Granite-Ampere`) must update this file first. Put pending, unreleased work under `## [Unreleased]` in the appropriate subsection (`Added`, `Changed`, `Fixed`, `Removed`); when cutting a build/release, move those entries under a version heading with its date.

## [Unreleased]

### Fixed

- **MSVC C4244 warning in `ppl_gate.hpp`:** `PplGate::begin_stream` no longer assigns `const int64_t*` ids directly into `std::vector<int32_t>` (which produced `conversion from 'const int64_t' to 'int'` warnings in `<vector>/<xutility>`); ids are validated in `int64_t` against `n_vocab` and then explicitly cast to `int32_t`. Also made the two remaining C4244 narrowing conversions explicit in `qfn_read.cpp` and `qfn_vision.cpp`, so the build log has no C4244 warnings.
- **Launcher picked a stale Qwen4 server instead of the selected model:** `Run_basalt.bat` previously attached to any already-running Basalt server on port 8080. It now stops an existing Basalt server on that port, waits for the port to free, and starts the newly selected model (verified with a fake stale Qwen4 server on :8080 then choice 2 → Gemma 4 loaded). On TUI exit it kills the server and engine process tree (PID file + port-owner/engine fallback, plus `GRANITE_BASALT_SERVER_PID` handled by the TUI itself); verified no Gemma server/engine processes remain and port 8080 is free after closing the TUI.
- **Command palette rendering and input cursor:** `/` command panel now has a border, brighter background, highlighted selection, scroll position (`start-end/total`), and `PgUp/PgDn`/`Home`/`End` paging. Blinking blue block cursor now overlays the cell in a fixed-width cell grid without inserting/removing characters, so text never shifts while blinking. Plan badge is yellow; input box left marker is green.

### Added

- **Access modes (4):** `/permissions`, `/settings`, and `Ctrl+Tab` cycle **Ask for approval**, **Approve for me**, **Run automatically**, and **Full access**; the active access type is shown in the status bar next to Build/Plan. Run automatically and Full access never ask for permission; Approve for me only asks for risky file/shell actions.
- **Build scripts bundle the TUI and document model selection:** `build.bat` and `build.sh` now copy `tui/granite_basalt_tui.py` to `bin/tui/granite_basalt_tui.py`, print the `bin/basalt --ui` hint, and document the selected-model form (`build.bat 86 "qwen4exp;gemma4;inkling2"` / `./build.sh 86 "qwen4exp;gemma4;inkling2"`). `basalt --ui` now also finds `tui/granite_basalt_tui.py` beside `basalt.exe` (self-contained `bin/` layout), falling back to `<root>/tui/`.
- **Infinite context in Granite-Basalt TUI (host-side memory):** added a stdlib SQLite + FTS5 `MemoryStore` (`%APPDATA%\granite-basalt\memory.db`). Every user/assistant message is saved permanently; each prompt retrieves relevant prior memories and injects a compact memory block just before the current user turn (kept in history, preserving the stable system/history prefix for Basalt's prompt cache); automatic compaction preserves recent turns (`preserve_recent_messages`, default 10) when active estimated tokens exceed `max_active_tokens` (default 24,000) and writes a summary to the DB while keeping originals. Added `/memory [query]` and `/context` commands. This implements the host-layer parts of `context.txt` (active context manager, persistent memory, hybrid keyword retrieval, hierarchical compaction records) without confusing them with the engine's KV/prompt cache; Basalt's native context window/KV/prompt-cache remain unchanged.
- **TUI input & live metrics polish:** `Shift+Enter` inserts a newline; `Ctrl+Backspace` deletes the previous word; `Ctrl+Left/Right` moves by word; `Ctrl+Delete` deletes the next word. Input box now draws a blinking thick blue block cursor instead of the thin terminal caret. Assistant Markdown renders on a subtly different background. Prefill/decode tok/s and token estimate update periodically during generation via Basalt `return_progress`/`prompt_progress` and streaming delta estimates, then settle to exact `usage`/`timings`. Status bar now shows `Ready · Build` or `Ready · Plan`; `Shift+Tab` toggles Build ↔ Plan with the Plan badge in green.
- **TUI polish & OpenCode-style commands:** `/` now opens live command autocomplete/search above the prompt (`↑/↓`, `Tab`/`Enter`), with commands `/agents` (Build/Plan/Ask agent picker), `/connect` (OpenAI/OpenRouter/DeepSeek/Ollama/LM Studio/custom URL), `/permissions`, `/cd`, `/provider`, `/settings`, `/compact`, `/init`, `/review`, `/stats`, `/theme`, `/think`, `/image`, `/skills`, `/copy`, `/history`-equivalent (`PgUp/PgDn`), `/help`, `/quit`. `/permissions` is a 3-option dropdown: **Ask for approval** (tools/internet), **Approve for me** (risky actions only), **Run automatically** (never ask, full access). Input is now a 3-row elevated input box with a brighter background, colored border and left marker. `Ctrl+V` pastes clipboard text or clipboard images (image becomes an attachment via a PNG data URI). Status bar bottom-right shows cumulative tokens, last prefill/decode tok/s (from Basalt `timings` or wall-clock fallback) and estimated USD cost (local `$0.0000`, online via built-in price table or per-provider `input_price`/`output_price`). Final answer card stays copyable with `Ctrl+Y` / `/copy`.
- **Granite-Basalt TUI (`basalt.exe --ui`):** `basalt.exe --ui` (also `--UI`, `-ui`, `ui`) now launches a standalone terminal coding agent with a blank model. `/models` offers a local `.basalt` file browser (strict `.basalt` extension filter) that starts `basalt.exe serve` on a free port and auto-selects the loaded model, auto-detection of a local Basalt server on `:8080`, and online OpenAI-compatible providers (`/provider add`, env `OPENAI_BASE_URL` / `OPENAI_API_KEY`). The TUI is a zero-dependency Python stdlib fallback (`tui/granite_basalt_tui.py`) because the Rust toolchain/crates network was unavailable; the C++ entrypoint forwards to it from `src/program/cli/ui.cpp`. Includes streaming SSE chat, reasoning toggle (`/think`), final-answer card with `Ctrl+Y` / `/copy`, random persisted themes, skills discovery, image attachments (`/image`), session restore, permission prompts, and tools `read`, `write`, `edit`, `patch`, `glob`, `grep`, `bash`, `webfetch`, `websearch`, `skill`. See `PLAN.MD` for the checklist and Phase A2 Rust port/Plan B.

### Fixed

- **Launcher Gemma 4 / Inkling 2 Mini models on the installed RTX 3060 build:** the installed `basalt.exe` had been built with `BASALT_MODELS=qwen4exp` only, so choices 2 and 3 failed with `architecture is 'gemma4', a Basalt model this build left out`. Rebuilt the installed binary with `BASALT_MODELS="qwen4exp;gemma4;inkling2"` (covers all three launcher presets and the models in `C:\AI\Model\basalt`). Also made the TUI retry `/v1/models` / fall back to `/health.model` after the launcher opens it, and the launcher now resolves the loaded model id (e.g. `Gemma 4`, `Inkling 2 Mini`) and passes `--model` so names with spaces attach correctly. Verified launcher choices 1, 2, 3: Qwen4, Gemma 4 (~14 s load), Inkling 2 Mini (~16 s load) all reach `loaded=true` and open the TUI with the model auto-selected.

### Changed

- **Launcher `Run_basalt.bat` (installed runtime) now opens the TUI after model load:** starts `basalt.exe serve` hidden in the background with logs under `%LOCALAPPDATA%\granite-basalt\logs`, polls `/health` until `loaded=true`, then launches `basalt.exe --ui --base-url http://127.0.0.1:8080/v1` with the server's model auto-selected. Attaches to an already-running Basalt server without killing it; stops a server it started when the TUI exits. `--base-url` without `--model` now auto-fetches the first `/v1/models` id in the TUI.
- **Ampere FP8 hyper-connection decode read (sm_86):** in `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, the pre-sm_89 path no longer calls the branchy software `__nv_cvt_fp8_to_halfraw` for every weight byte. A shared 256-entry table holds the exact E4M3-to-float values, and the down/up kernels decode each weight chunk once and apply it to a tile of window tokens instead of re-reading and re-decoding the weights per token. Each token keeps the original `fmaf` order and addition tree, so rows are bitwise identical to the T=1 path (verified with cold greedy A/B runs across MTP spec 8/16/24 and dflash2 spec 32, plus a standalone FP8 up-kernel parity test for T=1..33). On the RTX 3060 12 GB, Qwen4-35B-A3B NVFP4 with `--drafter mtp`: 2,600-token counting prompt **172 -> 200 tok/s (+16%)**, short ocean paragraph **~76.5 -> ~85.8 tok/s (+12%)**, and the `hc-read0` + `hc-read1+router` GPU stages in the `--profile` window report fell from **17.3 to 12.2 ms/window (-30%)**.
- **Qwen4 recommended launcher flags:** `Run_basalt.bat` and the README quick start now pass `--drafter mtp`. On the RTX 3060 12 GB, `--drafter mtp` beat the pack's default `dflash2` on a representative 300-token mixed prompt (~95 vs ~87 tok/s), and `--spec 8` (the MTP default) was the best of 4/8/12/16 in the sweep.

## [v0.7.2-granite.1] - 2026-12-19

First Granite-Ampere snapshot (renamed from our Basalt-Ampere work to avoid colliding with `dunkman/Basalt-Ampere`). Base: `dunkman/Basalt-Ampere` `ampere-sm86` (v0.7.2) plus PR #3 (`jRodCt`) and PR #6 (`vadimbz`).

### Added

- **Ampere `hc_fp8` prompt prefill fallback (sm_86):** tiled software-E4M3 fallback kernels for the FP8 hyper-connection prompt path, so Qwen4-35B-A3B NVFP4 packs (`hc_fp8`) run on RTX 30-series cards (from `jRodCt/Basalt-Ampere` PR #3).
- **Dense FP8 E4M3 prefill fallback (sm_86):** branchless E4M3 -> FP16 unpack and `mma.m16n8k16` FP16 tensor-core path for `prefill::fp8` (used by Gemma 4 FP8 projections), plus the Ampere fixes for stale `hc_fused` int8 pointers and uninitialized Inkling `d.gs` (from `vadimbz/Basalt-Ampere` PR #6).
- **Native Ampere MXFP8 prefill kernel (type 46):** BF16 activations, E4M3 x UE8M0 weights dequantized to BF16 shared-memory tiles, `mma.m16n8k16` BF16, double-buffered `cp.async`; wired into the Inkling 2 Mini prompt path.
- **Native Ampere MXFP4 prefill kernel (type 39):** BF16 activations, E2M1 x E8M0 blocks dequantized to BF16 tiles, same tiling; wired into the Inkling 2 Mini prompt path, with `tests/kernels/moe_mxfp4_test.cpp` parity coverage.
- **Server: automatic image input:** `--vision auto` (default) enables in-engine `dynamic` vision for `qwen4exp`, `gemma4` and `inkling2` packs carrying `vision/mmproj`; `--vision off` remains available.
- **Server: startup waiting indicator:** live `waiting: <phase> <percent> (<GiB>) <elapsed>s <dots>` row on a terminal, text heartbeat off a terminal, and a final `[server] ready ... loaded and ready` line.
- **Build scripts and docs:** `build.bat` (Windows x64) and `build.sh` (Linux x64) for `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all`; rewritten `README.md` with requirements, supported models and supported weight/KV formats; `THIRD_PARTY_LICENSES` credits for `jesdga95/basalt` and `dunkman/Basalt-Ampere`.
- **Launcher example:** updated `Run_basalt.bat` for Qwen4 with 131072 context, `--kv int8 --kv-resident 20480 --fit-max-tokens`.

### Changed

- **Project renamed to Granite-Ampere:** repository moved to `https://github.com/k4noe/Granite-Ampere`; web console branding (`index.html`, `monitor.html`, `app.js`, `mark.svg`), build scripts and documentation now say Granite-Ampere.
- **Repository workflow:** `origin` points to `k4noe/Granite-Ampere` and is the default push target; `upstream` is fetch-only from `dunkman/Basalt-Ampere` (push disabled).

### Fixed

- **Server HTTP/1.1 keep-alive:** ordinary responses (static assets, JSON, health, models, non-streaming chat) keep the connection alive instead of closing after every HTTP/1.0 response, fixing intermittent connection resets that left the web console stuck at "Connecting"; SSE streams still send `Connection: close`.
- **Stale `hc_fused` int8 pointers** cleared below `sm_90`.
- **Inkling prompt `d.gs`** initialized to `nullptr` below `sm_100`.
- **README/credits:** corrected upstream lineage and added the `dunkman/Basalt-Ampere` license entry.

### Verified on RTX 3060 12 GB (Windows)

- Qwen4-35B-A3B NVFP4: text, image (`vision_mode=dynamic`) and a 15,040-token prompt (~1,736 tok/s prefill) with `--kv int8 --max-context 131072 --kv-resident 20480 --fit-max-tokens`.
- Gemma-4-26B-A4B NVFP4-F8: text, image and 400-token prompt (~581 tok/s prefill) after the FP8 prefill fallback.
- Inkling-2-Mini NVFP4-MX8: text, image and long prompt (~1,239 tok/s prefill at 1,782 tokens) through the MXFP8 Ampere kernel.
- `moe_mxfp4_test`: MXFP4 Ampere kernel parity passed against CPU reference.
