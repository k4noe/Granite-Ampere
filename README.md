# Granite-Ampere

Repository: `https://github.com/k4noe/Granite-Ampere`

**Granite-Ampere** is a community fork of [Basalt](https://github.com/jesdga95/basalt) for NVIDIA Ampere (`sm_86`: RTX 30-series / RTX A-series) and Ada (`sm_89`: RTX 40-series) GPUs. It builds on [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere), and keeps the local 3-tier design: **VRAM + system RAM + NVMe SSD**. The server speaks the OpenAI and Anthropic APIs and serves its own web console.

This tree adds the Ampere prompt kernels and server fixes needed to run NVFP4, MXFP8, MXFP4 and dense FP8 packs on RTX 30-series cards, together with the original fork's independent `sm_86` build support. All 10 model families build under `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all`.

**Fork lineage:** Granite-Ampere is a standalone repository renamed from our Basalt-Ampere work so it does not collide with `dunkman/Basalt-Ampere`. Its git `upstream` remote points to [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (the standalone Ampere fork of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and [jesdga95/basalt](https://github.com/jesdga95/basalt/tree/main)). If GitHub shows a "forked from KurrynDev13/Basalt-Ada" banner, that is GitHub's fork-network metadata inherited from the upstream fork chain; create/push Granite-Ampere as a new standalone repository (not a GitHub fork) to have no parent banner while keeping the credits in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## What this fork adds

- **Qwen4 `hc_fp8` prompt fallback (`sm_86`):** tiled Ampere fallback kernels for the FP8 hyper-connection prefill path, so the published `Qwen4-35B-A3B-NVFP4.basalt` pack runs on Ampere (PR #3 from `jRodCt/Basalt-Ampere`).
- **Dense FP8 E4M3 prefill fallback (`sm_86`):** branchless E4M3 -> FP16 unpack with `mma.m16n8k16` FP16 tensor-core products for `prefill::fp8` (used by Gemma 4's FP8 projections), plus the Ampere bugfixes for stale `hc_fused` i8 pointers and Inkling's uninitialized `d.gs`.
- **Native Ampere MXFP8 prefill kernel (type 46):** BF16 activations, E4M3 x UE8M0 weights dequantized to BF16 shared-memory tiles, `mma.m16n8k16` BF16, double-buffered `cp.async`; wired into the Inkling 2 Mini prompt path and usable by MXFP8 prompt paths.
- **Native Ampere MXFP4 prefill kernel (type 39):** same tiling with E2M1 x E8M0 blocks (`block_mxfp4`, 17 bytes per 32 values), wired into the Inkling 2 Mini prompt path; covered by `tests/kernels/moe_mxfp4_test.cpp`.
- **Server fixes and quality of life:**
  - HTTP/1.1 keep-alive for ordinary responses (fixes intermittent connection resets that left the web console stuck at "Connecting"); SSE streams still close with `Connection: close`.
  - Automatic image input: `--vision auto` (the default) enables in-engine `dynamic` vision for `qwen4exp`, `gemma4` and `inkling2` packs that carry a `vision/mmproj` section. `--vision off` restores the old behaviour.
  - Startup waiting indicator with growing dots, percentage, GiB loaded, phase and elapsed seconds, plus a final `[server] ready ... loaded and ready` line.
- **Branding, build scripts and documentation:** web console rebranded to Granite-Ampere, `build.bat` for Windows and `build.sh` for Linux, and the supported-format documentation below.

## Requirements

### Windows x64

- Windows 10 1903+ or Windows 11, x86-64 with AVX2.
- NVIDIA Ampere GPU (`sm_86`: RTX 3060/3070/3080/3090, RTX A-series) or Ada GPU (`sm_89`: RTX 40-series, if built with `89`).
- NVIDIA driver **R580 branch or newer** (CUDA 13).
- **CUDA 13 toolkit** (`nvcc`) on `PATH`; at run time `cublas64_13.dll` and `cublasLt64_13.dll` must be beside `basalt.exe` or in a `PATH` directory.
- **CMake 3.24+**, **Ninja**, and **Visual Studio 2022+** (Community or Build Tools, including VS 2026/18 Build Tools) with the MSVC C++ x64 workload. `build.bat` can also be run from an x64 Developer Command Prompt.
- **Python 3.12+** for `basalt serve` (the server is Python; the inference engine is C++/CUDA).
- Enough system RAM for experts that do not fit in VRAM (32 GB minimum is sensible for a 35B MoE; 64 GB verified).
- Optional: FFmpeg 6-9 shared DLLs on `PATH` for video input.

### Linux x64 (and WSL2)

- Linux x86-64 with AVX2; NVIDIA Ampere (`sm_86`) or Ada (`sm_89`) GPU.
- NVIDIA driver R580 branch or newer and **CUDA 13** toolkit (`nvcc`, cuBLAS runtime libraries).
- **GCC 13+** (or a compatible Clang), **CMake 3.24+**, **Ninja**.
- Python 3.12+ with the packages in `requirements.txt`.
- Enough system RAM for the RAM expert tier.

### Not supported

- **macOS** (Intel or Apple Silicon): Basalt requires NVIDIA CUDA; modern macOS has no CUDA support and Apple Silicon has no NVIDIA GPU. A Mac can only act as a browser/API client to a Granite-Ampere server running on Windows or Linux.
- AMD/ROCm, Intel GPUs, CPU-only main path.
- Blackwell (`sm_120`/`sm_121`) as the main card: use upstream [jesdga95/basalt](https://github.com/jesdga95/basalt) for Blackwell.

## Supported models

| Model | Context | Drafter | Images | Pack | Weight formats on this fork |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | NVFP4, MXFP8, GGUF K/IQ quants, int8 dense, `hc_fp8`/`hc8` |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) | NVFP4, MXFP8, MXFP4 (Engram/MMQ), GGUF K/IQ quants |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | NVFP4 planes, dense FP8/int8, GGUF |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | NVFP4, MXFP8, GGUF K/IQ quants, `hc_fp8`/`hc8`, int8 dense |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | NVFP4, GGUF |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) | NVFP4, GGUF |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | NVFP4 + MXFP8 (`NVFP4-MX8` pack), NVFP4 + Q8_0 (`DQ8`), MXFP4 prompt kernel |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | MXFP4 routed experts (type 39) via MMQ, dense Q8_0/FP8 |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | NVFP4 experts, MXFP8 expert layers, FP8 E4M3 projections, NVFP4 dense MLP (`--mlp-nvfp4`) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | next-n, off by default | no | [convert from GGUF](docs/models/glm-5-3-flash.md#pack) | GGUF quant types (including MXFP4) via MMQ |

Verified end-to-end on a single **RTX 3060 12 GB (Windows)**: Qwen4-35B-A3B NVFP4 (text, image, 15K-token prompts), Gemma-4-26B-A4B NVFP4-F8 (text, image, long prompts) and Inkling-2-Mini NVFP4-MX8 (text, long prompts, image). The other model families are built by the fork and inherit its Ampere paths; they have not all been runtime-tested on this machine.

## Supported weight and compute formats

| Format | Type / layout | How Granite-Ampere runs it on `sm_86` |
|---|---|---|
| **NVFP4** | Type 40: E2M1 codes, UE4M3 scale per 16 values, FP32 per-matrix scale; planes layout for dense (`NVFP4_PLANES`, type 45) | `prefill/moe_fp4.cu` and `prefill/fp4_dense.cu` Ampere branches: weights decode to FP16, `mma.m16n8k16` FP16 with FP32 accumulate |
| **MXFP8** | Type 46: E4M3 codes, UE8M0 scale per 32 values (128-value blocks of 132 bytes) | New `src/prefill/moe_mxfp8_ampere.inc` (`prefill::mxfp8`): BF16 activations, weights dequantized to BF16 shared tiles, `mma.m16n8k16` BF16, fused SwiGLU/softcap/GELU epilogue |
| **MXFP4** | GGML type 39: E2M1 codes, E8M0 scale per 32 values (17-byte blocks) | New `src/prefill/moe_mxfp4_ampere.inc` (`prefill::mxfp4`): BF16 activations, E2M1 x E8M0 dequantized to BF16 tiles, `mma.m16n8k16` BF16; also MMQ int8 path for models that use it (ERNIE/GLM/GGUF) |
| **FP8 E4M3 dense** | Type 44 / FP8 projections: E4M3 codes + FP32 scale per matrix or row | New Ampere fallback in `src/prefill/fp8_gemm.cu`: branchless E4M3 -> FP16 unpack, `mma.m16n8k16` FP16, scale applied in FP32 epilogue (used by Gemma 4) |
| **Hyper-connections** | `hc_fp8` (E4M3 rows, BF16 row scale) or `hc8` (int8 copies) | `hc_fp8` batched prompt fallback (`pr3`) with software E4M3 conversion; `hc8` uses the fork's int8 path |
| **Dense int8 rows** | `dense_i8`, `head_i8`, `Q8_0` blocks (int8 codes + FP16 scale) | Int8 tensor-core / native int8-row kernels in the Ampere fork |
| **GGUF K-quants / I-quants** | `Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_*`, `IQ2_*`, `IQ3_*`, `IQ4_NL`, `IQ4_XS`, `MXFP4` | MMQ int8 tensor-core prompt path, native grouped decode kernels, CPU workers (AVX2/AVX-512/VNNI) for RAM experts |
| **BF16 / FP16 / F32** | Norms, routers, embeddings, activations, drafter tensors | Native CUDA/C++ kernels |

KV-cache formats: `fp16`, `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5` and `fp8` depending on the model; `mx`/`int8` KV is the usual low-memory choice. `--kv-resident N` keeps N cells in VRAM and streams the rest from pinned RAM (`nvfp4`, `k8v4` and `k8v5` do not combine with `--kv-resident`).

## Memory tiers (VRAM / RAM / SSD)

- **VRAM:** dense weights, the hot expert cache, KV resident cells, prompt workspace.
- **System RAM:** experts that do not fit in VRAM (`--resident-experts`, `--expert-cache auto`), KV cells beyond `--kv-resident N`, page-locked checkpoints and the CPU expert pool (AVX2/AVX-512/VNNI).
- **NVMe SSD:** the n-gram/PLE table (about 10.7 GiB for Qwen4) is read from disk with `--ple-io direct` (default; `--ple-io ram` locks it in RAM instead); `--mmap-experts` can map experts from disk when RAM is short (much slower); `--conversation-cache-disk-mib` can park conversations on disk.

## Build

Binaries land in `bin/`: `basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision` (`.exe` on Windows).

### Windows (x64)

```bat
build.bat
```

or choose CUDA arch / models:

```bat
build.bat 86 all
build.bat 86 qwen4exp
build.bat 89 all
```

`build.bat` locates Visual Studio Build Tools (`vcvars64.bat`), configures CMake with Ninja into `build\`, and builds with `BASALT_JOBS` parallel jobs (default 8). Run it from a normal PowerShell/cmd or from an x64 Developer Command Prompt. CUDA 13 `nvcc` and `ninja` must be on `PATH`.

### Linux (x64)

```sh
chmod +x build.sh
./build.sh
# or: ./build.sh 86 all
```

Requirements: GCC 13+, CMake 3.24+, Ninja, CUDA 13 toolkit on `PATH`. Output binaries are in `bin/`.

### Python server environment

```powershell
# Windows
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```sh
# Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`basalt serve` uses `.venv` beside the binaries when present. On Windows make sure `cublas64_13.dll` and `cublasLt64_13.dll` are beside `basalt.exe` (or on `PATH`).

## Quick start

```powershell
# Windows, from the repository root
.\bin\basalt.exe serve "C:\AI\Model\basalt\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt" `
  --kv int8 --max-context 131072 --kv-resident 20480 --fit-max-tokens `
  --ple-io direct --vram-reserve-mib 512 --ram-reserve-mib 4096 --drafter mtp
```

```sh
# Linux
./bin/basalt serve /models/Qwen4-35B-A3B-NVFP4.basalt \
  --kv int8 --max-context 131072 --kv-resident 20480 --fit-max-tokens \
  --ple-io direct --vram-reserve-mib 512 --ram-reserve-mib 4096 --drafter mtp
```

Open `http://127.0.0.1:8080/` (or call `/v1/chat/completions`). The startup console shows a live `waiting: ...` progress line and ends with `[server] ready ... loaded and ready`. Images are on automatically for `qwen4exp`, `gemma4` and `inkling2` packs with a vision projector; pass `--vision off` to disable.

### Granite-Basalt TUI (`--ui`)

`basalt.exe --ui` opens the built-in terminal coding agent directly, with **no model loaded**. Everything stays on the local machine and no Node.js runtime is needed. (The Phase A MVP lives in `tui/granite_basalt_tui.py` and uses only the Python standard library; copy the `tui/` folder beside `bin/` in an installed runtime.)

```powershell
# standalone TUI, blank model
.\bin\basalt.exe --ui

# or launch a local .basalt model immediately
.\bin\basalt.exe --ui "C:\AI\Model\basalt\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt"
```

Inside the TUI:

| Command / key | What it does |
|---|---|
| `/models` | Pick a model: **Browse local model (.basalt only)** file browser, an auto-detected local Basalt server on `:8080`, or a configured online provider. Selecting a local `.basalt` file starts `basalt.exe serve <file>` on a free port, waits for `loaded`, and selects it automatically. |
| `/provider add <name> <base_url> [api_key]` | Add an OpenAI-compatible online provider; `list` / `remove <name>` also work. `OPENAI_BASE_URL` / `OPENAI_API_KEY` (or `GRANITE_*`) are picked up automatically. |
| `/image <path>` | Attach an image to the next message (sent as `image_url` data URI; use `/image clear` to remove). |
| `/think none\|low\|medium\|high` | Reasoning effort; `none` disables thinking for faster coding answers. |
| `/max-tokens N` | Output token budget (default 8192). |
| `/theme [name\|random]` | Cycle/choose a random Granite-Basalt palette (5 built-in themes, persisted in config). |
| `/copy`, `/copy-fence`, `Ctrl+Y` | Copy the last final answer as raw Markdown (or fenced), without the card border. |
| `/skills`, `skill` tool | Lists/loads `SKILL.md` files from `.granite-basalt/skills`, `.granite/skills`, `.claude/skills`, `.opencode/skills`, and the config dir. |
| `/new`, `/clear`, `/help`, `/quit` | Session/help commands. |

The agent streams answers, uses OpenAI function calling with built-in tools (`read`, `write`, `edit`, `patch`, `glob`, `grep`, `bash`, `webfetch`, `websearch`, `skill`), and wraps final answers in a copyable **FINAL ANSWER** card. `basalt.exe --ui --help` shows TUI flags (`--theme`, `--base-url`, `--api-key`, `--model`, `--engine`, `--fresh`).

TUI interaction details:

- **Command autocomplete:** typing `/` (or `/mod`, `/agent`, `/conn`, ...) opens a bordered, brighter-background command panel above the input with a scroll/page indicator (`start-end/total`). Use `↑/↓` to scroll one row, `PgUp/PgDn` to page, `Home/End` for first/last, and `Tab`/`Enter` to select; commands with arguments insert `/name ` so you can type them. Built-ins include `/models`, `/agents` (switch Build/Plan/Ask), `/connect` (OpenAI/OpenRouter/DeepSeek/Ollama/LM Studio/custom URL), `/permissions`, `/cd <path>`, `/provider`, `/theme`, `/think`, `/max-tokens`, `/image`, `/skills`, `/skill`, `/copy`, `/copy-fence`, `/new`, `/compact`, `/memory`, `/context`, `/init`, `/review`, `/stats`, `/settings`, `/help`, `/quit`.
- **Permission / access modes** (`/permissions`, `/settings`, or `Ctrl+Tab` to cycle; shown in the status bar): **Ask for approval** (ask before using tools or the internet), **Approve for me** (only ask for actions that look risky: file edits / shell commands), **Run automatically** (never ask; tools run automatically inside the workspace), **Full access** (never ask; full access to your computer, no sandbox, any path or command). The active agent and permission mode are shown in the header and status bar. Mouse support: click tabs, `+`, chips, input cells, and use right-click for the context menu.
- **Tabs / fresh windows:** a tab bar sits at the top (`1 Session 1 | 2 ... | + New tab`). Click a tab to switch, or click **+ New tab** (or `Ctrl+T`) to open a brand-new clean UI session: empty transcript, empty input box, fresh history/stats and its own in-memory memory store. Every launch starts from a clean window too - transcripts and memory are never restored from disk. Switching/opening tabs waits until the current generation finishes or is cancelled.
- **Input box:** 3-row scrollable text area with a brighter background, colored border, green left marker, plus a blinking thick blue block cursor that overlays the current cell without shifting text. Only the cursor cell blinks; typed text and the `Type a message or / for commands` placeholder never blink. `Shift+Enter` inserts a newline; `Ctrl+Backspace` deletes the previous word; `Ctrl+Left/Right` moves a word; `Ctrl+V` pastes. **Paste chips:** long or multi-line clipboard text becomes a compact orange chip showing `N lines`; a pasted image becomes an orange `image_<number>` chip inline at the cursor position (beside the text on that line). Clicking a text chip opens the full pasted text in a scrollable modal; clicking an image chip opens the image in the operating system's default image viewer. Clicking inside the input box moves the cursor to that cell (including wrapped/multi-line text). Right-click opens a context menu (`Paste from clipboard`, `Clear input`, `Copy last answer`, `Close menu`; on a chip: `Open/View`, `Remove`) instead of pasting directly. The input box's bottom border shows the current working directory (`/cd` changes it; long paths are truncated at the front with `…`). Images are sent as `image_url` data URIs and `/image clear` removes image chips. Assistant Markdown is rendered on a subtly different background surface.
- **Build / Plan mode:** the header shows `Granite-Basalt · Ready` (or `Busy` while generating); the status bar starts with `Build` or `Plan` (Plan in yellow) followed by the active access mode. `Shift+Tab` toggles Build/Plan; Plan restricts the agent to read-only tools, Build has all tools. `Ctrl+Tab` cycles the access type.
- **Launcher cleanup:** `Run_basalt.bat` always stops an older Basalt server on port 8080 before starting the newly selected model (so a stale Qwen4 server can no longer hijack choices 2/3). On TUI close it kills the server and engine process tree; a launcher-started server is also killed immediately by the TUI via `GRANITE_BASALT_SERVER_PID`.
- **Status bar:** bottom-right shows cumulative tokens, prefill/decode speed in tok/s, and estimated dollar cost. Speeds update periodically during generation (Basalt `prompt_progress` for prefill and streaming-delta estimates for decode, then exact `usage`/`timings` at completion). Local Basalt endpoints are `$0.0000`; online estimates use a built-in price table or per-provider prices: `/provider add <name> <base_url> [api_key] [input_usd_per_mtok output_usd_per_mtok]`.
- **Infinite context / session memory:** each tab/window keeps its own **in-memory** SQLite + FTS5 store (no `memory.db` file is written). Original user and assistant messages are kept for the lifetime of the session; each new prompt retrieves relevant prior memories and injects a compact memory block as a system message just before the current user turn, kept in history so the earlier prompt prefix stays cacheable. When the active conversation estimate exceeds `max_active_tokens` (default 24,000), older turns are compacted automatically into a saved summary while recent turns (`preserve_recent_messages`, default 10) stay active. `/memory [query]` searches/inspects session memory and `/context` shows active context, memory and compaction status. Closing the tab/window/UI discards the memory completely; opening a new launch or new tab starts with zero memory. Config keys: `max_active_tokens`, `preserve_recent_messages`, `memory_inject`, `memory_results`, `auto_compact`. This is host-side logical context; Basalt's KV cache, prompt cache and native 131K-1M attention window stay separate engine concerns.

### Verified RTX 3060 12 GB example (Qwen4-35B-A3B NVFP4)

With `--kv int8 --max-context 131072 --kv-resident 20480 --fit-max-tokens`:

- loaded 19.6 GiB: `cuda0=9.1GiB ram=10.5GiB`, KV `0.3/0.5GiB` VRAM, ceiling 131072 tokens;
- a **15,040-token** prompt was read at about **1,736 tok/s** (8.7 s) and answered correctly; generation around 110 tok/s on a short reply;
- after the Ampere `hc_fp8` decode fix, with `--drafter mtp` the same RTX 3060 decodes a short ocean paragraph at about **86 tok/s** (was about 77 tok/s) and a 2,600-token counting prompt at about **200 tok/s** (was about 172 tok/s, +16%); `--drafter mtp` was also faster than the default `dflash2` on a 300-token mixed prompt (about 95 vs 87 tok/s), and `--spec 8` was the best setting in a 4/8/12/16 sweep;
- forcing smaller KV (`--kv q4_0 --max-context 32768 --kv-resident 20480`) uses about 0.2 GiB of VRAM for KV.

If a harness reports `prompt (...) + max tokens (...) exceeds the context (8192)`, raise `--max-context` (e.g. `32768`, `65536` or `131072`) and add `--fit-max-tokens`; prompts longer than the configured context are still refused, never silently truncated.

## Documentation

- [Changelog](CHANGELOG.md)
- [Running and configuration](docs/running.md)
- [Configuration index](docs/configuration/index.md)
- [Models](docs/models/index.md)
- [Precision and quality](docs/precision/index.md)
- [.basalt file format](docs/model-file.md)
- [Building details](docs/building.md)
- [GPUs and peer mode](docs/configuration/gpus.md)

## Credits and license

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesus Gulfo (`jesdga95`) and contributors.
- **Basalt-Ada / Basalt-Ampere upstream forks:** [KurrynDev13](https://github.com/KurrynDev13), [dunkman](https://github.com/dunkman) and the Basalt-Ada/Basalt-Ampere contributors, including PR authors `jRodCt` (PR #3) and `vadimbz` (PR #6). Granite-Ampere is the renamed standalone fork built on top of them.
- **Code:** Strata (MIT), Infernix (Apache-2.0), ggml/llama.cpp (MIT), NInfer (Apache-2.0); see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** Qwen, DeepSeek, Tencent (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), Baidu (ERNIE-5.5-Flash), Google (Gemma 4), Unsloth GGUFs, NVIDIA NVFP4 checkpoints, QUASAR-QAT, z-lab.

This project is licensed under the MIT License; see [LICENSE](LICENSE).
