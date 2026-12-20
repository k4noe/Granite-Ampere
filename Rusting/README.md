# Rusting — the Rust engine for `.basalt` packs

A from-scratch Rust reader and (eventually) inference engine for the `.basalt` container that the
C++ `Granite-Ampere` engine produces. The two must agree byte for byte on how a pack is read; where
they can be compared, they are.

The Rust CLI mirrors `basalt.exe` (`--version`, `--list-flags`, `--help`, `--gpu-plan`, `serve`,
`--ui`, and the full flag set). Qwen4-Exp generation runs natively through the Rust SM86 CUDA engine
(`basalt-cuda` + `basalt-model-qwen4exp::cuda`, `Qwen4CudaEngine`) when a CUDA device and NVRTC are
available, including `--serve` through the native stdin/stdout protocol runtime in Phase R6; the
other model packages still bridge to the reference `basalt.exe` until Phase R7. Set `BASALT_CPP_ENGINE` to point at another engine binary,
`BASALT_RUST_NO_NATIVE_QWEN4=1` to force the old Qwen4 bridge for an A/B comparison, or
`BASALT_RUST_NO_BRIDGE=1` / `BASALT_RUST_NATIVE_CLI_ONLY=1` to exercise only the native Rust CLI path. The bundled UI/server assets live in `Rusting/tui`, `Rusting/serve` and
`Rusting/data`; `basalt-rust --ui` and `basalt-rust serve` find them in both installed and development
layouts. The container, metadata, indexes and reference dequantisers are the Phase 0 foundation; the
native Rust inference kernels are the remaining port tracked in `../PLAN.MD`.

The container reader accepts both version 2 (one file) and version 3 (one file or multipart
`NAME-01.basalt`, `NAME-02.basalt`, ...) layouts from `include/basalt/core/model_format.hpp`.

## Layout

| crate | what it holds |
| --- | --- |
| `basalt-container` | the `.basalt` container: v2/v3 header and section table (including multipart part tables), `meta` → GGUF view, `dense.index`, `experts.layout`, `hc8`, `meta.hc_fp8` |
| `basalt-quant` | reference dequantisers: NVFP4 (both layouts), MXFP4, MXFP8, E4M3/E8M0, FP16/BF16, and the ggml block formats Q2_0, Q8_0, Q4_0, Q5_0, Q5_1, IQ4_NL, Q6_K, Q4_K, Q5_K, Q3_K, IQ4_XS |
| `basalt-cuda` | Phase R5 dynamic CUDA driver + NVRTC loader: loads `nvcuda.dll` and the toolkit NVRTC at run time, compiles kernels to SM86 PTX with an on-disk cache, and provides RAII device buffers/kernel launch without linking CUDA import libraries |
| `basalt-model-qwen4exp` | the independent `qwen4exp` package: geometry from `gguf_kv`, shape selection (`Flash`/`MoE`/`A3B`), dense-index weight metadata (including the `hc_fp8` rows), the per-layer shape checks of `layout.cpp`, Phase R4 typed weight provider (`PackWeights` over gguf/dense/dense_i8/hc_fp8/experts/mtp/dflash2 with row-int8, FP8-row and NVFP4 expert decoding), the CPU FP32 reference forward, and Phase R5/R6 SM86 CUDA kernel source + `Qwen4CudaEngine` (compressed dense weights on GPU, GPU GDN/QSA/PLE caches, bounded VRAM/RAM/SSD expert cache, conversation `EngineSnapshot` capture/restore, control-vector steering) |
| `basalt-runtime` | Phase R2/R3 runtime API: `SessionConfig`, `TokenEvent`, `EngineError`, `EngineBackend` trait, lifecycle-managing `EngineSession`, `ReferenceBackend` subprocess bridge, `.basalt` Qwen tokenizer (byte-level BPE + qwen35 pre-tokenizer), output assembler and greedy/sampled token selection with Philox |
| `basalt-model-gemma4` | Phase R7 independent Gemma 4 package: pack/geometry parser, SM86 CUDA kernels and `Gemma4CudaEngine` (FP8 dense, BF16 embedding, hybrid SWA/full attention with partial RoPE, NVFP4 top-8 experts, expert cache) |
| `basalt-model-inkling2` | Phase R7 independent Inkling 2 package: pack/geometry/walk parser, Q8_0/NVFP4/MXFP8 CUDA kernels and `Inkling2CudaEngine` (looped layer walk, loop controllers, relative-bias/sink attention, short convolutions, NVFP4/MXFP8 experts) |
| `granite-basalt-tui` | Phase A2 Rust TUI (Ratatui/Crossterm): chat, streaming SSE, model browser/launcher, tools, skills, commands, permissions |
| `basalt-cli` | `basalt-rust`: `inspect`/`describe`, native Qwen4/Gemma 4/Inkling 2 generation, and the Phase R6 native stdin/stdout serve protocol (`serve_qwen4.rs`: `GEN`/`GENT`, solo-compatible slot commands, streaming `T`/`P`/`PP`, prompt-cache `RESUME`/`REUSED`, RAM conversation cache with `CONV` facts, control vectors). `INFO` currently advertises `batch_slots=0` (serialized requests; true concurrent slot batching and disk conversation tier are still open); Gemma 4/Inkling 2 `--serve` still bridges to the reference engine |

```
build.bat            # release workspace (fat LTO + strip) + DLLs beside basalt-rust.exe
build.bat --with-cpp # also build the copied C++ engine in cpp\ and copy its binaries beside the exe
cargo test  --release
cargo run   --release --bin basalt-rust -- inspect  <pack.basalt> [-v]
cargo run   --release --bin basalt-rust -- describe <pack.basalt>
cargo run   --release --bin basalt-rust -- --model <pack.basalt> --tokens 2 --max-new 16 --greedy
```

`build.bat` sets `CARGO_PROFILE_RELEASE_LTO=fat`, strips symbols, compresses with UPX
`--best --lzma` when UPX is on PATH, and copies `cudart`/`cublas`/`cublasLt` plus
`nvrtc64*.dll`/`nvrtc-builtins*.dll`/`nvjitlink*.dll` next to `basalt-rust.exe`. The copied
C++ source lives in `cpp/`; `--with-cpp` configures it for `sm_86` with `qwen4exp;gemma4;inkling2`
by default (`BASALT_CPP_MODELS` overrides).

## What the container is

One file, or for a pack over the single-file limit a sequence of parts (`NAME-01.basalt`,
`NAME-02.basalt`, ...). A 64 KiB header holds a `FileHeader` and up to 510 `SectionEntry` records
(plus a `PartEntry` table after the sections in part 1 of a multipart pack); each section starts at
a multiple of 2 MiB inside the part that holds it. `ModelFile::open` mirrors the C++ reader's
default and accepts one file only; `ModelFile::open_with(path, true)` resolves the other parts
beside part 1 and checks their headers and pack ids. The constants are checked against
`include/basalt/core/model_format.hpp`, and the unit tests assert the struct sizes (64, 128 and 40
bytes) so a field added on one side cannot silently shift the other.

Sections this reader understands:

| section | contents |
| --- | --- |
| `meta` | JSON: model name, provenance, `gguf_kv` (the source GGUF's metadata) and `tensors` (every source tensor's type, shape and offset) |
| `dense` / `dense.index` | the dense weight pool and its text index (`# dense index v3`, 19 fields per row) |
| `experts` / `experts.layout` | the routed experts' blobs and their per-layer layout (`# experts v3`…`v8`) |
| `gguf` | every non-expert tensor, raw, each at a 4096-aligned offset within the section |
| `hc8` | the int8 hyper-connection copies (`BASALTH8`, 160-byte entries) |
| `hc_fp8` | the E4M3 + BF16-row-scale hyper-connection copies (`meta.hc_fp8` describes them) |

Tensor offsets in `meta.tensors` are relative to a named section (the `gguf` section unless the
tensor names another, such as the Engram table). `PackMeta::load` resolves them to absolute file
offsets, which is what lets a GGUF tensor be read in place. An offset that runs past its section is
an error, never a clamp: a wrong offset decodes to plausible weights.

## Two conventions that are easy to get backwards

Both are covered by tests that would fail if the two were swapped.

1. **NVFP4 has two layouts.** ggml's block form (36 bytes per 64 values, used by `experts` blobs)
   packs value `j` and `j + 8` into the two nibbles of byte `8s + j`. The planes layout (tensor type
   45) packs value `2b` and `2b + 1` into byte `b` — adjacent values, not offset ones.
2. **Two different expert sizes.** `expert_data_bytes` (1769488 for hidden 2048 / ff 512) is the gap
   between experts in the file. `expert_stride_bytes` rounds that up to a multiple of 144 for MMQ.
   Using the stride as the file gap reads every expert after the first at the wrong offset.

## Verification status

Honest accounting, because "the tests pass" is not the same as "verified against a real model":

**Checked against the C++ source**, line by line:

- container constants, v2/v3 header, section-entry and part-entry sizes and layout, plus the
  validation order of `ModelFile::open` (`model_format.hpp`, `src/core/model_file.cpp`);
- the `hc8` entry layout and every validation `hc8_read` performs;
- `meta.hc_fp8` parsing, bounds checks and absolute offset resolution (`hc_fp8_read`);
- the expert layout grammar and validation, including v8 per-expert lines, slot widths, contiguous
  layer offsets and exact total (`kernels/cpu/expert_layout.cpp`);
- the expert blob geometry (`moe::tail_offset`, `moe::blob_bytes` in `moe_ffn.cu`);
- the NVFP4 E2M1 code table, the UE4M3 scale (whole and halved) and both nibble conventions
  (`artifact/dequant.hpp`, `kernels/kv_fp4.cuh`, `kernels/nvfp4_planes.hpp`);
- the MXFP4 and MXFP8 block layouts, E4M3 and E8M0 decoding (`artifact/dequant.hpp`);
- the ggml block formats and dequantisers — Q2_0, Q8_0, Q4_0, Q5_0, Q5_1, IQ4_NL, Q6_K, Q4_K,
  Q5_K, Q3_K, IQ4_XS — including the codebooks, nibble orderings and super-block scales
  (`artifact/dequant.hpp`);
- the GGUF block geometry table (`artifact/gguf_reader.hpp`);
- the `qwen4exp` geometry guard, shape table and refusal strings (`src/models/qwen4exp/meta.hpp`,
  `include/basalt/models/qwen4exp/shape.hpp`), the dense-index row checks of `WeightTable::load`,
  the `hc_fp8_place` row additions, and `check_all` (`decode/layout.cpp`).

**Checked against real packs on this machine** (all are container v2, single file):

| pack | arch | container | `inspect` result |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` | v2 | 739 dense tensors, 40 expert layers × 256, `experts.layout` total matches the 18,119,557,120-byte section, 168 `hc_fp8` entries |
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` | `gemma4` | v2 | 815 witness tensors in `meta`, 30 expert layers × 128, total matches the 12,846,428,160-byte section |
| `Inkling-2-Mini-NVFP4-MX8.basalt` | `inkling2` | v2 | 710 tensors, 24 expert layers × 128 with mixed NVFP4/MXFP8 blobs, layer totals match the 15,670,484,992-byte section |

The CLI's `inspect` sums the layout's per-layer totals (including v8 per-expert lines) rather than
`max_blob × experts × layers`, so mixed-format packs such as Inkling 2 no longer produce a false
`NOTE`.

Running `basalt-rust describe` on the Qwen4-35B-A3B NVFP4 pack validates its metadata and every
layer's tensor layout against the Rust `qwen4exp` package: it selects the `kA3b` shape
`(2048, 16, 32, 128, 512, 256)`, counts 10 QSA / 30 GDN layers, and checks the 901 rows (739 dense
index rows plus the 162 non-draft `hc_fp8` rows that `hc_fp8_place` adds). The other two real packs
are refused as architectures without a Rust model package yet.

**Not yet checked**, and the reason this is Phase 0 rather than a finished reader:

- No multipart v3 pack has been read from disk yet; v3 single-file and multipart headers, part
  checks and section bounds are covered by synthetic tests.
- No real pack with `experts.layout` v8 per-expert lines has been read yet.
- The quant dequantisers are verified against the C++ source and synthetic blocks, but no
  byte-for-byte cross-check against the C++ `basalt-dequant` tool on a real pack's tensors has been
  recorded yet.
- `meta` arrays are kept whole rather than truncated to the C++ parser's first 64 items; the
  contents agree for every array a model adapter reads today.
- `meta.tensors` entries are not yet required to live in the same part as `gguf`
  (`register_gguf_view` in the C++ reader).

The next step is the `qwen4exp` weight loader (reading dense, `dense_i8`, `hc_fp8`, GGUF-native and
expert blobs into host buffers) and a CPU reference forward/decode path; the other models follow one
independent package at a time.

