# AGENTS.md
# UNIVERSAL STRATA AMPERE
## Performance-First MoE and Dense Inference Engine

Version: 2.0  
Base architecture: Basalt  
Reference release: v0.10.0  
Reference commit: a4cfc94  
Platform: Windows 11 x64  
GPU: NVIDIA RTX 3060 12GB, SM86  
CPU: Intel Core i7-13700  
RAM: 64GB DDR5  
Storage: NVMe Gen4  
Language: C++20 / CUDA C++  
Development priority: Maximum practical inference speed.

---

# 1. PROJECT OBJECTIVE

Build a high-performance inference runtime derived from Basalt architecture.

The engine must support different model architectures through independent model packages.

The runtime is shared.

The model parsers are independent.

The model execution implementations are independent.

The chat and tool protocols are independent.

The CUDA backend is shared only where operations are mathematically compatible.

Primary hardware target:

NVIDIA Ampere SM86.

Primary optimization target:

Single-stream autoregressive decode throughput.

Secondary targets:

- Prompt processing speed.
- Time to first token.
- Long-context efficiency.
- Expert cache efficiency.
- Memory transfer efficiency.
- Speculative decoding performance.

Do not optimize model loading speed at the expense of token generation speed.

---

# 2. SUPPORTED MODEL REGISTRY

The following architectures are official project targets.

## 2.1 Muse Glimmer 1.5

Architecture ID: museglimmer

Model:
Meta Muse Glimmer 1.5 30B.

Architecture:
- Dense.
- 52 layers.
- Hidden width 6656.
- 32 query heads.
- 2 KV heads.
- 39 sliding-window attention layers.
- 13 global attention layers.
- SwiGLU MLP.
- MLP width 19968.
- 202048 vocabulary.
- Softcapped output head.

Attention:
- Sliding window: 2048 positions.
- Global attention every fourth layer.
- Weightless RMS normalization on queries and keys.
- Learned query scaling.
- Sigmoid output gate per query channel.

Quantization:
- Native NVFP4 pack.
- FP16/FP32 fallback where supported.
- NVFP4 KV cache must be implemented as an independent optional feature.

Drafter:
- Meta DFlash 2.

Multimodal:
- Text.
- Images.
- Video.

Context:
- Up to 1,048,576 tokens in the reference implementation.

Pack:
Muse-Glimmer-1.5-30B-NVFP4.basalt.

Parser location:
models/muse_glimmer/parser/

Architecture location:
models/muse_glimmer/architecture/

Protocol location:
models/muse_glimmer/protocol/

Drafter location:
models/muse_glimmer/drafter/

Vision location:
models/muse_glimmer/vision/

Official guide:
https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md

Important:
Muse Glimmer is DENSE.

Do not implement expert routing for this model.

Do not confuse the DFlash drafter with an MoE expert.

---

## 2.2 Mistral 5 Nano

Architecture ID: mistral5

Model:
Mistral 5 Nano Preview.

Architecture:
- 95B total parameters.
- Approximately 7B active parameters.
- 72 sublayers.
- Three residual streams.
- 32 DeltaProduct mixers.
- 8 sparse attention layers.
- 28 expert layers.
- 4 dense MLP layers.
- 512 experts per expert layer.
- Top-10 expert routing.
- Shared expert.
- Latent expert width 768.

DeltaProduct:
- Per-head linear-attention state.
- Three Householder steps per token.
- Short causal convolution.
- Gated group normalization.
- Context-independent recurrent state.

Sparse attention:
- 16 query heads.
- One KV row per position.
- Four-head indexer.
- Top-2048 selected positions.
- No rotary positions.

Expert execution:
- Latent down projection.
- Expert up projection.
- Capped squared ReLU.
- Expert down projection.
- Weighted aggregation.
- Shared expert.

Drafter:
- Native MTP.
- Up to three draft tokens.

Quantization:
- Routed experts: native MXFP4.
- Selected projections: MXFP8.
- BF16 components.
- F32 norms, convolutions and router biases.

Multimodal:
- Text.
- Images.
- Pixtral vision encoder.

Tokenizer:
Tekken.

Context:
Up to 1,048,576 tokens in the reference implementation.

Pack:
Mistral-5-Nano-Preview-MXFP4.basalt.

Parser location:
models/mistral5/parser/

Architecture location:
models/mistral5/architecture/

Protocol location:
models/mistral5/protocol/

Drafter location:
models/mistral5/drafter/

Vision location:
models/mistral5/vision/

Official guide:
https://github.com/jesdga95/basalt/blob/main/docs/models/mistral5.md

Important:
Do not replace DeltaProduct with ordinary attention.

Do not replace its three-stream residual system with a conventional single residual stream.

Do not assume its expert format is interchangeable with Q4 or NVFP4.

---

## 2.3 ERNIE 5.5 Flash

Architecture ID: ernie55

Model:
Baidu ERNIE-5.5-Flash-Preview.

Architecture:
- 43 layers.
- 1 dense layer.
- 42 Latent MoE layers.
- 512 routed experts per MoE layer.
- Top-10 active experts.
- Shared expert.
- Four-stream mHC residual system.
- Sinkhorn-Knopp residual mixing.

Attention:
- 37 HCA layers.
- 6 sparse MLA-DSA layers.
- 64-head Lightning Indexer.
- 256-bin deterministic radix top-K.
- Compressed KV representation.
- Attention sinks.

MoE:
- Latent down/up projections.
- SiTU-GLU.
- Softcap 4.0 / 25.0.

Drafter:
- DSpark.
- Three stages.
- Up to seven draft tokens per verification window.

Quantization:
- Routed experts: MXFP4.
- Dense projections: Q8_0.
- Selected tensors: BF16.
- Norms, mHC mixers, sinks and routers: F32.

Multimodal:
The official preview checkpoint is text-only.

Context:
Up to 1,048,576 tokens in the reference implementation.

Pack:
ERNIE-5.5-Flash-Preview-MXFP4.basalt.

Parser location:
models/ernie55/parser/

Architecture location:
models/ernie55/architecture/

Protocol location:
models/ernie55/protocol/

Drafter location:
models/ernie55/drafter/

Official guide:
https://github.com/jesdga95/basalt/blob/main/docs/models/ernie55.md

Important:
Do not implement ERNIE mHC as ordinary residual addition.

Do not replace HCA with standard MHA.

Do not treat MLA-DSA as ordinary MLA.

Do not implement DSpark using another model's drafter interface internals.

---

## 2.4 Hy4 Flash

Architecture ID: hy4flash

Keep the existing Hy4 adapter.

Required:
- Four-stream hyper-connections.
- MLA.
- Sparse attention indexer.
- Sliding-window attention.
- Top-16 expert routing.
- Latent MoE.
- Engram.
- DFly2.
- Optional vision tower.

All checkpoint parsing belongs to:

models/hy4/parser/

All architecture operations belong to:

models/hy4/architecture/

---

## 2.5 DeepSeek V4.1 Flash 1214

Architecture ID: deepseek41

Keep the existing DeepSeek adapter.

Required:
- Exact 1214 model configuration.
- Model-specific attention.
- MLA/indexer operations.
- Engram.
- MoE routing.
- Native quantization handling.
- DSpark drafter.
- Optional vision projector.

All parsing belongs to:

models/deepseek41/parser/

Do not assume compatibility with another DeepSeek revision without checkpoint verification.

---

## 2.6 NemoChonk Nano

Architecture ID: nemochonk

Keep the existing NemoChonk adapter.

Required:
- Three-stream residual architecture.
- GDP recurrence.
- Householder operations.
- Sparse MQA.
- Shortcut latent MoE.
- Top-10 routing.
- Shared expert.
- Native MTP.

All parsing belongs to:

models/nemochonk/parser/

Do not replace GDP with generic recurrent attention without numerical parity.

---

# 3. ABSOLUTE MODEL ISOLATION RULE

This is one of the most important project rules.

Every model MUST have its own parser.

Never create one universal checkpoint parser that interprets all model architectures through hardcoded conditional branches.

Shared file I/O is permitted.

Shared tensor allocation is permitted.

Shared low-level quantization primitives are permitted.

Shared model-specific interpretation is prohibited.

For example:

Allowed:

common/file_reader.cpp
common/tensor_storage.cpp
common/checksum.cpp
common/memory_mapping.cpp

Not allowed:

common/universal_model_parser.cpp

The model-specific parser must determine:

- Checkpoint format.
- Configuration format.
- Tensor naming.
- Tensor shape.
- Tensor layout.
- Tensor ordering.
- Quantization metadata.
- Tokenizer metadata.
- Vision metadata.
- Drafter metadata.
- Architecture-specific tensor transformations.

Every model must be loadable and testable independently.

---

# 4. REQUIRED SOURCE DIRECTORY STRUCTURE

Use this structure as the canonical target.

```text
UniversalStrataAmpere/
|
+-- AGENTS.md
+-- CMakeLists.txt
+-- CMakePresets.json
|
+-- core/
|   +-- runtime/
|   +-- scheduler/
|   +-- execution/
|   +-- tensor/
|   +-- sampling/
|   +-- tokenizer/
|   +-- registry/
|   +-- session/
|   +-- logging/
|
+-- common/
|   +-- io/
|   +-- file_reader/
|   +-- checksum/
|   +-- tensor_storage/
|   +-- serialization/
|   +-- metadata/
|
+-- memory/
|   +-- vram/
|   +-- ram/
|   +-- mmap/
|   +-- pinned/
|   +-- expert_cache/
|   +-- prefetch/
|   +-- kv_cache/
|
+-- backend/
|   +-- cpu/
|   +-- cuda/
|       +-- sm86/
|           +-- gemm/
|           +-- moe/
|           +-- attention/
|           +-- quant/
|           +-- normalization/
|           +-- memory/
|
+-- quant/
|   +-- fp16/
|   +-- bf16/
|   +-- int8/
|   +-- int4/
|   +-- q8_0/
|   +-- mxfp4/
|   +-- mxfp8/
|   +-- nvfp4/
|   +-- iq/
|
+-- models/
|   |
|   +-- common/
|   |   +-- model_interface.hpp
|   |   +-- architecture_registry.hpp
|   |   +-- model_metadata.hpp
|   |   +-- execution_context.hpp
|   |
|   +-- muse_glimmer/
|   |   +-- parser/
|   |   +-- architecture/
|   |   +-- attention/
|   |   +-- mlp/
|   |   +-- quant/
|   |   +-- vision/
|   |   +-- drafter/
|   |   +-- protocol/
|   |   +-- tests/
|   |
|   +-- mistral5/
|   |   +-- parser/
|   |   +-- architecture/
|   |   +-- delta_product/
|   |   +-- attention/
|   |   +-- indexer/
|   |   +-- moe/
|   |   +-- residual/
|   |   +-- quant/
|   |   +-- vision/
|   |   +-- drafter/
|   |   +-- protocol/
|   |   +-- tests/
|   |
|   +-- ernie55/
|   |   +-- parser/
|   |   +-- architecture/
|   |   +-- mhc/
|   |   +-- attention/
|   |   +-- indexer/
|   |   +-- moe/
|   |   +-- quant/
|   |   +-- drafter/
|   |   +-- protocol/
|   |   +-- tests/
|   |
|   +-- hy4/
|   |   +-- parser/
|   |   +-- architecture/
|   |   +-- attention/
|   |   +-- engram/
|   |   +-- moe/
|   |   +-- quant/
|   |   +-- vision/
|   |   +-- drafter/
|   |   +-- protocol/
|   |   +-- tests/
|   |
|   +-- deepseek41/
|   |   +-- parser/
|   |   +-- architecture/
|   |   +-- attention/
|   |   +-- engram/
|   |   +-- indexer/
|   |   +-- moe/
|   |   +-- quant/
|   |   +-- drafter/
|   |   +-- protocol/
|   |   +-- tests/
|   |
|   +-- nemochonk/
|       +-- parser/
|       +-- architecture/
|       +-- attention/
|       +-- gdp/
|       +-- moe/
|       +-- quant/
|       +-- drafter/
|       +-- protocol/
|       +-- tests/
|
+-- server/
|   +-- openai/
|   +-- anthropic/
|   +-- streaming/
|   +-- tool_execution/
|
+-- tools/
|   +-- converter/
|   +-- inspector/
|   +-- profiler/
|   +-- tokenizer/
|
+-- tests/
|   +-- core/
|   +-- memory/
|   +-- backend/
|   +-- integration/
|
+-- benchmarks/
|   +-- kernels/
|   +-- memory/
|   +-- models/
|   +-- fixtures/
|   +-- results/
|
+-- configs/
|   +-- hardware/
|   +-- models/
|   +-- profiles/
|
+-- scripts/
    +-- build_windows.bat
    +-- test_all.bat
    +-- benchmark.bat
    +-- run_server.bat
```

This is the required logical source structure.

Do not create empty placeholder implementations merely to satisfy directory names.

---

# 5. MODEL PARSER CONTRACT

Every model must expose an independent parser.

Conceptual interface:

```cpp
class ModelCheckpointParser {
public:
    virtual ~ModelCheckpointParser() = default;

    virtual ModelMetadata parse_metadata(
        const ModelPath& path
    ) = 0;

    virtual TensorManifest parse_tensor_manifest(
        const ModelPath& path
    ) = 0;

    virtual TokenizerMetadata parse_tokenizer(
        const ModelPath& path
    ) = 0;

    virtual QuantizationMetadata parse_quantization(
        const ModelPath& path
    ) = 0;

    virtual void validate_checkpoint(
        const ModelPath& path
    ) = 0;
};
```

Each model implements its own parser class.

Examples:

MuseGlimmerParser
Mistral5Parser
Ernie55Parser
Hy4FlashParser
DeepSeek41Parser
NemoChonkParser

The common interface must not force every model to have the same checkpoint format.

A parser may delegate file reading to common utilities.

A parser must never delegate architecture interpretation to another model parser.

The loader must reject:
- Missing required tensors.
- Unexpected tensor dimensions.
- Unsupported quantization layouts.
- Incorrect tokenizer metadata.
- Incompatible architecture IDs.
- Incomplete drafter sections when drafter support is requested.

Never silently ignore an incompatible tensor.

---

# 6. MODEL EXECUTION CONTRACT

Each model must implement an independent architecture adapter.

Required operations:

- Model initialization.
- Embedding.
- Layer execution.
- Attention.
- Residual handling.
- MLP or MoE.
- Normalization.
- Output projection.
- KV/state management.
- Sampling integration.

Shared CUDA kernels may be reused only when the mathematical operation and memory layout are compatible.

Do not force different architectures into a single generic TransformerBlock.

Do not implement model execution as a large switch statement.

---

# 7. CHAT AND TOOL PARSERS

Every model must have its own protocol implementation.

This is mandatory.

Muse Glimmer:
- Meta-specific addressed assistant messages.
- Reasoning and user channels.
- atem:function_calls syntax.
- atem:invoke and parameter parsing.

Mistral 5:
- Tekken tokenizer.
- [SYSTEM_PROMPT].
- [MODEL_SETTINGS].
- [INST].
- [THINK] and [/THINK].
- [TOOL_CALLS].
- [TOOL_RESULTS].

ERNIE 5.5:
- ERNIE-specific prompt template.
- <ernie:think>.
- <ernie:tool_call>.
- XML-like argument parsing.
- reasoning_effort mapping.
- Parallel tool calls.

Hy4:
- Its own official chat dialect.
- Its own reasoning parser.
- Its own tool-call syntax.

DeepSeek:
- Its own official prompt template.
- Its own reasoning parser.
- Its own tool-call syntax.

NemoChonk:
- Its own official prompt template.
- Its own reasoning parser.
- Its own tool-call syntax.

Never parse tool calls using generic string matching.

Implement token-aware state machines.

The parser must support:
- Complete tool calls.
- Partial streamed tool calls.
- Multiple calls in one response.
- Nested JSON values.
- Escaped strings.
- Interrupted generation.
- Malformed tool arguments.
- Reasoning boundaries.
- Final answer boundaries.

All tool calls must be validated against the requested tool schema.

---

# 8. SPECULATIVE DECODING

Drafter plugins:

Muse Glimmer:
DFlash 2.

Mistral 5:
Native MTP.

ERNIE 5.5:
DSpark.

Hy4:
DFly2.

DeepSeek:
DSpark.

NemoChonk:
Native MTP.

The target model is authoritative.

Every draft must be verified by the target.

Measure:
- Draft generation latency.
- Verification latency.
- Acceptance rate.
- Accepted tokens per window.
- Net decode TPS.

Disable speculation automatically when it reduces measured performance.

Never share drafter internals between models without proven compatibility.

---

# 9. MEMORY MANAGEMENT

Three memory tiers:

VRAM:
- GPU execution.
- Hot weights.
- Hot experts.
- KV cache.
- Activation buffers.

RAM:
- Warm experts.
- CPU execution.
- Pinned staging.
- Mapped pages.
- Model metadata.

SSD:
- Cold experts.
- Memory-mapped checkpoint.
- Prefetch source.

The runtime must support:
- Bounded VRAM allocation.
- Bounded RAM allocation.
- Asynchronous expert prefetch.
- Cache eviction.
- Memory pressure handling.
- Model-specific expert profiles.
- Context-dependent KV allocation.

Do not assume 64 GB RAM can hold all target models.

Only one large model should be active initially.

Do not use SSD reads synchronously in the decode critical path when a resident copy can be used.

---

# 10. AMPERE SM86 BACKEND

Primary target:
RTX 3060.

CUDA architecture:
86.

Required:
- FP16 GEMM.
- INT8 GEMM.
- INT4 operations.
- Dequantization.
- Grouped GEMM.
- Fused MoE.
- Attention kernels.
- CUDA memory management.

Important:

RTX 3060 does not provide native Blackwell NVFP4 tensor-core execution.

Do not use Blackwell-only instructions.

MXFP4 and NVFP4 formats must be explicitly decoded.

A format being readable does not mean native tensor-core execution is supported.

Benchmark:
- Conversion overhead.
- Dequantization overhead.
- Kernel throughput.
- Memory bandwidth.
- Numerical accuracy.

Use the fastest correct execution path available on SM86.

---

# 11. WINDOWS PLATFORM

Primary platform:
Windows 11 x64.

Required:
- MSVC.
- CMake.
- CUDA Toolkit.
- C++20.
- CUDA C++.
- Python only for tools and optional server components.

Do not introduce Linux-only dependencies into shared runtime code.

Use RAII for all resources.

Use explicit Windows-compatible memory mapping and asynchronous I/O.

Do not assume Linux page-locked memory behavior is identical to Windows.

Do not assume the upstream Linux performance characteristics apply to Windows.

All CUDA and memory behavior must be benchmarked natively on Windows.

---

# 12. DEPENDENCY POLICY

Required:
- MSVC.
- CMake.
- CUDA Toolkit.
- fmt.
- spdlog.
- nlohmann/json.
- GoogleTest.
- Git.

Optional:
- CUTLASS.
- NVTX.
- Tracy.
- pybind11.
- Python tokenizer tooling.

Dependencies must be pinned.

Do not add PyTorch to the runtime.

Do not add large Python frameworks to the critical inference path.

Do not introduce a dependency without documenting its purpose and license.

---

# 13. TESTING POLICY

Every model requires separate tests.

Parser tests:

- Metadata parsing.
- Tensor manifest.
- Tensor shapes.
- Tokenizer.
- Quantization.
- Drafter sections.
- Corrupt checkpoint handling.

Architecture tests:

- Embedding.
- Attention.
- Residual operations.
- MLP/MoE.
- Normalization.
- Output logits.

Protocol tests:

- Chat template.
- Reasoning.
- Tool calls.
- Streaming.
- JSON arguments.
- Multiple tool calls.

Model parity tests:

Compare against a trusted reference implementation.

Record:
- Maximum absolute error.
- Mean absolute error.
- Relative error.
- Logit differences.
- Top-1 agreement.

Never mark a model as supported just because the checkpoint loads.

---

# 14. BENCHMARK POLICY

Required benchmarks:

1. Kernel performance.
2. Memory performance.
3. Model prefill.
4. Model decode.
5. Context scaling.
6. Expert cache.
7. Speculative decoding.
8. OpenCode tool calling.

Test context lengths:
- 1K.
- 4K.
- 8K.
- 16K.
- 32K.

For every test record:
- Git commit.
- Build configuration.
- CUDA version.
- GPU.
- RAM.
- VRAM.
- Model.
- Quantization.
- Context.
- Prefill TPS.
- Decode TPS.
- TTFT.
- Cache hit ratio.
- SSD reads.
- Peak memory.

At least five measured runs after warm-up.

Report median and p95.

Do not fabricate TPS.

Do not compare different prompts as if they were equivalent.

---

# 15. DEVELOPMENT ROADMAP

Phase 0:
Audit Basalt v0.10.0 and identify reusable subsystems.

Phase 1:
Windows SM86 backend.

Phase 2:
Memory manager and expert cache.

Phase 3:
Independent parser framework.

Phase 4:
Muse Glimmer parser and dense execution.

Phase 5:
Mistral 5 parser and DeltaProduct/MoE execution.

Phase 6:
ERNIE 5.5 parser and mHC/HCA/DSA execution.

Phase 7:
NemoChonk adapter.

Phase 8:
Hy4 adapter.

Phase 9:
DeepSeek adapter.

Phase 10:
Speculative decoding.

Phase 11:
OpenAI-compatible server and OpenCode integration.

Phase 12:
Performance optimization.

Do not implement all models simultaneously.

Muse Glimmer should be the first model parser because it is dense and avoids expert scheduler complexity.

Mistral 5 should be the first large MoE implementation.

ERNIE should follow after its independent architecture and parser are validated.

---

# 16. CODING AGENT WORKFLOW

For every task:

1. Inspect existing code.
2. Read the relevant model documentation.
3. Inspect the checkpoint metadata.
4. Identify exact tensors and dimensions.
5. Write an implementation plan.
6. Implement the smallest correct change.
7. Build on Windows.
8. Run unit tests.
9. Run model parity tests.
10. Benchmark if performance-related.
11. Review git diff.
12. Report results and limitations.

Do not modify multiple model packages in one task unless explicitly required.

Do not change shared runtime code to compensate for an incorrect model parser.

Do not use one model as a reference for another model's architecture.

---

# 17. GIT SAFETY

Before modifying files:
- Inspect git status.
- Preserve user changes.
- Record the current commit.

Never:
- Force-push.
- Reset user changes.
- Delete user files.
- Upload checkpoints.
- Publish source code.
- Change upstream history.

Use focused branches.

Keep upstream Basalt history intact.

---

# 18. FIRST IMPLEMENTATION TASK

The first coding-agent task must be:

SOURCE AUDIT + MODEL PACKAGE DESIGN.

Inspect:
- Basalt v0.10.0.
- Existing model registry.
- Existing model parsers.
- Model-specific protocol implementations.
- CUDA architecture requirements.
- Memory management.
- Windows-specific code.
- Model conversion tools.

Deliver:
1. Upstream reuse report.
2. SM86 compatibility report.
3. Independent model parser design.
4. Proposed source tree.
5. Dependency report.
6. Build plan.
7. Benchmark baseline plan.

Do not begin implementing all models before completing this audit.

---

# FINAL ENGINEERING PRINCIPLE

One runtime.

One shared memory manager.

One shared hardware backend.

Independent model parsers.

Independent architecture implementations.

Independent chat and tool protocols.

Independent drafter implementations.

Never sacrifice architecture correctness to achieve superficial code reuse.

Optimize measured performance on RTX 3060 SM86.

Correctness before speed.

Measured speed before theoretical speed.