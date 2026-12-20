//! SM86 CUDA execution for the Qwen4-Exp package (Phase R5).
//!
//! The kernel source is compiled at run time by NVRTC (`basalt-cuda`) and the dense weights stay in
//! their compressed pack forms on the GPU: `dense_i8` row-int8, `hc_fp8` E4M3 rows, `head_i8` rows,
//! the small dense pool (F32/BF16/F16) and cached NVFP4 routed experts. GGUF token embeddings and PLE
//! rows are gathered/decoded on the CPU per token, so the 11.5 GiB PLE table never moves to VRAM.

mod engine;

pub use engine::{ControlVector, CudaStats, EngineSnapshot, Qwen4CudaEngine};

pub(crate) const KERNEL_SRC: &str = include_str!("qwen4_kernels.cu");


