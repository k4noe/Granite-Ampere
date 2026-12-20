mod engine;

pub use engine::{CudaStats, Gemma4CudaEngine};

pub(crate) const KERNEL_SRC: &str = include_str!("kernels.cu");

