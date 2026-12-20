mod engine;

pub use engine::{CudaStats, Inkling2CudaEngine};

pub(crate) const KERNEL_SRC: &str = include_str!("kernels.cu");
