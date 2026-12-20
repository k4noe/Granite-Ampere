mod engine;

pub use engine::{CudaStats, Inkling2CudaEngine};

pub(crate) const KERNEL_SRC: &str = include_str!("kernels.cu");

/// Raw pointer to a pack-mapped expert blob; valid while the pack mapping or RAM cache entry lives.
pub(crate) fn expert_slice_ptr(s: &[u8]) -> *const u8 {
    s.as_ptr()
}
