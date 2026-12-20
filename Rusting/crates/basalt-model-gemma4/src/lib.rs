//! Gemma 4 architecture package (Phase R7): independent pack parser, geometry and SM86 CUDA engine.

pub mod cuda;
pub mod pack;

pub use cuda::{CudaStats, Gemma4CudaEngine};
pub use pack::{Gemma4Pack, Geometry, LayerShape};
