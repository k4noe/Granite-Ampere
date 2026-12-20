//! The independent `qwen4exp` model package.
//!
//! Qwen4-Exp is the architecture Qwen4-35B-A3B and Qwen3.8-Flash-Next run: gated delta-net layers
//! interleaved with QSA sparse-attention layers (with an indexer), four-stream hyper-connections,
//! routed MoE with a shared expert, and per-layer n-gram embeddings (PLE) on layer 1.
//!
//! This crate owns the pack's interpretation: the geometry its metadata states, the shape it
//! selects, and the tensor layout its dense index must have. It does not share a universal parser
//! with any other model.

pub mod cuda;
pub mod geometry;
pub mod layout;
pub mod provider;
pub mod reference;
pub mod weights;

use basalt_container::{DenseIndex, ModelFile, PackMeta};

pub use geometry::{
    describe_meta, geometry_from_meta, is_qsa_layer, shape_of, validate_meta, ModelDesc,
    ModelGeometry, Shape, K_A3B, K_A3B_SHAPE, K_FLASH, K_FLASH_SHAPE, K_MOE, K_MOE_SHAPE,
    K_SHAPES, PLE_HEAD_DIM, PLE_N_HEADS,
};
pub use layout::check_all;
pub use provider::{
    decode_nvfp4_expert, q2_blob_bytes, Dflash2Config, Dflash2TensorRef, Dflash2View, ExpertWeights,
    ExpertsView, Fp8RowRef, GgufTensorRef, MtpKind, MtpTensorRef, MtpView, PackWeights, ResolvedWeight,
    RowI8Ref, WeightStorage,
};
pub use cuda::{ControlVector, CudaStats, EngineSnapshot, Qwen4CudaEngine};
pub use reference::{
    forward_layers, forward_token, ngram_rows, PleConsts, RefMatrix, RefPle, RefState, RefWeights,
};
pub use weights::{LayerView, WeightMeta, WeightTable};

/// A validated pack: its geometry, selected shape index and dense weight metadata, with the layout
/// check already run.
#[derive(Debug, Clone)]
pub struct LoadedPack {
    pub geometry: ModelGeometry,
    /// Index into [`K_SHAPES`], or `None` for a dense pack whose widths match a shape with its own
    /// feed-forward width.
    pub shape_index: Option<usize>,
    pub weights: WeightTable,
}

impl LoadedPack {
    /// Reads and validates a pack's metadata, dense index and layer layout without loading a weight
    /// byte into memory.
    pub fn open(mf: &ModelFile) -> Result<Self, String> {
        let meta = PackMeta::load(mf).map_err(|e| e.to_string())?;
        let geometry = validate_meta(&meta)?;
        let shape_index = shape_of(&geometry);
        let mut weights = if mf.find("dense.index").is_some() {
            let text = std::str::from_utf8(mf.section_bytes("dense.index").map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let idx = DenseIndex::parse(text, "dense.index").map_err(|e| e.to_string())?;
            WeightTable::from_dense_index(&idx)?
        } else {
            WeightTable::default()
        };
        // The 2048-wide shape keeps its hyper-connection down/up matrices only as the pack's FP8
        // copies; hc_fp8_place adds those rows before check_all.
        let hc_fp8 = meta.hc_fp8(mf).map_err(|e| e.to_string())?;
        if !hc_fp8.entries.is_empty() {
            weights.add_hc_fp8(&hc_fp8)?;
        }
        if mf.find("dense.index").is_some() {
            check_all(&weights, &geometry)?;
        }
        Ok(Self { geometry, shape_index, weights })
    }
}
