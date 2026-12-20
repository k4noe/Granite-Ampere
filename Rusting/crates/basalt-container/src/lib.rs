//! Reading a `.basalt` model pack.
//!
//! The container is one file holding a fixed header, a section table, and the sections themselves at
//! 2 MiB alignment. Everything the engine loads is reached through it: the dense weight pool and its
//! index, the routed experts and their layout, the non-expert tensors (served as a GGUF view), the
//! drafter, the vision projector, and the hyper-connection copies.
//!
//! ```no_run
//! use basalt_container::{ModelFile, PackMeta, DenseIndex, ExpertsLayout};
//!
//! let mf = ModelFile::open("Qwen4-35B-A3B-NVFP4.basalt")?;
//! let meta = PackMeta::load(&mf)?;
//! println!("{}: {} ({} sections)", meta.name().unwrap_or("?"), meta.arch().unwrap_or("?"), mf.sections().len());
//!
//! let idx = DenseIndex::parse(std::str::from_utf8(mf.section_bytes("dense.index")?)?, "dense.index")?;
//! let lay = ExpertsLayout::parse(std::str::from_utf8(mf.section_bytes("experts.layout")?)?, "experts.layout")?;
//! println!("{} dense tensors, {} expert layers", idx.rows.len(), lay.layers.len());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod format;
pub mod gguf;
pub mod indices;
pub mod meta;
pub mod model_file;

pub use format::{
    ContainerError, FIRST_PART_SUFFIX, FileHeader, FileRange, HEADER_BYTES, MAX_PARTS, MAX_SECTIONS,
    MODEL_MAGIC, MODEL_VERSION, MODEL_VERSION_V2, PartEntry, Result, SECTION_ALIGN, Section,
    SectionEntry, TENSOR_ALIGN,
};
pub use gguf::{GgufFile, GgufMeta, MetaValue, TensorInfo, block_geometry, ggml_type_name};
pub use indices::{
    DenseIndex, EXPERT_LAYOUT_VERSION, ExpertLine, ExpertsLayout, IndexRow, LayerExperts, WeightKind,
};
pub use meta::{Hc8Entry, Hc8Table, HcFp8Entry, HcFp8Table, PackMeta};
pub use model_file::ModelFile;
