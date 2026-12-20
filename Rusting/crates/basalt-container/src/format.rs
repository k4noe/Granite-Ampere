//! The `.basalt` model container: one file (or several parts) holds everything the engine, the
//! server and the vision sidecar load.
//!
//! Layout (little-endian), byte-compatible with `include/basalt/core/model_format.hpp`:
//!
//! ```text
//! [0, 64 KiB)   FileHeader, then n_sections SectionEntry records (the table fits in the first 64 KiB)
//! every section starts at a multiple of SECTION_ALIGN, so it can be mapped, read with O_DIRECT
//!               and backed by huge pages; the bytes between sections are zero
//! ```
//!
//! A pack too large for one file comes in parts, `NAME-01.basalt`, `NAME-02.basalt`, ...; a pack that
//! fits in one file is `NAME.basalt` and is a one-part pack. Part 1 holds the whole section table:
//! each entry names the part that holds the section (`part`, from 0) and the offset inside that
//! part's file, and a table of the other parts (`PartEntry`: size and pack id) follows the section
//! table. Every other part starts with its own header (its index in `part`, the same `pack_id`, a
//! table of its own sections) and is refused as `--model`. A section is never split across files.
//! `pack_id` is the SHA-256 of the section table and is zero in a one-file pack, in either version.
//!
//! Version 3 is what a writer writes, one file or parts; version 2 (one file) still reads.
//!
//! Sections (version 2):
//!
//! | section | holds |
//! |---|---|
//! | `meta` | JSON: format/version, model name, source GGUF metadata (`gguf_kv`), the type/shape/size/offset of every source tensor (`tensors`), provenance and license |
//! | `tokenizer/<file>` | the tokenizer directory's files |
//! | `dense` | the dense weight pool |
//! | `dense.index` | its tensor index (text, first line `# dense index v3`) |
//! | `experts` | the routed experts' blobs |
//! | `experts.layout` | their per-layer layout (text, first line `# experts v3`) |
//! | `gguf` | every non-expert tensor of the source GGUFs, raw bytes, each at a multiple of `TENSOR_ALIGN` |
//! | `engram` | an Engram table alone, rows of 256 values |
//! | `mtp/*` | the drafter (the files of an mtp runtime directory) |
//! | `hc8` | the 8-bit copies of the hyper-connection matrices |
//! | `hc_fp8` | the FP8 copies of the hyper-connection matrices (meta.hc_fp8 describes them) |
//! | `dspark/gguf` | a DSpark drafter GGUF, whole |
//! | `vision/mmproj` | the vision projector GGUF, whole |

use std::fmt;

/// `BASALTMF`: the first eight bytes of every container.
pub const MODEL_MAGIC: [u8; 8] = *b"BASALTMF";
/// The container version a writer writes, one file or parts.
pub const MODEL_VERSION: u32 = 3;
/// Version 2 is read too: a pack of one file, never parts.
pub const MODEL_VERSION_V2: u32 = 2;
/// Every section starts at a multiple of this, so it can be mapped and read unbuffered.
pub const SECTION_ALIGN: u64 = 2 << 20;
/// The header region: `FileHeader` then the section table (and the part table for part 1).
pub const HEADER_BYTES: u64 = 64 << 10;
/// Every tensor inside a section starts at a multiple of this.
pub const TENSOR_ALIGN: u64 = 4096;
/// The most sections the 64 KiB header can describe.
pub const MAX_SECTIONS: u32 =
    ((HEADER_BYTES - size_of::<FileHeader>() as u64) / size_of::<SectionEntry>() as u64) as u32;
/// The most parts a pack may have: two digits in the file names.
pub const MAX_PARTS: u32 = 99;
/// The trailing suffix of a multipart pack's first file.
pub const FIRST_PART_SUFFIX: &str = "-01.basalt";

/// The fixed 64-byte header at offset 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub n_sections: u32,
    /// This whole file, for a truncation check.
    pub file_bytes: u64,
    /// This file's index in the pack, from 0 (0 for a one-file pack).
    pub part: u8,
    /// The files after the first (0 for a one-file pack).
    pub extra_parts: u8,
    pub reserved: [u8; 6],
    /// Identifies the pack across its parts; zero for a one-file pack.
    pub pack_id: [u8; 32],
}

const _: () = assert!(size_of::<FileHeader>() == 64);

/// One 128-byte section table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SectionEntry {
    /// NUL-padded.
    pub name: [u8; 64],
    /// From the start of the part file, a multiple of `SECTION_ALIGN`.
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
    /// The part (file) that holds the section, from 0.
    pub part: u8,
    pub reserved: [u8; 15],
}

const _: () = assert!(size_of::<SectionEntry>() == 128);

/// Part 1 only: one record per later part, after the section table (extra_parts of them, parts 2, 3, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PartEntry {
    /// That part's file size.
    pub bytes: u64,
    /// The pack_id its header carries.
    pub pack_id: [u8; 32],
}

const _: () = assert!(size_of::<PartEntry>() == 40);

/// A section as the table describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    /// Part index (file) holding the section, from 0.
    pub part: u8,
    /// From the start of that part's file.
    pub offset: u64,
    pub bytes: u64,
}

impl Section {
    /// The end of the section inside its part, exclusive. Never overflows: `ModelFile::open`
    /// rejects a section whose bounds do not fit its part.
    pub fn end(&self) -> u64 {
        self.offset + self.bytes
    }
}

/// A byte range of a file. `bytes == 0` means to the end of the file, matching `FileRange`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRange {
    pub path: std::path::PathBuf,
    pub offset: u64,
    pub bytes: u64,
}

impl FileRange {
    pub fn new(path: impl Into<std::path::PathBuf>, offset: u64, bytes: u64) -> Self {
        Self { path: path.into(), offset, bytes }
    }

    /// Whether this is a whole file rather than a section.
    pub fn whole(&self) -> bool {
        self.offset == 0 && self.bytes == 0
    }

    pub fn is_empty(&self) -> bool {
        self.path.as_os_str().is_empty()
    }
}

/// Why a container could not be opened or read.
///
/// Each variant carries the file so a caller can report which pack failed without re-deriving the
/// path; the messages mirror the C++ reader's so a diff of the two engines' output lines up.
#[derive(Debug)]
pub enum ContainerError {
    /// The file does not exist or cannot be opened.
    Open { path: String, source: std::io::Error },
    /// Shorter than the 64 KiB header region.
    TooShort { path: String, actual: u64 },
    /// The first eight bytes are not `BASALTMF`.
    BadMagic { path: String },
    /// A version this reader does not read.
    BadVersion { path: String, found: u32 },
    /// `part` is not 0: another part was handed in place of part 1.
    NotPart1 { path: String, name: String },
    /// A version 2 file claims extra parts.
    Version2HasParts { path: String },
    /// More than 99 parts.
    TooManyParts { path: String, name: String },
    /// A multipart pack was opened by a reader that only reads one file.
    PartsNotAllowed { path: String, name: String },
    /// The section table does not fit the header region.
    TooManySections { path: String, found: u32 },
    /// The header claims more bytes than the file holds.
    Truncated { path: String, actual: u64, claimed: u64 },
    /// Part 1 of a multipart pack does not end in `-01.basalt`.
    NotNamedFirstPart { path: String, name: String },
    /// One of the later parts does not exist.
    PartMissing { path: String },
    /// A later part's header does not match the pack (magic, version, index, pack id or size).
    PartNotThisPack { path: String },
    /// A later part is shorter than its declared size.
    PartTruncated { path: String },
    /// A section names a part the pack does not have.
    SectionPartMissing { path: String, section: String },
    /// A section lies outside its file or is not aligned.
    SectionOutOfBounds { path: String, section: String },
    /// A read failed.
    Read { path: String, source: std::io::Error },
    /// A section that must exist does not.
    MissingSection { path: String, section: String },
    /// The `meta` section is not a JSON object, or does not parse.
    Meta { path: String, detail: String },
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open { path, source } => write!(f, "cannot open {path}: {source}"),
            Self::TooShort { path, .. } => {
                write!(f, "{path}: not a .basalt model file (too short)")
            }
            Self::BadMagic { path } => write!(f, "{path}: not a .basalt model file (bad magic)"),
            Self::BadVersion { path, found } => {
                write!(
                    f,
                    "{path}: .basalt version {found}, this build reads versions \
                     {MODEL_VERSION_V2} and {MODEL_VERSION}"
                )?;
                if *found < MODEL_VERSION_V2 {
                    write!(f, "; upgrade it with tools/migrations/basalt_v1_to_v2.py")?;
                }
                Ok(())
            }
            Self::NotPart1 { name, .. } => write!(f, "{name}: not part 1"),
            Self::Version2HasParts { path } => write!(f, "{path}: version 2 has no parts"),
            Self::TooManyParts { name, .. } => write!(f, "{name}: too many parts"),
            Self::PartsNotAllowed { name, .. } => {
                write!(f, "{name}: this model reads one file, not parts")
            }
            Self::TooManySections { path, found } => {
                write!(f, "{path}: the section table is too long ({found} sections)")
            }
            Self::Truncated { path, actual, claimed } => {
                write!(f, "{path}: truncated ({actual} of {claimed} bytes)")
            }
            Self::NotNamedFirstPart { name, .. } => write!(f, "{name}: not named -01"),
            Self::PartMissing { path } => write!(f, "{path}: missing"),
            Self::PartNotThisPack { path } => write!(f, "{path}: not this pack"),
            Self::PartTruncated { path } => write!(f, "{path}: truncated"),
            Self::SectionPartMissing { path, section } => {
                write!(f, "{path}: section '{section}' names a part the pack does not have")
            }
            Self::SectionOutOfBounds { path, section } => {
                write!(f, "{path}: section '{section}' lies outside the file or is misaligned")
            }
            Self::Read { path, source } => write!(f, "cannot read {path}: {source}"),
            Self::MissingSection { path, section } => {
                write!(f, "{path} has no '{section}' section")
            }
            Self::Meta { path, detail } => write!(f, "{path}: meta: {detail}"),
        }
    }
}

impl std::error::Error for ContainerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Open { source, .. } | Self::Read { source, .. } => Some(source),
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, ContainerError>;
