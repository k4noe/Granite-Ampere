//! The `.basalt` reader: validates the header, reads the section table, and hands out byte ranges.
//!
//! The validation order mirrors `src/core/model_file.cpp` exactly, so a pack the C++ engine accepts
//! is accepted here and a pack it rejects is rejected with the same reason.

use crate::format::{
    ContainerError, FileHeader, FileRange, FIRST_PART_SUFFIX, HEADER_BYTES, MAX_PARTS, MAX_SECTIONS,
    MODEL_MAGIC, MODEL_VERSION, MODEL_VERSION_V2, PartEntry, Result, SECTION_ALIGN, Section,
    SectionEntry,
};
use memmap2::Mmap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// An open `.basalt` container.
///
/// The file (and, for a multipart pack, every part) is memory-mapped, so [`ModelFile::range`] hands
/// out ranges that readers can slice without copying and the OS pages in only what is touched. On
/// Windows the map is read-only and a pack can be replaced only once every `ModelFile` for it is
/// dropped.
pub struct ModelFile {
    path: PathBuf,
    /// Part 1's size.
    file_bytes: u64,
    /// Every part's size together.
    pack_bytes: u64,
    part_paths: Vec<PathBuf>,
    sections: Vec<Section>,
    maps: Vec<Mmap>,
}

impl std::fmt::Debug for ModelFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelFile")
            .field("path", &self.path)
            .field("file_bytes", &self.file_bytes)
            .field("parts", &self.part_paths.len())
            .field("sections", &self.sections.len())
            .finish()
    }
}

impl ModelFile {
    /// Opens `path`, checking the magic, the version, the size and every section's bounds.
    ///
    /// Mirrors the C++ reader's default (`allow_parts = false`): a multipart pack is refused unless
    /// [`ModelFile::open_with`] is called with `allow_parts = true`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, false)
    }

    /// Opens `path` as part 1 of a pack. When `allow_parts` is false a pack of several parts is
    /// refused; when true, the other parts are found beside it (`NAME-02.basalt`, ...) and their
    /// headers are checked against part 1's part table and pack id.
    pub fn open_with(path: impl AsRef<Path>, allow_parts: bool) -> Result<Self> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let name = base_name(path);

        let (actual, head) = match read_head(path) {
            HeadRead::Ok { actual, bytes } => (actual, bytes),
            HeadRead::Missing(source) => {
                return Err(ContainerError::Open { path: shown, source });
            }
            HeadRead::TooShort { actual } => {
                return Err(ContainerError::TooShort { path: shown, actual });
            }
            HeadRead::Failed(source) => {
                return Err(ContainerError::Read { path: shown, source });
            }
        };

        let h: FileHeader = read_struct(&head[..size_of::<FileHeader>()]);

        if h.magic != MODEL_MAGIC {
            return Err(ContainerError::BadMagic { path: shown });
        }
        if h.version != MODEL_VERSION && h.version != MODEL_VERSION_V2 {
            return Err(ContainerError::BadVersion { path: shown, found: h.version });
        }
        if h.part != 0 {
            return Err(ContainerError::NotPart1 { path: shown, name });
        }
        if h.version == MODEL_VERSION_V2 && h.extra_parts != 0 {
            return Err(ContainerError::Version2HasParts { path: shown });
        }
        let n_parts = h.extra_parts as u32 + 1;
        if n_parts > MAX_PARTS {
            return Err(ContainerError::TooManyParts { path: shown, name });
        }
        if n_parts > 1 && !allow_parts {
            return Err(ContainerError::PartsNotAllowed { path: shown, name });
        }
        let table_bytes = size_of::<FileHeader>() as u64
            + h.n_sections as u64 * size_of::<SectionEntry>() as u64
            + h.extra_parts as u64 * size_of::<PartEntry>() as u64;
        if h.n_sections > MAX_SECTIONS || table_bytes > HEADER_BYTES {
            return Err(ContainerError::TooManySections { path: shown, found: h.n_sections });
        }
        if actual < h.file_bytes {
            return Err(ContainerError::Truncated { path: shown, actual, claimed: h.file_bytes });
        }

        let mut part_paths: Vec<PathBuf> = vec![path.to_path_buf()];
        let mut part_bytes: Vec<u64> = vec![h.file_bytes];
        let mut pack_bytes = h.file_bytes;

        if n_parts > 1 {
            if !name.ends_with(FIRST_PART_SUFFIX) {
                return Err(ContainerError::NotNamedFirstPart { path: shown, name });
            }
            for i in 1..n_parts {
                let at = size_of::<FileHeader>()
                    + h.n_sections as usize * size_of::<SectionEntry>()
                    + (i as usize - 1) * size_of::<PartEntry>();
                let pe: PartEntry = read_struct(&head[at..at + size_of::<PartEntry>()]);
                let pp = part_path_of(path, i);
                let pn = base_name(&pp);
                let (have, ph) = match read_head(&pp) {
                    HeadRead::Ok { actual, bytes } => (actual, bytes),
                    HeadRead::Missing(_) => {
                        return Err(ContainerError::PartMissing { path: pn });
                    }
                    HeadRead::TooShort { .. } | HeadRead::Failed(_) => {
                        return Err(ContainerError::PartNotThisPack { path: pn });
                    }
                };
                let x: FileHeader = read_struct(&ph[..size_of::<FileHeader>()]);
                if x.magic != MODEL_MAGIC
                    || x.version != MODEL_VERSION
                    || x.part != i as u8
                    || x.extra_parts != h.extra_parts
                    || x.pack_id != h.pack_id
                    || pe.pack_id != h.pack_id
                    || x.file_bytes != pe.bytes
                {
                    return Err(ContainerError::PartNotThisPack { path: pn });
                }
                if have < pe.bytes {
                    return Err(ContainerError::PartTruncated { path: pn });
                }
                part_paths.push(pp);
                part_bytes.push(pe.bytes);
                pack_bytes += pe.bytes;
            }
        }

        let mut sections = Vec::with_capacity(h.n_sections as usize);
        for i in 0..h.n_sections as usize {
            let at = size_of::<FileHeader>() + i * size_of::<SectionEntry>();
            let e: SectionEntry = read_struct(&head[at..at + size_of::<SectionEntry>()]);
            let name = nul_terminated(&e.name);
            if e.part as u32 >= n_parts {
                return Err(ContainerError::SectionPartMissing { path: shown, section: name });
            }
            let fb = part_bytes[e.part as usize];
            // A misaligned or out-of-file section is refused rather than clamped: a wrong offset
            // decodes to plausible weights, which is the one failure mode worth being loud about.
            if e.offset % SECTION_ALIGN != 0
                || e.offset < HEADER_BYTES
                || e.offset > fb
                || e.bytes > fb - e.offset
            {
                return Err(ContainerError::SectionOutOfBounds { path: shown, section: name });
            }
            sections.push(Section { name, part: e.part, offset: e.offset, bytes: e.bytes });
        }

        let mut maps = Vec::with_capacity(part_paths.len());
        for p in &part_paths {
            let pshown = p.display().to_string();
            let file = File::open(p).map_err(|source| ContainerError::Open {
                path: pshown.clone(),
                source,
            })?;
            // SAFETY: the map is read-only and lives as long as `ModelFile`. A file truncated by
            // another process while mapped would fault on access, which is the same exposure the
            // C++ reader has when it reads past a shrunk file; the size check above catches the
            // common case.
            let map = unsafe { Mmap::map(&file) }.map_err(|source| ContainerError::Open {
                path: pshown,
                source,
            })?;
            maps.push(map);
        }

        Ok(Self {
            path: path.to_path_buf(),
            file_bytes: h.file_bytes,
            pack_bytes,
            part_paths,
            sections,
            maps,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Part 1's size.
    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// Every part's size together.
    pub fn pack_bytes(&self) -> u64 {
        self.pack_bytes
    }

    /// Every part's path in order (one for a one-file pack).
    pub fn part_paths(&self) -> &[PathBuf] {
        &self.part_paths
    }

    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    pub fn find(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.name == name)
    }

    /// The part that holds a section.
    pub fn section_path(&self, s: &Section) -> &Path {
        &self.part_paths[s.part as usize]
    }

    /// The section as a range of the part file that holds it; an empty range when there is no such
    /// section, or when it is zero-length (a zero size would otherwise mean "to the end of the file").
    pub fn range(&self, name: &str) -> FileRange {
        match self.find(name) {
            Some(s) if s.bytes != 0 => {
                FileRange::new(self.part_paths[s.part as usize].clone(), s.offset, s.bytes)
            }
            _ => FileRange::new(PathBuf::new(), 0, 0),
        }
    }

    /// The section's bytes, or `None` when there is no such section.
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let s = self.find(name)?;
        let map = &self.maps[s.part as usize];
        Some(&map[s.offset as usize..s.end() as usize])
    }

    /// The section's bytes, refusing when it is absent.
    pub fn section_bytes(&self, name: &str) -> Result<&[u8]> {
        self.bytes(name).ok_or_else(|| ContainerError::MissingSection {
            path: self.path.display().to_string(),
            section: name.to_string(),
        })
    }

    /// Reads a range of a part file into a fresh `Vec`.
    pub fn read_range(&self, r: &FileRange) -> Result<Vec<u8>> {
        Ok(self.range_slice(r)?.to_vec())
    }

    /// Borrows a range that lies inside one of this pack's part files. A range naming another file,
    /// or one that runs past the map, is an error rather than a panic.
    pub fn range_slice(&self, r: &FileRange) -> Result<&[u8]> {
        let part = self
            .part_paths
            .iter()
            .position(|p| *p == r.path)
            .ok_or_else(|| ContainerError::Read {
                path: r.path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "range names a file that is not part of this pack",
                ),
            })?;
        let map = &self.maps[part];
        let end = r.offset.checked_add(r.bytes).ok_or_else(|| ContainerError::Read {
            path: r.path.display().to_string(),
            source: std::io::Error::new(std::io::ErrorKind::InvalidInput, "range overflows"),
        })?;
        if end > map.len() as u64 {
            return Err(ContainerError::Read {
                path: r.path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("range {}..{} runs past the {}-byte file", r.offset, end, map.len()),
                ),
            });
        }
        Ok(&map[r.offset as usize..end as usize])
    }

    /// The first part, mapped.
    pub fn map(&self) -> &[u8] {
        &self.maps[0]
    }
}

enum HeadRead {
    Ok { actual: u64, bytes: Vec<u8> },
    Missing(std::io::Error),
    TooShort { actual: u64 },
    Failed(std::io::Error),
}

/// Reads the 64 KiB header region of `path` and its size.
fn read_head(path: &Path) -> HeadRead {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) => return HeadRead::Missing(e),
    };
    let actual = match file.metadata() {
        Ok(m) => m.len(),
        Err(e) => return HeadRead::Failed(e),
    };
    if actual < HEADER_BYTES {
        return HeadRead::TooShort { actual };
    }
    let mut bytes = vec![0u8; HEADER_BYTES as usize];
    if let Err(e) = file.read_exact(&mut bytes) {
        return HeadRead::Failed(e);
    }
    HeadRead::Ok { actual, bytes }
}

fn base_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

/// The path of part `index` (from 0) of the pack whose first part is `first`: its trailing `-01`
/// becomes `-02`, `-03`, ...
fn part_path_of(first: &Path, index: u32) -> PathBuf {
    let s = first.to_string_lossy();
    let stem = &s[..s.len() - FIRST_PART_SUFFIX.len()];
    PathBuf::from(format!("{stem}-{:02}.basalt", index + 1))
}

/// Reads a `#[repr(C)]` struct out of a byte slice without an alignment requirement.
///
/// The header and table entries are little-endian and packed at offsets that are not guaranteed to
/// satisfy the struct's alignment, so a plain pointer cast would be undefined; `read_unaligned`
/// states the requirement that is actually met.
fn read_struct<T: Copy>(bytes: &[u8]) -> T {
    debug_assert_eq!(bytes.len(), size_of::<T>());
    // SAFETY: `bytes` is exactly `size_of::<T>()` long and `read_unaligned` imposes no alignment.
    unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const T) }
}

/// A NUL-padded fixed-width name, as the section table stores it.
fn nul_terminated(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_container(path: &Path, sections: &[(&str, &[u8])]) {
        write_container_version(path, MODEL_VERSION, sections);
    }

    fn write_container_version(path: &Path, version: u32, sections: &[(&str, &[u8])]) {
        let mut table = Vec::new();
        let mut body = Vec::new();
        let mut at = HEADER_BYTES;
        for (name, bytes) in sections {
            let pad = (SECTION_ALIGN - (at % SECTION_ALIGN)) % SECTION_ALIGN;
            body.extend(std::iter::repeat_n(0u8, pad as usize));
            at += pad;

            let mut entry = SectionEntry {
                name: [0; 64],
                offset: at,
                bytes: bytes.len() as u64,
                sha256: [0; 32],
                part: 0,
                reserved: [0; 15],
            };
            let n = name.len().min(63);
            entry.name[..n].copy_from_slice(&name.as_bytes()[..n]);
            table.push(entry);
            body.extend_from_slice(bytes);
            at += bytes.len() as u64;
        }

        let total = at;
        let header = FileHeader {
            magic: MODEL_MAGIC,
            version,
            n_sections: sections.len() as u32,
            file_bytes: total,
            part: 0,
            extra_parts: 0,
            reserved: [0; 6],
            pack_id: [0; 32],
        };

        let mut out = vec![0u8; HEADER_BYTES as usize];
        out[..size_of::<FileHeader>()].copy_from_slice(as_bytes(&header));
        for (i, e) in table.iter().enumerate() {
            let o = size_of::<FileHeader>() + i * size_of::<SectionEntry>();
            out[o..o + size_of::<SectionEntry>()].copy_from_slice(as_bytes(e));
        }
        out.extend_from_slice(&body);
        std::fs::write(path, out).unwrap();
    }

    /// Builds a two-part pack on disk. `sections` are `(name, part, bytes)` and written to their
    /// named part at a `SECTION_ALIGN` multiple. Returns the part 1 path.
    fn write_two_part_pack(
        dir: &Path,
        first_name: &str,
        sections: &[(&str, u8, &[u8])],
        pack_id: [u8; 32],
        part2_patch: impl Fn(&mut Vec<u8>),
    ) -> PathBuf {
        let first = dir.join(first_name);
        let second = dir.join("pack-02.basalt");
        let mut parts: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut table = Vec::new();
        for (name, part, bytes) in sections {
            let p = *part as usize;
            let at = parts[p].len() as u64 + HEADER_BYTES;
            let pad = (SECTION_ALIGN - (at % SECTION_ALIGN)) % SECTION_ALIGN;
            parts[p].extend(std::iter::repeat_n(0u8, pad as usize));
            let off = parts[p].len() as u64 + HEADER_BYTES;
            let mut e = SectionEntry {
                name: [0; 64],
                offset: off,
                bytes: bytes.len() as u64,
                sha256: [0; 32],
                part: *part,
                reserved: [0; 15],
            };
            let n = name.len().min(63);
            e.name[..n].copy_from_slice(&name.as_bytes()[..n]);
            table.push(e);
            parts[p].extend_from_slice(bytes);
        }
        let lens = [parts[0].len() as u64 + HEADER_BYTES, parts[1].len() as u64 + HEADER_BYTES];

        let mut out0 = vec![0u8; HEADER_BYTES as usize];
        let h0 = FileHeader {
            magic: MODEL_MAGIC,
            version: MODEL_VERSION,
            n_sections: table.len() as u32,
            file_bytes: lens[0],
            part: 0,
            extra_parts: 1,
            reserved: [0; 6],
            pack_id,
        };
        out0[..size_of::<FileHeader>()].copy_from_slice(as_bytes(&h0));
        for (i, e) in table.iter().enumerate() {
            let o = size_of::<FileHeader>() + i * size_of::<SectionEntry>();
            out0[o..o + size_of::<SectionEntry>()].copy_from_slice(as_bytes(e));
        }
        let pe_at = size_of::<FileHeader>() + table.len() * size_of::<SectionEntry>();
        let pe = PartEntry { bytes: lens[1], pack_id };
        out0[pe_at..pe_at + size_of::<PartEntry>()].copy_from_slice(as_bytes(&pe));
        out0.extend_from_slice(&parts[0]);
        std::fs::write(&first, out0).unwrap();

        let mut out1 = vec![0u8; HEADER_BYTES as usize];
        let h1 = FileHeader {
            magic: MODEL_MAGIC,
            version: MODEL_VERSION,
            n_sections: 0,
            file_bytes: lens[1],
            part: 1,
            extra_parts: 1,
            reserved: [0; 6],
            pack_id,
        };
        out1[..size_of::<FileHeader>()].copy_from_slice(as_bytes(&h1));
        part2_patch(&mut out1);
        out1.extend_from_slice(&parts[1]);
        std::fs::write(&second, out1).unwrap();
        first
    }

    fn as_bytes<T: Copy>(v: &T) -> &[u8] {
        // SAFETY: any `Copy` value is a valid byte sequence of its own size.
        unsafe { std::slice::from_raw_parts(v as *const T as *const u8, size_of::<T>()) }
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("basalt-container-{tag}"));
        std::fs::create_dir_all(&d).unwrap();
        // Remove leftovers from an earlier run so part files cannot leak between cases.
        let _ = std::fs::remove_file(d.join("t.basalt"));
        let _ = std::fs::remove_file(d.join("pack-01.basalt"));
        let _ = std::fs::remove_file(d.join("pack-02.basalt"));
        d
    }

    #[test]
    fn header_part_and_section_sizes_match_the_cpp_layout() {
        assert_eq!(size_of::<FileHeader>(), 64);
        assert_eq!(size_of::<SectionEntry>(), 128);
        assert_eq!(size_of::<PartEntry>(), 40);
        assert_eq!(MAX_SECTIONS, (65536 - 64) / 128);
        assert_eq!(MAX_PARTS, 99);
    }

    #[test]
    fn nul_terminated_stops_at_the_first_zero() {
        let mut raw = [0u8; 64];
        raw[..7].copy_from_slice(b"dense.i");
        assert_eq!(nul_terminated(&raw), "dense.i");
        assert_eq!(nul_terminated(&[0u8; 64]), "");
    }

    #[test]
    fn round_trips_a_v3_container_it_built() {
        let p = temp_dir("roundtrip").join("t.basalt");
        let index = b"# dense index v3\n# align 64 pool 64 tensors 1\nw 0 2 0 4 0 4 1 0 0 0 1 0 0 0 0 0 0 0\n";
        write_container(&p, &[("meta", b"{\"name\":\"t\"}"), ("dense.index", index)]);

        let mf = ModelFile::open(&p).unwrap();
        assert_eq!(mf.sections().len(), 2);
        assert_eq!(mf.part_paths().len(), 1);
        assert_eq!(mf.file_bytes(), mf.pack_bytes());
        assert_eq!(mf.find("meta").unwrap().name, "meta");
        assert_eq!(mf.section_bytes("dense.index").unwrap(), index);
        assert!(mf.find("nope").is_none());
        assert!(mf.range("nope").is_empty());

        // Sections are handed out as ranges of the file and must slice back to the same bytes.
        let r = mf.range("dense.index");
        assert_eq!(mf.range_slice(&r).unwrap(), index);
        assert_eq!(mf.read_range(&r).unwrap(), index);

        // The declared file size covers the last section.
        let last = mf.sections().last().unwrap();
        assert_eq!(last.end(), mf.file_bytes());
        assert_eq!(last.part, 0);
    }

    #[test]
    fn reads_a_v2_container() {
        let p = temp_dir("v2").join("t.basalt");
        write_container_version(&p, MODEL_VERSION_V2, &[("meta", b"{}")]);
        let mf = ModelFile::open(&p).unwrap();
        assert_eq!(mf.sections().len(), 1);
        assert_eq!(mf.section_bytes("meta").unwrap(), b"{}");
    }

    #[test]
    fn opens_a_v3_multipart_pack_with_parts_allowed() {
        let dir = temp_dir("multipart");
        let p = write_two_part_pack(
            &dir,
            "pack-01.basalt",
            &[("meta", 0, b"{\"name\":\"mp\"}"), ("gguf", 1, b"DATA")],
            [7; 32],
            |_| {},
        );

        // Default refuses parts, matching the C++ reader's allow_parts = false.
        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::PartsNotAllowed { .. }), "{err}");

        let mf = ModelFile::open_with(&p, true).unwrap();
        assert_eq!(mf.part_paths().len(), 2);
        assert_eq!(mf.file_bytes(), mf.maps[0].len() as u64);
        assert_eq!(mf.pack_bytes(), mf.maps[0].len() as u64 + mf.maps[1].len() as u64);
        assert_eq!(mf.section_bytes("meta").unwrap(), b"{\"name\":\"mp\"}");
        assert_eq!(mf.section_bytes("gguf").unwrap(), b"DATA");
        let r = mf.range("gguf");
        assert_eq!(r.path, dir.join("pack-02.basalt"));
        assert_eq!(mf.range_slice(&r).unwrap(), b"DATA");
    }

    #[test]
    fn refuses_a_misaligned_section() {
        let p = temp_dir("misaligned").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        let off_at = size_of::<FileHeader>() + 64;
        let bad = HEADER_BYTES + 1;
        bytes[off_at..off_at + 8].copy_from_slice(&bad.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();

        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::SectionOutOfBounds { .. }), "{err}");
    }

    #[test]
    fn refuses_a_truncated_file() {
        let p = temp_dir("truncated").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        let claim = bytes.len() as u64 + 4096;
        bytes[16..24].copy_from_slice(&claim.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();

        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::Truncated { .. }), "{err}");
    }

    #[test]
    fn short_file_is_refused() {
        let p = temp_dir("short").join("short.basalt");
        std::fs::write(&p, b"BASALTMF").unwrap();
        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::TooShort { .. }), "{err}");
    }

    #[test]
    fn bad_magic_is_refused() {
        let p = temp_dir("magic").join("bad.basalt");
        std::fs::write(&p, vec![0u8; HEADER_BYTES as usize + 4096]).unwrap();
        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::BadMagic { .. }), "{err}");
    }

    #[test]
    fn wrong_version_is_refused() {
        let p = temp_dir("version").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::BadVersion { found: 99, .. }), "{err}");
    }

    #[test]
    fn version_one_suggests_the_migration() {
        let p = temp_dir("v1").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        let err = ModelFile::open(&p).unwrap_err();
        assert!(format!("{err}").contains("basalt_v1_to_v2.py"), "{err}");
    }

    #[test]
    fn opens_a_later_part_directly_is_refused() {
        let dir = temp_dir("partindex");
        let p = write_two_part_pack(
            &dir,
            "pack-01.basalt",
            &[("meta", 0, b"{}")],
            [3; 32],
            |_| {},
        );
        let _ = p;
        let err = ModelFile::open(dir.join("pack-02.basalt")).unwrap_err();
        assert!(matches!(err, ContainerError::NotPart1 { .. }), "{err}");
    }

    #[test]
    fn multipart_pack_must_be_named_01() {
        let dir = temp_dir("badname");
        let p = write_two_part_pack(&dir, "pack.basalt", &[("meta", 0, b"{}")], [3; 32], |_| {});
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(matches!(err, ContainerError::NotNamedFirstPart { .. }), "{err}");
    }

    #[test]
    fn missing_later_part_is_refused() {
        let dir = temp_dir("missingpart");
        let p = write_two_part_pack(&dir, "pack-01.basalt", &[("meta", 0, b"{}")], [3; 32], |_| {});
        std::fs::remove_file(dir.join("pack-02.basalt")).unwrap();
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(matches!(err, ContainerError::PartMissing { .. }), "{err}");
    }

    #[test]
    fn later_part_with_wrong_pack_id_is_refused() {
        let dir = temp_dir("badpackid");
        let p = write_two_part_pack(&dir, "pack-01.basalt", &[("meta", 0, b"{}")], [3; 32], |out1| {
            out1[32] ^= 0xff; // first byte of pack_id
        });
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(matches!(err, ContainerError::PartNotThisPack { .. }), "{err}");
    }

    #[test]
    fn later_part_with_wrong_index_is_refused() {
        let dir = temp_dir("badpartidx");
        let p = write_two_part_pack(&dir, "pack-01.basalt", &[("meta", 0, b"{}")], [3; 32], |out1| {
            out1[24] = 2;
        });
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(matches!(err, ContainerError::PartNotThisPack { .. }), "{err}");
    }

    #[test]
    fn truncated_later_part_is_refused() {
        let dir = temp_dir("truncpart");
        let p = write_two_part_pack(&dir, "pack-01.basalt", &[("meta", 0, b"{}")], [3; 32], |_| {});
        let mut bytes = std::fs::read(dir.join("pack-02.basalt")).unwrap();
        bytes.truncate(bytes.len() - 1);
        std::fs::write(dir.join("pack-02.basalt"), &bytes).unwrap();
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(
            matches!(err, ContainerError::PartTruncated { .. } | ContainerError::PartNotThisPack { .. }),
            "{err}"
        );
    }

    #[test]
    fn v2_with_parts_is_refused() {
        let p = temp_dir("v2parts").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&MODEL_VERSION_V2.to_le_bytes());
        bytes[25] = 1; // extra_parts
        std::fs::write(&p, &bytes).unwrap();
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(matches!(err, ContainerError::Version2HasParts { .. }), "{err}");
    }

    #[test]
    fn section_naming_a_missing_part_is_refused() {
        let p = temp_dir("badpart").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        let part_at = size_of::<FileHeader>() + 112;
        bytes[part_at] = 2;
        std::fs::write(&p, &bytes).unwrap();
        let err = ModelFile::open(&p).unwrap_err();
        assert!(matches!(err, ContainerError::SectionPartMissing { .. }), "{err}");
    }

    #[test]
    fn too_many_parts_is_refused() {
        let p = temp_dir("toomanyparts").join("t.basalt");
        write_container(&p, &[("meta", b"{}")]);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&MODEL_VERSION.to_le_bytes());
        bytes[25] = 99; // extra_parts -> 100 parts
        std::fs::write(&p, &bytes).unwrap();
        let err = ModelFile::open_with(&p, true).unwrap_err();
        assert!(matches!(err, ContainerError::TooManyParts { .. }), "{err}");
    }
}
