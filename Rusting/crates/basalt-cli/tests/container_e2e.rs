//! End-to-end coverage of the container reader against a **synthetic** pack built in a temp file.
//!
//! The real `.basalt` packs are 18–35 GB and are not part of the repository, so the tests here build
//! a small container with the same structure and every section the engine reads. That exercises the
//! header, the section table, the meta → GGUF view resolution, both text indexes and the hc8 table
//! on real bytes, and it pins the cross-module contracts (a tensor offset resolved from `meta` must
//! land inside the section it names) that unit tests in one module cannot see.

use basalt_container::{
    DenseIndex, ExpertsLayout, Hc8Table, ModelFile, PackMeta, TENSOR_ALIGN,
};
use std::path::{Path, PathBuf};

const HEADER_BYTES: u64 = 64 << 10;
const SECTION_ALIGN: u64 = 2 << 20;
const MODEL_MAGIC: [u8; 8] = *b"BASALTMF";

/// Lays out a container the way the writer does, so the reader is tested against the real geometry
/// (2 MiB section alignment, a 64 KiB header, a little-endian table) rather than against itself.
struct Builder {
    sections: Vec<(String, Vec<u8>)>,
}

impl Builder {
    fn new() -> Self {
        Self { sections: Vec::new() }
    }

    fn add(mut self, name: &str, bytes: Vec<u8>) -> Self {
        self.sections.push((name.to_string(), bytes));
        self
    }

    fn write(self, path: &Path) -> u64 {
        let mut table = Vec::new();
        let mut body = Vec::new();
        let mut at = HEADER_BYTES;
        for (name, bytes) in &self.sections {
            let pad = (SECTION_ALIGN - (at % SECTION_ALIGN)) % SECTION_ALIGN;
            body.extend(std::iter::repeat_n(0u8, pad as usize));
            at += pad;

            let mut e = [0u8; 128];
            let n = name.len().min(63);
            e[..n].copy_from_slice(&name.as_bytes()[..n]);
            e[64..72].copy_from_slice(&at.to_le_bytes());
            e[72..80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            table.push(e);

            body.extend_from_slice(bytes);
            at += bytes.len() as u64;
        }

        let mut out = vec![0u8; HEADER_BYTES as usize];
        out[..8].copy_from_slice(&MODEL_MAGIC);
        out[8..12].copy_from_slice(&3u32.to_le_bytes()); // version
        out[12..16].copy_from_slice(&(self.sections.len() as u32).to_le_bytes());
        out[16..24].copy_from_slice(&at.to_le_bytes());
        for (i, e) in table.iter().enumerate() {
            let o = 64 + i * 128;
            out[o..o + 128].copy_from_slice(e);
        }
        out.extend_from_slice(&body);
        std::fs::write(path, &out).unwrap();
        at
    }
}

fn temp_pack(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("basalt-e2e-{tag}"));
    std::fs::create_dir_all(&d).unwrap();
    d.join("pack.basalt")
}

/// A `meta` section describing a small pack: one GGUF tensor at a known offset, plus the geometry
/// keys a model adapter reads.
fn meta_json(tensor_offset: u64, tensor_bytes: u64) -> Vec<u8> {
    format!(
        r#"{{
  "name": "synthetic",
  "format": "basalt",
  "version": 2,
  "license": "test-only",
  "gguf_kv": {{
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 40,
    "qwen4exp.embedding_length": 2048,
    "qwen4exp.attention.head_count": 16,
    "qwen4exp.attention.head_count_kv": 2,
    "qwen4exp.expert_count": 256,
    "qwen4exp.expert_used_count": 8,
    "qwen4exp.rope.freq_base": 1000000.0,
    "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
    "qwen4exp.attention.q_lora_rank": [1, 2, 3]
  }},
  "tensors": {{
    "token_embd.weight": {{ "type_id": 8, "shape": [2048, 248320], "offset": {tensor_offset}, "bytes": {tensor_bytes} }}
  }}
}}"#
    )
    .into_bytes()
}

#[test]
fn reads_a_synthetic_pack_end_to_end() {
    // The `gguf` section holds the one tensor the meta describes, at an aligned offset.
    let gguf = vec![0xa5u8; TENSOR_ALIGN as usize * 2];

    let dense_index = b"# dense index v3\n\
# align 64 pool 65536 tensors 2\n\
blk.0.attn_norm.weight 0 2 0 8192 0 8192 2048 0 0 0 1 0 0 0 0 0 0 0\n\
blk.0.ffn_gate.weight 0 0 0 32768 8192 32768 2048 512 8 0 32 0 0 4 2048 0 0 1\n"
        .to_vec();

    let experts_layout = b"# experts v6: layer gu_type d_type offset blob_bytes (n_expert 256, total 262144)\n\
0 40 40 0 512\n\
1 40 40 131072 512\n"
        .to_vec();

    // An hc8 section with one entry, whose data sits where the entry says. The record is 160 bytes
    // (name[128], four u32, two u64) exactly as `Hc8Entry` is declared in C++ — building it any other
    // way would test the reader against a layout no pack has.
    let mut hc8 = Vec::new();
    hc8.extend_from_slice(b"BASALTH8");
    hc8.extend_from_slice(&1u32.to_le_bytes()); // version
    hc8.extend_from_slice(&1u32.to_le_bytes()); // n_entries
    let mut entry = [0u8; 160];
    let name = b"blk.0.hc_attn_down.weight";
    entry[..name.len()].copy_from_slice(name);
    entry[128..132].copy_from_slice(&4u32.to_le_bytes()); // rows
    entry[132..136].copy_from_slice(&32u32.to_le_bytes()); // cols (a multiple of 32)
    entry[136..140].copy_from_slice(&1u32.to_le_bytes()); // srow (>= cols / 32)
    entry[144..152].copy_from_slice(&256u64.to_le_bytes()); // offset, 256-aligned
    // bytes = rows * cols int8 codes + rows * srow f16 scales = 128 + 8.
    entry[152..160].copy_from_slice(&136u64.to_le_bytes());
    hc8.extend_from_slice(&entry);
    hc8.resize(256 + 136, 0);

    let path = temp_pack("full");
    let gguf_len = gguf.len() as u64;
    Builder::new()
        .add("meta", meta_json(0, gguf_len))
        .add("gguf", gguf)
        .add("dense.index", dense_index)
        .add("experts.layout", experts_layout)
        .add("hc8", hc8)
        .write(&path);

    let mf = ModelFile::open(&path).unwrap();
    assert_eq!(mf.sections().len(), 5);

    // ---- the meta section and the GGUF view it builds ----
    let meta = PackMeta::load(&mf).unwrap();
    assert_eq!(meta.name(), Some("synthetic"));
    assert_eq!(meta.arch(), Some("qwen4exp"));
    assert_eq!(meta.kv_i64("qwen4exp.block_count"), Some(40));
    assert_eq!(meta.kv_i64("qwen4exp.expert_count"), Some(256));
    assert_eq!(meta.kv_f64("qwen4exp.rope.freq_base"), Some(1_000_000.0));
    assert_eq!(meta.kv_f64("qwen4exp.attention.layer_norm_rms_epsilon"), Some(1e-6));
    assert_eq!(meta.kv_i64_array("qwen4exp.attention.q_lora_rank"), Some(vec![1, 2, 3]));

    // The tensor's offset is resolved from the section it names, so it must land inside `gguf`.
    let t = meta.gguf.find("token_embd.weight").expect("the tensor is in the view");
    assert_eq!(t.type_id, 8);
    assert_eq!(t.shape, vec![2048, 248320]);
    let gguf_section = mf.find("gguf").unwrap();
    assert!(t.offset >= gguf_section.offset, "resolved to an absolute offset");
    assert!(t.offset + gguf_len <= gguf_section.end(), "and stays inside the section");
    // Q8_0: 508_559_360 values / 32 * 34 bytes.
    assert_eq!(t.byte_len(), Some(508_559_360 / 32 * 34));

    // ---- the dense index ----
    let text = std::str::from_utf8(mf.section_bytes("dense.index").unwrap()).unwrap();
    let idx = DenseIndex::parse(text, "dense.index").unwrap();
    assert_eq!(idx.rows.len(), 2);
    assert_eq!(idx.align, 64);
    assert_eq!(idx.pool, 65536);
    assert_eq!(idx.rows[0].kind, basalt_container::WeightKind::F32);
    assert!(!idx.rows[0].quantized());
    assert_eq!(idx.rows[1].code_bits, 8);
    assert!(idx.rows[1].quantized());
    assert_eq!(idx.code_bits("blk.0.ffn_gate.weight"), Some(8));
    assert_eq!(idx.code_bits("no.such.tensor"), None);
    assert_eq!(idx.find("blk.0.ffn_gate.weight").unwrap().act_kind, 1);

    // ---- the experts layout ----
    let text = std::str::from_utf8(mf.section_bytes("experts.layout").unwrap()).unwrap();
    let lay = ExpertsLayout::parse(text, "experts.layout").unwrap();
    assert_eq!(lay.version, 6);
    assert_eq!(lay.n_expert, 256);
    assert_eq!(lay.layers.len(), 2);
    assert_eq!(lay.max_blob(), 512);

    // ---- the hc8 table ----
    let hc8 = Hc8Table::load(&mf).unwrap();
    assert_eq!(hc8.entries.len(), 1);
    let e = hc8.find("blk.0.hc_attn_down.weight").unwrap();
    assert_eq!((e.rows, e.cols, e.srow), (4, 32, 1));
    assert_eq!(e.offset, 256);
    assert_eq!(e.code_bytes(), 128);
    assert_eq!(e.scale_bytes(), 8);
    assert_eq!(e.bytes, 136);
    assert_eq!(hc8.mtp_entries().count(), 0);
}

#[test]
fn an_hc8_entry_that_lies_about_its_size_is_refused() {
    // The declared byte count must be exactly the codes plus the scales. A reader that trusted it
    // would read one entry's data as the next entry's.
    let mut hc8 = Vec::new();
    hc8.extend_from_slice(b"BASALTH8");
    hc8.extend_from_slice(&1u32.to_le_bytes());
    hc8.extend_from_slice(&1u32.to_le_bytes());
    let mut entry = [0u8; 160];
    entry[..3].copy_from_slice(b"bad");
    entry[128..132].copy_from_slice(&4u32.to_le_bytes());
    entry[132..136].copy_from_slice(&32u32.to_le_bytes());
    entry[136..140].copy_from_slice(&1u32.to_le_bytes());
    entry[144..152].copy_from_slice(&256u64.to_le_bytes());
    entry[152..160].copy_from_slice(&999u64.to_le_bytes()); // wrong
    hc8.extend_from_slice(&entry);
    hc8.resize(512, 0);

    let path = temp_pack("hc8bad");
    Builder::new().add("hc8", hc8).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let err = Hc8Table::load(&mf).unwrap_err();
    assert!(format!("{err}").contains("declares 999 bytes"), "{err}");
}

#[test]
fn an_hc8_entry_with_too_few_scales_is_refused() {
    // cols 32 needs at least 1 scale per row; srow 0 cannot describe it.
    let mut hc8 = Vec::new();
    hc8.extend_from_slice(b"BASALTH8");
    hc8.extend_from_slice(&1u32.to_le_bytes());
    hc8.extend_from_slice(&1u32.to_le_bytes());
    let mut entry = [0u8; 160];
    entry[128..132].copy_from_slice(&4u32.to_le_bytes());
    entry[132..136].copy_from_slice(&32u32.to_le_bytes());
    entry[136..140].copy_from_slice(&0u32.to_le_bytes());
    entry[144..152].copy_from_slice(&256u64.to_le_bytes());
    entry[152..160].copy_from_slice(&128u64.to_le_bytes());
    hc8.extend_from_slice(&entry);
    hc8.resize(512, 0);

    let path = temp_pack("hc8srow");
    Builder::new().add("hc8", hc8).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let err = Hc8Table::load(&mf).unwrap_err();
    assert!(format!("{err}").contains("fewer scales"), "{err}");
}

#[test]
fn a_pack_without_hc8_reports_an_empty_table() {
    let path = temp_pack("nohc8");
    Builder::new().add("meta", meta_json(0, 4096)).add("gguf", vec![0u8; 4096]).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    assert!(Hc8Table::load(&mf).unwrap().entries.is_empty());
}

#[test]
fn a_tensor_offset_past_its_section_is_refused() {
    // The tensor claims to start 8 MiB into a 4 KiB section: a wrong offset decodes to plausible
    // weights, so this must be an error rather than a clamp.
    let path = temp_pack("badoffset");
    Builder::new()
        .add("meta", meta_json(8 << 20, 4096))
        .add("gguf", vec![0u8; 4096])
        .write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let err = PackMeta::load(&mf).unwrap_err();
    assert!(format!("{err}").contains("runs past the end of its section"), "{err}");
}

#[test]
fn a_tensor_naming_a_missing_section_is_refused() {
    let meta = br#"{
      "name": "x", "gguf_kv": {"general.architecture": "qwen4exp"},
      "tensors": {"t": {"type_id": 8, "shape": [32], "offset": 0, "section": "engram"}}
    }"#
    .to_vec();
    let path = temp_pack("missingsection");
    Builder::new().add("meta", meta).add("gguf", vec![0u8; 4096]).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let err = PackMeta::load(&mf).unwrap_err();
    assert!(format!("{err}").contains("missing section engram"), "{err}");
}

#[test]
fn a_meta_without_the_gguf_view_is_refused() {
    let path = temp_pack("noview");
    Builder::new().add("meta", b"{\"name\": \"x\"}".to_vec()).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let err = PackMeta::load(&mf).unwrap_err();
    assert!(format!("{err}").contains("gguf_kv"), "{err}");
}

#[test]
fn a_meta_that_is_not_json_is_refused() {
    let path = temp_pack("badjson");
    Builder::new().add("meta", b"this is not json".to_vec()).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    assert!(PackMeta::load(&mf).is_err());
}

#[test]
fn the_cli_inspects_a_synthetic_pack() {
    // The CLI is the artefact a human diffs against the C++ engine, so it must run to completion on
    // a structurally valid pack and print the sections, the geometry and both indexes.
    let path = temp_pack("cli");
    let gguf = vec![0u8; 4096];
    Builder::new()
        .add("meta", meta_json(0, gguf.len() as u64))
        .add("gguf", gguf)
        .add(
            "dense.index",
            b"# dense index v3\n# align 64 pool 8192 tensors 1\nw 0 2 0 8192 0 8192 2048 0 0 0 1 0 0 0 0 0 0 0\n"
                .to_vec(),
        )
        .add(
            "experts.layout",
            b"# experts v6 (n_expert 256, total 512)\n0 40 40 0 512\n".to_vec(),
        )
        .write(&path);

    let exe = env!("CARGO_BIN_EXE_basalt-rust");
    let out = std::process::Command::new(exe).arg("inspect").arg(&path).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "inspect failed: {stderr}");
    assert!(stdout.contains("synthetic"), "{stdout}");
    assert!(stdout.contains("qwen4exp"), "{stdout}");
    assert!(stdout.contains("dense.index"), "{stdout}");
    assert!(stdout.contains("experts"), "{stdout}");
    assert!(stdout.contains("layers"), "{stdout}");
    // The geometry block must print the model's own numbers.
    assert!(stdout.contains("2048"), "{stdout}");
    assert!(stdout.contains("256"), "{stdout}");
}

#[test]
fn hc_fp8_entries_resolve_inside_the_section() {
    let meta = br#"{
      "name": "fp8", "gguf_kv": {"general.architecture": "qwen4exp"},
      "tensors": {},
      "hc_fp8": {"tensors": {
        "blk.0.hc_attn_down.weight": {"rows": 4, "cols": 8, "codes": 0, "scales": 32},
        "blk.1.hc_attn_up.weight": {"rows": 2, "cols": 4, "codes": 40, "scales": 48}
      }}
    }"#
    .to_vec();
    let path = temp_pack("hcfp8");
    Builder::new()
        .add("meta", meta)
        .add("gguf", vec![0u8; 4096])
        .add("hc_fp8", vec![0x11u8; 64])
        .write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let meta = PackMeta::load(&mf).unwrap();
    let table = meta.hc_fp8(&mf).unwrap();
    assert_eq!(table.entries.len(), 2);
    let e = table.find_shaped("blk.0.hc_attn_down.weight", 4, 8).unwrap();
    let section = mf.find("hc_fp8").unwrap();
    assert_eq!(e.codes, section.offset);
    assert_eq!(e.scales, section.offset + 32);
    assert_eq!(e.code_range().bytes, 32);
    assert_eq!(e.scale_range().bytes, 8);
    let e1 = table.find("blk.1.hc_attn_up.weight").unwrap();
    assert_eq!(e1.codes, section.offset + 40);
    assert_eq!(e1.scales, section.offset + 48);
    assert_eq!(mf.read_range(&e1.code_range()).unwrap().len(), 8);
    assert_eq!(mf.read_range(&e1.scale_range()).unwrap().len(), 4);
}

#[test]
fn hc_fp8_entry_past_the_section_is_refused() {
    let meta = br#"{
      "name": "fp8", "gguf_kv": {"general.architecture": "qwen4exp"},
      "tensors": {},
      "hc_fp8": {"tensors": {
        "blk.0.x": {"rows": 4, "cols": 8, "codes": 0, "scales": 60}
      }}
    }"#
    .to_vec();
    let path = temp_pack("hcfp8bad");
    Builder::new()
        .add("meta", meta)
        .add("gguf", vec![0u8; 4096])
        .add("hc_fp8", vec![0u8; 64])
        .write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let meta = PackMeta::load(&mf).unwrap();
    let err = meta.hc_fp8(&mf).unwrap_err();
    assert!(format!("{err}").contains("lies outside the section"), "{err}");
}

#[test]
fn hc_fp8_without_a_section_is_refused() {
    let meta = br#"{
      "name": "fp8", "gguf_kv": {"general.architecture": "qwen4exp"},
      "tensors": {},
      "hc_fp8": {"tensors": {}}
    }"#
    .to_vec();
    let path = temp_pack("hcfp8nosection");
    Builder::new().add("meta", meta).add("gguf", vec![0u8; 4096]).write(&path);
    let mf = ModelFile::open(&path).unwrap();
    let meta = PackMeta::load(&mf).unwrap();
    let err = meta.hc_fp8(&mf).unwrap_err();
    assert!(format!("{err}").contains("hc_fp8"), "{err}");
}

#[test]
fn the_cli_refuses_a_missing_file() {
    let exe = env!("CARGO_BIN_EXE_basalt-rust");
    let out = std::process::Command::new(exe)
        .arg("inspect")
        .arg("no/such/pack.basalt")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot open"));
}
