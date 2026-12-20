//! Byte-level BPE tokenizer for `.basalt` packs (Phase R3), matching
//! `src/program/tokenizer/bpe.cpp` and `pretok_qwen35.cpp`.

use crate::unicode_flags::flag_of;
use std::collections::HashMap;
use std::path::Path;

const KPIECE_MEMO_MAX: usize = 64;
const K_NUMBER: u16 = 0x0002;
const K_LETTER: u16 = 0x0004;
const K_MARK: u16 = 0x0010;
const K_WHITESPACE: u16 = 0x0100;

fn byte_alphabet() -> [i16; 324] {
    let mut from_cp = [-1i16; 324];
    let mut next = 256u32;
    for b in 0..256u32 {
        let plain = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let idx = if plain { b } else { next };
        if !plain {
            next += 1;
        }
        from_cp[idx as usize] = b as i16;
    }
    from_cp
}

fn unspell(key: &str, out: &mut Vec<u8>) -> bool {
    static ALPHA: std::sync::OnceLock<[i16; 324]> = std::sync::OnceLock::new();
    let alpha = ALPHA.get_or_init(byte_alphabet);
    out.clear();
    let mut pure = true;
    for ch in key.chars() {
        let cp = ch as u32;
        if cp < 324 && alpha[cp as usize] >= 0 {
            out.push(alpha[cp as usize] as u8);
        } else {
            pure = false;
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    pure
}

#[derive(Clone)]
struct Literal {
    text: Vec<u8>,
    id: i32,
    control: bool,
}

struct LiteralSet {
    lits: Vec<Literal>,
    by_first: [Vec<usize>; 256],
    first: [bool; 256],
    single_first: Option<u8>,
}

impl LiteralSet {
    fn build(mut lits: Vec<Literal>) -> Self {
        lits.sort_by(|a, b| b.text.len().cmp(&a.text.len()));
        let mut by_first: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
        let mut first = [false; 256];
        for (i, l) in lits.iter().enumerate() {
            if l.text.is_empty() {
                continue;
            }
            let f = l.text[0] as usize;
            if !first[f] {
                first[f] = true;
            }
            by_first[f].push(i);
        }
        let distinct = first.iter().filter(|v| **v).count();
        let single_first = if distinct == 1 {
            first.iter().position(|v| *v).map(|i| i as u8)
        } else {
            None
        };
        Self { lits, by_first, first, single_first }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pretok {
    Qwen35,
    Whole,
    Inkling2,
}

impl Pretok {
    pub fn from_name(name: &str) -> Self {
        match name {
            "gemma4" => Pretok::Whole,
            "inkling2" => Pretok::Inkling2,
            _ => Pretok::Qwen35,
        }
    }
}

pub struct Tokenizer {
    raw: Vec<Vec<u8>>,
    special: Vec<bool>,
    byte_id: [i32; 256],
    spm_ascii: [i32; 128],
    spm_space_id: i32,
    spm: bool,
    chars: HashMap<Vec<u8>, i32>,
    merges: HashMap<(i32, i32), (u32, i32)>,
    always: LiteralSet,
    all: LiteralSet,
    ignore_merges: bool,
    whole: HashMap<Vec<u8>, i32>,
    memo: HashMap<Vec<u8>, Vec<i32>>,
    pretok: Pretok,
}

impl Tokenizer {
    pub fn load(vocab_json: &str, merges_txt: &str, types_json: &str) -> Result<Self, String> {
        Self::load_with_modes(vocab_json, merges_txt, types_json, false, false, Pretok::Qwen35)
    }

    pub fn load_with_ignore_merges(vocab_json: &str, merges_txt: &str, types_json: &str, ignore_merges: bool) -> Result<Self, String> {
        Self::load_with_modes(vocab_json, merges_txt, types_json, ignore_merges, false, Pretok::Qwen35)
    }

    pub fn load_with_modes(
        vocab_json: &str,
        merges_txt: &str,
        types_json: &str,
        ignore_merges: bool,
        spm: bool,
        pretok: Pretok,
    ) -> Result<Self, String> {
        let types_val: serde_json::Value = serde_json::from_str(types_json).map_err(|e| format!("token_type.json: {e}"))?;
        let types: Vec<i64> = types_val
            .as_array()
            .ok_or_else(|| "token_type.json: not an array".to_string())?
            .iter()
            .map(|v| v.as_i64().unwrap_or(0))
            .collect();

        let vocab_val: serde_json::Value = serde_json::from_str(vocab_json).map_err(|e| format!("vocab.json: {e}"))?;
        let vocab = vocab_val.as_object().ok_or_else(|| "vocab.json: not an object".to_string())?;
        let mut entries: Vec<(String, i64)> = Vec::with_capacity(vocab.len());
        let mut max_id: i64 = -1;
        for (k, v) in vocab {
            let id = v.as_i64().ok_or_else(|| "vocab.json: bad entry".to_string())?;
            max_id = max_id.max(id);
            entries.push((k.clone(), id));
        }
        if max_id < 0 {
            return Err("vocab.json: empty".into());
        }
        let n = (max_id + 1) as usize;
        let mut raw: Vec<Vec<u8>> = vec![Vec::new(); n];
        let mut special = vec![false; n];
        let mut have: Vec<u8> = vec![0; n];
        let mut fallback: Vec<bool> = vec![false; n];
        let mut byte_id = [-1i32; 256];
        let mut by_bytes: HashMap<Vec<u8>, i32> = HashMap::new();
        let mut literals_all: Vec<Literal> = Vec::new();
        let mut bytes = Vec::new();
        for (key, id) in entries {
            let id_usize = id as usize;
            let ty = if id_usize < types.len() { types[id_usize] } else { -1 };
            if spm && ty == 6 {
                let t = key.as_bytes();
                let hex = |c: u8| -> Option<u8> {
                    match c {
                        b'0'..=b'9' => Some(c - b'0'),
                        b'A'..=b'F' => Some(c - b'A' + 10),
                        _ => None,
                    }
                };
                if t.len() != 6 || &t[..3] != b"<0x" || t[5] != b'>' {
                    return Err("token_type.json: a byte-fallback token that is not <0xNN>".into());
                }
                let (Some(hi), Some(lo)) = (hex(t[3]), hex(t[4])) else {
                    return Err("token_type.json: a byte-fallback token that is not <0xNN>".into());
                };
                let b = hi * 16 + lo;
                raw[id_usize] = vec![b];
                have[id_usize] = 2;
                fallback[id_usize] = true;
                byte_id[b as usize] = id as i32;
                continue;
            }
            let pure = unspell(&key, &mut bytes);
            if ty == 3 || ty == 4 {
                bytes = key.as_bytes().to_vec();
                literals_all.push(Literal { text: key.as_bytes().to_vec(), id: id as i32, control: ty == 3 });
                special[id_usize] = true;
            }
            raw[id_usize] = bytes.clone();
            have[id_usize] = if pure { 2 } else { 1 };
        }
        let type_of = |id: usize| -> i64 {
            if id < types.len() { types[id] } else { -1 }
        };
        for id in 0..raw.len() {
            if have[id] == 0 || fallback[id] {
                continue;
            }
            let key = raw[id].clone();
            if !by_bytes.contains_key(&key) {
                by_bytes.insert(key, id as i32);
            } else if have[id] == 2 && have[*by_bytes.get(&key).unwrap() as usize] != 2 {
                by_bytes.insert(key, id as i32);
            }
        }
        let mut spm_ascii = [-1i32; 128];
        let mut chars: HashMap<Vec<u8>, i32> = HashMap::new();
        let mut spm_space_id = -1i32;
        if spm {
            for b in 0..256usize {
                if byte_id[b] < 0 {
                    return Err("sentencepiece vocabulary without a byte-fallback token for every byte".into());
                }
            }
            for (bytes_of, &id) in &by_bytes {
                let ty = type_of(id as usize);
                if ty == 3 || ty == 4 || bytes_of.is_empty() {
                    continue;
                }
                if let Ok(s) = std::str::from_utf8(bytes_of) {
                    let mut it = s.chars();
                    if let (Some(c), None) = (it.next(), it.next()) {
                        chars.insert(bytes_of.clone(), id);
                        if bytes_of.len() == 1 && bytes_of[0] < 0x80 {
                            spm_ascii[bytes_of[0] as usize] = id;
                        }
                        let _ = c;
                    }
                }
            }
            spm_space_id = spm_ascii[b' ' as usize];
            for b in 0..128usize {
                if spm_ascii[b] < 0 {
                    spm_ascii[b] = byte_id[b];
                }
            }
        } else {
            for b in 0..256usize {
                let key = vec![b as u8];
                if let Some(id) = by_bytes.get(&key) {
                    byte_id[b] = *id;
                }
            }
        }
        let mut whole = HashMap::new();
        if ignore_merges {
            for (bytes_of, id) in &by_bytes {
                let ty = type_of(*id as usize);
                if have[*id as usize] == 2 && ty != 3 && ty != 4 {
                    whole.insert(bytes_of.clone(), *id);
                }
            }
        }
        // merges.txt
        let mut merges = HashMap::new();
        let mb = merges_txt.as_bytes();
        let mut pos = 0usize;
        let mut rank: u32 = 0;
        while pos < mb.len() {
            let nl = mb[pos..].iter().position(|&b| b == b'\n').map(|p| pos + p).unwrap_or(mb.len());
            let mut line = &mb[pos..nl];
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            pos = nl + 1;
            let Some(sp) = line.iter().position(|&b| b == b' ') else {
                return Err(format!("merges.txt: line {rank} is not a pair"));
            };
            if line[sp + 1..].contains(&b' ') {
                return Err(format!("merges.txt: line {rank} is not a pair"));
            }
            let left_key = std::str::from_utf8(&line[..sp]).map_err(|_| "merges.txt: bad utf8".to_string())?;
            let right_key = std::str::from_utf8(&line[sp + 1..]).map_err(|_| "merges.txt: bad utf8".to_string())?;
            let mut l = Vec::new();
            let mut r = Vec::new();
            unspell(left_key, &mut l);
            unspell(right_key, &mut r);
            let li = *by_bytes.get(&l).ok_or_else(|| format!("merges.txt: merge {rank} names a token outside the vocabulary"))?;
            let ri = *by_bytes.get(&r).ok_or_else(|| format!("merges.txt: merge {rank} names a token outside the vocabulary"))?;
            let mut combined = l.clone();
            combined.extend_from_slice(&r);
            let mi = *by_bytes.get(&combined).ok_or_else(|| format!("merges.txt: merge {rank} makes a token outside the vocabulary"))?;
            merges.insert((li, ri), (rank, mi));
            rank += 1;
        }
        let always_lits = literals_all.iter().filter(|l| !l.control).cloned().collect();
        let all_lits = literals_all.clone();
        Ok(Self {
            raw,
            special,
            byte_id,
            spm_ascii,
            spm_space_id,
            spm,
            chars,
            merges,
            always: LiteralSet::build(always_lits),
            all: LiteralSet::build(all_lits),
            ignore_merges,
            whole,
            memo: HashMap::new(),
            pretok,
        })
    }

    pub fn from_pack(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let mf = basalt_container::ModelFile::open_with(path, true)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let get = |name: &str| -> Result<String, String> {
            let b = mf.section_bytes(name).map_err(|e| format!("{}: {e}", path.display()))?;
            String::from_utf8(b.to_vec()).map_err(|e| format!("{name}: {e}"))
        };
        let vocab = get("tokenizer/vocab.json")?;
        let merges = get("tokenizer/merges.txt")?;
        let types = get("tokenizer/token_type.json")?;
        let meta_raw = mf.section_bytes("meta").map_err(|e| format!("{}: {e}", path.display()))?;
        let meta: serde_json::Value = serde_json::from_slice(meta_raw).map_err(|e| format!("meta: {e}"))?;
        let arch = meta
            .get("gguf_kv")
            .and_then(|kv| kv.get("general.architecture"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let pre = meta
            .get("gguf_kv")
            .and_then(|kv| kv.get("tokenizer.ggml.pre"))
            .and_then(|v| v.as_str())
            .unwrap_or(arch);
        let pretok = Pretok::from_name(pre);
        let (spm, ignore_merges) = match pre {
            "gemma4" => (true, false),
            "inkling2" => (false, true),
            _ => (false, false),
        };
        Self::load_with_modes(&vocab, &merges, &types, ignore_merges, spm, pretok)
    }

    pub fn vocab_size(&self) -> usize {
        self.raw.len()
    }

    pub fn token_bytes(&self, id: i64) -> &[u8] {
        if id < 0 || id as usize >= self.raw.len() {
            &[]
        } else {
            &self.raw[id as usize]
        }
    }

    pub fn is_special(&self, id: i64) -> bool {
        id >= 0 && (id as usize) < self.special.len() && self.special[id as usize]
    }

    pub fn decode_bytes(&self, ids: &[i64]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if id >= 0 && (id as usize) < self.raw.len() {
                out.extend_from_slice(&self.raw[id as usize]);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[i64]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    fn find_merge(&self, left: i32, right: i32) -> Option<(u32, i32)> {
        self.merges.get(&(left, right)).copied()
    }

    fn merge_symbols(&self, mut sym: Vec<i32>, out: &mut Vec<i32>) {
        while sym.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = 0usize;
            let mut best_res = -1i32;
            for i in 0..sym.len() - 1 {
                if let Some((rank, res)) = self.find_merge(sym[i], sym[i + 1]) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                        best_res = res;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            sym[best_pos] = best_res;
            sym.remove(best_pos + 1);
        }
        out.extend(sym);
    }

    fn merge_piece(&mut self, p: &[u8], out: &mut Vec<i32>) -> Result<(), String> {
        if self.ignore_merges {
            if let Some(id) = self.whole.get(p) {
                out.push(*id);
                return Ok(());
            }
        }
        if p.is_empty() {
            return Ok(());
        }
        if self.spm {
            let mut sym: Vec<i32> = Vec::with_capacity(p.len());
            let mut i = 0usize;
            while i < p.len() {
                let b = p[i];
                if b < 0x80 {
                    if p.len() == 1 {
                        sym.push(self.spm_ascii[b as usize]);
                        i += 1;
                        continue;
                    }
                    let id = self.spm_ascii[b as usize];
                    if id >= 0 {
                        sym.push(id);
                    }
                    i += 1;
                } else if b == 0xE2 && i + 2 < p.len() && p[i + 1] == 0x96 && p[i + 2] == 0x81 {
                    if self.spm_space_id >= 0 {
                        sym.push(self.spm_space_id);
                    } else {
                        sym.push(self.byte_id[0xE2]);
                        sym.push(self.byte_id[0x96]);
                        sym.push(self.byte_id[0x81]);
                    }
                    i += 3;
                } else {
                    let len = if b >> 5 == 0b110 { 2 } else if b >> 4 == 0b1110 { 3 } else if b >> 3 == 0b11110 { 4 } else { 1 };
                    let len = len.min(p.len() - i);
                    let key = p[i..i + len].to_vec();
                    if let Some(&id) = self.chars.get(&key) {
                        sym.push(id);
                    } else {
                        for j in 0..len {
                            let id = self.byte_id[p[i + j] as usize];
                            if id < 0 {
                                return Err("a byte has no token in the vocabulary".into());
                            }
                            sym.push(id);
                        }
                    }
                    i += len;
                }
            }
            if sym.len() == 1 {
                out.push(sym[0]);
            } else if !sym.is_empty() {
                self.merge_symbols(sym, out);
            }
            return Ok(());
        }
        if p.len() == 1 {
            let id = self.byte_id[p[0] as usize];
            if id < 0 {
                return Err("a byte has no token in the vocabulary".into());
            }
            out.push(id);
            return Ok(());
        }
        let mut sym: Vec<i32> = Vec::with_capacity(p.len());
        for &b in p {
            let id = self.byte_id[b as usize];
            if id < 0 {
                return Err("a byte has no token in the vocabulary".into());
            }
            sym.push(id);
        }
        self.merge_symbols(sym, out);
        Ok(())
    }

    fn encode_plain(&mut self, text: &[u8], out: &mut Vec<i32>) -> Result<(), String> {
        let ends = match self.pretok {
            Pretok::Whole => {
                if text.is_empty() {
                    Vec::new()
                } else {
                    vec![text.len()]
                }
            }
            Pretok::Inkling2 => pretok_cased_approx(text),
            Pretok::Qwen35 => pretok_qwen35(text),
        };
        let mut begin = 0usize;
        for end in ends {
            let piece = &text[begin..end];
            begin = end;
            if piece.len() <= KPIECE_MEMO_MAX {
                if let Some(ids) = self.memo.get(piece) {
                    out.extend_from_slice(ids);
                    continue;
                }
                let before = out.len();
                self.merge_piece(piece, out)?;
                let ids = out[before..].to_vec();
                self.memo.insert(piece.to_vec(), ids);
            } else {
                self.merge_piece(piece, out)?;
            }
        }
        Ok(())
    }

    /// Tokenizes UTF-8 `text`. `plain` spans are byte ranges where special literals stay text; `cuts`
    /// are offsets at which pre-tokenization restarts.
    pub fn encode(
        &mut self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<Vec<i32>, String> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut out = Vec::with_capacity(n / 3 + 16);
        if n == 0 {
            return Ok(out);
        }
        // literal scanning; borrow set info before mutably encoding plain runs
        let (lits, by_first, first, single_first) = {
            let set = if parse_special { &self.all } else { &self.always };
            let first: [bool; 256] = set.first;
            let by_first: Vec<Vec<usize>> = set.by_first.to_vec();
            (set.lits.clone(), by_first, first, set.single_first)
        };
        let mut pos = 0usize;
        let mut scan = 0usize;
        let mut next_cut = 0usize;
        let mut encode_run = |this: &mut Self, a: usize, b: usize, out: &mut Vec<i32>| -> Result<(), String> {
            while next_cut < cuts.len() && cuts[next_cut] <= a {
                next_cut += 1;
            }
            let mut start = a;
            while next_cut < cuts.len() && cuts[next_cut] < b {
                this.encode_plain(&bytes[start..cuts[next_cut]], out)?;
                start = cuts[next_cut];
                next_cut += 1;
            }
            this.encode_plain(&bytes[start..b], out)
        };
        if !lits.is_empty() {
            while scan < n {
                let mut at = scan;
                let mut hit: Option<usize> = None;
                while at < n {
                    if let Some(f) = single_first {
                        match bytes[at..].iter().position(|&b| b == f) {
                            Some(off) => at += off,
                            None => {
                                at = n;
                                break;
                            }
                        }
                    } else {
                        while at < n && !first[bytes[at] as usize] {
                            at += 1;
                        }
                        if at >= n {
                            break;
                        }
                    }
                    let b = bytes[at] as usize;
                    if let Some(list) = by_first.get(b) {
                        for &idx in list {
                            let lit = &lits[idx];
                            if lit.text.len() <= n - at && &bytes[at..at + lit.text.len()] == lit.text.as_slice() {
                                hit = Some(idx);
                                break;
                            }
                        }
                    }
                    if hit.is_some() {
                        break;
                    }
                    at += 1;
                }
                let Some(idx) = hit else { break };
                let end = at + lits[idx].text.len();
                let inside = plain.iter().any(|&(s, e)| s <= at && at < e);
                scan = end;
                if inside {
                    continue;
                }
                if at > pos {
                    encode_run(&mut *self, pos, at, &mut out)?;
                }
                out.push(lits[idx].id);
                pos = end;
            }
        }
        if pos < n {
            encode_run(self, pos, n, &mut out)?;
        }
        Ok(out)
    }

    pub fn encode_text(&mut self, text: &str) -> Result<Vec<i64>, String> {
        self.encode(text, true, &[], &[]).map(|v| v.into_iter().map(|i| i as i64).collect())
    }
}

// ---- qwen35 pre-tokenizer ----

#[inline]
fn decode_cp(s: &[u8], i: usize) -> (u32, usize) {
    if i >= s.len() {
        return (0xFFFD, 1);
    }
    let c = s[i];
    if c < 0x80 {
        return (c as u32, 1);
    }
    let (extra, mut v, lo): (usize, u32, u32) = if c & 0xE0 == 0xC0 {
        (1, (c & 0x1F) as u32, 0x80)
    } else if c & 0xF0 == 0xE0 {
        (2, (c & 0x0F) as u32, 0x800)
    } else if c & 0xF8 == 0xF0 {
        (3, (c & 0x07) as u32, 0x10000)
    } else {
        return (0xFFFD, 1);
    };
    if i + extra >= s.len() {
        return (0xFFFD, 1);
    }
    for k in 1..=extra {
        let b = s[i + k];
        if b & 0xC0 != 0x80 {
            return (0xFFFD, 1);
        }
        v = (v << 6) | (b & 0x3F) as u32;
    }
    if v < lo || v > 0x10FFFF {
        return (0xFFFD, 1);
    }
    (v, extra + 1)
}

/// The `qwen35` pre-tokenizer split: byte end offsets of the pieces.
pub fn pretok_qwen35(s: &[u8]) -> Vec<usize> {
    let mut ends = Vec::new();
    let size = s.len();
    if size == 0 {
        return ends;
    }
    let mut prev_end = 0usize;
    let mut add = |end: usize, ends: &mut Vec<usize>| {
        if end > prev_end {
            ends.push(end);
            prev_end = end;
        }
    };
    let letter_or_mark = K_LETTER | K_MARK;
    let not_punct = K_WHITESPACE | K_LETTER | K_MARK | K_NUMBER;
    let ascii_low = |c: u8| -> u8 {
        if c.is_ascii_uppercase() { c + 32 } else { c }
    };
    let mut pos = 0usize;
    while pos < size {
        let cur_cp = decode_cp(s, pos);
        let (cur, cur_len) = cur_cp;
        let cur_fl = flag_of(cur);
        let cur_next = pos + cur_len;

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cur == '\'' as u32 && cur_next < size {
            let c1 = ascii_low(s[cur_next]);
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                pos = cur_next + 1;
                add(pos, &mut ends);
                continue;
            }
            if cur_next + 1 < size {
                let c2 = ascii_low(s[cur_next + 1]);
                if (c1 == b'r' && c2 == b'e') || (c1 == b'v' && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
                    pos = cur_next + 2;
                    add(pos, &mut ends);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cur == '\r' as u32 || cur == '\n' as u32 || (cur_fl & K_NUMBER) != 0) {
            let mut run = 0usize;
            if (cur_fl & letter_or_mark) != 0 {
                run = cur_next;
            } else {
                let (nxt, nlen) = decode_cp(s, cur_next);
                if (flag_of(nxt) & letter_or_mark) != 0 {
                    run = cur_next + nlen;
                }
            }
            if run != 0 {
                pos = run;
                while pos < size {
                    let (c, l) = decode_cp(s, pos);
                    if (flag_of(c) & letter_or_mark) == 0 {
                        break;
                    }
                    pos += l;
                }
                add(pos, &mut ends);
                continue;
            }
        }

        // \p{N}
        if (cur_fl & K_NUMBER) != 0 {
            pos = cur_next;
            add(pos, &mut ends);
            continue;
        }

        // ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let (probe, probe_next, probe_fl) = if cur == ' ' as u32 {
            let (pc, pl) = decode_cp(s, cur_next);
            (pc, cur_next + pl, flag_of(pc))
        } else {
            (cur, cur_next, cur_fl)
        };
        let probe_has_fl = probe_fl != 0;
        if (probe_fl & not_punct) == 0 {
            pos = if probe_has_fl { probe_next } else { cur_next };
            if probe_has_fl {
                while pos < size {
                    let (c, l) = decode_cp(s, pos);
                    if (flag_of(c) & not_punct) != 0 {
                        break;
                    }
                    pos += l;
                }
                while pos < size && (s[pos] == b'\r' || s[pos] == b'\n') {
                    pos += 1;
                }
            }
            let _ = probe;
            add(pos, &mut ends);
            continue;
        }

        // whitespace runs
        let mut ws_pos = pos;
        let mut prev_ws_pos = pos;
        let mut last_end_rn = 0usize;
        let mut num_ws = 0usize;
        while ws_pos < size {
            let (wcp, wlen) = if ws_pos == pos {
                (cur, cur_len)
            } else {
                decode_cp(s, ws_pos)
            };
            let wfl = flag_of(wcp);
            if (wfl & K_WHITESPACE) == 0 {
                break;
            }
            prev_ws_pos = ws_pos;
            ws_pos += wlen;
            if wcp == '\r' as u32 || wcp == '\n' as u32 {
                last_end_rn = ws_pos;
            }
            num_ws += 1;
        }

        if last_end_rn > 0 {
            pos = last_end_rn;
            add(pos, &mut ends);
            continue;
        }
        if num_ws > 1 && ws_pos < size {
            pos = prev_ws_pos;
            add(pos, &mut ends);
            continue;
        }
        if num_ws > 0 {
            pos = ws_pos;
            add(pos, &mut ends);
            continue;
        }
        pos = cur_next;
        add(pos, &mut ends);
    }
    ends
}


// ---- inkling2 cased pre-tokenizer (llama.cpp GPT4O / o200k split) ----

fn cp_mask(cp: u32) -> u8 {
    let Some(c) = char::from_u32(cp) else { return 0 };
    if c.is_whitespace() {
        return 0;
    }
    if c.is_numeric() {
        return 0;
    }
    if !c.is_alphabetic() {
        return 0;
    }
    if c.is_lowercase() {
        2
    } else if c.is_uppercase() {
        1
    } else {
        3
    }
}

fn is_ws(cp: u32) -> bool {
    char::from_u32(cp).map(|c| c.is_whitespace()).unwrap_or(false)
}

fn is_num(cp: u32) -> bool {
    char::from_u32(cp).map(|c| c.is_numeric()).unwrap_or(false)
}

fn is_letter(cp: u32) -> bool {
    char::from_u32(cp).map(|c| c.is_alphabetic()).unwrap_or(false)
}

fn apply_contraction(s: &[u8], end: usize) -> usize {
    let size = s.len();
    if end + 1 >= size || s[end] != b'\'' {
        return end;
    }
    let b1 = s[end + 1];
    if b1 >= 0x80 {
        return end;
    }
    let a = b1 | 0x20;
    if a == b's' || a == b't' || a == b'm' || a == b'd' {
        return end + 2;
    }
    if end + 2 < size {
        let b2 = s[end + 2];
        if b2 < 0x80 {
            let b = b2 | 0x20;
            if ((a == b'r' || a == b'v') && b == b'e') || (a == b'l' && b == b'l') {
                return end + 3;
            }
        }
    }
    end
}

fn scan_lower_tail(s: &[u8], mut p: usize) -> usize {
    let size = s.len();
    while p < size {
        let (cp, len) = decode_cp(s, p);
        if cp < 0x80 {
            let b = s[p];
            if b.is_ascii_lowercase() {
                p += 1;
                continue;
            }
            break;
        }
        if cp_mask(cp) & 2 == 0 {
            break;
        }
        p += len;
    }
    p
}

fn scan_upper_lower(s: &[u8], j: usize) -> (usize, usize) {
    let size = s.len();
    if j < size && s[j].is_ascii_lowercase() {
        let mut p = j + 1;
        while p < size && s[p].is_ascii_lowercase() {
            p += 1;
        }
        let end = if p < size && s[p] >= 0x80 { scan_lower_tail(s, p) } else { p };
        return (end, j);
    }
    let mut p = j;
    let mut last_both_end = 0usize;
    while p < size {
        if s[p].is_ascii_uppercase() {
            p += 1;
            continue;
        }
        if s[p] < 0x80 {
            break;
        }
        let (cp, len) = decode_cp(s, p);
        let m = cp_mask(cp);
        if m & 1 == 0 {
            break;
        }
        p += len;
        if m & 2 != 0 {
            last_both_end = p;
        }
    }
    let upper_run_end = p;
    if p < size {
        if s[p].is_ascii_lowercase() {
            let mut q = p + 1;
            while q < size && s[q].is_ascii_lowercase() {
                q += 1;
            }
            let end = if q < size && s[q] >= 0x80 { scan_lower_tail(s, q) } else { q };
            return (end, upper_run_end);
        }
        if s[p] >= 0x80 {
            let (cp, len) = decode_cp(s, p);
            if cp_mask(cp) & 2 != 0 {
                return (scan_lower_tail(s, p + len), upper_run_end);
            }
        }
    }
    (last_both_end, upper_run_end)
}

fn pretok_cased_approx(s: &[u8]) -> Vec<usize> {
    let size = s.len();
    let mut ends = Vec::with_capacity(size / 3 + 16);
    let mut pos = 0usize;
    let next_digit = |q: usize| -> usize {
        if q >= size {
            return 0;
        }
        let (cp, len) = decode_cp(s, q);
        if is_num(cp) { q + len } else { 0 }
    };
    while pos < size {
        let b0 = s[pos];
        if b0 == b' ' && pos + 1 < size && s[pos + 1].is_ascii_lowercase() {
            let mut q = pos + 2;
            while q < size && s[q].is_ascii_lowercase() {
                q += 1;
            }
            if q < size && s[q] >= 0x80 {
                q = scan_lower_tail(s, q);
            }
            pos = apply_contraction(s, q);
            ends.push(pos);
            continue;
        }
        if b0.is_ascii_lowercase() {
            let mut q = pos + 1;
            while q < size && s[q].is_ascii_lowercase() {
                q += 1;
            }
            if q < size && s[q] >= 0x80 {
                q = scan_lower_tail(s, q);
            }
            pos = apply_contraction(s, q);
            ends.push(pos);
            continue;
        }
        let (cp, clen) = decode_cp(s, pos);
        // A letter (or mark + letter) run.
        if (is_letter(cp) || cp_mask(cp) != 0) && !is_num(cp) && !is_ws(cp) {
            // only letters enter here; punctuation goes below
        }
        if is_letter(cp) && !is_num(cp) {
            let (end, up_end) = scan_upper_lower(s, pos);
            let end = if end == 0 { up_end } else { end };
            pos = apply_contraction(s, end);
            ends.push(pos);
            continue;
        }
        if cp != '\r' as u32 && cp != '\n' as u32 && !is_num(cp) {
            if pos + clen < size {
                let nb = s[pos + clen];
                if nb < 0x80 {
                    if nb.is_ascii_alphabetic() || (nb >= 0x80) {
                        let (end, up_end) = scan_upper_lower(s, pos + clen);
                        let end = if end == 0 && up_end > pos + clen { up_end } else { end };
                        if end != 0 {
                            pos = apply_contraction(s, end);
                            ends.push(pos);
                            continue;
                        }
                    }
                } else {
                    let (ncp, _) = decode_cp(s, pos + clen);
                    if is_letter(ncp) {
                        let (end, up_end) = scan_upper_lower(s, pos + clen);
                        let end = if end == 0 && up_end > pos + clen { up_end } else { end };
                        if end != 0 {
                            pos = apply_contraction(s, end);
                            ends.push(pos);
                            continue;
                        }
                    }
                }
            }
        }
        if is_num(cp) {
            let mut q = pos + clen;
            let mut run = 1;
            while run < 3 {
                let e = next_digit(q);
                if e == 0 {
                    break;
                }
                q = e;
                run += 1;
            }
            pos = q;
            ends.push(pos);
            continue;
        }
        // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        let start_q = if cp == ' ' as u32 {
            if pos + clen < size {
                let (nc, nl) = decode_cp(s, pos + clen);
                if !is_ws(nc) && !is_letter(nc) && !is_num(nc) { Some(pos + clen + nl) } else { None }
            } else {
                None
            }
        } else if !is_ws(cp) && !is_letter(cp) && !is_num(cp) {
            Some(pos + clen)
        } else {
            None
        };
        if let Some(mut q) = start_q {
            while q < size {
                let (c, l) = decode_cp(s, q);
                if is_ws(c) || is_letter(c) || is_num(c) {
                    break;
                }
                q += l;
            }
            while q < size && (s[q] == b'\r' || s[q] == b'\n' || s[q] == b'/') {
                q += 1;
            }
            pos = q;
            ends.push(pos);
            continue;
        }
        if is_ws(cp) {
            let mut ws_pos = pos;
            let mut prev_ws_pos = pos;
            let mut last_end_rn = 0usize;
            let mut num_ws = 0usize;
            while ws_pos < size {
                let (wcp, wlen) = decode_cp(s, ws_pos);
                if !is_ws(wcp) {
                    break;
                }
                prev_ws_pos = ws_pos;
                ws_pos += wlen;
                if wcp == '\r' as u32 || wcp == '\n' as u32 {
                    last_end_rn = ws_pos;
                }
                num_ws += 1;
            }
            if last_end_rn > 0 {
                pos = last_end_rn;
            } else if ws_pos == size {
                pos = ws_pos;
            } else if num_ws > 1 {
                pos = prev_ws_pos;
            } else {
                pos = pos + clen;
            }
            ends.push(pos);
            continue;
        }
        pos += clen;
        ends.push(pos);
    }
    ends
}

// ---- output assembly ----

use crate::TokenEvent;

/// Assembles generated token events into decoded text and stop decisions.
pub struct OutputAssembler {
    stop_enabled: bool,
    stop_ids: std::collections::HashSet<u32>,
    pending: Vec<u8>,
    generated: u64,
    text: String,
}

pub struct TextChunk {
    pub event: TokenEvent,
    pub delta: String,
    pub text: String,
    pub stopped: bool,
}

impl OutputAssembler {
    pub fn from_session_config(cfg: &crate::SessionConfig) -> Self {
        let stop_enabled = cfg.stop_eos || !cfg.eos_ids.is_empty();
        let stop_ids = cfg.eos_ids.iter().filter(|&&v| v >= 0).map(|&v| v as u32).collect();
        Self { stop_enabled, stop_ids, pending: Vec::new(), generated: 0, text: String::new() }
    }

    pub fn new(stop_enabled: bool, stop_ids: &[i64]) -> Self {
        Self {
            stop_enabled,
            stop_ids: stop_ids.iter().filter(|&&v| v >= 0).map(|&v| v as u32).collect(),
            pending: Vec::new(),
            generated: 0,
            text: String::new(),
        }
    }

    pub fn push(&mut self, tk: &Tokenizer, id: u32) -> TextChunk {
        if self.stop_enabled && self.stop_ids.contains(&id) {
            let event = TokenEvent::Done { generated: Some(self.generated), reason: Some("stop".into()) };
            return TextChunk { event, delta: String::new(), text: self.text.clone(), stopped: true };
        }
        self.generated += 1;
        self.pending.extend_from_slice(tk.token_bytes(id as i64));
        let mut delta = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    delta.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = std::str::from_utf8(&self.pending[..valid]) {
                            delta.push_str(s);
                        }
                    }
                    if let Some(bad) = e.error_len() {
                        delta.push('\u{FFFD}');
                        self.pending.drain(..valid + bad);
                    } else {
                        self.pending.drain(..valid);
                        break;
                    }
                }
            }
        }
        self.text.push_str(&delta);
        TextChunk {
            event: TokenEvent::Token { id },
            delta,
            text: self.text.clone(),
            stopped: false,
        }
    }

    pub fn finish(&mut self, reason: &str) -> TokenEvent {
        if !self.pending.is_empty() {
            self.text.push_str(&String::from_utf8_lossy(&self.pending));
            self.pending.clear();
        }
        TokenEvent::Done { generated: Some(self.generated), reason: Some(reason.to_string()) }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

