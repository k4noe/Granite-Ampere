//! GPU selection and `--gpu-plan` (`src/program/gpu_select.cpp`).

use crate::log;
use crate::platform;
use crate::util;
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong, c_void};

/// The compute capability this build's kernels are compiled for (the reference build: SM86).
pub const CUDA_CC: i32 = 86;

#[derive(Debug, Clone)]
pub struct GpuCard {
    pub token: String,
    pub smi: i32,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub mem_gbps: f64,
    pub vram: u64,
}

impl Default for GpuCard {
    fn default() -> Self {
        Self {
            token: String::new(),
            smi: -1,
            name: String::new(),
            cc_major: 0,
            cc_minor: 0,
            mem_gbps: 0.0,
            vram: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMode {
    One,
    Peer,
    Split,
    Tensor,
}

pub fn gpu_mode_name(m: GpuMode) -> &'static str {
    match m {
        GpuMode::One => "",
        GpuMode::Peer => "peer",
        GpuMode::Split => "split",
        GpuMode::Tensor => "tensor",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSpecKind {
    Unset,
    List,
    All,
}

#[derive(Debug, Clone)]
pub struct GpuSpec {
    pub kind: GpuSpecKind,
    pub list: Vec<i32>,
    pub text: String,
}

impl Default for GpuSpec {
    fn default() -> Self {
        Self { kind: GpuSpecKind::Unset, list: Vec::new(), text: String::new() }
    }
}

fn trim(s: &str) -> &str {
    s.trim_matches(|c| c == ' ' || c == '\t')
}

fn split_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut at = 0usize;
    loop {
        let end = s[at..].find(',').map(|p| at + p).unwrap_or(s.len());
        out.push(trim(&s[at..end]).to_string());
        if end == s.len() {
            break;
        }
        at = end + 1;
    }
    out
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.len() <= 4 && s.bytes().all(|b| b.is_ascii_digit())
}

fn short_name(mut n: String) -> String {
    for v in ["NVIDIA ", "GeForce "] {
        if let Some(rest) = n.strip_prefix(v) {
            n = rest.to_string();
        }
    }
    n
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for &c in s.as_bytes() {
        if c == b'"' || c == b'\\' {
            o.push('\\');
            o.push(c as char);
        } else if c < 0x20 {
            o.push_str(&format!("\\u{:04x}", c));
        } else {
            o.push(c as char);
        }
    }
    // Re-decode UTF-8 safely: pushing bytes as chars above would corrupt non-ASCII. Rebuild when needed.
    if s.bytes().any(|b| b >= 0x80) {
        let mut out = String::from("\"");
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        return out;
    }
    o.push('"');
    o
}

// ---- NVML (dynamically loaded, nvidia-smi order) ----

#[repr(C)]
struct NvmlMemInfo {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

struct NvmlCards {
    cards: Vec<GpuCard>,
    uuids: Vec<String>,
    ok: bool,
}

#[cfg(windows)]
mod dynlib {
    use std::os::raw::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
    }

    pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x00000800;
    pub const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x00000100;
    pub const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x00001000;

    pub fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn open_ex(name: &str, flags: u32) -> *mut c_void {
        let w = wide(name);
        unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), flags) }
    }

    pub fn sym<T>(module: *mut c_void, name: &str) -> Option<T> {
        if module.is_null() {
            return None;
        }
        let mut n = name.as_bytes().to_vec();
        n.push(0);
        let p = unsafe { GetProcAddress(module, n.as_ptr()) };
        if p.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*const c_void, T>(&p) })
    }
}

#[cfg(not(windows))]
mod dynlib {
    use std::os::raw::c_void;
    pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0;
    pub const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0;
    pub const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0;
    pub fn wide(s: &str) -> Vec<u16> {
        s.as_bytes().iter().map(|&b| b as u16).chain(std::iter::once(0)).collect()
    }
    pub fn open_ex(_name: &str, _flags: u32) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub fn sym<T>(_module: *mut c_void, _name: &str) -> Option<T> {
        None
    }
}

fn open_nvml() -> *mut c_void {
    let mut m = dynlib::open_ex("nvml.dll", dynlib::LOAD_LIBRARY_SEARCH_SYSTEM32);
    if m.is_null() {
        for root in ["ProgramFiles", "ProgramFiles(x86)"] {
            if let Ok(dir) = std::env::var(root) {
                let path = format!("{dir}\\NVIDIA Corporation\\NVSMI\\nvml.dll");
                m = dynlib::open_ex(&path, dynlib::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | dynlib::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if !m.is_null() {
                    break;
                }
            }
        }
    }
    m
}

type NvmlInit = unsafe extern "C" fn() -> c_int;
type NvmlCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
type NvmlHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
type NvmlName = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
type NvmlUuid = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
type NvmlCc = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int) -> c_int;
type NvmlMem = unsafe extern "C" fn(*mut c_void, *mut NvmlMemInfo) -> c_int;
type NvmlBus = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
type NvmlClk = unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int;

fn read_nvml() -> NvmlCards {
    let mut out = NvmlCards { cards: Vec::new(), uuids: Vec::new(), ok: false };
    let lib = open_nvml();
    if lib.is_null() {
        return out;
    }
    let init = dynlib::sym::<NvmlInit>(lib, "nvmlInit_v2");
    let shut = dynlib::sym::<unsafe extern "C" fn() -> c_int>(lib, "nvmlShutdown");
    let count = dynlib::sym::<NvmlCount>(lib, "nvmlDeviceGetCount_v2");
    let handle = dynlib::sym::<NvmlHandle>(lib, "nvmlDeviceGetHandleByIndex_v2");
    let name = dynlib::sym::<NvmlName>(lib, "nvmlDeviceGetName");
    let uuid = dynlib::sym::<NvmlUuid>(lib, "nvmlDeviceGetUUID");
    let cc = dynlib::sym::<NvmlCc>(lib, "nvmlDeviceGetCudaComputeCapability");
    let mem = dynlib::sym::<NvmlMem>(lib, "nvmlDeviceGetMemoryInfo");
    let bus = dynlib::sym::<NvmlBus>(lib, "nvmlDeviceGetMemoryBusWidth");
    let clk = dynlib::sym::<NvmlClk>(lib, "nvmlDeviceGetMaxClockInfo");
    let (Some(init), Some(count), Some(handle)) = (init, count, handle) else {
        return out;
    };
    if unsafe { init() } != 0 {
        return out;
    }
    let mut n: c_uint = 0;
    if unsafe { count(&mut n) } == 0 {
        for i in 0..n {
            let mut c = GpuCard::default();
            c.token = i.to_string();
            c.smi = i as i32;
            let mut id = String::new();
            let mut h: *mut c_void = std::ptr::null_mut();
            if unsafe { handle(i, &mut h) } == 0 {
                let mut b = [0u8; 128];
                if let Some(name) = name {
                    if unsafe { name(h, b.as_mut_ptr() as *mut c_char, b.len() as c_uint) } == 0 {
                        let len = b.iter().position(|&x| x == 0).unwrap_or(b.len());
                        c.name = short_name(String::from_utf8_lossy(&b[..len]).into_owned());
                    }
                }
                let mut u = [0u8; 96];
                if let Some(uuid) = uuid {
                    if unsafe { uuid(h, u.as_mut_ptr() as *mut c_char, u.len() as c_uint) } == 0 {
                        let len = u.iter().position(|&x| x == 0).unwrap_or(u.len());
                        id = String::from_utf8_lossy(&u[..len]).into_owned();
                    }
                }
                let mut ma = 0;
                let mut mi = 0;
                let got = if let Some(cc) = cc { unsafe { cc(h, &mut ma, &mut mi) } } else { -1 };
                if got == 3 {
                    continue;
                }
                if got == 0 {
                    c.cc_major = ma;
                    c.cc_minor = mi;
                }
                let mut m = NvmlMemInfo { total: 0, free: 0, used: 0 };
                if let Some(mem) = mem {
                    if unsafe { mem(h, &mut m) } == 0 {
                        c.vram = m.total;
                    }
                }
                let mut width: c_uint = 0;
                let mut mhz: c_uint = 0;
                if let (Some(bus), Some(clk)) = (bus, clk) {
                    if unsafe { bus(h, &mut width) } == 0 && unsafe { clk(h, 2, &mut mhz) } == 0 {
                        c.mem_gbps = mhz as f64 * width as f64 / 4000.0;
                    }
                }
            }
            out.cards.push(c);
            out.uuids.push(id);
        }
        out.ok = true;
    }
    if let Some(shut) = shut {
        unsafe { shut() };
    }
    out
}

// ---- GPU spec / mode / choice ----

pub fn parse_gpu_spec(text: &str, out: &mut GpuSpec, err: &mut String) -> bool {
    *out = GpuSpec::default();
    let t = trim(text);
    if t.is_empty() {
        return true;
    }
    if t == "all" {
        out.kind = GpuSpecKind::All;
        out.text = t.to_string();
        return true;
    }
    out.kind = GpuSpecKind::List;
    for w in split_commas(t) {
        if !all_digits(&w) {
            *err = format!("gpu \"{t}\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md");
            return false;
        }
        let v = util::atoi(&w);
        if out.list.contains(&v) {
            *err = format!("gpu {t}: GPU {w} is listed twice");
            return false;
        }
        out.list.push(v);
        if !out.text.is_empty() {
            out.text.push(',');
        }
        out.text.push_str(&v.to_string());
    }
    true
}

pub fn parse_gpu_mode(text: &str, out: &mut GpuMode, err: &mut String) -> bool {
    *out = GpuMode::One;
    let t = trim(text);
    if t.is_empty() {
        return true;
    }
    for m in [GpuMode::Peer, GpuMode::Split, GpuMode::Tensor] {
        if t == gpu_mode_name(m) {
            *out = m;
            return true;
        }
    }
    *err = format!("gpu-mode \"{t}\": expected peer, split or tensor; see docs/configuration/gpus.md");
    false
}

fn parse_shares(text: &str, n: usize) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for w in split_commas(trim(text)) {
        let v = if w.is_empty() { None } else { util::strtod_full(&w) };
        match v {
            Some(v) if v > 0.0 && v.is_finite() => out.push(v),
            _ => return None,
        }
    }
    if out.len() == n { Some(out) } else { None }
}

fn arch_name(c: &GpuCard) -> String {
    format!("sm_{}{}", c.cc_major, c.cc_minor)
}

pub fn cuda_cc_name() -> String {
    format!("sm_{CUDA_CC}")
}

pub fn cuda_cc_is_ours(major: i32, minor: i32) -> bool {
    major == CUDA_CC / 10 && minor == CUDA_CC % 10
}

pub fn gpu_main_supported(c: &GpuCard) -> bool {
    c.cc_major == 0 || cuda_cc_is_ours(c.cc_major, c.cc_minor)
}

pub fn gpu_peer_supported(c: &GpuCard) -> bool {
    c.cc_major == 0 || cuda_cc_is_ours(c.cc_major, c.cc_minor)
}

pub fn gpu_label(visible: &[GpuCard], index: i32) -> String {
    let mut s = format!("GPU {index}");
    if index >= 0 && (index as usize) < visible.len() {
        let name = &visible[index as usize].name;
        if !name.is_empty() {
            s.push_str(&format!(" ({name})"));
        }
    }
    s
}

#[derive(Debug, Clone, Default)]
pub struct GpuChoice {
    pub cards: Vec<i32>,
    pub mode: GpuMode,
    pub shares: Vec<f64>,
    pub notes: Vec<String>,
    pub warning: String,
    pub error: String,
}

impl Default for GpuMode {
    fn default() -> Self {
        GpuMode::One
    }
}

pub fn choose_gpus(spec: &GpuSpec, mode: GpuMode, share_text: &str, visible: &[GpuCard], known: bool) -> GpuChoice {
    let mut c = GpuChoice::default();
    let n = visible.len() as i32;
    let shown = if spec.kind == GpuSpecKind::Unset { "0".to_string() } else { spec.text.clone() };
    if spec.kind == GpuSpecKind::All {
        if !known {
            c.error = "gpu all: GPUs not listable (no NVML)".into();
            return c;
        }
        if n == 0 {
            c.error = "gpu all: no GPU is visible".into();
            return c;
        }
        for i in 0..n {
            c.cards.push(i);
        }
    } else if spec.kind == GpuSpecKind::Unset {
        if known && n == 0 {
            c.error = "gpu: no GPU is visible".into();
            return c;
        }
        c.cards.push(0);
    } else {
        for &i in &spec.list {
            if known && i >= n {
                c.error = format!(
                    "gpu {i}: {}",
                    if n == 0 {
                        "no GPU is visible".to_string()
                    } else {
                        format!("{n} {} visible (0-{})", if n == 1 { "GPU is" } else { "GPUs are" }, n - 1)
                    }
                );
                c.cards.clear();
                return c;
            }
            c.cards.push(i);
        }
    }
    let refuse = |mut c: GpuChoice, why: String| -> GpuChoice {
        c.error = why;
        c.cards.clear();
        c
    };
    if known && !gpu_main_supported(&visible[c.cards[0] as usize]) {
        let ci = c.cards[0];
        let g = &visible[ci as usize];
        let label = gpu_label(visible, ci);
        let an = arch_name(g);
        return refuse(
            c,
            format!("gpu {shown}: {label} is {an}; the main card must be {}", cuda_cc_name()),
        );
    }
    let count = c.cards.len();
    let mode_text = gpu_mode_name(mode);
    if count == 1 {
        if mode != GpuMode::One {
            return refuse(
                c,
                format!("gpu-mode {mode_text}: gpu names one card (gpu \"{shown}\"); a mode needs two or more"),
            );
        }
        if !trim(share_text).is_empty() {
            return refuse(c, format!("gpu-share: gpu names one card (gpu \"{shown}\"); shares need two or more"));
        }
        c.mode = mode;
        if spec.kind == GpuSpecKind::Unset {
            let others: Vec<i32> = (1..n).filter(|&i| gpu_peer_supported(&visible[i as usize])).collect();
            if !others.is_empty() {
                let names: Vec<String> = others.iter().map(|&i| gpu_label(visible, i)).collect();
                c.warning = format!(
                    "{} unused; to use more cards set gpu (0,1 or all) and gpu-mode",
                    names.join(", ")
                );
            }
        }
        return c;
    }
    if mode == GpuMode::One {
        return refuse(
            c,
            format!("gpu {shown} names {count} cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md"),
        );
    }
    c.mode = mode;
    if !trim(share_text).is_empty() {
        match parse_shares(share_text, count) {
            Some(shares) => {
                let sum: f64 = shares.iter().sum();
                c.shares = shares.into_iter().map(|v| v / sum).collect();
            }
            None => {
                return refuse(
                    c,
                    format!(
                        "gpu-share \"{}\": expected one positive number per card of gpu ({count} cards), like 3,1",
                        trim(share_text)
                    ),
                );
            }
        }
    }
    let mut idx = 1usize;
    while idx < count {
        let card_idx = c.cards[idx];
        let g = &visible[card_idx as usize];
        let who = gpu_label(visible, card_idx);
        let ada = g.cc_major == 8 && g.cc_minor == 9;
        let ampere = g.cc_major == 8 && g.cc_minor == 6;
        let peer_hint = if ada {
            Some("; peer takes sm_89 in a -DPEER_ADA=ON build")
        } else if ampere {
            Some("; peer takes sm_86 in a -DPEER_AMPERE=ON build")
        } else {
            None
        };
        let peer_paren = if ada {
            " (peer takes sm_89 in a -DPEER_ADA=ON build)"
        } else if ampere {
            " (peer takes sm_86 in a -DPEER_AMPERE=ON build)"
        } else {
            ""
        };
        if mode == GpuMode::Peer {
            if !gpu_peer_supported(g) {
                let tail = match peer_hint {
                    Some(h) => h.to_string(),
                    None => format!("; peer runs on {} cards", cuda_cc_name()),
                };
                return refuse(c, format!("gpu-mode peer: {who} is {}{tail}", arch_name(g)));
            }
        } else if !gpu_main_supported(g) {
            return refuse(
                c,
                format!(
                    "gpu-mode {mode_text}: {who} is {}; split and tensor run on {} cards{peer_paren}",
                    arch_name(g),
                    cuda_cc_name()
                ),
            );
        }
        idx += 1;
    }
    c
}

pub fn check_gpu_modes(c: &GpuChoice, model: &str, m: &crate::adapters::GpuModes, visible: &[GpuCard]) -> String {
    if c.mode == GpuMode::One {
        return String::new();
    }
    let name = gpu_mode_name(c.mode);
    let most = match c.mode {
        GpuMode::Peer => m.peer,
        GpuMode::Split => m.split,
        GpuMode::Tensor => m.tensor,
        GpuMode::One => 0,
    };
    let head = format!("gpu-mode {name}: {model}");
    if most == 0 {
        let names = ["peer", "split", "tensor"];
        let takes = [m.peer, m.split, m.tensor];
        let mut runs: Vec<&str> = Vec::new();
        for i in 0..3 {
            if takes[i] > 0 {
                runs.push(names[i]);
            }
        }
        return format!(
            "{head} does not run it{}{}; it runs {}",
            if c.mode == GpuMode::Tensor { " (not built)" } else { "" },
            "",
            runs.join(" or ")
        );
    }
    if c.cards.len() as i32 > most {
        let peers = if c.mode == GpuMode::Peer {
            format!(
                " (the main card and {}{})",
                most - 1,
                if most == 2 { " peer)" } else { " peers)" }
            )
        } else {
            String::new()
        };
        return format!(
            "{head} takes at most {most} cards{peers}; gpu names {}",
            c.cards.len()
        );
    }
    if c.mode == GpuMode::Peer && !m.peer_ada {
        for &k in c.cards.iter().skip(1) {
            if k >= 0 && (k as usize) < visible.len() {
                let g = &visible[k as usize];
                if !cuda_cc_is_ours(g.cc_major, g.cc_minor)
                    && ((g.cc_major == 8 && g.cc_minor == 9) || (g.cc_major == 8 && g.cc_minor == 6))
                {
                    return format!(
                        "gpu-mode peer: {} is {}; {model} runs peer on {} cards",
                        gpu_label(visible, k),
                        arch_name(g),
                        cuda_cc_name()
                    );
                }
            }
        }
    }
    String::new()
}

pub fn visible_gpus(known: &mut bool) -> Vec<GpuCard> {
    let nv = read_nvml();
    let env = std::env::var_os("CUDA_VISIBLE_DEVICES");
    let Some(env) = env else {
        *known = nv.ok;
        return nv.cards;
    };
    *known = true;
    let env_s = env.to_string_lossy().into_owned();
    let mut out = Vec::new();
    for w in split_commas(&env_s) {
        if w.is_empty() || w == "-1" {
            break;
        }
        let mut c = GpuCard::default();
        c.token = w.clone();
        if all_digits(&w) {
            let i = util::atoi(&w) as usize;
            if i < nv.cards.len() {
                c = nv.cards[i].clone();
            } else {
                c.smi = i as i32;
            }
            c.token = w;
        } else {
            for i in 0..nv.uuids.len() {
                if !nv.uuids[i].is_empty() && nv.uuids[i].starts_with(&w) {
                    c = nv.cards[i].clone();
                    c.token = w;
                    break;
                }
            }
        }
        out.push(c);
    }
    out
}

pub fn apply_gpus(visible: &[GpuCard], cards: &[i32]) {
    let mut list = String::new();
    for &i in cards {
        if !list.is_empty() {
            list.push(',');
        }
        if i >= 0 && (i as usize) < visible.len() {
            list.push_str(&visible[i as usize].token);
        } else {
            list.push_str(&i.to_string());
        }
    }
    platform::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    platform::set_env("CUDA_VISIBLE_DEVICES", &list);
}

fn unknown_card(i: i32) -> GpuCard {
    let mut c = GpuCard::default();
    c.token = i.to_string();
    c
}

pub fn gpu_identity(n: usize) -> String {
    (0..n).map(|i| i.to_string()).collect::<Vec<_>>().join(",")
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_plan_json(
    visible: &[GpuCard],
    c: &GpuChoice,
    arch: &str,
    quality_flags: &str,
    quality_window: i32,
    spec: i32,
    max_context: i64,
    model_name: &str,
    lossy: &str,
    community_kv: &str,
) -> String {
    let mut devices = String::new();
    let mut cards = String::new();
    for &i in &c.cards {
        let g = if i >= 0 && (i as usize) < visible.len() { visible[i as usize].clone() } else { unknown_card(i) };
        if !devices.is_empty() {
            devices.push(',');
        }
        devices.push_str(&g.token);
        if !cards.is_empty() {
            cards.push(',');
        }
        cards.push_str(&format!(
            "{{\"visible\":{i},\"token\":{},\"smi\":{},\"name\":{}}}",
            json_str(&g.token),
            g.smi,
            json_str(&g.name)
        ));
    }
    let notes = c.notes.iter().map(|s| json_str(s)).collect::<Vec<_>>().join(",");
    let shares = c.shares.iter().map(|&v| util::g6(v)).collect::<Vec<_>>().join(",");
    let mut out = String::from("{");
    if !arch.is_empty() {
        out.push_str(&format!(
            "\"arch\":{},\"model\":{},\"community_kv\":{},\"quality_flags\":{},\"quality_window\":\"{}\",\"lossy\":{},\"spec\":{},\"max_context\":{},",
            json_str(arch),
            json_str(model_name),
            json_str(community_kv),
            json_str(quality_flags),
            quality_window,
            json_str(lossy),
            spec,
            max_context
        ));
    }
    out.push_str(&format!(
        "\"devices\":{},\"cards\":[{}],\"mode\":{},\"shares\":[{}],\"notes\":[{}],\"warning\":{},\"error\":{},\"visible_count\":{}",
        json_str(&devices),
        cards,
        json_str(gpu_mode_name(c.mode)),
        shares,
        notes,
        json_str(&c.warning),
        json_str(&c.error),
        visible.len()
    ));
    out.push('}');
    out
}

/// The nvidia driver/runtime version for the startup log line, when available.
pub fn cuda_versions() -> Option<(i32, i32)> {
    let lib = dynlib::open_ex("nvcuda.dll", dynlib::LOAD_LIBRARY_SEARCH_SYSTEM32);
    if lib.is_null() {
        return None;
    }
    type CuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
    let f = dynlib::sym::<CuDriverGetVersion>(lib, "cuDriverGetVersion")?;
    let mut v = 0;
    if unsafe { f(&mut v) } != 0 {
        return None;
    }
    Some((v / 1000, (v % 1000) / 10))
}

/// `cudaGetDeviceCount`: the number of CUDA devices visible to the driver.
pub fn cuda_device_count() -> Option<i32> {
    let lib = dynlib::open_ex("nvcuda.dll", dynlib::LOAD_LIBRARY_SEARCH_SYSTEM32);
    if lib.is_null() {
        return None;
    }
    type CuInit = unsafe extern "C" fn(c_uint) -> c_int;
    type CuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> c_int;
    let init = dynlib::sym::<CuInit>(lib, "cuInit")?;
    let count = dynlib::sym::<CuDeviceGetCount>(lib, "cuDeviceGetCount")?;
    if unsafe { init(0) } != 0 {
        return Some(0);
    }
    let mut n = 0;
    if unsafe { count(&mut n) } != 0 {
        return Some(0);
    }
    Some(n)
}

/// `cli::select_gpus`: the card choice, or an exit code. `--gpu-plan` prints the JSON and exits.
pub fn select_gpus(o: &mut crate::options::Options, adapter: Option<&dyn crate::adapters::Adapter>) -> Option<i32> {
    let mut spec = GpuSpec::default();
    let mut mode = GpuMode::One;
    let mut gerr = String::new();
    if !parse_gpu_spec(&o.gpu, &mut spec, &mut gerr) || !parse_gpu_mode(&o.gpu_mode, &mut mode, &mut gerr) {
        if o.gpu_plan {
            let bad = GpuChoice { error: gerr, ..Default::default() };
            println!("{}", gpu_plan_json(&[], &bad, "", "", 1, 0, 0, "", "", ""));
        } else {
            log::error("basalt", &gerr);
        }
        return Some(2);
    }
    let mut known = false;
    let visible = visible_gpus(&mut known);
    let mut choice = choose_gpus(&spec, mode, &o.gpu_share, &visible, known);
    if choice.error.is_empty() {
        if let Some(ad) = adapter {
            choice.error = check_gpu_modes(&choice, &o.model_name, &ad.gpu_modes(), &visible);
        }
    }
    if o.gpu_plan {
        let lossy = o.lossy.iter().map(|f| f.flag.clone()).collect::<Vec<_>>().join(",");
        println!(
            "{}",
            gpu_plan_json(
                &visible,
                &choice,
                &o.arch,
                &o.quality_flags,
                o.quality_window,
                o.plan_spec,
                o.max_context,
                &o.model_name,
                &lossy,
                &o.community_kv
            )
        );
        return Some(if choice.error.is_empty() { 0 } else { 2 });
    }
    if !choice.error.is_empty() {
        log::error("basalt", &choice.error);
        return Some(2);
    }
    for s in &choice.notes {
        log::info("basalt", s);
    }
    if !choice.warning.is_empty() {
        log::warn("basalt", &choice.warning);
    }
    apply_gpus(&visible, &choice.cards);
    let seen = cuda_device_count().unwrap_or(0);
    if seen < choice.cards.len() as i32 {
        let gpu_text = if o.gpu.is_empty() { "0" } else { o.gpu.as_str() };
        log::error("basalt", &format!("gpu {gpu_text}: CUDA sees {seen} of the {} GPUs chosen", choice.cards.len()));
        return Some(2);
    }
    // The cards the load receives; the Rust build has no CUDA model loader yet.
    let (drv_maj, drv_min) = cuda_versions().unwrap_or((0, 0));
    log::info(
        "basalt",
        &format!("system: Windows, CUDA driver {drv_maj}.{drv_min} / runtime {drv_maj}.{drv_min}"),
    );
    let mut line = String::new();
    for (d, &i) in choice.cards.iter().enumerate() {
        let info = if i >= 0 && (i as usize) < visible.len() { visible[i as usize].clone() } else { GpuCard::default() };
        let cname = format!(
            "{}{}",
            if info.name.is_empty() { "GPU".to_string() } else { info.name.clone() },
            if info.smi >= 0 { format!(" (nvidia-smi {})", info.smi) } else { String::new() }
        );
        if d == 0 {
            line = format!("gpus: {cname}");
        }
    }
    if !line.is_empty() {
        log::info("basalt", &line);
    }
    None
}
