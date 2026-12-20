//! `basalt-rust` — the Rust port of the Basalt engine's command line.
//!
//! Dispatch, flags, logging, `--version`, `--list-flags`, `--gpu-plan`, `serve`, `ui`, and the
//! independent per-model adapters match the C++ `basalt.exe` (`v0.7.2`). `inspect` and `describe`
//! remain as the Rust build's pack-inspection extras.

mod adapters;
mod args;
mod flags;
mod gpu_select;
mod help;
mod log;
mod native_gemma4;
mod native_inkling2;
mod native_qwen4;
mod options;
mod serve_qwen4;
mod platform;
mod registry;
mod runtime_config;
mod subcommands;
mod util;
mod vocab;

use adapters::Adapter;
use basalt_container::{ContainerError, DenseIndex, ExpertsLayout, Hc8Table, ModelFile, PackMeta};
use options::Options;
use registry::PackIdentity;
use std::io::Write;

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let code = run(&argv);
    let _ = std::io::stdout().flush();
    std::process::exit(code);
}

fn run(argv: &[String]) -> i32 {
    // Rust-only extras, kept for the existing inspection tooling.
    if argv.len() >= 2 && argv[1] == "inspect" {
        return match argv.get(2) {
            Some(path) => match inspect(path, argv.iter().any(|a| a == "--verbose" || a == "-v")) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("basalt-rust: {e}");
                    1
                }
            },
            None => {
                eprintln!("usage: basalt-rust inspect <pack.basalt> [-v]");
                1
            }
        };
    }
    if argv.len() >= 2 && argv[1] == "describe" {
        return match argv.get(2) {
            Some(path) => match describe(path) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("basalt-rust: {e}");
                    1
                }
            },
            None => {
                eprintln!("usage: basalt-rust describe <pack.basalt>");
                1
            }
        };
    }

    if argv.len() == 2 && argv[1] == "--version" {
        println!("v{}", help::VERSION);
        return 0;
    }
    if argv.len() == 2 && argv[1] == "--list-flags" {
        print!("{}", help::FLAGS);
        return 0;
    }
    if argv.len() >= 2 && argv[1] == "serve" {
        return subcommands::serve_subcommand(argv);
    }
    if argv.len() >= 2 && (argv[1] == "--ui" || argv[1] == "--UI" || argv[1] == "-ui" || argv[1] == "ui") {
        return subcommands::ui_subcommand(argv);
    }
    run_generate(argv)
}

fn cpp_model_error(e: &ContainerError, path: &str) -> String {
    match e {
        ContainerError::Open { .. } => format!("cannot open {path}"),
        other => other.to_string(),
    }
}

/// `resolve_adapter`: opens the pack, finds the registered adapter for its `general.architecture`,
/// and identifies it. `Ok(None)` only in quiet mode on failure.
fn resolve_adapter(path: &str, quiet: bool) -> Result<Option<(Box<dyn Adapter>, PackIdentity)>, i32> {
    let fail = |msg: String| -> Result<Option<(Box<dyn Adapter>, PackIdentity)>, i32> {
        if quiet {
            Ok(None)
        } else {
            log::error("basalt", &format!("--model: {msg}"));
            Err(2)
        }
    };
    let file = match ModelFile::open_with(path, true) {
        Ok(f) => f,
        Err(e) => return fail(cpp_model_error(&e, path)),
    };
    let meta = match PackMeta::load(&file) {
        Ok(m) => m,
        Err(e) => return fail(cpp_model_error(&e, path)),
    };
    let name = meta
        .json
        .get("gguf_kv")
        .and_then(|kv| kv.get("general.architecture"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let Some(adapter) = adapters::find_adapter(&name) else {
        return fail(adapters::unavailable_architecture(&name));
    };
    let identity = registry::identify_pack(&file, &meta);
    Ok(Some((adapter, identity)))
}

/// The architecture named in the file `--model` gives; empty without one.
fn find_model(argv: &[String], quiet_help: bool) -> Result<Option<(Box<dyn Adapter>, PackIdentity)>, i32> {
    let mut path = String::new();
    let mut saw_help = false;
    let mut i = 1usize;
    while i < argv.len() {
        let a = &argv[i];
        if a == "--model" && i + 1 < argv.len() {
            i += 1;
            path = argv[i].clone();
        } else if a == "--help" || a == "-h" {
            saw_help = true;
        }
        i += 1;
    }
    if path.is_empty() {
        return Ok(None);
    }
    let quiet = saw_help && quiet_help;
    resolve_adapter(&path, quiet)
}

fn fill_adapter_meta(o: &mut Options, adapter: &dyn Adapter, identity: &PackIdentity) {
    o.arch = adapter.arch().to_string();
    o.model_name = if identity.known { identity.model.clone() } else { String::new() };
    o.community_kv = identity.community_kv.clone();
    o.quality_flags = adapter.quality_flags().to_string();
    o.quality_window = adapter.quality_window();
}

fn id_of(entries: &[(String, i64)], name: &str) -> i64 {
    if let Some(star) = name.find('*') {
        let head = &name[..star];
        let tail = &name[star + 1..];
        for (text, v) in entries {
            if text.len() >= head.len() + tail.len() && text.starts_with(head) && text.ends_with(tail) {
                return *v;
            }
        }
        -1
    } else {
        entries.iter().find(|(k, _)| k == name).map(|(_, v)| *v).unwrap_or(-1)
    }
}

/// What the flags left unset: each id is the pack's own token.
fn pack_tokens(adapter: &dyn Adapter, o: &mut Options) {
    let loaded: Result<(ModelFile, PackMeta, Vec<(String, i64)>), String> = (|| {
        let file = ModelFile::open_with(&o.model, true).map_err(|e| cpp_model_error(&e, &o.model))?;
        let _meta = PackMeta::load(&file).map_err(|e| e.to_string())?;
        let entries = vocab::read_vocab(&file)?;
        Ok((file, _meta, entries))
    })();
    let entries = match loaded {
        Ok((_, _, entries)) => entries,
        Err(err) => {
            log::warn(
                "basalt",
                &format!("the pack's vocabulary cannot be read ({err}): no end-of-turn or turn token"),
            );
            return;
        }
    };
    let names = adapter.token_names();
    if o.eos_ids.is_empty() {
        for name in &names.eos {
            let id = id_of(&entries, name);
            if id >= 0 {
                o.eos_ids.push(id);
            }
        }
    }
    if !o.turn_token_given {
        o.turn_token = id_of(&entries, &names.turn);
    }
    if !names.reply_role.is_empty() {
        o.reply_role_token = id_of(&entries, &names.reply_role);
    }
    if !names.system_role.is_empty() {
        o.system_role_token = id_of(&entries, &names.system_role);
    }
    if !o.image_pad_given {
        o.image_pad_id = id_of(&entries, &names.image_pad);
    }
    if !names.video_pad.is_empty() {
        o.video_pad_id = id_of(&entries, &names.video_pad);
    }
}

/// The `cli::start` flow: resolve the model, parse flags into its options, and finish flag work.
fn start(argv: &[String]) -> Result<(Options, Option<Box<dyn Adapter>>), i32> {
    let module_loading_set = platform::env_set("CUDA_MODULE_LOADING");
    if !module_loading_set {
        platform::set_env("CUDA_MODULE_LOADING", "LAZY");
    }
    let resolved = find_model(argv, true)?;
    let (mut adapter, mut identity): (Option<Box<dyn Adapter>>, PackIdentity) = match resolved {
        Some((a, id)) => (Some(a), id),
        None => (None, PackIdentity::default()),
    };

    let mut o = Options::for_arch(adapter.as_deref().map(|a| a.arch()).unwrap_or(""));
    if let Some(ad) = adapter.as_deref() {
        fill_adapter_meta(&mut o, ad, &identity);
    }
    if let Some(code) = args::parse_options(argv, &mut o, adapter.as_deref()) {
        return Err(code);
    }
    if adapter.is_none() && !o.model.is_empty() {
        let Some((a, id)) = resolve_adapter(&o.model, false)? else {
            return Err(2);
        };
        adapter = Some(a);
        identity = id;
        let mut o2 = Options::for_arch(adapter.as_deref().map(|a| a.arch()).unwrap_or(""));
        if let Some(ad) = adapter.as_deref() {
            fill_adapter_meta(&mut o2, ad, &identity);
        }
        if let Some(code) = args::parse_options(argv, &mut o2, adapter.as_deref()) {
            return Err(code);
        }
        o = o2;
    }
    if let Some(ad) = adapter.as_deref() {
        if o.gpu_plan {
            o.plan_spec = ad.planned_spec(&o);
        }
        pack_tokens(ad, &mut o);
        if o.eos_ids.is_empty() && o.generates && !o.gpu_plan && (o.serve || (o.max_new > 0 && o.stop_eos)) {
            log::error("basalt", "this pack names no end-of-text token: give --eos-ids");
            return Err(2);
        }
    }
    if o.serve && o.batch >= 2 && (adapter.is_none() || adapter.as_deref().unwrap().reads_beside(&o)) && !module_loading_set {
        platform::set_env("CUDA_MODULE_LOADING", "EAGER");
    }
    if let Some(ad) = adapter.as_deref() {
        if ad.blas_own_workspaces() && !platform::env_set("CUBLAS_WORKSPACE_CONFIG") {
            platform::set_env("CUBLAS_WORKSPACE_CONFIG", ":16:8");
        }
    }
    Ok((o, adapter))
}

fn run_generate(argv: &[String]) -> i32 {
    // Phase R5: Qwen4-Exp generation runs natively on the Rust SM86 CUDA engine. Other model
    // packages and the `--serve` stdin/stdout protocol (Phase R6) still forward to the reference
    // engine. `BASALT_RUST_NO_NATIVE_QWEN4=1` is an explicit A/B escape hatch back to the bridge,
    // and `BASALT_RUST_NATIVE_CLI_ONLY=1` keeps the Rust-only CLI path for its own tests.
    let model_arch = find_model(argv, true)
        .ok()
        .flatten()
        .map(|(a, _)| a.arch().to_string())
        .unwrap_or_default();
    let is_serve = argv.iter().any(|a| a == "--serve");
    // Phase R7: native generation for qwen4exp, gemma4 and inkling2. Serve is native for
    // qwen4exp (R6); gemma4/inkling2 serve still forwards to the reference engine.
    let native_model = std::env::var_os("BASALT_RUST_NO_NATIVE_QWEN4").is_none()
        && match model_arch.as_str() {
            "qwen4exp" => true,
            "gemma4" | "inkling2" => !is_serve,
            _ => false,
        };
    if !native_model
        && std::env::var_os("BASALT_RUST_NATIVE_CLI_ONLY").is_none()
        && std::env::var_os("BASALT_RUST_NO_BRIDGE").is_none()
    {
        if let Some(engine) = platform::find_reference_engine() {
            return subcommands::exec_reference(&engine, &argv[1..]);
        }
    }
    let (mut o, adapter) = match start(argv) {
        Ok(v) => v,
        Err(code) => return code,
    };
    if let Some(code) = gpu_select::select_gpus(&mut o, adapter.as_deref()) {
        return code;
    }
    if o.model.is_empty() {
        log::error("basalt generate", "--model FILE.basalt is required");
        help::usage();
        return 2;
    }
    let Some(ad) = adapter.as_deref() else {
        log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    };
    if ad.arch() == "qwen4exp" {
        if o.serve {
            return serve_qwen4::serve_qwen4(&o);
        }
        return native_qwen4::generate_qwen4(&o);
    }
    if ad.arch() == "gemma4" {
        return native_gemma4::generate_gemma4(&o);
    }
    if ad.arch() == "inkling2" {
        return native_inkling2::generate_inkling2(&o);
    }
    // The CLI layer is ported; other model execution kernels are not yet.
    log::error(
        "basalt generate",
        &format!(
            "inference for architecture '{}' is not yet implemented in basalt-rust (flags and GPU selection validated)",
            ad.arch()
        ),
    );
    1
}

// ---- Rust-only pack inspection extras (kept from Phase 0) ----

/// The bytes a value takes, in the unit a human reads model files in.
fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn inspect(path: &str, verbose: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mf = ModelFile::open_with(path, true)?;

    println!("pack      {}", mf.path().display());
    println!("bytes     {} ({:.2} GiB)", mf.pack_bytes(), gib(mf.pack_bytes()));
    if mf.part_paths().len() > 1 {
        println!("parts     {}", mf.part_paths().len());
    }
    println!("sections  {}", mf.sections().len());
    println!();
    if mf.part_paths().len() > 1 {
        println!("{:<24} {:>4} {:>16} {:>16}  {:>8}", "section", "part", "offset", "bytes", "share");
        for s in mf.sections() {
            println!(
                "{:<24} {:>4} {:>16} {:>16}  {:>7.1}%",
                s.name,
                s.part,
                s.offset,
                s.bytes,
                s.bytes as f64 / mf.pack_bytes() as f64 * 100.0
            );
        }
    } else {
        println!("{:<24} {:>16} {:>16}  {:>8}", "section", "offset", "bytes", "share");
        for s in mf.sections() {
            println!(
                "{:<24} {:>16} {:>16}  {:>7.1}%",
                s.name,
                s.offset,
                s.bytes,
                s.bytes as f64 / mf.pack_bytes() as f64 * 100.0
            );
        }
    }

    let meta = PackMeta::load(&mf)?;
    println!();
    println!("name      {}", meta.name().unwrap_or("(none)"));
    println!("format    {} v{}", meta.format().unwrap_or("?"), meta.version().unwrap_or(0));
    println!("arch      {}", meta.arch().unwrap_or("(none)"));
    println!("license   {}", meta.license().unwrap_or("(none)"));
    println!("kv keys   {}", meta.gguf.kv.len());
    println!("tensors   {}", meta.gguf.tensors.len());

    if let Some(arch) = meta.arch() {
        println!();
        println!("geometry ({}.*)", arch);
        let keys = [
            ("block_count", "layers"),
            ("embedding_length", "hidden"),
            ("attention.head_count", "q heads"),
            ("attention.head_count_kv", "kv heads"),
            ("attention.key_length", "head dim"),
            ("expert_count", "experts"),
            ("expert_used_count", "top-k"),
            ("expert_feed_forward_length", "expert width"),
            ("context_length", "context"),
        ];
        for (k, label) in keys {
            if let Some(v) = meta.kv_i64(&format!("{arch}.{k}")) {
                println!("  {label:<14} {v}");
            }
        }
    }

    if mf.find("dense.index").is_some() {
        let text = std::str::from_utf8(mf.section_bytes("dense.index")?)?;
        let idx = DenseIndex::parse(text, "dense.index")?;
        println!();
        println!("dense index");
        println!("  tensors      {}", idx.rows.len());
        println!("  align        {}", idx.align);
        println!("  pool bytes   {} ({:.2} GiB)", idx.pool, gib(idx.pool));
        let quantized = idx.rows.iter().filter(|r| r.quantized()).count();
        println!("  quantized    {quantized}");
        let unquantized = idx.rows.len() - quantized;
        println!("  plain        {unquantized}");
        let source: u64 = idx.rows.iter().map(|r| r.src_bytes).sum();
        println!("  source bytes {} ({:.2} GiB)", source, gib(source));
        if verbose {
            println!();
            for r in &idx.rows {
                println!(
                    "  {:<44} kind={:?} ne0={} ne1={} bits={} src={} dst={}",
                    r.name, r.kind, r.ne0, r.ne1, r.code_bits, r.src_bytes, r.dst_bytes
                );
            }
        }
    }

    if mf.find("experts.layout").is_some() {
        let text = std::str::from_utf8(mf.section_bytes("experts.layout")?)?;
        let lay = ExpertsLayout::parse(text, "experts.layout")?;
        let section_bytes = mf.find("experts").map(|s| s.bytes).unwrap_or(0);
        println!();
        println!("experts");
        println!("  layout       v{}", lay.version);
        println!("  per layer    {}", lay.n_expert);
        println!("  layers       {}", lay.layers.len());
        println!("  blob bytes   {} ({:.2} MiB)", lay.max_blob(), lay.max_blob() as f64 / 1048576.0);
        println!("  section      {} ({:.2} GiB)", section_bytes, gib(section_bytes));
        if let Some(total) = lay.total_bytes {
            println!("  stated total {} ({:.2} GiB)", total, gib(total));
        }
        if let Some(l0) = lay.layer(0) {
            println!("  layer 0      gu={} down={} up={}", l0.gu_type, l0.down_type, l0.up_type);
        }
        let computed = lay.total;
        if computed != section_bytes {
            println!(
                "  NOTE         layer totals = {computed}, section holds {section_bytes} \
                 (difference {})",
                section_bytes as i64 - computed as i64
            );
        }
    }

    let hc8 = Hc8Table::load(&mf)?;
    if !hc8.entries.is_empty() {
        println!();
        println!("hc8");
        println!("  entries      {}", hc8.entries.len());
        println!("  mtp entries  {}", hc8.mtp_entries().count());
    }
    let hc_fp8 = meta.hc_fp8(&mf)?;
    if !hc_fp8.entries.is_empty() {
        println!();
        println!("hc_fp8");
        println!("  entries      {}", hc_fp8.entries.len());
        if let Some(e) = hc_fp8.entries.first() {
            println!("  first        {} [{}x{}]", e.name, e.rows, e.cols);
        }
    }

    Ok(())
}

fn describe(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mf = ModelFile::open_with(path, true)?;
    let meta = PackMeta::load(&mf)?;
    let arch = meta.arch().unwrap_or("(none)");
    match arch {
        "qwen4exp" => {
            let loaded = basalt_model_qwen4exp::LoadedPack::open(&mf).map_err(|e| format!("{path}: {e}"))?;
            let g = &loaded.geometry;
            let shape = loaded.shape_index.and_then(|i| basalt_model_qwen4exp::K_SHAPES.get(i));
            println!("arch          qwen4exp");
            println!("layers        {} ({} QSA / {} GDN)", g.n_layers, g.n_qsa_layers(), g.n_gdn_layers());
            println!("hidden        {}", g.n_embd);
            println!(
                "shape         {}",
                shape
                    .map(|s| format!("({}, {}, {}, {}, {}, {})", s.embd, s.heads, s.gdn_v, s.idx_dim, s.ff, s.lr))
                    .unwrap_or_else(|| "(dense, own width)".into())
            );
            println!(
                "experts       {} routed, top-{}, width {} ({})",
                g.n_expert,
                g.n_expert_used,
                g.n_ff,
                if g.dense() { "dense" } else { "MoE" }
            );
            println!(
                "gdn           state {} k-heads {} v-heads {} conv {}",
                g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads, g.ssm_d_conv
            );
            println!(
                "qsa           heads {} kv {} dim {} rot {}",
                g.n_head, g.n_head_kv, g.head_dim, g.n_rot
            );
            println!("ple           layer {} dim {} eos {}", g.ple_layer, g.ple_dim, g.ple_eos);
            println!("weights       {} dense-index rows", loaded.weights.len());
            println!("layout        ok");
            Ok(())
        }
        other => Err(format!(
            "{path}: architecture is '{other}', this build has a model package only for 'qwen4exp'"
        )
        .into()),
    }
}


