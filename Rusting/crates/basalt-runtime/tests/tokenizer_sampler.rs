//! Phase R3 tokenizer/output-assembly parity tests.

use basalt_runtime::{OutputAssembler, TokenEvent, Tokenizer};
use serde_json::Value;

const SYNTHETIC_FIXTURE: &str = include_str!("data/tokenizer_synthetic.json");
const REAL_CASES_FIXTURE: &str = include_str!("data/tokenizer_qwen4_real_cases.json");
const REAL_PACK: &str = r"C:\AI\Model\basalt\Qwen4-35B-A3B-Basalt\Qwen4-35B-A3B-NVFP4.basalt";

fn synthetic_tokenizer() -> Tokenizer {
    let v: Value = serde_json::from_str(SYNTHETIC_FIXTURE).unwrap();
    let vocab_json = serde_json::to_string(&v["vocab"]).unwrap();
    let merges: Vec<String> = v["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect();
    let types_json = serde_json::to_string(&v["types"]).unwrap();
    Tokenizer::load(&vocab_json, &merges.join("\n"), &types_json).unwrap()
}

#[test]
fn synthetic_tokenizer_matches_python_reference() {
    let mut tk = synthetic_tokenizer();
    let v: Value = serde_json::from_str(SYNTHETIC_FIXTURE).unwrap();
    let cases = v["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for (n, c) in cases.iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let parse_special = c["parse_special"].as_bool().unwrap();
        let expected: Vec<i64> = c["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let got: Vec<i64> = tk
            .encode(text, parse_special, &[], &[])
            .unwrap_or_else(|e| panic!("case {n}: {e}"))
            .into_iter()
            .map(|i| i as i64)
            .collect();
        assert_eq!(got, expected, "case {n} text={text:?} parse_special={parse_special}");
        assert_eq!(tk.decode(&got), text, "round-trip case {n} text={text:?}");
    }
}

#[test]
fn real_qwen4_pack_tokenizer_matches_python_reference() {
    let path = std::path::Path::new(REAL_PACK);
    if !path.is_file() {
        return; // pack not present on this machine; synthetic fixture still covers the algorithm
    }
    let mut tk = Tokenizer::from_pack(path).expect("load real pack tokenizer");
    let cases: Value = serde_json::from_str(REAL_CASES_FIXTURE).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(!cases.is_empty());
    for (n, c) in cases.iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        let parse_special = c["parse_special"].as_bool().unwrap();
        let expected: Vec<i64> = c["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let got: Vec<i64> = tk
            .encode(text, parse_special, &[], &[])
            .unwrap_or_else(|e| panic!("real case {n}: {e}"))
            .into_iter()
            .map(|i| i as i64)
            .collect();
        assert_eq!(got, expected, "real case {n} text={text:?} parse_special={parse_special}");
        assert_eq!(tk.decode(&got), text, "real round-trip {n}");
    }
}

#[test]
fn output_assembler_decodes_text_and_stops_on_eos() {
    // synthetic tokenizer has tokens for ASCII letters; encode a piece and decode through assembler
    let mut tk = synthetic_tokenizer();
    let ids = tk.encode("Hello", true, &[], &[]).unwrap();
    let mut asm = OutputAssembler::new(true, &[1]);
    let mut all = String::new();
    let mut last_event = None;
    for id in ids {
        let chunk = asm.push(&tk, id as u32);
        all.push_str(&chunk.delta);
        last_event = Some(chunk.event);
        assert!(!chunk.stopped);
    }
    assert_eq!(all, "Hello");
    assert!(matches!(last_event, Some(TokenEvent::Token { .. })));
    let stop = asm.push(&tk, 1);
    assert!(stop.stopped);
    assert!(matches!(stop.event, TokenEvent::Done { generated: Some(_), reason: Some(_) }));
    let done = asm.finish("length");
    assert!(matches!(done, TokenEvent::Done { reason: Some(r), .. } if r == "length"));
}
