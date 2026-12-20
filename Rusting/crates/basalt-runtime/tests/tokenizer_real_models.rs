use basalt_runtime::tokenizer::Tokenizer;

fn check(path: &str, cases: &[(&str, &[i64])]) {
    if !std::path::Path::new(path).exists() {
        eprintln!("skip missing {path}");
        return;
    }
    let mut tk = Tokenizer::from_pack(path).expect("load tokenizer");
    for (i, (text, want)) in cases.iter().enumerate() {
        let got = tk.encode_text(text).unwrap_or_else(|e| panic!("case {i}: {e}"));
        assert_eq!(&got[..], *want, "case {i} {text:?}: got {got:?}");
    }
}

#[test]
#[ignore]
fn real_model_tokenizers_match_python() {
    let gemma = r"C:\AI\Model\basalt\Gemma-4-Basalt\Gemma-4-26B-A4B-it-NVFP4-F8.basalt";
    check(gemma, &[
        ("Hello, world!", &[9259, 236764, 1902, 236888]),
        ("The quick brown fox jumps over the lazy dog.", &[818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761]),
        ("Halo dunia! Apa kabar?", &[65112, 46887, 236888, 68095, 111108, 236881]),
        ("  leading and trailing  ", &[138, 26016, 532, 45330, 138]),
        ("1234567890", &[236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828, 236819, 236771]),
        ("<|turn>model\nHalo<turn|>", &[105, 4368, 107, 65112, 106]),
    ]);
    let inkling = r"C:\AI\Model\basalt\Inkling-2-Mini-Basalt\Inkling-2-Mini-NVFP4-MX8.basalt";
    check(inkling, &[
        ("Hello, world!", &[32269, 11, 150770, 0]),
        ("The quick brown fox jumps over the lazy dog.", &[371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13]),
        ("Halo dunia! Apa kabar?", &[54304, 174872, 0, 179199, 177537, 30]),
        ("  leading and trailing  ", &[220, 154384, 149880, 162610, 279, 149859]),
        ("1234567890", &[70904, 81554, 91927, 15]),
        ("<|turn>model\nHalo<turn|>", &[27, 91, 896, 29, 1119, 198, 54304, 27, 896, 91, 29]),
    ]);
}
