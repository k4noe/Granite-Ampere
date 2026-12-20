//! Order-preserving reader for a pack's `tokenizer/vocab.json`, used by `pack_tokens` to resolve
//! wildcard special-token names in member order (the same order the C++ JSON reader keeps).

use basalt_container::ModelFile;

type Entries = Vec<(String, i64)>;

struct Parser<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.p < self.b.len() && matches!(self.b[self.p], b' ' | b'\t' | b'\n' | b'\r') {
            self.p += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.p).copied()
    }
    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.p += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(format!("json: expected '{c}' at byte {}", self.p))
        }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        if self.p + 4 > self.b.len() {
            return Err("json: short \\u escape".into());
        }
        let s = std::str::from_utf8(&self.b[self.p..self.p + 4]).map_err(|_| "json: bad \\u escape".to_string())?;
        let v = u32::from_str_radix(s, 16).map_err(|_| format!("json: bad \\u escape at byte {}", self.p))?;
        self.p += 4;
        Ok(v)
    }
    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.p < self.b.len() {
            let c = self.b[self.p];
            self.p += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.p >= self.b.len() {
                        return Err("json: unterminated escape".into());
                    }
                    let e = self.b[self.p];
                    self.p += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) {
                                if self.p + 2 <= self.b.len() && self.b[self.p] == b'\\' && self.b[self.p + 1] == b'u' {
                                    self.p += 2;
                                    let lo = self.hex4()?;
                                    let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF);
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                            }
                        }
                        _ => return Err(format!("json: bad escape at byte {}", self.p - 1)),
                    }
                }
                other if other < 0x20 => return Err(format!("json: control character at byte {}", self.p - 1)),
                other => {
                    // Copy the raw UTF-8 bytes of this character.
                    let start = self.p - 1;
                    let need = if other < 0x80 {
                        1
                    } else if other >> 5 == 0b110 {
                        2
                    } else if other >> 4 == 0b1110 {
                        3
                    } else {
                        4
                    };
                    let end = start + need;
                    if end > self.b.len() {
                        return Err("json: truncated UTF-8".into());
                    }
                    match std::str::from_utf8(&self.b[start..end]) {
                        Ok(s) => {
                            out.push_str(s);
                            self.p = end;
                        }
                        Err(_) => return Err(format!("json: bad UTF-8 at byte {start}")),
                    }
                }
            }
        }
        Err("json: unterminated string".into())
    }
    fn value(&mut self) -> Result<i64, String> {
        self.ws();
        match self.peek() {
            Some(b'"') => {
                self.string()?;
                Ok(0)
            }
            Some(b't') => {
                if self.b[self.p..].starts_with(b"true") { self.p += 4; Ok(0) } else { Err("json: bad token".into()) }
            }
            Some(b'f') => {
                if self.b[self.p..].starts_with(b"false") { self.p += 5; Ok(0) } else { Err("json: bad token".into()) }
            }
            Some(b'n') => {
                if self.b[self.p..].starts_with(b"null") { self.p += 4; Ok(0) } else { Err("json: bad token".into()) }
            }
            Some(b'[') => {
                self.p += 1;
                self.ws();
                if !self.eat(b']') {
                    loop {
                        self.value()?;
                        self.ws();
                        if self.eat(b']') {
                            break;
                        }
                        self.expect(b',')?;
                    }
                }
                Ok(0)
            }
            Some(b'{') => {
                self.p += 1;
                self.ws();
                if !self.eat(b'}') {
                    loop {
                        self.ws();
                        self.string()?;
                        self.ws();
                        self.expect(b':')?;
                        self.value()?;
                        self.ws();
                        if self.eat(b'}') {
                            break;
                        }
                        self.expect(b',')?;
                    }
                }
                Ok(0)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => {
                let start = self.p;
                if self.eat(b'-') {}
                while let Some(d) = self.peek() {
                    if d.is_ascii_digit() || d == b'.' || d == b'e' || d == b'E' || d == b'+' || d == b'-' {
                        self.p += 1;
                    } else {
                        break;
                    }
                }
                let text = std::str::from_utf8(&self.b[start..self.p]).map_err(|_| "json: bad number".to_string())?;
                let v = if let Ok(u) = text.parse::<u64>() {
                    u as i64
                } else if let Ok(i) = text.parse::<i64>() {
                    i
                } else {
                    // float or out of range: C++ u64() of a float is its integer part
                    text.parse::<f64>().map(|f| f as i64).unwrap_or(0)
                };
                Ok(v)
            }
            _ => Err(format!("json: unexpected byte at {}", self.p)),
        }
    }
}

/// Reads `tokenizer/vocab.json` from the pack, preserving member order.
pub fn read_vocab(mf: &ModelFile) -> Result<Entries, String> {
    let raw = mf
        .section_bytes("tokenizer/vocab.json")
        .map_err(|e| e.to_string())?;
    let mut p = Parser { b: raw, p: 0 };
    p.ws();
    p.expect(b'{')?;
    let mut out = Vec::new();
    p.ws();
    if !p.eat(b'}') {
        loop {
            p.ws();
            let key = p.string()?;
            p.ws();
            p.expect(b':')?;
            let v = p.value()?;
            out.push((key, v));
            p.ws();
            if p.eat(b'}') {
                break;
            }
            p.expect(b',')?;
        }
    }
    p.ws();
    if p.p != p.b.len() {
        return Err(format!("json: trailing data at byte {}", p.p));
    }
    Ok(out)
}
