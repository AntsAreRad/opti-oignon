//! What this crate makes of texts, one line a text and way: `cargo run --example tokens TEXTS.json MODEL`. A tool to
//! compare it with llama.cpp's own library: each line is a count of tokens and the CRC-32 of them.
use oo_infer::{gguf::Gguf, vocab::Vocab};
use std::path::Path;

fn crc(bytes: impl IntoIterator<Item = u8>, held: u32) -> u32 {
    !bytes.into_iter().fold(!held, |held, byte| {
        (0..8).fold(held ^ u32::from(byte), |held, _| if held & 1 == 1 { held >> 1 ^ 0xedb8_8320 } else { held >> 1 })
    })
}

/// The strings of a JSON list written in ASCII.
fn strings(raw: &str) -> Vec<String> {
    let (mut out, mut units, mut inside) = (Vec::new(), Vec::new(), false);
    let mut raw = raw.chars();
    while let Some(one) = raw.next() {
        match one {
            '"' if inside => {
                out.push(String::from_utf16(&units).expect("text"));
                units.clear();
                inside = false;
            }
            '"' => inside = true,
            '\\' => match raw.next().expect("an escape") {
                'u' => units.push(u16::from_str_radix(&raw.by_ref().take(4).collect::<String>(), 16).expect("four digits")),
                'n' => units.push(10),
                't' => units.push(9),
                'r' => units.push(13),
                'b' => units.push(8),
                'f' => units.push(12),
                other => units.push(other as u16),
            },
            _ if inside => units.push(one as u16),
            _ => {}
        }
    }
    out
}

fn main() {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let texts = strings(&std::fs::read_to_string(&given[0]).expect("the texts"));
    let file = Gguf::open(Path::new(&given[1])).expect("a model file");
    let began = std::time::Instant::now();
    let vocab = match Vocab::load(&file) {
        Ok(vocab) => vocab,
        Err(why) => return println!("unfit {why}"),
    };
    let loaded = began.elapsed();
    let began = std::time::Instant::now();
    for (framed, parsed) in [(true, true), (false, false)] {
        for text in &texts {
            let ids = vocab.encode(text, framed, parsed);
            println!("{} {:08x}", ids.len(), crc(ids.iter().flat_map(|id| id.to_le_bytes()), 0));
        }
    }
    eprintln!("loaded in {loaded:?}, {} texts twice in {:?}", texts.len(), began.elapsed());
    println!("ends {}", vocab.stops().iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    let pieces = |control| (0..vocab.len() as u32).fold(0, |held, id| crc(vocab.piece(id, control).iter().copied().chain([0xff]), held));
    println!("pieces {:08x} {:08x}", pieces(true), pieces(false));
    let shown = |id: Option<u32>| id.map_or(-1, i64::from);
    println!("bos {} eos {}", shown(vocab.start()), shown(vocab.end()));
}
