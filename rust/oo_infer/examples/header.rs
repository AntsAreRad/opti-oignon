//! What GGUF files say of themselves, one fact a line: `cargo run --example header FILE...`. A tool to compare this
//! reader with another: each value is given by its type, its count and a digest of its bytes.
use oo_infer::gguf::{Gguf, Number, Value};
use std::path::Path;

/// The bytes as words of eight, each times an odd number of its own place, summed.
fn digest(parts: impl IntoIterator<Item = u8>) -> String {
    let mut bytes: Vec<u8> = parts.into_iter().collect();
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    let words = bytes.chunks_exact(8).map(|word| u64::from_le_bytes(word.try_into().expect("eight bytes")));
    let sum = words.zip(0u64..).fold(0u64, |held, (word, at)| {
        held.wrapping_add((word ^ (word >> 29)).wrapping_mul((2 * at + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
    });
    format!("{sum:016x}")
}

fn main() {
    for name in std::env::args().skip(1) {
        let file = match Gguf::open(Path::new(&name)) {
            Ok(file) => file,
            Err(why) => {
                println!("file\t{name}\trefused\t{}", why.reason.name());
                continue;
            }
        };
        println!("file\t{name}\t{}\t{}\t{}\t{}", file.version, file.alignment, file.pairs.len(), file.tensors.len());
        for (key, value) in &file.pairs {
            let said = match value {
                Value::One(_, Number::Whole(given)) => format!("whole\t{given}"),
                Value::One(_, Number::Real(given)) => format!("real\t{:016x}", given.to_bits()),
                Value::One(_, Number::Truth(given)) => format!("truth\t{given}"),
                Value::Text(bytes) => format!("text\t{}\t{}", bytes.len(), digest(bytes.iter().copied())),
                Value::Texts(texts) => format!(
                    "texts\t{}\t{}",
                    texts.len(),
                    digest(texts.iter().flat_map(|text| (text.len() as u64).to_le_bytes().into_iter().chain(text.iter().copied())))
                ),
                Value::Numbers(given) => {
                    let bits = given.iter().flat_map(|number| match number {
                        Number::Whole(given) => (given as i64).to_le_bytes(),
                        Number::Real(given) => given.to_bits().to_le_bytes(),
                        Number::Truth(given) => i64::from(given).to_le_bytes(),
                    });
                    format!("numbers\t{}\t{}", given.len(), digest(bits))
                }
            };
            println!("pair\t{key}\t{said}");
        }
        for tensor in &file.tensors {
            println!("tensor\t{}\t{:?}\t{}\t{}\t{}", tensor.name, tensor.dims, tensor.layout.name, tensor.at, tensor.bytes);
        }
    }
}
