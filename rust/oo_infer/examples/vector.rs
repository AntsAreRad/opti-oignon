//! A model that gives vectors, run on the processor: `cargo run --example vector GGML_FOLDER MODEL INPUT.json THREADS`,
//! INPUT a list of texts for an encoder, a list of vectors for a predictor. A tool to compare this engine with another:
//! one JSON line for each.
use oo_infer::{encoder::Encoder, gguf::Gguf, parts::{Means, Nature}, predictor::Predictor, vocab::Vocab};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ggml = oo_ggml::Ggml::open(args[0].as_ref()).expect("ggml");
    let file = std::fs::File::open(&args[1]).expect("a file");
    let size = file.metadata().expect("its size").len();
    let head = Gguf::read(file, size).expect("a header");
    let given = std::fs::read_to_string(&args[2]).expect("the input");
    let threads: u16 = args[3].parse().expect("threads");
    match Nature::of(&head) {
        Some(Nature::Encoder) => {
            let vocab = Vocab::load(&head).expect("a vocabulary");
            let model = Encoder::open(ggml, args[1].as_ref()).expect("an encoder");
            let mut reader = model.reader(Means { threads, bytes: 8 << 30 }).expect("a reader");
            for text in serde_json::from_str::<Vec<String>>(&given).expect("texts") {
                let tokens = vocab.encode(&text, true, false);
                let started = std::time::Instant::now();
                let vector = reader.vector(&tokens).expect("a vector");
                println!("{}", serde_json::json!({"tokens": tokens, "vector": vector, "s": started.elapsed().as_secs_f64()}));
            }
        }
        Some(Nature::Predictor) => {
            let model = Predictor::open(ggml, args[1].as_ref()).expect("a predictor");
            let mut runner = model.runner(Means { threads, bytes: 8 << 30 }).expect("a runner");
            let asked: Vec<Vec<f32>> = serde_json::from_str(&given).expect("vectors");
            let started = std::time::Instant::now();
            let made = model.forward(&mut runner, &asked).expect("vectors");
            eprintln!("{} vectors in {:.6} s", made.len(), started.elapsed().as_secs_f64());
            made.iter().for_each(|one| println!("{}", serde_json::json!(one)));
        }
        other => panic!("a file of nature {other:?}"),
    }
}
