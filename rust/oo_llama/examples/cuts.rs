//! `cuts LIBRARIES MODEL THREADS TEXT CUT...`: the eight first words after a text, and how likely each was, when the text is
//! read whole but for its last CUT words, then the rest. Two engines that read a text in the same parts say the same.
use std::fs::File;
use std::path::Path;

use oo_ggml::Ggml;
use oo_llama::{Any, Llama, Place, Want};

fn main() {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let [libraries, model, threads, text, cuts @ ..] = &given[..] else { panic!("LIBRARIES MODEL THREADS TEXT CUT...") };
    let ggml: &'static Ggml = Box::leak(Box::new(Ggml::open(Path::new(libraries)).unwrap()));
    let llama: &'static Llama = Box::leak(Box::new(Llama::open(ggml).unwrap()));
    let any = Any::open(llama, &File::open(model).unwrap(), Place::default()).unwrap();
    let words = any.cut(text, false, true).unwrap();
    for cut in cuts.iter().map(|cut| cut.parse::<usize>().unwrap()) {
        let mut session = any.session(2048, threads.parse().unwrap()).unwrap();
        let first = words.len() - cut.min(words.len() - 1);
        let mut next = session.read(&words[..first], Want::Last).unwrap();
        if cut > 0 {
            next = session.read(&words[first..], Want::Last).unwrap();
        }
        let mut said = Vec::new();
        for _ in 0..8 {
            let most = next.iter().copied().fold(f32::MIN, f32::max);
            let all: f64 = next.iter().map(|one| f64::from(one - most).exp()).sum();
            let word = next.iter().position(|one| *one == most).unwrap() as u32;
            said.push(format!("{:?} {:.4}", String::from_utf8_lossy(&any.letters(word, false)), -all.ln()));
            next = session.read(&[word], Want::Last).unwrap();
        }
        println!("last {cut} apart: {}", said.join(", "));
    }
}
