//! A model run on the processor: `cargo run --example write GGML_FOLDER MODEL TEXTS.json COUNT THREADS`, TEXTS a list of
//! lists of tokens. A tool to compare this engine with another: for each text one JSON line, the tokens written with no
//! chance and, at each step, the twenty most awaited with the logarithm of their share.
use oo_infer::parts::Means;
use oo_infer::writer::{Want, Writer};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ggml = oo_ggml::Ggml::open(args[0].as_ref()).expect("ggml");
    let model = Writer::open(ggml, args[1].as_ref()).expect("a model");
    let texts: Vec<Vec<u32>> = serde_json::from_str(&std::fs::read_to_string(&args[2]).expect("the texts")).expect("lists of tokens");
    let (count, threads): (usize, u16) = (args[3].parse().expect("a count"), args[4].parse().expect("threads"));
    for text in texts {
        let mut session = model.session(text.len() + count, Means { threads, bytes: 8 << 30 }).expect("a session");
        let started = std::time::Instant::now();
        let mut next = session.read(&text, Want::Last).expect("the text is read");
        let read = started.elapsed().as_secs_f64();
        let (mut written, mut steps) = (Vec::new(), Vec::new());
        for at in 0..count {
            let most = next.iter().copied().fold(f32::MIN, f32::max);
            let total = next.iter().map(|&one| f64::from(one - most).exp()).sum::<f64>().ln();
            let mut order: Vec<u32> = (0..next.len() as u32).collect();
            order.select_nth_unstable_by(20, |&a, &b| next[b as usize].total_cmp(&next[a as usize]));
            order.truncate(20);
            order.sort_by(|&a, &b| next[b as usize].total_cmp(&next[a as usize]).then(a.cmp(&b)));
            steps.push(order.iter().map(|&word| (word, f64::from(next[word as usize] - most) - total)).collect::<Vec<_>>());
            written.push(order[0]);
            if at + 1 < count {
                next = session.read(&order[..1], Want::Last).expect("a word is read");
            }
        }
        println!("{}", serde_json::json!({"written": written, "steps": steps, "read_s": read, "all_s": started.elapsed().as_secs_f64()}));
    }
}
