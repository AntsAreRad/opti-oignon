//! Contracts of a model run on ggml, on small ones made by hand.
//!
//!  * WR1 -- the numbers of the next word are those of the formulas, written here a second time without ggml.
//!  * WR2 -- however a text is cut, and whatever was read then forgotten, its numbers are the same.
//!  * WR3 -- a file whose tensors are not those its own numbers call for is refused, and so is what is not known.
//!  * WR4 -- a word that is none, or one too many, is refused, and what was read stays.
//!
//! They run on the ggml that Ollama ships, and say so where there is none.
use std::path::PathBuf;

use oo_ggml::Ggml;
use oo_infer::parts::Means;
use oo_infer::writer::{Want, Writer};

mod made;
#[path = "made/small.rs"]
mod small;
use made::{on, chances, far, ggml, text, Made, Tensors};

const WORDS: usize = 40;
const WIDTH: usize = 24;
const HEADS: usize = 4;
const SHARED: usize = 2;
const HEAD: usize = 8;
const INNER: usize = 20;
const LAYERS: usize = 2;
const LEAST: f32 = 1e-6;
const BASE: f32 = 10_000.0;

/// A small model: its tensors by name, rows of numbers with their width.
#[derive(Clone)]
struct Small {
    tensors: Tensors,
    wholes: Vec<(&'static str, u32)>,
    reals: Vec<(&'static str, f32)>,
    family: &'static str,
}

impl Small {
    fn new(own_out: bool) -> Small {
        let mut chance = chances();
        let mut tensors = Vec::new();
        let mut put = |name: String, width: usize, rows: usize| tensors.push((name, width, (0..width * rows).map(|_| chance()).collect()));
        put("token_embd.weight".into(), WIDTH, WORDS);
        put("output_norm.weight".into(), WIDTH, 1);
        if own_out {
            put("output.weight".into(), WIDTH, WORDS);
        }
        for at in 0..LAYERS {
            for (part, width, rows) in [
                ("attn_norm", WIDTH, 1), ("attn_q", WIDTH, HEAD * HEADS), ("attn_k", WIDTH, HEAD * SHARED), ("attn_v", WIDTH, HEAD * SHARED), ("attn_q_norm", HEAD, 1),
                ("attn_k_norm", HEAD, 1), ("attn_output", HEAD * HEADS, WIDTH), ("ffn_norm", WIDTH, 1), ("ffn_gate", WIDTH, INNER), ("ffn_up", WIDTH, INNER), ("ffn_down", INNER, WIDTH),
            ] {
                put(format!("blk.{at}.{part}.weight"), width, rows);
            }
        }
        let wholes = vec![
            ("block_count", LAYERS), ("context_length", 4096), ("embedding_length", WIDTH), ("feed_forward_length", INNER), ("attention.head_count", HEADS),
            ("attention.head_count_kv", SHARED), ("attention.key_length", HEAD), ("attention.value_length", HEAD),
        ];
        let reals = vec![("rope.freq_base", BASE), ("attention.layer_norm_rms_epsilon", LEAST)];
        Small { tensors, wholes: wholes.into_iter().map(|(key, whole)| (key, whole as u32)).collect(), reals, family: "qwen3" }
    }

    fn file(&self, kind: u32) -> PathBuf {
        let mut made = Made::new().with("general.architecture", 8, &text(self.family.as_bytes()));
        for (key, whole) in &self.wholes {
            made = made.with(&format!("qwen3.{key}"), 4, &whole.to_le_bytes());
        }
        for (key, real) in &self.reals {
            made = made.with(&format!("qwen3.{key}"), 6, &real.to_le_bytes());
        }
        // A level in half numbers is no level here.
        made.model(&self.tensors, |name| if name.contains("norm") { kind } else { 0 })
    }

    fn open(&self, ggml: &'static Ggml) -> Result<Writer, String> {
        let path = self.file(0);
        let model = Writer::open(ggml, &path);
        std::fs::remove_file(path).unwrap();
        model.map_err(|why| why.0)
    }

    fn rows(&self, name: &str) -> Vec<&[f32]> {
        let (_, width, numbers) = self.tensors.iter().find(|tensor| tensor.0 == name).unwrap();
        numbers.chunks(*width).collect()
    }

    /// The numbers of the word after each of these, by the formulas alone.
    fn formula(&self, words: &[usize]) -> Vec<Vec<f32>> {
        let through = |name: &str, x: &[f32]| -> Vec<f32> { self.rows(name).iter().map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect() };
        let level = |name: &str, x: &[f32]| -> Vec<f32> {
            let mean = (x.iter().map(|one| one * one).sum::<f32>() / x.len() as f32 + LEAST).sqrt();
            x.iter().zip(self.rows(name)[0]).map(|(one, by)| one / mean * by).collect()
        };
        let turn = |x: &[f32], place: usize| -> Vec<f32> {
            let mut out = x.to_vec();
            for pair in 0..HEAD / 2 {
                let angle = place as f32 / BASE.powf(2.0 * pair as f32 / HEAD as f32);
                let (a, b) = (x[pair], x[pair + HEAD / 2]);
                (out[pair], out[pair + HEAD / 2]) = (a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos());
            }
            out
        };
        let table = self.rows("token_embd.weight");
        let mut text: Vec<Vec<f32>> = words.iter().map(|&word| table[word].to_vec()).collect();
        for layer in 0..LAYERS {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            let input: Vec<Vec<f32>> = text.iter().map(|x| level(&name("attn_norm"), x)).collect();
            let heads = |part: &str, by: Option<&str>| -> Vec<Vec<Vec<f32>>> {
                let cut = |(place, x): (usize, &Vec<f32>)| {
                    let all = through(&name(part), x);
                    all.chunks(HEAD).map(|head| by.map_or(head.to_vec(), |by| turn(&level(&name(by), head), place))).collect()
                };
                input.iter().enumerate().map(cut).collect()
            };
            let (asks, keys, values) = (heads("attn_q", Some("attn_q_norm")), heads("attn_k", Some("attn_k_norm")), heads("attn_v", None));
            for place in 0..words.len() {
                let mut seen = Vec::new();
                for head in 0..HEADS {
                    let own = head / (HEADS / SHARED);
                    let share: Vec<f32> = (0..=place).map(|other| {
                        let dot: f32 = asks[place][head].iter().zip(&keys[other][own]).map(|(a, b)| a * b).sum();
                        (dot / (HEAD as f32).sqrt()).exp()
                    }).collect();
                    let total: f32 = share.iter().sum();
                    seen.extend((0..HEAD).map(|at| (0..=place).map(|other| share[other] / total * values[other][own][at]).sum::<f32>()));
                }
                let looked = through(&name("attn_output"), &seen);
                text[place].iter_mut().zip(looked).for_each(|(one, more)| *one += more);
                let input = level(&name("ffn_norm"), &text[place]);
                let gate = through(&name("ffn_gate"), &input);
                let inner: Vec<f32> = gate.iter().zip(through(&name("ffn_up"), &input)).map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up).collect();
                text[place].iter_mut().zip(through(&name("ffn_down"), &inner)).for_each(|(one, more)| *one += more);
            }
        }
        let out = if self.tensors.iter().any(|tensor| tensor.0 == "output.weight") { "output.weight" } else { "token_embd.weight" };
        text.iter().map(|x| through(out, &level("output_norm.weight", x))).collect()
    }
}

fn words(count: usize) -> Vec<u32> {
    (0..count).map(|at| (at * at * 7 + at * 3 + 5) as u32 % WORDS as u32).collect()
}

#[test]
fn wr1_the_numbers_are_those_of_the_formulas() {
    let Some(ggml) = ggml() else { return };
    for own_out in [false, true] {
        let small = Small::new(own_out);
        let model = small.open(ggml).unwrap();
        for count in [1, 2, 9, 30] {
            let words = words(count);
            let due = small.formula(&words.iter().map(|&word| word as usize).collect::<Vec<_>>());
            let seen = model.session(count, on(2)).unwrap().read(&words, Want::Each).unwrap();
            assert!(due.concat().iter().any(|one| one.abs() > 0.5), "numbers too small to tell");
            let far = far(&seen, &due.concat());
            assert!(far < 4e-3, "{count} words: {far}");
        }
    }
}

#[test]
fn wr2_a_text_has_the_same_numbers_however_it_is_cut() {
    let Some(ggml) = ggml() else { return };
    let model = Small::new(true).open(ggml).unwrap();
    // Past what goes through the graph at once, and past what is looked at together.
    let words = words(700);
    let due = model.session(700, on(2)).unwrap().read(&words, Want::Each).unwrap();
    let near = |seen: &[f32], place: usize, what: &str| {
        let far = far(seen, &due[place * WORDS..(place + 1) * WORDS]);
        assert!(far < 4e-3, "{what}, word {place}: {far}");
    };
    for cuts in [vec![700], vec![1, 699], vec![511, 2, 187], vec![255, 1, 1, 443], vec![512, 188]] {
        let mut session = model.session(700, on(1)).unwrap();
        for cut in cuts {
            let at = session.len();
            let seen = session.read(&words[at..at + cut], Want::Last).unwrap();
            near(&seen, at + cut - 1, "cut");
        }
        assert_eq!(session.len(), 700);
    }
    let mut session = model.session(300, on(2)).unwrap();
    for at in 0..270 {
        near(&session.read(&words[at..at + 1], Want::Last).unwrap(), at, "one by one");
    }
    // What was read after the tenth word is forgotten: other words, then the true ones.
    session.keep(10);
    session.read(&[3; 40], Want::Last).unwrap();
    session.keep(10);
    assert_eq!(session.len(), 10);
    near(&session.read(&words[10..50], Want::Last).unwrap(), 49, "after forgetting");
    session.keep(1000);
    assert_eq!(session.len(), 50);
}

#[test]
fn wr3_a_file_that_is_not_what_it_says_is_refused() {
    let Some(ggml) = ggml() else { return };
    let good = Small::new(true);
    let refused = |change: &dyn Fn(&mut Small), why: &str| {
        let mut small = good.clone();
        change(&mut small);
        let said = small.open(ggml).err().unwrap_or_else(|| panic!("taken: {why}"));
        assert!(said.contains(why), "{said} for {why}");
    };
    refused(&|small| small.family = "qwen4", "family \"qwen4\"");
    refused(&|small| small.tensors.retain(|tensor| tensor.0 != "blk.1.ffn_up.weight"), "no blk.1.ffn_up.weight");
    refused(&|small| small.tensors.push(("blk.0.attn_q.scale".into(), 32, vec![0.0; 32])), "no use here");
    // What is added after a matrix is taken where a family has it, at its own size.
    refused(&|small| small.tensors.push(("blk.0.attn_q.bias".into(), 16, vec![0.0; 16])), "blk.0.attn_q.bias is of");
    refused(&|small| small.tensors.push(("blk.2.attn_q.weight".into(), 32, vec![0.0; 32])), "no use here");
    let on_its_side = |small: &mut Small| small.tensors.iter_mut().filter(|tensor| tensor.0 == "blk.0.ffn_gate.weight").for_each(|tensor| tensor.1 = INNER);
    refused(&on_its_side, "blk.0.ffn_gate.weight is of");
    for (key, whole, why) in [
        ("block_count", 3, "no blk.2"), ("block_count", 1, "no use here"), ("block_count", 0, "block_count"), ("block_count", u32::MAX, "block_count"), ("embedding_length", 12, "is of"), ("attention.head_count", 8, "is of"),
        ("attention.head_count_kv", 3, "4 heads on 3"), ("attention.head_count_kv", 8, "head_count_kv"), ("attention.key_length", 7, "heads"), ("attention.value_length", 4, "heads"), ("feed_forward_length", 24, "is of"),
    ] {
        refused(&|small| small.wholes.iter_mut().filter(|pair| pair.0 == key).for_each(|pair| pair.1 = whole), why);
    }
    // Left out, a head is its share of the width: not the one of these matrices.
    refused(&|small| small.wholes.retain(|pair| pair.0 != "attention.key_length"), "heads on 2, of 6 numbers");
    let odd = |small: &mut Small| small.wholes.iter_mut().filter(|pair| pair.0.ends_with("y_length") || pair.0.ends_with("e_length")).for_each(|pair| pair.1 = 7);
    refused(&odd, "of 7 numbers");
    // Of six it would be refused by the first reading only.
    let six = |small: &mut Small| small.wholes.iter_mut().filter(|pair| pair.0.ends_with("y_length") || pair.0.ends_with("e_length")).for_each(|pair| pair.1 = 6);
    refused(&six, "of 6 numbers");
    // A pipe no one writes in is told from a file, and not waited for.
    let pipe = std::env::temp_dir().join(format!("oo_infer_pipe_{}", std::process::id()));
    assert!(std::process::Command::new("mkfifo").arg(&pipe).status().unwrap().success());
    let said = Writer::open(ggml, &pipe).err().map(|why| why.0);
    std::fs::remove_file(&pipe).unwrap();
    assert!(said.as_ref().is_some_and(|said| said.contains("not a file")), "{said:?}");
    refused(&|small| small.reals.push(("rope.scaling.factor", 4.0)), "rope.scaling.factor");
    for (at, real, why) in [(0, 0.0, "freq_base"), (0, f32::NAN, "freq_base"), (1, -1.0, "epsilon"), (1, f32::INFINITY, "epsilon")] {
        refused(&|small| small.reals[at].1 = real, why);
    }
    for (key, whole) in [("pooling_type", 3), ("attention.causal", 0), ("expert_count", 4), ("attention.sliding_window", 64), ("attention.scale", 2)] {
        refused(&|small| small.wholes.push((key, whole)), key);
    }
    let mut none = good.clone();
    none.wholes.push(("pooling_type", 0));
    assert!(none.open(ggml).is_ok(), "one that pools nothing is refused");
    let path = good.file(1);
    let said = Writer::open(ggml, &path).err().map(|why| why.0);
    std::fs::remove_file(&path).unwrap();
    assert!(said.as_ref().is_some_and(|said| said.contains("F16")), "a level in half numbers: {said:?}");
}

#[test]
fn wr4_a_word_that_is_none_changes_nothing() {
    let Some(ggml) = ggml() else { return };
    let model = Small::new(false).open(ggml).unwrap();
    assert!(model.session(0, on(1)).is_err() && model.session(4097, on(1)).is_err() && model.session(8, on(0)).is_err());
    let words = words(8);
    let due = model.session(8, on(1)).unwrap().read(&words, Want::Last).unwrap();
    let mut session = model.session(8, on(1)).unwrap();
    session.read(&words[..5], Want::Last).unwrap();
    for bad in [&[][..], &[WORDS as u32], &[1, 2, u32::MAX], &[1, 1, 1, 1]] {
        let said = session.read(bad, Want::Last).err().unwrap_or_else(|| panic!("{bad:?} is read")).0;
        // Which word it is, and before anything is run for it.
        assert!(bad.iter().all(|word| *word < WORDS as u32) || said.contains(&format!("the word {}, in", bad[bad.len() - 1].max(bad[0]))), "{said}");
        assert_eq!(session.len(), 5);
    }
    assert!(far(&session.read(&words[5..], Want::Last).unwrap(), &due) < 4e-3);
    // Nor when it comes long after words that are some.
    let mut session = model.session(900, on(1)).unwrap();
    let mut long = vec![1; 700];
    long[650] = WORDS as u32;
    let said = session.read(&long, Want::Last).err().unwrap().0;
    assert!(said.contains(&format!("the word {WORDS}, in")) && session.is_empty(), "{said}");
}

#[test]
fn wr5_what_a_text_takes_is_bounded_by_who_asks() {
    let Some(ggml) = ggml() else { return };
    let model = Small::new(false).open(ggml).unwrap();
    // What is kept, then what a reading takes: each is refused, and says how much it is.
    let little = |bytes| Means { threads: 1, bytes };
    let kept = LAYERS as u64 * 2 * 2 * (HEAD * SHARED * 4096) as u64;
    let said = model.session(4096, little(kept - 1)).err().unwrap().0;
    assert!(said.contains(&format!("{kept} bytes")), "{said}");
    let mut session = model.session(4096, little(kept + (1 << 20))).unwrap();
    let said = session.read(&words(4000), Want::Each).err().unwrap().0;
    assert!(said.contains("bytes, where") && session.is_empty(), "{said}");
    assert!(model.session(4096, on(1)).unwrap().read(&words(4000), Want::Each).is_ok());
    // Weights that give no numbers are said to.
    let mut broken = Small::new(true);
    broken.tensors.iter_mut().filter(|tensor| tensor.0 == "output.weight").for_each(|tensor| tensor.2[5] = f32::NAN);
    let model = broken.open(ggml).unwrap();
    // Said after a first part was read: nothing of the text is.
    let mut session = model.session(700, on(1)).unwrap();
    assert!(session.read(&words(600), Want::Last).err().unwrap().0.contains("no number") && session.is_empty());
}

#[test]
fn wr_words_read_ahead_that_do_not_stay_were_never_read() {
    let Some(ggml) = ggml() else { return };
    for family in ["llama", "qwen3", "gemma3", "qwen35", "qwen35moe"] {
        let path = small::file(family);
        let model = Writer::open(ggml, &path).unwrap();
        std::fs::remove_file(path).unwrap();
        let fresh = |words: &[u32]| { let mut one = model.session(300, on(1)).unwrap(); let made = one.read(words, Want::Last).unwrap(); (one, made) };
        let all: Vec<u32> = (0..40).map(|at| (at * 37 + 11) % 200).collect();
        for right in [0, 1, 5, 11, 12] {
            let mut session = fresh(&all[..20]).0;
            let mut guess = all[20..32].to_vec();
            guess[right..].iter_mut().for_each(|word| *word = (*word + 1) % 200);
            let seen = session.ahead(&guess).unwrap().unwrap();
            let each = seen.len() / guess.len();
            assert_eq!(session.len(), 32);
            if right > 0 {
                assert!(far(&seen[(right - 1) * each..right * each], &fresh(&all[..20 + right]).1) < 2e-3, "{family}, {right}");
            }
            session.stay(right).unwrap();
            assert_eq!((session.len(), session.place()), (20 + right, 20 + right));
            for end in [33, 34] {
                let from = session.len();
                assert!(far(&session.read(&all[from..end], Want::Last).unwrap(), &fresh(&all[..end]).1) < 2e-3, "{family}, {right}, to {end}");
            }
            assert!(session.stay(1).is_err() && session.stay(0).is_ok());
        }
        // Past its room, or past the memory it may take, nothing is read, and it goes on.
        let mut session = model.session(24, on(1)).unwrap();
        session.read(&all[..20], Want::Last).unwrap();
        assert!(session.ahead(&all[20..25]).unwrap().is_none() && session.len() == 20 && session.ahead(&all[20..24]).unwrap().is_some());
    }
}

#[test]
fn wr_a_guess_that_has_no_room_changes_nothing() {
    let Some(ggml) = ggml() else { return };
    let all: Vec<u32> = (0..40).map(|at| (at * 37 + 11) % 200).collect();
    for family in ["llama", "qwen35"] {
        let path = small::file(family);
        let model = Writer::open(ggml, &path).unwrap();
        std::fs::remove_file(path).unwrap();
        let due = model.session(300, on(1)).unwrap().read(&all[..21], Want::Last).unwrap();
        let (mut refused, mut made) = (0, 0);
        // From too little to go on one by one to enough for the guess.
        for bytes in (40..900).step_by(4).map(|many| many << 10) {
            let Ok(mut session) = model.session(300, oo_infer::parts::Means { threads: 1, bytes }) else { continue };
            if all[..20].iter().any(|word| session.read(&[*word], Want::Last).is_err()) {
                continue;
            }
            match session.ahead(&all[20..36]).unwrap() {
                Some(_) => { made += 1; session.stay(0).unwrap(); }
                None => refused += 1,
            }
            assert_eq!((session.len(), session.place()), (20, 20), "{family}, {bytes}");
            assert!(far(&session.read(&all[20..21], Want::Last).unwrap(), &due) < 2e-3, "{family}, {bytes}");
        }
        assert!(refused > 3 && made > 3, "{family}: {refused} {made}");
        // Nor one with a word that gives no numbers, though the summary went through it.
        let (made, mut tensors) = small::small(family);
        // What is written is read from a table of its own, which is whole.
        if !tensors.iter().any(|(name, ..)| name == "output.weight") {
            let whole = tensors[0].2.clone();
            tensors.push(("output.weight".into(), small::WIDTH, whole));
        }
        tensors[0].2[150 * small::WIDTH..151 * small::WIDTH].fill(f32::INFINITY);
        let path = made.model(&tensors, |_| 0);
        let odd = Writer::open(ggml, &path).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut session = odd.session(300, on(1)).unwrap();
        session.read(&all[..20], Want::Last).unwrap();
        assert!(session.ahead(&[all[20], 150, 7]).unwrap().is_none() && session.len() == 20);
        let mut fresh = odd.session(300, on(1)).unwrap();
        assert!(far(&session.read(&all[20..21], Want::Last).unwrap(), &fresh.read(&all[..21], Want::Last).unwrap()) < 2e-3, "{family}");
        // Nor does a word the model does not have.
        let mut session = model.session(300, on(1)).unwrap();
        session.read(&all[..20], Want::Last).unwrap();
        assert!(session.ahead(&[5, 1 << 30]).unwrap().is_none() && session.len() == 20);
    }
}
