//! Contracts of the models that give vectors, on small ones made by hand.
//!
//!  * LT1 -- the vector of a text is that of the formulas, written here a second time without ggml.
//!  * LT2 -- one reader gives a text the same vector whatever it read before, and a word that is none changes nothing.
//!  * LT3 -- an encoder whose file is not what its own numbers call for is refused, and so is what is not known.
//!  * LT4 -- a predictor goes from a vector to that of its formula, one or many at once.
//!  * LT5 -- a predictor's file is refused in the same way, and so is a vector of another width or of no direction.
//!  * LT6 -- what a file is comes from its family, and a file of one is not opened as another.
//!
//! They run on the ggml that Ollama ships, and say so where there is none.
use std::path::PathBuf;

use oo_ggml::Ggml;
use oo_infer::parts::Means;
use oo_infer::encoder::Encoder;
use oo_infer::gguf::Gguf;
use oo_infer::parts::Nature;
use oo_infer::predictor::Predictor;
use oo_infer::writer::Writer;

mod made;
use made::{on, chances, far, ggml, rows, text, through, Made, Tensors};

const WORDS: usize = 40;
const WIDTH: usize = 24;
const HEADS: usize = 3;
const HEAD: usize = 8;
const INNER: usize = 20;
const LAYERS: usize = 2;
const LEAST: f32 = 0.01;
const BASE: f32 = 1000.0;

/// A small model of one of the two natures: its file, key by key.
#[derive(Clone)]
struct Small {
    family: &'static str,
    keys: Vec<(&'static str, u32, Vec<u8>)>,
    tensors: Tensors,
}

fn whole(key: &'static str, whole: usize) -> (&'static str, u32, Vec<u8>) {
    (key, 4, (whole as u32).to_le_bytes().to_vec())
}

impl Small {
    fn new(family: &'static str, keys: Vec<(&'static str, u32, Vec<u8>)>, shapes: &[(String, usize, usize)]) -> Small {
        let mut chance = chances();
        let tensors = shapes.iter().map(|(name, width, rows)| (name.clone(), *width, (0..width * rows).map(|_| chance()).collect())).collect();
        Small { family, keys, tensors }
    }

    fn encoder(pool: usize, kinds: bool) -> Small {
        let mut shapes = vec![("token_embd.weight".to_string(), WIDTH, WORDS), ("token_embd_norm.weight".into(), WIDTH, 1), ("token_embd_norm.bias".into(), WIDTH, 1)];
        if kinds {
            shapes.push(("token_types.weight".into(), WIDTH, 2));
        }
        for at in 0..LAYERS {
            for (part, width, rows) in [
                ("attn_qkv.weight", WIDTH, 3 * WIDTH), ("attn_output.weight", WIDTH, WIDTH), ("attn_output_norm.weight", WIDTH, 1), ("attn_output_norm.bias", WIDTH, 1), ("ffn_gate.weight", WIDTH, INNER),
                ("ffn_up.weight", WIDTH, INNER), ("ffn_down.weight", INNER, WIDTH), ("layer_output_norm.weight", WIDTH, 1), ("layer_output_norm.bias", WIDTH, 1),
            ] {
                shapes.push((format!("blk.{at}.{part}"), width, rows));
            }
        }
        let keys = vec![
            whole("block_count", LAYERS), whole("context_length", 64), whole("embedding_length", WIDTH), whole("feed_forward_length", INNER), whole("attention.head_count", HEADS), whole("pooling_type", pool),
            ("attention.layer_norm_epsilon", 6, LEAST.to_le_bytes().to_vec()), ("rope.freq_base", 6, BASE.to_le_bytes().to_vec()), ("attention.causal", 7, vec![0]),
        ];
        Small::new("nomic-bert", keys, &shapes)
    }

    fn predictor(bend: &str, unit: bool) -> Small {
        let shapes = [("in.weight", WIDTH, INNER), ("in.bias", INNER, 1), ("out.weight", INNER, WIDTH), ("out.bias", WIDTH, 1)];
        let keys = vec![whole("embedding_length", WIDTH), whole("feed_forward_length", INNER), ("activation", 8, text(bend.as_bytes())), ("unit_output", 7, vec![u8::from(unit)])];
        Small::new("latent-predictor", keys, &shapes.map(|(name, width, rows)| (name.to_string(), width, rows)))
    }

    fn set(&mut self, key: &'static str, kind: u32, value: &[u8]) {
        self.keys.retain(|pair| pair.0 != key);
        self.keys.push((key, kind, value.to_vec()));
    }

    fn file(&self, kind: impl Fn(&str) -> u32) -> PathBuf {
        let mut made = Made::new().with("general.architecture", 8, &text(self.family.as_bytes()));
        for (key, kind, value) in &self.keys {
            made = made.with(&format!("{}.{key}", self.family), *kind, value);
        }
        made.model(&self.tensors, kind)
    }

    fn open<T>(&self, kind: impl Fn(&str) -> u32, open: impl Fn(&std::path::Path) -> Result<T, oo_infer::parts::Unfit>) -> Result<T, String> {
        let path = self.file(kind);
        let model = open(&path);
        std::fs::remove_file(path).unwrap();
        model.map_err(|why| why.0)
    }

    fn encodes(&self, ggml: &'static Ggml) -> Result<Encoder, String> {
        self.open(|_| 0, |path| Encoder::open(ggml, path))
    }

    fn predicts(&self, ggml: &'static Ggml) -> Result<Predictor, String> {
        self.open(|_| 0, |path| Predictor::open(ggml, path))
    }

    /// The vector of a text, by the formulas alone.
    fn vector(&self, words: &[usize], first: bool) -> Vec<f32> {
        let t = &self.tensors;
        let level = |name: &str, x: &[f32]| -> Vec<f32> {
            let mean = x.iter().sum::<f32>() / x.len() as f32;
            let spread = (x.iter().map(|one| (one - mean) * (one - mean)).sum::<f32>() / x.len() as f32 + LEAST).sqrt();
            let (by, more) = (rows(t, &format!("{name}.weight"))[0], rows(t, &format!("{name}.bias"))[0]);
            x.iter().zip(by.iter().zip(more)).map(|(one, (by, more))| (one - mean) / spread * by + more).collect()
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
        let plus = |one: &[f32], two: &[f32]| -> Vec<f32> { one.iter().zip(two).map(|(a, b)| a + b).collect() };
        let kinds = t.iter().any(|tensor| tensor.0 == "token_types.weight");
        let mut vectors: Vec<Vec<f32>> = words.iter().map(|&word| {
            let own = rows(t, "token_embd.weight")[word].to_vec();
            level("token_embd_norm", &if kinds { plus(&own, rows(t, "token_types.weight")[0]) } else { own })
        }).collect();
        for at in 0..LAYERS {
            let name = |part: &str| format!("blk.{at}.{part}");
            let all: Vec<Vec<f32>> = vectors.iter().map(|x| through(t, &name("attn_qkv.weight"), x)).collect();
            let head = |place: usize, third: usize, head: usize| &all[place][third * WIDTH + head * HEAD..][..HEAD];
            vectors = (0..words.len()).map(|place| {
                let mut seen = Vec::new();
                for h in 0..HEADS {
                    let asks = turn(head(place, 0, h), place);
                    let share: Vec<f32> = (0..words.len()).map(|other| (asks.iter().zip(turn(head(other, 1, h), other)).map(|(a, b)| a * b).sum::<f32>() / (HEAD as f32).sqrt()).exp()).collect();
                    let total: f32 = share.iter().sum();
                    seen.extend((0..HEAD).map(|at| (0..words.len()).map(|other| share[other] / total * head(other, 2, h)[at]).sum::<f32>()));
                }
                let sum = level(&name("attn_output_norm"), &plus(&vectors[place], &through(t, &name("attn_output.weight"), &seen)));
                let gate = through(t, &name("ffn_gate.weight"), &sum);
                let inner: Vec<f32> = gate.iter().zip(through(t, &name("ffn_up.weight"), &sum)).map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up).collect();
                level(&name("layer_output_norm"), &plus(&sum, &through(t, &name("ffn_down.weight"), &inner)))
            }).collect();
        }
        let from = if first { &vectors[..1] } else { &vectors[..] };
        unit(&from.iter().fold(vec![0.0; WIDTH], |sum, one| plus(&sum, one)))
    }
}

fn unit(vector: &[f32]) -> Vec<f32> {
    let length = vector.iter().map(|one| one * one).sum::<f32>().sqrt();
    vector.iter().map(|one| one / length).collect()
}

fn words(count: usize) -> Vec<u32> {
    (0..count).map(|at| (at * at * 7 + at * 3 + 5) as u32 % WORDS as u32).collect()
}

fn refused<T>(good: &Small, open: impl Fn(&Small) -> Result<T, String>, change: impl Fn(&mut Small), why: &str) {
    let mut small = good.clone();
    change(&mut small);
    let said = open(&small).err().unwrap_or_else(|| panic!("taken: {why}"));
    assert!(said.contains(why), "{said} for {why}");
}

#[test]
fn lt1_the_vector_of_a_text_is_that_of_the_formulas() {
    let Some(ggml) = ggml() else { return };
    for (pool, kinds) in [(1, true), (2, true), (2, false)] {
        let small = Small::encoder(pool, kinds);
        let model = small.encodes(ggml).unwrap();
        for count in [1, 2, 9, 30] {
            let words = words(count);
            let due = small.vector(&words.iter().map(|&word| word as usize).collect::<Vec<_>>(), pool == 2);
            let far = far(&model.reader(on(2)).unwrap().vector(&words).unwrap(), &due);
            assert!(far < 1e-5, "{count} words, by {pool}, {kinds}: {far}");
        }
    }
    // The two ways of making one vector are told apart here.
    let (mean, first) = (Small::encoder(1, true), Small::encoder(2, true));
    let of = |small: &Small| small.encodes(ggml).unwrap().reader(on(1)).unwrap().vector(&words(9)).unwrap();
    let apart = far(&of(&mean), &of(&first));
    assert!(apart > 1e-3, "{apart}");
}

#[test]
fn lt2_a_reader_keeps_nothing_of_what_it_read() {
    let Some(ggml) = ggml() else { return };
    let model = Small::encoder(2, true).encodes(ggml).unwrap();
    let mut reader = model.reader(on(1)).unwrap();
    let due = reader.vector(&words(9)).unwrap();
    assert!((due.iter().map(|one| one * one).sum::<f32>() - 1.0).abs() < 1e-5);
    for bad in [&[][..], &[WORDS as u32], &[1, u32::MAX], &[1; 65]] {
        assert!(reader.vector(bad).is_err(), "{} words", bad.len());
    }
    reader.vector(&words(64)).unwrap();
    assert_eq!(reader.vector(&words(9)).unwrap(), due);
    assert!(model.reader(on(0)).is_err());
    let mut little = model.reader(Means { threads: 1, bytes: 1 << 10 }).unwrap();
    assert!(little.vector(&words(9)).err().unwrap().0.contains("bytes, where"));
}

#[test]
fn lt3_an_encoder_that_is_not_what_it_says_is_refused() {
    let Some(ggml) = ggml() else { return };
    let good = Small::encoder(2, true);
    let no = |change: &dyn Fn(&mut Small), why: &str| refused(&good, |small| small.encodes(ggml), change, why);
    no(&|small| small.family = "nomic-bert-moe", "family \"nomic-bert-moe\"");
    no(&|small| small.tensors.retain(|tensor| tensor.0 != "blk.1.ffn_up.weight"), "no blk.1.ffn_up.weight");
    no(&|small| small.tensors.retain(|tensor| tensor.0 != "token_embd_norm.bias"), "no token_embd_norm.bias");
    no(&|small| small.tensors.push(("blk.0.attn_output.bias".into(), WIDTH, vec![0.0; WIDTH])), "no use here");
    for (key, given, why) in [
        ("block_count", 3, "no blk.2"), ("block_count", 1, "no use here"), ("block_count", 0, "block_count"), ("embedding_length", 12, "is of"), ("feed_forward_length", 24, "is of"), ("attention.head_count", 5, "24 numbers in 5"),
        ("attention.head_count", 8, "24 numbers in 8"), ("attention.key_length", 16, "key_length"), ("attention.value_length", 4, "value_length"), ("pooling_type", 3, "the way 3"), ("pooling_type", 0, "pooling_type"), ("attention.head_count_kv", 3, "head_count_kv is not known"),
        ("expert_count", 2, "expert_count is not known"),
    ] {
        no(&|small| small.set(key, 4, &(given as u32).to_le_bytes()), why);
    }
    no(&|small| small.set("attention.causal", 7, &[1]), "read from its start only");
    no(&|small| small.keys.retain(|pair| pair.0 != "attention.causal"), "causal is not said");
    for (key, real) in [("rope.freq_base", 0.0), ("rope.freq_base", f32::NAN), ("attention.layer_norm_epsilon", -1.0), ("rope.scaling.factor", 2.0)] {
        no(&|small| small.set(key, 6, &real.to_le_bytes()), key);
    }
    let half = good.open(|name| u32::from(name.contains("norm.bias")), |path| Encoder::open(ggml, path)).err().unwrap();
    assert!(half.contains("F16"), "{half}");
}

#[test]
fn lt4_a_predictor_gives_the_vector_of_its_formula() {
    let Some(ggml) = ggml() else { return };
    let mut chance = chances();
    let mut seen = Vec::new();
    let asked: Vec<Vec<f32>> = (0..600).map(|_| (0..WIDTH).map(|_| chance() * 40.0).collect()).collect();
    for (name, bend, unit_output) in [
        ("gelu_tanh", (|x| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())) as fn(f32) -> f32, false), ("gelu_erf", |x| 0.5 * x * (1.0 + erf(x / 2f32.sqrt())), false), ("gelu_erf", |x| 0.5 * x * (1.0 + erf(x / 2f32.sqrt())), true),
    ] {
        let mut small = Small::predictor(name, unit_output);
        // Large enough for the two bends to be told apart.
        small.tensors[0].2.iter_mut().for_each(|one| *one *= 8.0);
        let model = small.predicts(ggml).unwrap();
        let made = model.forward(&mut model.runner(on(2)).unwrap(), &asked).unwrap();
        assert_eq!(made.len(), asked.len());
        for (asked, made) in asked.iter().zip(&made) {
            let (q, t) = (unit(asked), &small.tensors);
            let inner: Vec<f32> = through(t, "in.weight", &q).iter().zip(rows(t, "in.bias")[0]).map(|(one, more)| bend(one + more)).collect();
            let due: Vec<f32> = through(t, "out.weight", &inner).iter().zip(rows(t, "out.bias")[0]).zip(&q).map(|((one, more), q)| one + more + q).collect();
            let far = far(made, &if unit_output { unit(&due) } else { due });
            seen.push(made.clone());
            assert!(far < if name == "gelu_erf" { 1e-5 } else { 3e-3 }, "{name}, {unit_output}: {far}");
        }
    }
    // The tangent comes from a table, less close to its formula than the two bends are to one another: they are two.
    assert_ne!(seen[..600], seen[600..1200]);
}

/// By its series: enough for numbers of a few units.
fn erf(x: f32) -> f32 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (x, mut sum, mut term) = (f64::from(x), f64::from(x), f64::from(x));
    for at in 1..200 {
        term *= -x * x / f64::from(at);
        sum += term / f64::from(2 * at + 1);
    }
    (sum * 2.0 / std::f64::consts::PI.sqrt()) as f32
}

#[test]
fn lt5_a_predictor_that_is_not_what_it_says_is_refused() {
    let Some(ggml) = ggml() else { return };
    let good = Small::predictor("gelu_erf", false);
    let no = |change: &dyn Fn(&mut Small), why: &str| refused(&good, |small| small.predicts(ggml), change, why);
    no(&|small| small.tensors.retain(|tensor| tensor.0 != "out.bias"), "no out.bias");
    no(&|small| small.tensors.push(("more".into(), 4, vec![0.0; 4])), "no use here");
    no(&|small| small.set("embedding_length", 4, &12u32.to_le_bytes()), "is of");
    no(&|small| small.set("feed_forward_length", 4, &0u32.to_le_bytes()), "feed_forward_length");
    no(&|small| small.set("activation", 8, &text(b"relu")), "relu");
    no(&|small| small.keys.retain(|pair| pair.0 != "activation"), "activation");
    no(&|small| small.keys.retain(|pair| pair.0 != "unit_output"), "unit_output");
    no(&|small| small.set("dropout", 6, &0.1f32.to_le_bytes()), "dropout is not known");
    let model = good.predicts(ggml).unwrap();
    let mut runner = model.runner(on(1)).unwrap();
    for bad in [vec![1.0; WIDTH + 1], vec![], vec![0.0; WIDTH], vec![f32::NAN; WIDTH], vec![f32::INFINITY; WIDTH]] {
        assert!(model.forward(&mut runner, &[vec![1.0; WIDTH], bad.clone()]).is_err(), "{bad:?}");
    }
    assert!(model.forward(&mut runner, &[vec![1.0; WIDTH - 1], vec![1.0; WIDTH + 1]]).is_err(), "two wrong widths make two right ones");
    assert!(model.forward(&mut runner, &[]).unwrap().is_empty());
    let mut little = model.runner(Means { threads: 1, bytes: 1 << 8 }).unwrap();
    assert!(model.forward(&mut little, &[vec![1.0; WIDTH]]).err().unwrap().0.contains("bytes, where"));
    assert_eq!(model.forward(&mut runner, &[vec![1.0; WIDTH]]).unwrap(), model.forward(&mut runner, &[vec![2.0; WIDTH]]).unwrap(), "the length of what is asked counts");
}

#[test]
fn lt6_a_file_is_of_one_nature() {
    let Some(ggml) = ggml() else { return };
    let (one, two) = (Small::encoder(1, true), Small::predictor("gelu_erf", true));
    let nature = |family: &str| {
        let raw = Made::new().with("general.architecture", 8, &text(family.as_bytes())).file();
        Nature::of(&Gguf::read(&raw[..], raw.len() as u64).unwrap())
    };
    assert_eq!(["qwen3", "nomic-bert", "latent-predictor", "gemma3", "oignon"].map(nature), [Some(Nature::Writer), Some(Nature::Encoder), Some(Nature::Predictor), Some(Nature::Writer), None]);
    let pooled = |how: u32| {
        let raw = Made::new().with("general.architecture", 8, &text(b"qwen3")).with("qwen3.pooling_type", 4, &how.to_le_bytes()).file();
        Nature::of(&Gguf::read(&raw[..], raw.len() as u64).unwrap())
    };
    assert_eq!([pooled(0), pooled(3)], [Some(Nature::Writer), None], "one that gives a vector does not write");
    assert!(one.predicts(ggml).err().unwrap().contains("nomic-bert") && two.encodes(ggml).err().unwrap().contains("latent-predictor"));
    assert!(one.open(|_| 0, |path| Writer::open(ggml, path)).err().unwrap().contains("nomic-bert"));
}
