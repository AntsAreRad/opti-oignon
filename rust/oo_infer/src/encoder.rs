//! A model that reads a text whole and gives one vector for it, of the family of nomic-bert, run on ggml.
use std::path::Path;

use oo_ggml::{Bend, Ggml, Graph, Node, Rope, Runner, Store};

use crate::parts::{open, unfit, unit, Keys, Means, Parts, Unfit};

/// What the file says of itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sizes {
    pub layers: u64,
    pub width: u64,
    pub heads: u64,
    pub head: u64,
    pub inner: u64,
    pub words: u64,
    /// The longest text it was made for.
    pub longest: u64,
    pub least: f32,
    pub base: f32,
    pub pool: Pool,
}

/// How the vectors of the words make that of the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Mean,
    /// The first word's, which is no word of the text.
    First,
}

/// A level: what multiplies, and what is added.
#[derive(Clone, Copy)]
struct Level(usize, usize);

/// The places of a layer's tensors in the store.
struct Layer {
    /// What asks, the keys and the values, one after the other.
    all: usize,
    out: usize,
    level: Level,
    gate: usize,
    up: usize,
    down: usize,
    out_level: Level,
}

pub struct Encoder {
    ggml: &'static Ggml,
    weights: Store,
    pub sizes: Sizes,
    layers: Vec<Layer>,
    words: usize,
    /// What is added to every word: which of two texts it is of, here always the first.
    kinds: Option<usize>,
    level: Level,
}

impl Sizes {
    fn of(keys: &Keys) -> Result<Sizes, Unfit> {
        keys.only("", &[
            "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count", "attention.key_length", "attention.value_length",
            "attention.layer_norm_epsilon", "attention.causal", "rope.freq_base", "pooling_type",
        ])?;
        let (width, heads) = (keys.whole("embedding_length", 1 << 16)?, keys.whole("attention.head_count", 1 << 10)?);
        let head = width / heads;
        for key in ["attention.key_length", "attention.value_length"] {
            if keys.says(key) && keys.whole(key, 1 << 16)? != head {
                return unfit(format!("{key} is not the width of one of {heads} heads"));
            }
        }
        // Of four numbers at a time: ggml looks from rows of sixteen bytes.
        if head * heads != width || head % 4 != 0 {
            return unfit(format!("{width} numbers in {heads} heads"));
        }
        if keys.truth("attention.causal")? {
            return unfit("a text read from its start only gives no vector here");
        }
        let pool = match keys.whole("pooling_type", 1 << 16)? {
            1 => Pool::Mean,
            2 => Pool::First,
            other => return unfit(format!("the way {other} of making one vector is not known here")),
        };
        Ok(Sizes {
            layers: keys.whole("block_count", 1 << 10)?, width, heads, head, inner: keys.whole("feed_forward_length", 1 << 20)?,
            words: keys.file.tensor("token_embd.weight").map_or(0, |table| table.dims[1]), longest: keys.whole("context_length", 1 << 26)?,
            least: keys.real("attention.layer_norm_epsilon")?, base: keys.real("rope.freq_base")?, pool,
        })
    }
}

impl Encoder {
    pub fn open(ggml: &'static Ggml, path: &Path) -> Result<Encoder, Unfit> {
        let (file, head) = open(path)?;
        let sizes = Sizes::of(&Keys::of(&head, "nomic-bert")?)?;
        let Sizes { width, inner, .. } = sizes;
        let mut parts = Parts::of(&head);
        let words = parts.tensor("token_embd.weight".into(), [width, sizes.words], false)?;
        let kinds = match head.tensor("token_types.weight") {
            Some(found) => Some(parts.tensor("token_types.weight".into(), [width, found.dims[1].max(1)], true)?),
            None => None,
        };
        let level = |parts: &mut Parts, name: &str| -> Result<Level, Unfit> {
            Ok(Level(parts.tensor(format!("{name}.weight"), [width, 1], true)?, parts.tensor(format!("{name}.bias"), [width, 1], true)?))
        };
        let first = level(&mut parts, "token_embd_norm")?;
        let mut layers = Vec::with_capacity(sizes.layers as usize);
        for at in 0..sizes.layers {
            let name = |part: &str| format!("blk.{at}.{part}");
            layers.push(Layer {
                all: parts.tensor(name("attn_qkv.weight"), [width, 3 * width], false)?,
                out: parts.tensor(name("attn_output.weight"), [width, width], false)?,
                level: level(&mut parts, &name("attn_output_norm"))?,
                gate: parts.tensor(name("ffn_gate.weight"), [width, inner], false)?,
                up: parts.tensor(name("ffn_up.weight"), [width, inner], false)?,
                down: parts.tensor(name("ffn_down.weight"), [inner, width], false)?,
                out_level: level(&mut parts, &name("layer_output_norm"))?,
            });
        }
        Ok(Encoder { ggml, weights: parts.done(ggml, &file)?, sizes, layers, words, kinds, level: first })
    }

    /// What reads texts, one after the other.
    pub fn reader(&self, means: Means) -> Result<Reader<'_>, Unfit> {
        Ok(Reader { model: self, runner: Runner::new(self.ggml, &[], means.threads, self.steps() + self.weights.len(), means.bytes)? })
    }

    /// More than the operations of one graph.
    fn steps(&self) -> usize {
        self.layers.len() * 48 + 32
    }
}

pub struct Reader<'m> {
    model: &'m Encoder,
    runner: Runner,
}

impl Reader<'_> {
    /// The vector of a text, of length one. The words that open and close it are the caller's to give.
    pub fn vector(&mut self, words: &[u32]) -> Result<Vec<f32>, Unfit> {
        let model = self.model;
        let Sizes { width, heads, head, least, longest, pool, .. } = model.sizes;
        if words.is_empty() || words.len() as u64 > longest {
            return unfit(format!("a text of {} words, where the model takes {longest}", words.len()));
        }
        let count = words.len() as u64;
        let held = |at: usize| model.weights.node(at);
        let rope = Rope { dims: head, halves: true, base: model.sizes.base, scale: 1.0, factors: None };
        let mut graph = Graph::new(model.ggml, model.steps(), vec![&model.weights], vec![])?;
        let g = &mut graph;
        let level = |g: &mut Graph, node: Node, by: Level| {
            let node = g.leveled(node, least, true)?;
            let node = g.times(node, held(by.0))?;
            g.add(node, held(by.1))
        };
        let mut text = g.rows(held(model.words), words)?;
        if let Some(kinds) = model.kinds {
            let first = g.part(held(kinds), 0, 1)?;
            text = g.add(text, first)?;
        }
        text = level(g, text, model.level)?;
        let places = g.places(&(0..count as i32).collect::<Vec<_>>())?;
        for (at, layer) in model.layers.iter().enumerate() {
            let input = text;
            let cut = |g: &mut Graph, third: u64| {
                let by = g.part(held(layer.all), third * width, width)?;
                let node = g.through(by, input)?;
                g.shaped(node, [head, heads, count, 1])
            };
            let (asks, keys, values) = (cut(g, 0)?, cut(g, 1)?, cut(g, 2)?);
            let (asks, keys) = (g.rope(asks, places, rope)?, g.rope(keys, places, rope)?);
            let [asks, keys, values] = [asks, keys, values].map(|node| g.turned(node, [0, 2, 1, 3]));
            // Every word sees every other.
            let looked = g.look(asks?, keys?, values?, None, 1.0 / (head as f32).sqrt())?;
            let looked = g.shaped(looked, [width, count, 1, 1])?;
            let mut looked = g.through(held(layer.out), looked)?;
            if pool == Pool::First && at + 1 == model.layers.len() {
                (looked, text) = (g.rows(looked, &[0])?, g.rows(text, &[0])?);
            }
            let sum = g.add(looked, text)?;
            let input = level(g, sum, layer.level)?;
            let (gate, up) = (g.through(held(layer.gate), input)?, g.through(held(layer.up), input)?);
            let gate = g.bent(gate, Bend::Silu)?;
            let inner = g.times(gate, up)?;
            let inner = g.through(held(layer.down), inner)?;
            let sum = g.add(inner, input)?;
            text = level(g, sum, layer.out_level)?;
        }
        let made = self.runner.run(graph, &[text])?.remove(0);
        let mut whole = vec![0f32; width as usize];
        made.chunks(width as usize).for_each(|row| whole.iter_mut().zip(row).for_each(|(sum, one)| *sum += one));
        unit(whole)
    }
}
