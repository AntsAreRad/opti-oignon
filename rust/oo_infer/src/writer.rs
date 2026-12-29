//! A model that writes word by word, run on ggml: the numbers of the next word, given those before it.
//!
//! An architecture is a function that puts the graph together from what the file says. The file is hostile: every
//! tensor an architecture uses is looked for by name with the dimensions the file's own numbers give, and a tensor
//! it does not use is refused, before anything runs.
use std::path::Path;

use oo_ggml::{Again, Bend, Card, Ggml, Graph, Kind, Node, Rope, Runner, Shape, Store, SUMMED_ON_CARDS};

use crate::gguf::Number;
use crate::parts::{open, unfit, Keys, Means, Parts, Split, Unfit};

/// How many words go through the graph at once.
const BATCH: usize = 512;
/// What is looked at grows by this many words at a time, those not read yet being hidden: ggml shares the work between
/// threads by that length, and llama.cpp counts it so. The sums are then made in the same order, to the last bit.
const GROWS: u64 = 256;

/// What tells a family from the others, once its file has said its sizes. All of them are one way of putting the same
/// parts together; a new one is a new row of `FAMILIES`, and a part that is missing is a new field.
#[derive(Clone, Copy, Debug)]
struct Family {
    name: &'static str,
    /// Two numbers that turn together stand half a vector apart.
    halves: bool,
    /// Asks and keys are levelled, head by head.
    levels: bool,
    /// What a layer adds is levelled once more before it is added: with this bound, or the file's if zero.
    after: Option<f32>,
    /// What was looked at goes through a gate made from the layer's input.
    gate: bool,
    bend: Bend,
    /// What is done to the words as they come in.
    enter: Enter,
    /// Of so many layers, all but the last look only at the words near them, where the file says how near.
    near: Option<u64>,
    /// The places of the words turn the asks and the keys only in those.
    near_only: bool,
    /// How fast those turn, where the file does not say: as the others if zero.
    near_base: f32,
    /// The gate of what was looked at comes out of the same matrix as the asks, after them.
    doubled: bool,
    /// Of so many layers, all but the last look at nothing: they keep a summary of what came before.
    sums: Option<u64>,
    /// The level before the two inner matrices.
    inner: &'static str,
    /// The inner matrices are many, and each word goes through the few that suit it.
    mixes: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Enter {
    AsTheyAre,
    /// Made larger by the root of their width.
    Larger,
    Levelled,
}

const PLAIN: Family = Family {
    name: "llama", halves: false, levels: false, after: None, gate: false, bend: Bend::Silu, enter: Enter::AsTheyAre, near: None, near_only: false, near_base: 0.0,
    doubled: false, sums: None, inner: "ffn_norm", mixes: false,
};
const QWEN3: Family = Family { name: "qwen3", halves: true, levels: true, ..PLAIN };
const QWEN35: Family = Family { name: "qwen35", doubled: true, sums: Some(4), inner: "post_attention_norm", ..QWEN3 };
const FAMILIES: [Family; 8] = [
    PLAIN,
    Family { name: "qwen2", halves: true, ..PLAIN },
    QWEN3,
    Family { name: "qwen3moe", mixes: true, ..QWEN3 },
    Family {
        name: "gemma3", halves: true, levels: true, after: Some(0.0), bend: Bend::Gelu, enter: Enter::Larger, near: Some(6), near_base: 10_000.0, ..PLAIN
    },
    Family { name: "muse-glimmer", levels: true, after: Some(1e-8), gate: true, enter: Enter::Levelled, near: Some(4), near_only: true, ..PLAIN },
    QWEN35,
    Family { name: "qwen35moe", mixes: true, ..QWEN35 },
];

/// Whether a family is put together here.
pub(crate) fn known(family: &str) -> bool {
    FAMILIES.iter().any(|known| known.name == family)
}

/// What the file says of itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Sizes {
    pub layers: u64,
    pub width: u64,
    pub heads: u64,
    /// The heads of the keys and the values, shared by as many heads each.
    pub shared: u64,
    /// The width of a head, and how many of its numbers turn with the place of the word.
    pub head: u64,
    pub turns: u64,
    pub inner: u64,
    pub words: u64,
    /// The longest text it was made for.
    pub longest: u64,
    pub least: f32,
    pub base: f32,
    /// How much closer places are than they were when it was first made.
    pub closer: f32,
    /// By what the match of an ask and a key is weighed.
    pub weighs: f32,
    /// Layer by layer, whether only the words near are looked at; how near, and how fast those turn.
    pub near: Vec<bool>,
    pub nearness: u64,
    pub near_base: f32,
    /// What is done to the numbers of the next word: so many times larger, then never past a bound.
    pub larger: f32,
    pub bound: Option<f32>,
    /// Layer by layer, whether it keeps a summary of what came before instead of looking at it; and of what sizes.
    pub sums: Vec<bool>,
    pub summary: Option<Summary>,
    pub mixture: Option<Mixture>,
    /// How many pairs of numbers turn with each of the places of what is seen in a picture: when, down and across. None where
    /// the file does not say, or leaves some of them without one: the model then reads words alone.
    pub parts: Option<[u32; 4]>,
}

/// Of `all` inner layers of `inner` numbers, each word goes through the `few` that suit it best; and through one of
/// `shared` numbers that all words share, if it is not zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mixture {
    pub all: u64,
    pub few: u64,
    pub inner: u64,
    pub shared: u64,
}

/// What a layer that sums up keeps: for each of `heads`, a square of `width`; and the last words but one of the window it
/// sees the text through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub width: u64,
    pub heads: u64,
    /// The heads of the asks and the keys, shared by as many of the values each.
    pub shared: u64,
    pub window: u64,
}

impl Summary {
    /// The numbers that go through the window at each word: the asks, the keys, then the values.
    fn swept(&self) -> u64 {
        self.width * (2 * self.shared + self.heads)
    }
}

/// A matrix, and what is added after it.
#[derive(Clone, Copy)]
struct Matrix {
    by: usize,
    shift: Option<usize>,
}

/// The first half of a layer: what it takes from the words before.
enum Before {
    Looks { asks: Matrix, keys: Matrix, values: Matrix, levels: Option<(usize, usize)>, door: Option<usize>, out: Matrix },
    /// The gate, and how much is taken, may come out of the matrix of the others, after them.
    Sums { all: usize, door: Option<usize>, window: usize, takes: usize, fades: Option<usize>, shift: usize, slope: usize, level: usize, out: usize },
}

/// The second half of a layer: what it makes of each word alone.
enum Inner {
    One { gate: Matrix, up: Matrix, down: Matrix },
    /// The gates may be in one tensor with the others, before them. What is shared has a gate of its own.
    Some { suits: usize, gate: usize, up: Option<usize>, down: usize, shared: Option<([usize; 3], usize)> },
}

/// The places of a layer's tensors in the store.
struct Layer {
    level: usize,
    before: Before,
    after: Option<(usize, usize)>,
    factors: Option<usize>,
    inner_level: usize,
    inner: Inner,
}

pub struct Writer {
    ggml: &'static Ggml,
    family: Family,
    weights: Split,
    /// The card its last layers are on, and how many: one more than there are when what comes after them is there too.
    card: Option<(Card, u64)>,
    pub sizes: Sizes,
    layers: Vec<Layer>,
    words: usize,
    level: usize,
    /// The table of words itself, where the file has no other.
    out: Matrix,
}

impl Sizes {
    fn of(keys: &Keys, family: &Family) -> Result<Sizes, Unfit> {
        // What would change the numbers and is not done here is refused, not passed over.
        let mut known = vec![
            "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
            "attention.key_length", "attention.value_length", "attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.dimension_count",
            "rope.scaling.type", "rope.scaling.factor", "rope.scaling.original_context_length", "rope.scaling.finetuned", "vocab_size", "pooling_type",
        ];
        if family.near.is_some() {
            known.extend(["attention.sliding_window", "attention.sliding_window_pattern", "rope.freq_base_swa", "final_logit_softcapping", "logit_scale"]);
        }
        if family.mixes {
            known.extend(["expert_count", "expert_used_count", "expert_feed_forward_length", "expert_shared_feed_forward_length"]);
        }
        if family.sums.is_some() {
            // A text has one place a word: the three it has among images are then the same, and turn as one.
            known.extend([
                "full_attention_interval", "attention.recurrent_layers", "nextn_predict_layers", "ssm.conv_kernel", "ssm.group_count", "ssm.inner_size",
                "ssm.state_size", "ssm.time_step_rank", "ssm.v_head_reordered", "rope.dimension_sections", "rope.mrope_section", "rope.mrope_interleaved",
                "mrope_sections", "image_token_id", "vision_start_token_id", "vision_end_token_id", "vision.",
            ]);
        }
        keys.only("", &known)?;
        if keys.says("pooling_type") && keys.file.whole(&keys.name("pooling_type")) != Some(0) {
            return unfit("pooling_type: a model that gives a vector does not write");
        }
        let (width, heads) = (keys.whole("embedding_length", 1 << 16)?, keys.whole("attention.head_count", 1 << 10)?);
        let written = keys.whole("block_count", 1 << 10)?;
        // The last ones are of another model, which writes words ahead.
        let ahead = if keys.says("nextn_predict_layers") { keys.file.whole(&keys.name("nextn_predict_layers")).unwrap_or(u64::MAX) } else { 0 };
        let Some(layers) = written.checked_sub(ahead).filter(|layers| *layers > 0) else {
            return unfit(format!("nextn_predict_layers: {ahead} of {written} layers"));
        };
        let sums = Sizes::sums(keys, family, layers)?;
        let shared = match keys.file.numbers(&keys.name("attention.head_count_kv")) {
            // Layer by layer: none where nothing is looked at, the same everywhere else.
            Some(listed) => {
                let looks = listed.iter().zip(&sums).filter(|(_, sums)| !**sums).map(|(one, _)| one);
                let mut looks = looks.map(|one| if let Number::Whole(one) = one { u64::try_from(one).unwrap_or(0) } else { 0 });
                let first = looks.next().unwrap_or(0);
                if listed.len() as u64 != written || first == 0 || first > heads || looks.any(|one| one != first) {
                    return unfit("attention.head_count_kv is not the same in all the layers that look");
                }
                first
            }
            None => keys.whole_or("attention.head_count_kv", heads, heads)?,
        };
        let head = keys.whole_or("attention.key_length", 1 << 12, width / heads)?;
        let turns = keys.whole_or("rope.dimension_count", head.max(1), head.max(1))?;
        let same = keys.whole_or("attention.value_length", 1 << 12, head)? == head && turns % 2 == 0;
        if heads % shared != 0 || head == 0 || head % 4 != 0 || !same {
            return unfit(format!("{heads} heads on {shared}, of {head} numbers"));
        }
        let mixture = if family.mixes {
            let (all, few) = (keys.whole("expert_count", 1 << 14)?, keys.whole("expert_used_count", 1 << 8)?);
            if few > all {
                return unfit(format!("expert_used_count: {few} of {all}"));
            }
            Some(Mixture { all, few, inner: keys.whole("expert_feed_forward_length", 1 << 20)?, shared: keys.whole_or("expert_shared_feed_forward_length", 1 << 20, 0)? })
        } else {
            None
        };
        let summary = if sums.contains(&true) { Some(Sizes::summary(keys)?) } else { None };
        let factor = keys.real_or("rope.scaling.factor", 1.0)?;
        match keys.file.text(&keys.name("rope.scaling.type")) {
            Some("none") => {}
            None | Some("linear") if keys.says("rope.scaling.type") || !keys.says("rope.scaling.factor") => {}
            said => return unfit(format!("rope.scaling.factor: places brought closer in the way {said:?}")),
        }
        let closer = if keys.file.text(&keys.name("rope.scaling.type")) == Some("linear") { 1.0 / factor } else { 1.0 };
        let base = keys.real_or("rope.freq_base", 10_000.0)?;
        let nearness = keys.whole_or("attention.sliding_window", 1 << 26, 0)?;
        let near = if nearness == 0 { vec![false; layers as usize] } else { Sizes::near(keys, family, layers)? };
        let words = keys.file.tensor("token_embd.weight").map_or(0, |table| table.dims[1]);
        // The largest of this family alone weighs by the width it would have had.
        let weighs = if family.name == "gemma3" && layers == 62 { width / heads } else { head };
        Ok(Sizes {
            layers, width, heads, shared, head, turns, sums, summary, mixture, parts: Sizes::parts(keys, turns),
            inner: if mixture.is_some() { 0 } else { keys.whole("feed_forward_length", 1 << 20)? }, words, longest: keys.whole("context_length", 1 << 26)?,
            least: keys.real("attention.layer_norm_rms_epsilon")?, base, closer, weighs: 1.0 / (weighs as f32).sqrt(), near, nearness,
            near_base: keys.real_or("rope.freq_base_swa", if family.near_base > 0.0 { family.near_base } else { base })?,
            larger: keys.real_or("logit_scale", 1.0)?, bound: if keys.says("final_logit_softcapping") { Some(keys.real("final_logit_softcapping")?) } else { None },
        })
    }

    /// Which layers sum up what came before: as the file lists them, or all but one of so many.
    fn sums(keys: &Keys, family: &Family, layers: u64) -> Result<Vec<bool>, Unfit> {
        let Some(usual) = family.sums else { return Ok(vec![false; layers as usize]) };
        if let Some(listed) = keys.file.numbers(&keys.name("attention.recurrent_layers")) {
            if (listed.len() as u64) < layers {
                return unfit(format!("attention.recurrent_layers: {} of {layers}", listed.len()));
            }
            return Ok(listed.iter().take(layers as usize).map(|one| one != Number::Whole(0) && one != Number::Truth(false)).collect());
        }
        let of = keys.whole_or("full_attention_interval", 1 << 10, usual)?;
        Ok((1..=layers).map(|at| at % of != 0).collect())
    }

    fn summary(keys: &Keys) -> Result<Summary, Unfit> {
        let whole = |key: &str, most: u64| keys.whole(key, most);
        let (width, heads, shared) = (whole("ssm.state_size", 1 << 12)?, whole("ssm.time_step_rank", 1 << 10)?, whole("ssm.group_count", 1 << 10)?);
        let window = whole("ssm.conv_kernel", 1 << 6)?;
        if width * heads != whole("ssm.inner_size", 1 << 22)? || heads % shared != 0 || window < 2 || width % 4 != 0 {
            return unfit(format!("a summary of {heads} heads on {shared}, of {width} numbers, through {window}"));
        }
        if keys.says("ssm.v_head_reordered") && !keys.truth("ssm.v_head_reordered")? {
            return unfit("ssm.v_head_reordered: heads in the order of the first files are not known here");
        }
        Ok(Summary { width, heads, shared, window })
    }

    fn parts(keys: &Keys, turns: u64) -> Option<[u32; 4]> {
        let listed = keys.file.numbers(&keys.name("rope.dimension_sections"))?;
        let parts: Vec<u32> = listed.iter().filter_map(|one| if let Number::Whole(one) = one { u32::try_from(one).ok() } else { None }).collect();
        let parts = <[u32; 4]>::try_from(parts).ok().filter(|_| listed.len() == 4)?;
        let all = parts.iter().try_fold(0u32, |all, part| all.checked_add(*part))?;
        // They are dealt out in turn: a pair past its part would turn with a fourth place, which nothing here has.
        let each = (0..all).all(|pair| pair < 3 * parts[pair as usize % 3]);
        (each && u64::from(all) * 2 == turns).then_some(parts)
    }

    /// Which layers look only near them: as the file lists them, or all but one of so many.
    fn near(keys: &Keys, family: &Family, layers: u64) -> Result<Vec<bool>, Unfit> {
        let name = keys.name("attention.sliding_window_pattern");
        if let Some(listed) = keys.file.numbers(&name) {
            if listed.len() as u64 != layers {
                return unfit(format!("which of {} layers look near, where there are {layers}", listed.len()));
            }
            return Ok(listed.iter().map(|one| one != Number::Whole(0) && one != Number::Truth(false)).collect());
        }
        let of = keys.whole_or("attention.sliding_window_pattern", 1 << 10, family.near.unwrap_or(1))?;
        Ok((0..layers).map(|at| at % of < of - 1).collect())
    }
}

impl Writer {
    pub fn open(ggml: &'static Ggml, path: &Path) -> Result<Writer, Unfit> {
        Writer::open_on(ggml, path, None)
    }

    /// The same, with so many of its layers on a card, from the last one.
    pub fn open_on(ggml: &'static Ggml, path: &Path, card: Option<(Card, u64)>) -> Result<Writer, Unfit> {
        let card = card.filter(|(_, layers)| *layers > 0);
        let (file, head) = open(path)?;
        let said = head.text("general.architecture").unwrap_or_default();
        let Some(family) = FAMILIES.iter().find(|known| known.name == said) else {
            return unfit(format!("the family \"{}\" is not known here", said.escape_debug()));
        };
        let sizes = Sizes::of(&Keys::of(&head, family.name)?, family)?;
        let Sizes { width, inner, .. } = sizes;
        if let (Some(summary), true) = (sizes.summary, card.is_some()) {
            if !SUMMED_ON_CARDS.contains(&summary.width) {
                return unfit(format!("a summary {} wide, which cards do not know", summary.width));
            }
        }
        let (all, few) = (sizes.head * sizes.heads, sizes.head * sizes.shared);
        let mut parts = Parts::of(&head);
        let words = parts.tensor("token_embd.weight".into(), [width, sizes.words], false)?;
        let level = parts.tensor("output_norm.weight".into(), [width, 1], true)?;
        let own = parts.maybe("output.weight".into(), [width, sizes.words], false)?;
        // What comes after the last layer is on the card when all the layers are. The table of words, which is looked up
        // off it, is then there a second time if it is also what words are awaited by.
        let whole = card.as_ref().is_some_and(|(_, layers)| *layers > sizes.layers);
        let own = own.or_else(|| whole.then(|| parts.again(words)));
        let out = Matrix { by: own.unwrap_or(words), shift: parts.maybe("output.bias".into(), [sizes.words, 1], true)? };
        // One list of factors for all the layers, under the first one's name or under none.
        let factors = parts.maybe("rope_freqs.weight".into(), [sizes.turns / 2, 1], true)?;
        if family.sums.is_some() {
            // What sees and what writes ahead, in files that hold them too.
            ["v.", "mm.", "mtp."].into_iter().for_each(|start| parts.leave(start));
            (sizes.layers..head.whole(&format!("{said}.block_count")).unwrap_or(0)).for_each(|at| parts.leave(format!("blk.{at}.")));
        }
        let mut layers = Vec::with_capacity(sizes.layers as usize);
        for at in 0..sizes.layers {
            let name = |part: &str, end: &str| format!("blk.{at}.{part}.{end}");
            let level = |parts: &mut Parts, part: &str, width: u64| parts.tensor(name(part, "weight"), [width, 1], true);
            let matrix = |parts: &mut Parts, part: &str, from: u64, to: u64| {
                Ok::<Matrix, Unfit>(Matrix { by: parts.tensor(name(part, "weight"), [from, to], false)?, shift: parts.maybe(name(part, "bias"), [to, 1], true)? })
            };
            let p = &mut parts;
            let first = level(p, "attn_norm", width)?;
            let before = match sizes.summary {
                Some(summary) if sizes.sums[at as usize] => {
                    let (swept, wide) = (summary.swept(), summary.width * summary.heads);
                    let plain = |p: &mut Parts, part: &str, from: u64, to: u64| p.tensor(name(part, "weight"), [from, to], false);
                    let whole = p.maybe(name("attn_qkv_gate", "weight"), [width, swept + wide], false)?;
                    let (all, door) = match whole {
                        Some(whole) => (whole, None),
                        None => (plain(p, "attn_qkv", width, swept)?, Some(plain(p, "attn_gate", width, wide)?)),
                    };
                    let both = p.maybe(name("ssm_beta_alpha", "weight"), [width, 2 * summary.heads], false)?;
                    let (takes, fades) = match both {
                        Some(both) => (both, None),
                        None => (plain(p, "ssm_beta", width, summary.heads)?, Some(plain(p, "ssm_alpha", width, summary.heads)?)),
                    };
                    // One tensor, under the name of either of the two programs that write these files.
                    let shift = match p.maybe(name("ssm_dt", "bias"), [summary.heads, 1], true)? {
                        Some(shift) => shift,
                        None => p.tensor(format!("blk.{at}.ssm_dt"), [summary.heads, 1], true)?,
                    };
                    Before::Sums {
                        all, door, window: p.tensor(name("ssm_conv1d", "weight"), [summary.window, swept], true)?, takes, fades, shift,
                        slope: p.tensor(format!("blk.{at}.ssm_a"), [summary.heads, 1], true)?, level: level(p, "ssm_norm", summary.width)?, out: plain(p, "ssm_out", wide, width)?,
                    }
                }
                _ => Before::Looks {
                    asks: matrix(p, "attn_q", width, if family.doubled { 2 * all } else { all })?,
                    keys: matrix(p, "attn_k", width, few)?,
                    values: matrix(p, "attn_v", width, few)?,
                    levels: if family.levels { Some((level(p, "attn_q_norm", sizes.head)?, level(p, "attn_k_norm", sizes.head)?)) } else { None },
                    door: if family.gate { Some(p.tensor(name("attn_gate", "weight"), [width, all], false)?) } else { None },
                    out: matrix(p, "attn_output", all, width)?,
                },
            };
            layers.push(Layer {
                level: first,
                before,
                after: if family.after.is_some() { Some((level(p, "post_attention_norm", width)?, level(p, "post_ffw_norm", width)?)) } else { None },
                factors: p.maybe(name("rope_freqs", "weight"), [sizes.turns / 2, 1], true)?.or(factors),
                inner_level: level(p, family.inner, width)?,
                inner: match sizes.mixture {
                    Some(mix) => {
                        let both = head.tensor(&name("ffn_gate_up_exps", "weight")).is_some();
                        let mut many = |part: &str, from: u64, to: u64| p.many(name(part, "weight"), [from, to, mix.all], false);
                        let (gate, up) = if both {
                            (many("ffn_gate_up_exps", width, 2 * mix.inner)?, None)
                        } else {
                            (many("ffn_gate_exps", width, mix.inner)?, Some(many("ffn_up_exps", width, mix.inner)?))
                        };
                        let down = many("ffn_down_exps", mix.inner, width)?;
                        let mut one = |part: &str, from: u64, to: u64| p.tensor(name(part, "weight"), [from, to], false);
                        let shared = if mix.shared > 0 {
                            let three = [one("ffn_gate_shexp", width, mix.shared)?, one("ffn_up_shexp", width, mix.shared)?, one("ffn_down_shexp", mix.shared, width)?];
                            Some((three, one("ffn_gate_inp_shexp", width, 1)?))
                        } else {
                            None
                        };
                        Inner::Some { suits: one("ffn_gate_inp", width, mix.all)?, gate, up, down, shared }
                    }
                    None => Inner::One { gate: matrix(p, "ffn_gate", width, inner)?, up: matrix(p, "ffn_up", width, inner)?, down: matrix(p, "ffn_down", inner, width)? },
                },
            });
        }
        let first = sizes.layers.saturating_sub(card.as_ref().map_or(0, |(_, layers)| *layers));
        let there = |at: usize, name: &str| match name.strip_prefix("blk.").and_then(|rest| rest.split('.').next()?.parse::<u64>().ok()) {
            Some(layer) => layer >= first,
            None => whole && at != words,
        };
        let weights = parts.placed(ggml, &file, card.as_ref().map(|(card, _)| card), there)?;
        Ok(Writer { ggml, family: *family, weights, card, sizes, layers, words, level, out })
    }

    /// The bytes a session of `room` words keeps from its start to its end.
    pub fn keeps(&self, room: usize) -> u64 {
        self.kept((room as u64).saturating_add(GROWS - 1) / GROWS * GROWS).iter().fold(0, |all, shape| all.saturating_add(shape.kind.bytes(shape.dims).unwrap_or(u64::MAX)))
    }

    /// Whether the layer of a shape `kept` gives is on the card: what a layer keeps is where the layer is.
    fn away(&self, at: usize) -> bool {
        let count = self.layers.len();
        self.card.as_ref().is_some_and(|(_, layers)| at % count >= count.saturating_sub(*layers as usize))
    }

    /// The bytes a session of `room` words keeps in the machine's own memory from its start to its end.
    pub fn keeps_here(&self, room: usize) -> u64 {
        self.kept((room as u64).next_multiple_of(GROWS)).iter().enumerate().filter(|(at, _)| !self.away(*at))
            .fold(0, |all, (_, shape)| all.saturating_add(shape.kind.bytes(shape.dims).unwrap_or(u64::MAX)))
    }

    /// What is kept of a text, layer by layer: the keys then the values of each word, in two bytes a number; or what the
    /// window last saw, then the summary.
    fn kept(&self, room: u64) -> Vec<Shape> {
        let Sizes { head, shared, summary, .. } = &self.sizes;
        let part = |second: bool| {
            self.sizes.sums.iter().enumerate().map(move |(at, sums)| {
                let (kind, dims) = match (summary, second) {
                    (Some(one), false) if *sums => (Kind::F32, [one.window - 1, one.swept(), 1, 1]),
                    (Some(one), true) if *sums => (Kind::F32, [one.width * one.heads, one.width, 1, 1]),
                    _ => (Kind::F16, [head * shared, room, 1, 1]),
                };
                Shape { name: format!("{}.{at}", if second { "values" } else { "keys" }), kind, dims, at: 0 }
            })
        };
        part(false).chain(part(true)).collect()
    }

    /// A text to be read by this model, of `room` words at most.
    pub fn session(&self, room: usize, means: Means) -> Result<Session<'_>, Unfit> {
        if room == 0 || room as u64 > self.sizes.longest {
            return unfit(format!("a text of {room} words, where the model takes {}", self.sizes.longest));
        }
        let card = self.card.as_ref().map(|(card, _)| card);
        let shapes = self.kept((room as u64).next_multiple_of(GROWS));
        // A card says for itself that it has no room: the limit is the machine's own memory.
        let keeps = self.keeps_here(room);
        let Some(left) = means.bytes.checked_sub(keeps) else {
            return unfit(format!("a text of {room} words keeps {keeps} bytes, where {} may be taken", means.bytes));
        };
        let kept = Split::of(
            &shapes, |at, _| self.away(at),
            |shapes| Store::blank(self.ggml, None, shapes), |shapes| Store::blank(self.ggml, card, shapes),
        )?;
        let cards: Vec<Card> = card.into_iter().cloned().collect();
        let size = self.steps() + self.weights.len() + kept.len();
        Ok(Session { model: self, kept, runner: Runner::new(self.ggml, &cards, means.threads, size, left)?, same: None, left, read: 0, place: 0, room, ahead: None })
    }

    /// More than the operations of one graph.
    fn steps(&self) -> usize {
        // A mixture adds up what each of its few makes.
        self.layers.len() * (64 + self.sizes.mixture.map_or(0, |mix| 40 + 2 * mix.few as usize)) + 48
    }
}

/// Which words' next word is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    Last,
    Each,
}

/// The graph of one word, for those that follow it: what it may look at, and where each thing is given to it.
struct Same {
    graph: Again,
    seen: u64,
    word: usize,
    turn: usize,
    /// Each with how far back it looks.
    sights: [Option<(usize, u64)>; 2],
    row: Option<usize>,
}

fn numbers(made: Vec<f32>) -> Result<Vec<f32>, Unfit> {
    // By many at once: with no way out between two of them, the machine reads several together.
    if made.chunks(4096).any(|some| some.iter().fold(false, |not, one| not | !one.is_finite())) {
        return unfit("this model gives what is no number");
    }
    Ok(made)
}

/// A text being read or written: what the model keeps of the words it has read.
pub struct Session<'m> {
    model: &'m Writer,
    kept: Split,
    runner: Runner,
    same: Option<Same>,
    /// The bytes that may be taken over what is kept.
    left: u64,
    read: usize,
    /// The place of the next word: what is seen in a picture takes fewer of them than it takes room.
    place: usize,
    room: usize,
    ahead: Option<Known>,
}

/// Where things stood before words were read ahead, and which.
struct Known {
    read: usize,
    place: usize,
    summary: Vec<u8>,
    words: Vec<u32>,
}

/// What goes through the graph: words, or what is seen in a picture.
#[derive(Clone, Copy)]
enum Input<'a> {
    Words(&'a [u32]),
    /// Some of its vectors, how many there are across it, and which is the first of these.
    Seen { vectors: &'a [f32], wide: usize, first: usize },
}

impl Session<'_> {
    /// How many words were read, each vector of a picture counting for one.
    pub fn len(&self) -> usize {
        self.read
    }

    pub fn is_empty(&self) -> bool {
        self.read == 0
    }

    /// The place of the next word in the text.
    pub fn place(&self) -> usize {
        self.place
    }

    /// Forget all but the first words, as if the others had never been read; how many are still held. A summary cannot
    /// lose its last words: a model that keeps one forgets them all. So does one that saw a picture, whose words have
    /// places that are not told by their count.
    pub fn keep(&mut self, words: usize) -> usize {
        self.ahead = None;
        if words < self.read && (self.model.sizes.summary.is_some() || self.place != self.read) {
            self.kept.clear();
            (self.read, self.place) = (0, 0);
        }
        if words < self.read {
            (self.read, self.place) = (words, words);
        }
        self.read
    }

    /// Whether the first words can be kept without the others.
    pub fn goes_back(&self) -> bool {
        self.model.sizes.summary.is_none()
    }

    /// Read words that may not be what comes next, and say for each how much each word is awaited after it; `stay` is told
    /// how many were right before anything else is read. None where they cannot be read together, for want of memory or
    /// because one of them, which may be wrong, gives no numbers: all is then as it was. Read together, words give the
    /// numbers they give one by one but for their last bits.
    pub fn ahead(&mut self, words: &[u32]) -> Result<Option<Vec<f32>>, Unfit> {
        if words.len() > BATCH || words.len() > self.room - self.read || self.counted(words.len(), words.len() as u64 * self.model.sizes.words * 4).is_err() {
            return Ok(None);
        }
        // A summary cannot lose its last words: it is kept as it was before them.
        let mut summary = Vec::new();
        for (at, rows) in self.summary() {
            self.kept.save(at, rows, &mut summary)?;
        }
        if words.iter().any(|word| u64::from(*word) >= self.model.sizes.words) {
            return Ok(None);
        }
        let known = Known { read: self.read, place: self.place, summary, words: words.to_vec() };
        let Ok(made) = self.steps(words, Want::Each) else {
            // Of what is kept, only a summary changed below where the reading was.
            self.again(&known)?;
            return Ok(None);
        };
        self.ahead = Some(known);
        Ok(Some(made))
    }

    /// Be again where things stood before words were read ahead.
    fn again(&mut self, known: &Known) -> Result<(), Unfit> {
        (self.read, self.place) = (known.read, known.place);
        let mut left = &known.summary[..];
        for (at, rows) in self.summary() {
            left = self.kept.restore(at, rows, left)?;
        }
        Ok(())
    }

    /// Of the words read ahead, only these first ones were right: the others were never read.
    pub fn stay(&mut self, words: usize) -> Result<(), Unfit> {
        let Some(before) = self.ahead.take() else { return if words == 0 { Ok(()) } else { unfit("no word was read ahead") } };
        if words >= before.words.len() {
            return Ok(());
        }
        (self.read, self.place) = (before.read + words, before.place + words);
        if self.model.sizes.summary.is_none() {
            return Ok(());
        }
        // Taken up again as it was, it sums up those that were right.
        self.again(&before)?;
        if words > 0 {
            self.whole(|session| session.step(Input::Words(&before.words[..words]), &[]))?;
            (self.read, self.place) = (self.read + words, self.place + words);
        }
        Ok(())
    }

    /// The tensors that hold a summary, and their rows.
    fn summary(&self) -> Vec<(usize, u64)> {
        let sums = &self.model.sizes.sums;
        self.rows(0).filter(|(at, _)| sums[at % sums.len()]).collect()
    }

    /// How many rows of what is kept hold something, tensor by tensor.
    fn rows(&self, read: u64) -> impl Iterator<Item = (usize, u64)> + use<> {
        let layers = self.model.layers.len();
        let sums = self.model.sizes.sums.clone();
        let (window, square) = self.model.sizes.summary.map_or((0, 0), |one| (one.swept(), one.width));
        (0..2 * layers).map(move |at| (at, if !sums[at % layers] { read } else if at < layers { window } else { square }))
    }

    /// What is held of the words read, to be taken up again by a session of the same model.
    pub fn save(&self) -> Result<Vec<u8>, Unfit> {
        let mut out = Vec::new();
        for (at, rows) in self.rows(self.read as u64) {
            self.kept.save(at, rows, &mut out)?;
        }
        Ok(out)
    }

    /// Take up again what `save` gave after so many words. What does not hold together leaves nothing read.
    pub fn restore(&mut self, bytes: &[u8], words: usize) -> Result<(), Unfit> {
        self.restore_at(bytes, words, words)
    }

    /// The same, where the next word is at this place: pictures were seen among those.
    pub fn restore_at(&mut self, bytes: &[u8], words: usize, place: usize) -> Result<(), Unfit> {
        self.kept.clear();
        self.ahead = None;
        (self.read, self.place) = (0, 0);
        if words == 0 || words > self.room || place == 0 || place > words {
            return unfit(format!("{words} words, where {} have room, the next at {place}", self.room));
        }
        let mut left = bytes;
        for (at, rows) in self.rows(words as u64) {
            match self.kept.restore(at, rows, left) {
                Ok(rest) => left = rest,
                Err(why) => {
                    // What was put back before it is no summary of anything.
                    self.kept.clear();
                    return Err(why.into());
                }
            }
        }
        if !left.is_empty() {
            self.kept.clear();
            return unfit("more than was saved");
        }
        (self.read, self.place) = (words, place);
        Ok(())
    }

    /// Read these words after those before; for the last, or for each, how much each word of the vocabulary is awaited
    /// next.
    pub fn read(&mut self, words: &[u32], want: Want) -> Result<Vec<f32>, Unfit> {
        self.ahead = None;
        if words.is_empty() || words.len() > self.room - self.read {
            return unfit(format!("{} words, where {} have room", words.len(), self.room - self.read));
        }
        if let Some(word) = words.iter().find(|word| u64::from(**word) >= self.model.sizes.words) {
            return unfit(format!("the word {word}, in a vocabulary of {}", self.model.sizes.words));
        }
        let given = if want == Want::Each { words.len() as u64 } else { 1 } * self.model.sizes.words * 4;
        self.counted(words.len(), given)?;
        self.whole(|session| session.steps(words, want))
    }

    /// Read what is seen in a picture after what was read before: its vectors, row after row from the top, so many across.
    pub fn see(&mut self, vectors: &[f32], wide: usize) -> Result<(), Unfit> {
        self.ahead = None;
        let width = self.model.sizes.width as usize;
        if self.model.sizes.parts.is_none() {
            return unfit("this model has no places for what is seen");
        }
        let count = vectors.len() / width;
        if wide == 0 || count == 0 || count * width != vectors.len() || count % wide != 0 {
            return unfit(format!("{} numbers are no picture of {wide} across, for a model of {width}", vectors.len()));
        }
        if count > self.room - self.read {
            return unfit(format!("a picture of {count} vectors, where {} have room", self.room - self.read));
        }
        self.counted(count, (vectors.len() * 4) as u64)?;
        self.whole(|session| {
            for (at, vectors) in vectors.chunks(BATCH * width).enumerate() {
                session.step(Input::Seen { vectors, wide, first: at * BATCH }, &[])?;
                session.read += vectors.len() / width;
            }
            session.place += wide.max(count / wide);
            Ok(())
        })
    }

    /// What is given, and who may look at what, are ours to hold: counted before they are made.
    fn counted(&self, count: usize, given: u64) -> Result<(), Unfit> {
        let sight = 4 * count.min(BATCH) as u64 * ((self.read + count) as u64).next_multiple_of(GROWS);
        if given.saturating_add(sight) > self.left {
            return unfit(format!("a reading of {} bytes, where {} may be taken", given.saturating_add(sight), self.left));
        }
        Ok(())
    }

    /// Read all of something, or nothing of it.
    fn whole<T>(&mut self, read: impl FnOnce(&mut Self) -> Result<T, Unfit>) -> Result<T, Unfit> {
        let (before, place) = (self.read, self.place);
        let made = read(self);
        if made.is_err() {
            (self.read, self.place) = (before, place);
            // Some layers may have summed up words that others have not: those that sum up start again.
            if self.model.sizes.summary.is_some() {
                self.kept.clear();
                (self.read, self.place) = (0, 0);
            }
        }
        made
    }

    fn steps(&mut self, words: &[u32], want: Want) -> Result<Vec<f32>, Unfit> {
        let mut out = Vec::new();
        let chunks = words.chunks(BATCH).count();
        for (at, chunk) in words.chunks(BATCH).enumerate() {
            let wanted: Vec<u32> = match want {
                Want::Each => (0..chunk.len() as u32).collect(),
                Want::Last if at + 1 == chunks => vec![chunk.len() as u32 - 1],
                Want::Last => Vec::new(),
            };
            out.extend(self.step(Input::Words(chunk), &wanted)?);
            self.read += chunk.len();
            self.place += chunk.len();
        }
        Ok(out)
    }

    fn step(&mut self, input: Input, wanted: &[u32]) -> Result<Vec<f32>, Unfit> {
        let model = self.model;
        let (sizes, family) = (&model.sizes, &model.family);
        let Sizes { heads, shared, head, least, nearness, .. } = *sizes;
        let (past, place) = (self.read as u64, self.place as i32);
        let count = match input {
            Input::Words(words) => words.len(),
            Input::Seen { vectors, .. } => vectors.len() / sizes.width as usize,
        } as u64;
        let seen = (past + count).next_multiple_of(GROWS);
        let held = |at: usize| model.weights.node(at);
        let places: Vec<Node> = (0..self.kept.len()).map(|at| self.kept.node(at)).collect();
        // One word after another goes through the same graph, for as long as it has room for what is looked at.
        let alone = count == 1 && wanted == [0];
        if let (Input::Words(words), Some(mut same)) = (input, self.same.take().filter(|same| alone && same.seen == seen)) {
            same.graph.rows(same.word, words)?;
            same.graph.places(same.turn, &[place])?;
            for (at, reach) in same.sights.iter().flatten() {
                same.graph.sight(*at, |_, other| other <= past && past - other < *reach)?;
            }
            if let Some(at) = same.row {
                same.graph.place(at, &[past])?;
            }
            let next = self.runner.again(&same.graph, &model.weights.stores(), &self.kept.stores_mut())?.remove(0);
            self.same = Some(same);
            return numbers(next);
        }
        let mut graph = Graph::new(model.ggml, model.steps(), model.weights.stores(), self.kept.stores_mut())?;
        let g = &mut graph;
        let level = |g: &mut Graph, node: Node, least: f32, by: usize| {
            let node = g.leveled(node, least, false)?;
            g.times(node, held(by))
        };
        let through = |g: &mut Graph, by: Matrix, node: Node| {
            let node = g.through(held(by.by), node)?;
            by.shift.map_or(Ok(node), |shift| g.add(node, held(shift)))
        };
        let after = family.after.map(|own| if own > 0.0 { own } else { least }).unwrap_or(least);
        let word = g.inputs();
        let mut text = match input {
            Input::Words(words) => g.rows(held(model.words), words)?,
            Input::Seen { vectors, .. } => g.numbers(vectors, sizes.width)?,
        };
        match family.enter {
            Enter::Larger if matches!(input, Input::Words(_)) => text = g.scaled(text, (sizes.width as f32).sqrt())?,
            Enter::Levelled => text = g.leveled(text, least, false)?,
            _ => {}
        }
        let (turn, mut row) = (g.inputs(), None);
        let (turns, parts) = match input {
            Input::Words(_) => (g.places(&(place..place + count as i32).collect::<Vec<_>>())?, None),
            // When it is seen, how far down and how far across, and a fourth that is of no use.
            Input::Seen { wide, first, .. } => {
                let each = |of: fn(usize, usize) -> usize| (first..first + count as usize).map(move |at| place + of(at, wide) as i32);
                let all: Vec<i32> = each(|_, _| 0).chain(each(|at, wide| at / wide)).chain(each(|at, wide| at % wide)).chain((0..count).map(|_| 0)).collect();
                (g.places(&all)?, sizes.parts)
            }
        };
        let mut sights = [Some((g.inputs(), u64::MAX)), None];
        let sight = g.sight(count, seen, |looker, other| other <= past + looker)?;
        let near = if sizes.near.contains(&true) {
            sights[1] = Some((g.inputs(), nearness));
            Some(g.sight(count, seen, |looker, other| other <= past + looker && past + looker - other < nearness)?)
        } else {
            None
        };
        let last = model.layers.len() - 1;
        for (at, layer) in model.layers.iter().enumerate() {
            let (sight, base, scale) = match near {
                Some(near) if sizes.near[at] => (near, sizes.near_base, 1.0),
                _ => (sight, sizes.base, sizes.closer),
            };
            let rope = Rope { dims: sizes.turns, halves: family.halves, base, scale, factors: layer.factors.map(held) };
            let mut input = level(g, text, least, layer.level)?;
            let crops = at == last && !wanted.is_empty();
            let (first, second) = (places[at], places[at + model.layers.len()]);
            let mut looked = match (&layer.before, sizes.summary) {
                (Before::Looks { asks, keys, values, levels, door, out }, _) => {
                    let cut = |g: &mut Graph, by: Matrix, heads: u64| {
                        let node = through(g, by, input)?;
                        let width = node.dims()[0] / heads;
                        g.shaped(node, [width, heads, count, 1])
                    };
                    let (mut asks, mut keys, values) = (cut(g, *asks, heads)?, cut(g, *keys, shared)?, cut(g, *values, shared)?);
                    let mut gate = None;
                    if family.doubled {
                        let after = g.slice(asks, false, head, head)?;
                        let after = g.laid(after)?;
                        gate = Some(g.shaped(after, [head * heads, count, 1, 1])?);
                        asks = g.slice(asks, false, 0, head)?;
                    }
                    if let Some((ask, key)) = levels {
                        (asks, keys) = (level(g, asks, least, *ask)?, level(g, keys, least, *key)?);
                    }
                    if sizes.near[at] || !family.near_only {
                        (asks, keys) = match parts {
                            Some(parts) => (g.rope_by_four(asks, turns, rope, parts, true)?, g.rope_by_four(keys, turns, rope, parts, true)?),
                            None => (g.rope(asks, turns, rope)?, g.rope(keys, turns, rope)?),
                        };
                    }
                    // What is new goes after what was kept, then all of it is looked at.
                    let mut keep = |g: &mut Graph, new: Node, place: Node| {
                        let new = g.shaped(new, [head * shared, count, 1, 1])?;
                        row = Some(g.place(place, new, &(past..past + count).collect::<Vec<_>>())?);
                        let all = g.part(place, 0, seen)?;
                        let all = g.shaped(all, [head, shared, seen, 1])?;
                        g.turned(all, [0, 2, 1, 3])
                    };
                    let (keys, values) = (keep(g, keys, first)?, keep(g, values, second)?);
                    let asks = g.turned(asks, [0, 2, 1, 3])?;
                    let looked = g.look(asks, keys, values, Some(sight), sizes.weighs)?;
                    let mut looked = g.shaped(looked, [head * heads, count, 1, 1])?;
                    if crops {
                        looked = g.rows(looked, wanted)?;
                    }
                    if let Some(door) = door {
                        if crops {
                            input = g.rows(input, wanted)?;
                        }
                        gate = Some(g.through(held(*door), input)?);
                    } else if let (Some(whole), true) = (gate, crops) {
                        gate = Some(g.rows(whole, wanted)?);
                    }
                    if let Some(gate) = gate {
                        let gate = g.bent(gate, Bend::Sigmoid)?;
                        looked = g.times(looked, gate)?;
                    }
                    through(g, *out, looked)?
                }
                (Before::Sums { all, door, window, takes, fades, shift, slope, level: by, out }, Some(one)) => {
                    let (swept, wide) = (one.swept(), one.width * one.heads);
                    let all = g.through(held(*all), input)?;
                    let (all, gate) = match door {
                        Some(door) => (all, g.through(held(*door), input)?),
                        None => {
                            let gate = g.slice(all, false, swept, wide)?;
                            (g.slice(all, false, 0, swept)?, g.laid(gate)?)
                        }
                    };
                    let takes = g.through(held(*takes), input)?;
                    let (takes, fades) = match fades {
                        Some(fades) => (takes, g.through(held(*fades), input)?),
                        None => {
                            let (one, two) = (g.slice(takes, false, 0, one.heads)?, g.slice(takes, false, one.heads, one.heads)?);
                            (g.laid(one)?, g.laid(two)?)
                        }
                    };
                    // From here to the summary, all is in the order and the shapes that a card does in three steps; in others,
                    // the numbers are the same and it does them one by one.
                    let takes = g.shaped(takes, [1, one.heads, count, 1])?;
                    let takes = g.bent(takes, Bend::Sigmoid)?;
                    let fades = g.add(fades, held(*shift))?;
                    let fades = g.bent(fades, Bend::Softplus)?;
                    let fades = g.times(fades, held(*slope))?;
                    let fades = g.shaped(fades, [1, one.heads, count, 1])?;
                    // The window starts on the last words of what was read before, and leaves its own last ones.
                    let new = g.flipped(all)?;
                    let over = g.longer(first, new)?;
                    let ends = g.slice(over, false, count, one.window - 1)?;
                    let place = g.strip(first, 0, (one.window - 1) * swept)?;
                    g.write(place, ends)?;
                    let seen = g.swept(over, held(*window))?;
                    let seen = g.bent(seen, Bend::Silu)?;
                    let seen = g.shaped(seen, [one.width, 2 * one.shared + one.heads, count, 1])?;
                    // Of a length of one, not of a mean square of one.
                    let unit = |g: &mut Graph, from: u64| {
                        let some = g.slice(seen, true, from, one.shared)?;
                        let some = g.leveled(some, least / one.width as f32, false)?;
                        g.scaled(some, 1.0 / (one.width as f32).sqrt())
                    };
                    let (asks, keys) = (unit(g, 0)?, unit(g, one.shared)?);
                    let values = g.slice(seen, true, 2 * one.shared, one.heads)?;
                    let summary = g.shaped(second, [one.width, one.width, one.heads, 1])?;
                    let made = g.summed([asks, keys, values], fades, takes, summary)?;
                    let left = g.strip(made, wide * count, wide * one.width)?;
                    let place = g.strip(second, 0, wide * one.width)?;
                    g.write(place, left)?;
                    let looked = g.part(made, 0, count)?;
                    let looked = g.shaped(looked, [one.width, one.heads, count, 1])?;
                    let looked = level(g, looked, least, *by)?;
                    let gate = g.bent(gate, Bend::Silu)?;
                    let gate = g.shaped(gate, [one.width, one.heads, count, 1])?;
                    let looked = g.times(looked, gate)?;
                    let mut looked = g.shaped(looked, [wide, count, 1, 1])?;
                    if crops {
                        looked = g.rows(looked, wanted)?;
                    }
                    g.through(held(*out), looked)?
                }
                (Before::Sums { .. }, None) => return unfit("a layer that sums up, of no size"),
            };
            if crops {
                text = g.rows(text, wanted)?;
            }
            if let Some((by, _)) = layer.after {
                looked = level(g, looked, after, by)?;
            }
            text = g.add(looked, text)?;
            let input = level(g, text, least, layer.inner_level)?;
            let mut inner = match (&layer.inner, sizes.mixture) {
                (Inner::One { gate, up, down }, _) => {
                    let (gate, up) = (through(g, *gate, input)?, through(g, *up, input)?);
                    let inner = g.gated(gate, up, family.bend)?;
                    through(g, *down, inner)?
                }
                (Inner::Some { suits, gate, up, down, shared }, Some(mix)) => {
                    let count = input.dims()[1];
                    let suits = g.through(held(*suits), input)?;
                    let few = g.best(suits, mix.few)?;
                    // The shares of the few among themselves: those they have among all, brought back to one.
                    let suits = g.shaped(suits, [1, mix.all, count, 1])?;
                    let parts = g.picked(suits, few)?;
                    let parts = g.shaped(parts, [mix.few, count, 1, 1])?;
                    let parts = g.shares(parts)?;
                    let parts = g.shaped(parts, [1, mix.few, count, 1])?;
                    let each = g.shaped(input, [sizes.width, 1, count, 1])?;
                    let gate = g.through_some(held(*gate), each, few)?;
                    let (gate, up) = match up {
                        Some(up) => (gate, g.through_some(held(*up), each, few)?),
                        None => {
                            let (one, two) = (g.slice(gate, false, 0, mix.inner)?, g.slice(gate, false, mix.inner, mix.inner)?);
                            (g.laid(one)?, two)
                        }
                    };
                    let made = g.gated(gate, up, family.bend)?;
                    let made = g.through_some(held(*down), made, few)?;
                    let made = g.times(made, parts)?;
                    let mut sum = g.slice(made, true, 0, 1)?;
                    for at in 1..mix.few {
                        let next = g.slice(made, true, at, 1)?;
                        sum = g.add(sum, next)?;
                    }
                    let sum = g.laid(sum)?;
                    let sum = g.shaped(sum, [sizes.width, count, 1, 1])?;
                    match shared {
                        Some(([gate, up, down], door)) => {
                            let (gate, up) = (g.through(held(*gate), input)?, g.through(held(*up), input)?);
                            let made = g.gated(gate, up, family.bend)?;
                            let made = g.through(held(*down), made)?;
                            let door = g.through(held(*door), input)?;
                            let door = g.bent(door, Bend::Sigmoid)?;
                            let made = g.times(made, door)?;
                            g.add(sum, made)?
                        }
                        None => sum,
                    }
                }
                (Inner::Some { .. }, None) => return unfit("a mixture of no size"),
            };
            if let Some((_, by)) = layer.after {
                inner = level(g, inner, after, by)?;
            }
            text = g.add(inner, text)?;
        }
        if wanted.is_empty() {
            // Nothing is asked for but what the layers keep.
            self.runner.run(graph, &[])?;
            return Ok(Vec::new());
        }
        let text = level(g, text, least, model.level)?;
        let mut next = through(g, model.out, text)?;
        if sizes.larger != 1.0 {
            next = g.scaled(next, sizes.larger)?;
        }
        if let Some(bound) = sizes.bound {
            next = g.scaled(next, 1.0 / bound)?;
            next = g.bent(next, Bend::Tanh)?;
            next = g.scaled(next, bound)?;
        }
        if !alone {
            return numbers(self.runner.run(graph, &[next])?.remove(0));
        }
        let (mut made, graph) = self.runner.run_kept(graph, &[next])?;
        self.same = Some(Same { graph, seen, word, turn, sights, row });
        numbers(made.remove(0))
    }
}
