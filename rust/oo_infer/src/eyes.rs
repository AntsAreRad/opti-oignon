//! What turns a picture into what a model reads, run on ggml: the eyes of the Qwen family, from the file made for a model.
//!
//! A picture is cut in squares, four neighbours at a time; every square looks at all the others; then each four make one
//! vector, which takes the place of a word.
use std::path::Path;

use oo_ggml::{Bend, Card, Ggml, Graph, Node, Rope, Runner};

use crate::gguf::Number;
use crate::parts::{open, unfit, Keys, Means, Parts, Split, Unfit};
use crate::picture::Picture;

/// The fewest and the most vectors a picture is made into, where the file does not say.
const FEWEST: u64 = 8;
const MOST: u64 = 46 * 46;

/// What the file says of itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Sizes {
    pub layers: u64,
    pub width: u64,
    pub heads: u64,
    pub inner: u64,
    /// The width of what the model reads.
    pub out: u64,
    /// The side of a square, in points, and that of the table of places, in squares.
    pub patch: u64,
    pub side: u64,
    pub least: f32,
    pub mean: [f32; 3],
    pub spread: [f32; 3],
    /// The fewest and the most points a picture is brought to.
    pub few: u64,
    pub many: u64,
}

/// What multiplies, and what is added.
#[derive(Clone, Copy)]
struct Two(usize, usize);

struct Layer {
    level: Two,
    /// What asks, the keys and the values, one after the other.
    all: Two,
    out: Two,
    inner_level: Two,
    up: Two,
    down: Two,
}

pub struct Eyes {
    ggml: &'static Ggml,
    weights: Split,
    card: Option<Card>,
    pub sizes: Sizes,
    layers: Vec<Layer>,
    squares: [usize; 2],
    shift: usize,
    places: usize,
    level: Two,
    joins: [Two; 2],
}

/// A picture as the eyes want it, before they look at it.
#[derive(Clone)]
pub struct Sight {
    picture: Picture,
    /// How many vectors it makes, across and down.
    pub wide: u32,
    pub high: u32,
}

impl Sight {
    /// The vectors it is made into.
    pub fn room(&self) -> u32 {
        self.wide * self.high
    }

    /// The places it takes in a text: as many as its longer side.
    pub fn places(&self) -> u32 {
        self.wide.max(self.high)
    }
}

impl Sizes {
    fn of(keys: &Keys) -> Result<Sizes, Unfit> {
        keys.only("", &["projector_type", "has_vision_encoder", "has_audio_encoder", "use_gelu", "use_silu", "vision."])?;
        keys.only("vision.", &[
            "vision.projection_dim", "vision.image_size", "vision.patch_size", "vision.embedding_length", "vision.feed_forward_length", "vision.block_count",
            "vision.attention.head_count", "vision.attention.layer_norm_epsilon", "vision.image_mean", "vision.image_std", "vision.spatial_merge_size",
            "vision.is_deepstack_layers", "vision.image_min_pixels", "vision.image_max_pixels", "vision.projector_type",
        ])?;
        let kind = keys.file.text("clip.projector_type").or(keys.file.text("clip.vision.projector_type")).unwrap_or_default();
        if kind != "qwen3vl_merger" {
            return unfit(format!("eyes of the kind \"{}\" are not known here", kind.escape_debug()));
        }
        let not = |key: &str| keys.says(key) && keys.truth(key) != Ok(false);
        if !keys.truth("has_vision_encoder")? || not("has_audio_encoder") || not("use_silu") || !keys.truth("use_gelu")? {
            return unfit("a file that does not see, or not in the way that is known here");
        }
        let deep = keys.file.numbers("clip.vision.is_deepstack_layers");
        if keys.says("vision.is_deepstack_layers") && deep.is_none_or(|deep| deep.iter().any(|one| one != Number::Truth(false) && one != Number::Whole(0))) {
            return unfit("eyes that give more than one vector a place are not known here");
        }
        if keys.whole_or("vision.spatial_merge_size", 1 << 10, 2)? != 2 {
            return unfit("eyes that do not join squares four by four");
        }
        let (width, heads) = (keys.whole("vision.embedding_length", 1 << 14)?, keys.whole("vision.attention.head_count", 1 << 10)?);
        // Four numbers turn together, and ggml looks from rows of sixteen bytes.
        if width % heads != 0 || width / heads % 4 != 0 {
            return unfit(format!("{width} numbers in {heads} heads"));
        }
        // At the most, a picture is then brought to some thirty million points.
        let patch = keys.whole("vision.patch_size", 64)?;
        let three = |key: &str| {
            let listed = keys.file.numbers(&keys.name(key)).map(|listed| listed.iter().map(|one| if let Number::Real(one) = one { one as f32 } else { f32::NAN }).collect::<Vec<_>>());
            listed.and_then(|listed| <[f32; 3]>::try_from(listed).ok()).filter(|three| three.iter().all(|one| one.is_finite())).ok_or_else(|| Unfit(format!("{key} is no colour")))
        };
        let (mean, spread) = (three("vision.image_mean")?, three("vision.image_std")?);
        if spread.iter().any(|one| *one <= 0.0) {
            return unfit("vision.image_std: a colour that does not vary");
        }
        let area = 4 * patch * patch;
        let many = keys.whole_or("vision.image_max_pixels", 1 << 32, MOST * area)?.clamp(area, MOST * area);
        Ok(Sizes {
            layers: keys.whole("vision.block_count", 1 << 10)?, width, heads, inner: keys.whole("vision.feed_forward_length", 1 << 18)?, out: keys.whole("vision.projection_dim", 1 << 16)?,
            patch, side: keys.whole("vision.image_size", 1 << 16)? / patch, least: keys.real("vision.attention.layer_norm_epsilon")?, mean, spread,
            few: keys.whole_or("vision.image_min_pixels", 1 << 32, FEWEST * area)?.min(many), many,
        })
    }

    /// The size a picture is brought to: whole fours of squares, its shape kept as well as they let it.
    fn fit(&self, wide: u32, high: u32) -> (u32, u32) {
        let step = 2.0 * self.patch as f64;
        let (w, h) = (f64::from(wide), f64::from(high));
        let (mut to_w, mut to_h) = (((w / step).round_ties_even() * step).max(step), ((h / step).round_ties_even() * step).max(step));
        if to_w * to_h > self.many as f64 {
            let by = (h * w / self.many as f64).sqrt();
            (to_w, to_h) = ((w / by / step).floor() * step, (h / by / step).floor() * step);
        } else if to_w * to_h < self.few as f64 {
            let by = (self.few as f64 / (h * w)).sqrt();
            (to_w, to_h) = ((w * by / step).ceil() * step, (h * by / step).ceil() * step);
        }
        // What a long thin picture has over the most there may be is taken off its length.
        let (mut to_w, mut to_h) = (to_w.max(step), to_h.max(step));
        if to_w * to_h > self.many as f64 {
            let long = |short: f64| ((self.many as f64 / short / step).floor() * step).max(step);
            if to_w > to_h { to_w = long(to_h) } else { to_h = long(to_w) }
        }
        (to_w as u32, to_h as u32)
    }
}

impl Eyes {
    pub fn open(ggml: &'static Ggml, path: &Path, card: Option<Card>) -> Result<Eyes, Unfit> {
        let (file, head) = open(path)?;
        let sizes = Sizes::of(&Keys::of(&head, "clip")?)?;
        let Sizes { width, inner, patch, side, out, .. } = sizes;
        let mut parts = Parts::of(&head);
        let p = &mut parts;
        let two = |p: &mut Parts, name: String, from: u64, to: u64| {
            Ok::<Two, Unfit>(Two(p.tensor(format!("{name}.weight"), [from, to], false)?, p.tensor(format!("{name}.bias"), [to, 1], true)?))
        };
        let level = |p: &mut Parts, name: String| Ok::<Two, Unfit>(Two(p.tensor(format!("{name}.weight"), [width, 1], true)?, p.tensor(format!("{name}.bias"), [width, 1], true)?));
        let square = [patch, patch, 3, width];
        let squares = [p.block("v.patch_embd.weight".into(), square, false)?, p.block("v.patch_embd.weight.1".into(), square, false)?];
        let shift = p.tensor("v.patch_embd.bias".into(), [width, 1], true)?;
        let places = p.tensor("v.position_embd.weight".into(), [width, side * side], false)?;
        let mut layers = Vec::with_capacity(sizes.layers as usize);
        for at in 0..sizes.layers {
            let name = |part: &str| format!("v.blk.{at}.{part}");
            layers.push(Layer {
                level: level(p, name("ln1"))?, all: two(p, name("attn_qkv"), width, 3 * width)?, out: two(p, name("attn_out"), width, width)?,
                inner_level: level(p, name("ln2"))?, up: two(p, name("ffn_up"), width, inner)?, down: two(p, name("ffn_down"), inner, width)?,
            });
        }
        let last = level(p, "v.post_ln".into())?;
        let joins = [two(p, "mm.0".into(), 4 * width, 4 * width)?, two(p, "mm.2".into(), 4 * width, out)?];
        let weights = parts.placed(ggml, &file, card.as_ref(), |_, _| true)?;
        Ok(Eyes { ggml, weights, card, sizes, layers, squares, shift, places, level: last, joins })
    }

    /// Whether they are on a card.
    pub fn away(&self) -> bool {
        self.card.is_some()
    }

    /// Bring a picture to the size they see it in.
    pub fn sight(&self, picture: &Picture) -> Result<Sight, Unfit> {
        if picture.wide == 0 || picture.high == 0 || picture.points.len() as u64 != 3 * u64::from(picture.wide) * u64::from(picture.high) {
            return unfit("no picture");
        }
        let (wide, high) = self.sizes.fit(picture.wide, picture.high);
        let step = 2 * self.sizes.patch as u32;
        Ok(Sight { picture: picture.sized(wide, high), wide: wide / step, high: high / step })
    }

    /// The numbers of each square, those of a colour together, in the order the squares are read in: by four, row after row.
    fn cut(&self, sight: &Sight) -> Vec<f32> {
        let Sizes { patch, mean, spread, .. } = self.sizes;
        let (patch, line) = (patch as usize, 3 * sight.picture.wide as usize);
        let colours: Vec<[f32; 256]> = (0..3).map(|at| std::array::from_fn(|one| (one as f32 / 255.0 - mean[at]) / spread[at])).collect();
        let mut out = Vec::with_capacity(sight.picture.points.len());
        for (down, across) in order(sight.wide, sight.high) {
            for (at, colour) in colours.iter().enumerate() {
                for row in 0..patch {
                    let from = (down as usize * patch + row) * line + across as usize * patch * 3 + at;
                    out.extend(sight.picture.points[from..].iter().step_by(3).take(patch).map(|one| colour[usize::from(*one)]));
                }
            }
        }
        out
    }

    /// What the eyes make of a picture: its vectors, row after row from the top.
    pub fn look(&self, sight: &Sight, means: Means) -> Result<Vec<f32>, Unfit> {
        let Sizes { width, heads, patch, side, least, out, .. } = self.sizes;
        let count = 4 * u64::from(sight.room());
        let taken = (count * (3 * patch * patch + 8) + u64::from(sight.room()) * out).saturating_mul(4);
        if taken > means.bytes {
            return unfit(format!("a picture of {taken} bytes, where {} may be taken", means.bytes));
        }
        let held = |at: usize| self.weights.node(at);
        let steps = self.layers.len() * 40 + 64;
        let mut graph = Graph::new(self.ggml, steps, self.weights.stores(), vec![])?;
        let g = &mut graph;
        let level = |g: &mut Graph, node: Node, by: Two| {
            let node = g.leveled(node, least, true)?;
            let node = g.times(node, held(by.0))?;
            g.add(node, held(by.1))
        };
        let through = |g: &mut Graph, by: Two, node: Node| {
            let node = g.through(held(by.0), node)?;
            g.add(node, held(by.1))
        };
        let points = 3 * patch * patch;
        let squares = g.numbers(&self.cut(sight), points)?;
        let mut seen = None;
        for by in self.squares {
            let by = g.shaped(held(by), [points, width, 1, 1])?;
            let made = g.through(by, squares)?;
            seen = Some(match seen {
                Some(before) => g.add(before, made)?,
                None => made,
            });
        }
        let Some(mut text) = seen else { return unfit("eyes with no squares") };
        text = g.add(text, held(self.shift))?;
        // The table of places is that of one size of picture: for another, each place is between four of its own.
        let order: Vec<(u32, u32)> = order(sight.wide, sight.high).collect();
        let near = |at: u32, all: u32| between(at, all, side as u32);
        let mut whole: Option<Node> = None;
        for corner in 0..4 {
            let of = |(down, across): (u32, u32)| {
                let (one, two) = (near(down, 2 * sight.high), near(across, 2 * sight.wide));
                let ((row, by), (column, also)) = (one[corner / 2], two[corner % 2]);
                (row * side as u32 + column, by * also)
            };
            let (rows, by): (Vec<u32>, Vec<f32>) = order.iter().map(|at| of(*at)).unzip();
            let part = g.rows(held(self.places), &rows)?;
            let by = g.numbers(&by, 1)?;
            let part = g.times(part, by)?;
            whole = Some(match whole {
                Some(before) => g.add(before, part)?,
                None => part,
            });
        }
        if let Some(whole) = whole {
            text = g.add(text, whole)?;
        }
        let turns: Vec<i32> = [0, 1, 0, 1].into_iter().flat_map(|second| order.iter().map(move |at| if second == 1 { at.1 as i32 } else { at.0 as i32 })).collect();
        let turns = g.places(&turns)?;
        let one = width / heads;
        let rope = Rope { dims: one / 2, halves: true, base: 10_000.0, scale: 1.0, factors: None };
        for layer in &self.layers {
            let input = level(g, text, layer.level)?;
            let all = through(g, layer.all, input)?;
            let all = g.shaped(all, [one, 3 * heads, count, 1])?;
            let (asks, keys, values) = (g.slice(all, true, 0, heads)?, g.slice(all, true, heads, heads)?, g.slice(all, true, 2 * heads, heads)?);
            let parts = [(one / 4) as u32; 4];
            let (asks, keys) = (g.rope_by_four(asks, turns, rope, parts, false)?, g.rope_by_four(keys, turns, rope, parts, false)?);
            let [asks, keys, values] = [asks, keys, values].map(|node| g.turned(node, [0, 2, 1, 3]));
            let looked = g.look(asks?, keys?, values?, None, 1.0 / (one as f32).sqrt())?;
            let looked = g.shaped(looked, [width, count, 1, 1])?;
            let looked = through(g, layer.out, looked)?;
            text = g.add(looked, text)?;
            let input = level(g, text, layer.inner_level)?;
            let inner = through(g, layer.up, input)?;
            let inner = g.bent(inner, Bend::Gelu)?;
            let inner = through(g, layer.down, inner)?;
            text = g.add(text, inner)?;
        }
        let text = level(g, text, self.level)?;
        let text = g.shaped(text, [4 * width, count / 4, 1, 1])?;
        let text = through(g, self.joins[0], text)?;
        let text = g.bent(text, Bend::Gelu)?;
        let text = through(g, self.joins[1], text)?;
        // What it works in is given back at the end: a card holds the model that reads, too.
        let cards: Vec<Card> = self.card.iter().cloned().collect();
        let mut runner = Runner::new(self.ggml, &cards, means.threads, steps + self.weights.len(), means.bytes - taken)?;
        let made = runner.run(graph, &[text])?.remove(0);
        if made.iter().any(|one| !one.is_finite()) {
            return unfit("these eyes give what is no number");
        }
        Ok(made)
    }
}

/// The row and the column of each square, in the order they are read in.
fn order(wide: u32, high: u32) -> impl Iterator<Item = (u32, u32)> {
    let fours = (0..high).flat_map(move |down| (0..wide).map(move |across| (down, across)));
    fours.flat_map(|(down, across)| (0..4).map(move |at| (2 * down + at / 2, 2 * across + at % 2)))
}

/// Of a line of `all` places laid over a table of `side`, end to end: the two of the table around this one, and how near
/// each of them is.
fn between(at: u32, all: u32, side: u32) -> [(u32, f32); 2] {
    let scale = if all > 1 && side > 1 { (all - 1) as f32 / (side - 1) as f32 } else { all as f32 / side as f32 };
    let place = at as f32 / scale;
    let first = (place.floor() as u32).min(side - 1);
    let second = (first + 1).min(side - 1);
    let far = (place - first as f32).clamp(0.0, 1.0);
    [(first, 1.0 - far), (second, far)]
}
