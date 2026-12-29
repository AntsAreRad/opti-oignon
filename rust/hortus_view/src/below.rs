//! The garden cut open: the apple tree, the onion's place and the hazel above, and what lives in a metre of earth.
//!
//! The section is a drawing of its own, 428 pixels by 375, where everything has its place whatever the plot's plan; what
//! it shows there is the engine's: how wet and how cold each layer is, how high and how green the grass, what the trees
//! wear, how many worms and how deep they are, how large the nest is and where its ants are, whether the hedgehog is in.
//! What the garden does not have today is not drawn.

use std::f64::consts::PI;

use allium::ocj::{obj, s, Refused, Value};
use hortus::flora::Flower;
use hortus::garden::{Garden, World};
use hortus::ground;
use hortus::insects::Colony;
use hortus::life::{risen, Where, BLACKBIRD, CROW};
use hortus::plot::{Kind, Leaf, CELLS};
use hortus::protocol::{self, bad, flag, int, Answer};
use hortus::sky::ONE;
use hortus::year::{Opens, Year};

use crate::gnome::{dots, Beetle, Form, Gnome};
use crate::pencil::Draw;
use crate::shapes::{self, Shape};
use crate::today::{whitened, GOLD};
use crate::wild::{self, Patch, IN_FLOWER};

pub const WIDE: i32 = 428;
pub const HIGH: i32 = 375;
/// The row of the ground, and how far down each of the three layers goes under it, in rows.
const G: i32 = 254;
const DEPTH: [i32; 2] = [14, 48];
/// How far down each of the three warmths is taken to go.
const FROST: [i32; 3] = [7, 24, 42];

const INK: u32 = 0x33262a;
const BARK: [u32; 4] = [0x523a36, 0x745344, 0x977359, 0xba9875];
const SOIL: [u32; 4] = [0x3f2c2a, 0x5c4336, 0x7a5c46, 0xa18570];
const GREENS: [u32; 5] = [0x2c4230, 0x426042, 0x5c7e46, 0x7c9e54, 0xa4bc6c];
const FRESH: [u32; 5] = [0x426042, 0x5c7e46, 0x7c9e54, 0xa4bc6c, 0xc4d486];
const GOLDEN: [u32; 5] = [0x5a4030, 0x8a6236, 0xb4883e, 0xd2ae58, 0xe6ce86];
const STRAW: [u32; 3] = [0x8f7a50, 0xa39660, 0xbea570];
const HOLLOW: u32 = 0x2e2020;
const RIM: u32 = 0x6a503e;
const SNOW: [u32; 2] = [0xe8ecec, 0xc6d0d6];
const ROOT: [u32; 2] = [0x967050, 0xf1dfb4];

pub const LARGE: Form = Form {
    awake: shapes::ONION.rows, asleep: shapes::ONION_ASLEEP.rows, brim: 33, sides: &[(3, 36), (5, 34), (7, 32)], hat: b"abc", beard: b"jl", line: b'k', stem: (20, 62, 3, 8),
};

/// The onion's colours, those its year adds among them.
fn onion_ink(letter: u8) -> Option<u32> {
    const MORE: [u32; 9] = [0xe6cf92, 0xc8a45f, 0x8f6d40, 0x9fc07a, 0x5f8f55, 0xf4f0fa, 0xcbb8e2, 0x9c86bc, 0xa9c47c];
    match letter {
        b'1'..=b'9' => Some(MORE[usize::from(letter - b'1')]),
        _ => shapes::ONION.inks.iter().find(|(held, _)| *held == letter).map(|(_, ink)| *ink),
    }
}

/// Where the hedgehog is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hedgehog {
    /// In her winter's sleep.
    Winter,
    /// On the grass, with so many young behind her.
    Out(i64),
    /// Away, by day too: she comes through the hedge at dusk, and where she sleeps till then is not known.
    Away,
}

/// The largest nest of ants, as a cut would show it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nest {
    pub workers: i64,
    pub brood: i64,
    pub queen: bool,
    pub above: i64,
}

/// What a tree wears: the share of its leaves that is there, and of those the shares that have turned or are still new.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crown {
    pub kept: f64,
    pub gold: f64,
    pub fresh: f64,
}

impl Crown {
    /// The five colours, from the darkest, of the leaf whose own draw is `own`.
    fn tones(self, own: f64) -> &'static [u32; 5] {
        if own < self.gold { &GOLDEN } else if own > 1.0 - self.fresh { &FRESH } else { &GREENS }
    }
}

/// What the section shows, all of it read from the garden.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub night: bool,
    /// Each layer of the lawn's soil: 0 dry to a plant, 1 when it has drained, more when it is soaked.
    pub wet: [f64; 3],
    /// Degrees at 2, 10 and 30 cm.
    pub warm: [f64; 3],
    /// What lies, in millimetres of water.
    pub snow: f64,
    /// The lawn: millimetres high, and how green it is.
    pub grass: f64,
    pub green: f64,
    pub apple: Crown,
    pub blossom: f64,
    pub apples: i64,
    pub ripe: bool,
    pub windfalls: i64,
    pub hazel: Crown,
    /// Rows a catkin hangs, and whether it is open.
    pub catkins: Option<(i32, bool)>,
    pub nuts: bool,
    /// Whether the holly has its berries, where the plan has one.
    pub red: bool,
    /// The share of the wood's leaves that is out.
    pub wood: f64,
    /// The heap of leaves: how high it stands, and whether the leaves are of this autumn.
    pub heap: (i32, bool),
    pub hedgehog: Hedgehog,
    /// Knapweed: 0 its leaves, 1 in flower, 2 gone to seed.
    pub knapweed: Option<u8>,
    pub onion: Gnome,
    /// Whether the beetle is below with its ball.
    pub beetle: bool,
    /// The small flowers that are open.
    pub open: Vec<Flower>,
    /// How grown a troop of mushrooms is, in hundredths.
    pub mushrooms: i64,
    /// Earthworms to a square metre, and how many of a hundred are out on the grass.
    pub worms: i64,
    pub risen: i64,
    pub nest: Option<Nest>,
    /// A young queen shut in alone, with her first eggs.
    pub founder: bool,
    /// Mining bees: their cells are there; whether it is their weeks of flight; how far the young are, 0 egg to 3 bee.
    pub mining: Option<(bool, u8)>,
    pub blackbird: Where,
    pub crow: Where,
    pub thrush: bool,
}

/// The names a page may ask the place of; several say where, too.
pub const NAMES: [&str; 25] = [
    "Apple tree", "Hazel", "Knapweed", "Blackbird on the lawn", "Blackbird in the hedge", "Crow on the lawn", "Crow on the fence", "Song thrush",
    "Black garden ants", "Ants deep", "Young queen", "Hedgehog in winter", "Hedgehog out", "Earthworm deep", "Earthworm",
    "Earthworm out", "Mining bees", "Mushrooms", "Snowdrops", "Primroses", "Daisies", "Dandelions", "Clover", "Windfalls",
    "Beetle below",
];

/// Those who are easier to see by night than what they are in.
const LIVING: [&str; 8] =
    ["Black garden ants", "Ants deep", "Young queen", "Hedgehog in winter", "Earthworm deep", "Earthworm", "Earthworm out", "Beetle below"];

struct Scene {
    /// A colour each, or none.
    dots: Vec<Option<u32>>,
    names: Vec<u8>,
    name: u8,
    /// How far to the right everything is drawn, and the row over which no leaf is: the head of the page is over the first rows.
    shift: i32,
    top: i32,
}

fn at(x: i32, y: i32) -> Option<usize> {
    ((0..WIDE).contains(&x) && (0..HIGH).contains(&y)).then(|| (y * WIDE + x) as usize)
}

fn round(x: f64) -> i32 {
    x.round_ties_even() as i32
}

pub(crate) fn bayer(x: i32, y: i32) -> f64 {
    const HELD: [[f64; 4]; 4] = [[0.0, 8.0, 2.0, 10.0], [12.0, 4.0, 14.0, 6.0], [3.0, 11.0, 1.0, 9.0], [15.0, 7.0, 13.0, 5.0]];
    HELD[y.rem_euclid(4) as usize][x.rem_euclid(4) as usize] / 16.0
}

/// A colour with each of its parts passed through `with`.
pub(crate) fn each(ink: u32, with: impl Fn(f64) -> f64) -> u32 {
    let part = |shift: u32| (with(f64::from(ink >> shift & 0xff)).clamp(0.0, 255.0) as u32) << shift;
    part(16) | part(8) | part(0)
}

/// `ink` gone towards `to`, by `part` of the way, in steps wide enough to keep the colours few.
pub(crate) fn mixed(ink: u32, to: u32, part: f64) -> u32 {
    let one = |shift: u32| ((f64::from(ink >> shift & 0xff) * (1.0 - part) + f64::from(to >> shift & 0xff) * part) as u32) << shift;
    one(16) | one(8) | one(0)
}

fn lit(ink: u32) -> f64 {
    f64::from(ink >> 16 & 0xff) * 0.3 + f64::from(ink >> 8 & 0xff) * 0.59 + f64::from(ink & 0xff) * 0.11
}

/// By night everything but the beings goes towards the blue of the dark, in steps wide enough to keep the colours few.
fn nightly(ink: u32) -> u32 {
    let to = [44.0, 47.0, 56.0];
    let part = |shift: u32, toward: f64| {
        let held = f64::from(ink >> shift & 0xff) * 0.62 * 0.66 + toward * 0.34 + 6.0;
        ((held / 3.0) as u32 * 3) << shift
    };
    part(16, to[0]) | part(8, to[1]) | part(0, to[2])
}

type Limb = Vec<(f64, f64, f64)>;

impl Scene {
    fn new() -> Scene {
        let all = (WIDE * HIGH) as usize;
        Scene { dots: vec![None; all], names: vec![0; all], name: 0, shift: 0, top: 97 }
    }

    fn named(&mut self, name: &str) {
        self.name = NAMES.iter().position(|held| *held == name).map_or(0, |n| n as u8 + 1);
    }

    fn dot(&mut self, x: i32, y: i32, ink: u32) {
        if let Some(n) = at(x + self.shift, y) {
            (self.dots[n], self.names[n]) = (Some(ink), self.name);
        }
    }

    fn get(&self, x: i32, y: i32) -> Option<u32> {
        at(x + self.shift, y).and_then(|n| self.dots[n])
    }

    fn fine(&mut self, x: f64, y: f64, ink: u32) {
        self.dot(round(x), round(y), ink);
    }

    fn line(&mut self, points: &[(f64, f64)], ink: u32) {
        for pair in points.windows(2) {
            let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
            let n = ((x1 - x0).abs().max((y1 - y0).abs()) * 1.3).ceil().max(1.0);
            for k in 0..=n as i32 {
                let t = f64::from(k) / n;
                self.fine(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, ink);
            }
        }
    }

    /// A shape, every `step`th pixel of it each way, turned to face the other side or not, its colours passed through `ink`.
    fn stamp(&mut self, held: &Shape, x: i32, y: i32, step: f64, turned: bool, ink: impl Fn(u32) -> u32) {
        let wide = held.rows.iter().map(|row| row.len()).max().unwrap_or(0) as i32;
        let (across, down) = ((f64::from(wide) / step).ceil() as i32, (held.rows.len() as f64 / step).ceil() as i32);
        for j in 0..down {
            for i in 0..across {
                let from = if turned { across - 1 - i } else { i };
                let row = held.rows[((f64::from(j) + 0.5) * step) as usize % held.rows.len()].as_bytes();
                let letter = row.get(((f64::from(from) + 0.5) * step) as usize);
                if let Some((_, colour)) = letter.and_then(|letter| held.inks.iter().find(|(one, _)| one == letter)) {
                    self.dot(x + i, y + j, ink(*colour));
                }
            }
        }
    }

    /// Limbs of one mass, lit from the left, with one outline.
    fn wood(&mut self, limbs: &[Limb]) {
        let mut depth: Vec<f64> = vec![-1.0; (WIDE * HIGH) as usize];
        for pair in limbs.iter().flat_map(|limb| limb.windows(2)) {
            let ((x0, y0, r0), (x1, y1, r1)) = (pair[0], pair[1]);
            let n = ((x1 - x0).abs().max((y1 - y0).abs()) * 2.0).max(2.0) as i32;
            let long = (x1 - x0).hypot(y1 - y0).max(0.001);
            let (mut nx, mut ny) = (-(y1 - y0) / long, (x1 - x0) / long);
            if -nx - ny * 0.8 < 0.0 {
                (nx, ny) = (-nx, -ny);
            }
            for k in 0..=n {
                let t = f64::from(k) / f64::from(n);
                let (cx, cy, r) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r0 + (r1 - r0) * t);
                let reach = (r + 1.0) as i32;
                for j in -reach..=reach {
                    for i in -reach..=reach {
                        let (fi, fj) = (f64::from(i), f64::from(j));
                        if fi * fi + fj * fj <= r * r + 0.3 {
                            if let Some(n) = at(round(cx + fi) + self.shift, round(cy + fj)) {
                                depth[n] = (0.5 + (fi * nx + fj * ny) / (r + 0.01) * 0.5).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            }
        }
        let shift = self.shift;
        let on = |x: i32, y: i32| at(x + shift, y).is_some_and(|n| depth[n] >= 0.0);
        for y in 0..HIGH {
            for x in -shift..WIDE - shift {
                if on(x, y) {
                    let v = depth[(y * WIDE + x + shift) as usize] * 3.2 - 0.2 + (bayer(x, y) - 0.5) * 0.7 - if Draw::new(i64::from(y * WIDE + x) + 77_003).unit() < 0.05 { 1.0 } else { 0.0 };
                    self.dot(x, y, BARK[v.clamp(0.0, 3.0) as usize]);
                } else if on(x - 1, y) || on(x + 1, y) || on(x, y - 1) || on(x, y + 1) {
                    self.dot(x, y, INK);
                }
            }
        }
    }

    /// Small leaves, one over another: dark below, light where the day falls. Each is where it is and how lit, 0 to 1, and is
    /// drawn from its own place, so that one that falls changes no other; `tones` are a leaf's colours, by a draw of its own.
    fn foliage(&mut self, spots: &[(i32, i32, f64)], tones: impl Fn(f64) -> &'static [u32; 5]) {
        const SHAPES: [&[&str]; 3] = [&[".ab.", "abbc", ".bc."], &["ab..", "bbbc", "..cc"], &[".ab", "abb", "bbc", ".c."]];
        let mut spots = spots.to_vec();
        spots.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.1.cmp(&b.1)));
        for (x, y, light) in spots {
            let draw = &mut Draw::new(i64::from(y * WIDE + x) * 4096 + (light * 1024.0) as i64);
            let tones = tones(draw.unit());
            let k = (light * 2.2 + draw.within(-0.3, 0.8)).clamp(0.0, 2.0) as usize;
            let (turned, rows) = (draw.unit() < 0.5, draw.of(&SHAPES));
            for (row, j) in rows.iter().zip(0..) {
                for (ink, i) in row.bytes().zip(0..) {
                    if ink != b'.' {
                        let i = if turned { row.len() as i32 - 1 - i } else { i };
                        self.dot(x + i, y + j, tones[k + usize::from(b'c' - ink)]);
                    }
                }
            }
        }
    }

    fn rows(&mut self, x: i32, y: i32, rows: &[&str], inks: &[(u8, u32)]) {
        for (row, j) in rows.iter().zip(0..) {
            for (letter, i) in row.bytes().zip(0..) {
                if let Some((_, ink)) = inks.iter().find(|(held, _)| *held == letter) {
                    self.dot(x + i, y + j, *ink);
                }
            }
        }
    }

    fn chamber(&mut self, cx: i32, cy: i32, rx: i32, ry: i32, draw: &mut Draw) {
        for j in -ry - 1..=ry + 1 {
            for i in -rx - 1..=rx + 1 {
                let d = (f64::from(i) / f64::from(rx)).powi(2) + (f64::from(j) / f64::from(ry)).powi(2);
                if d <= 1.0 {
                    self.dot(cx + i, cy + j, HOLLOW);
                } else if d <= 1.45 && draw.unit() < 0.8 {
                    self.dot(cx + i, cy + j, RIM);
                }
            }
        }
    }

    fn gallery(&mut self, points: &[(f64, f64)]) {
        for (x, y) in points {
            self.fine(x - 2.0, *y, RIM);
            self.fine(x + 2.0, *y, RIM);
        }
        for off in [0.0, 1.0, -1.0] {
            let moved: Vec<(f64, f64)> = points.iter().map(|(x, y)| (x + off, *y)).collect();
            self.line(&moved, HOLLOW);
        }
    }
}

fn wander(from: (f64, f64), mut turn: f64, long: f64, bend: f64, pull: f64, draw: &mut Draw) -> Vec<(f64, f64)> {
    let mut out = vec![from];
    let (mut x, mut y) = from;
    for _ in 0..(long / 3.0) as i32 {
        turn += draw.within(-bend, bend) + pull * (PI / 2.0 - turn);
        (x, y) = (x + turn.cos() * 3.0, y + turn.sin() * 3.0);
        out.push((x, y));
    }
    out
}

/// Short twigs off a limb; the end of each goes to `ends`.
fn twigs(limb: &[(f64, f64, f64)], n: i32, up: f64, size: f64, draw: &mut Draw, limbs: &mut Vec<Limb>, ends: &mut Vec<(f64, f64)>) {
    for _ in 0..n {
        let (x, y, r) = limb[draw.whole(1, limb.len() as i32) as usize];
        let (turn, long) = (up + draw.within(-0.6, 0.6), draw.within(0.6, 1.0) * size / 2.0);
        let (mx, my) = (x + turn.cos() * long, y + turn.sin() * long);
        let turn = turn + draw.within(-0.5, 0.5);
        let (ex, ey) = (mx + turn.cos() * long, my + turn.sin() * long);
        limbs.push(vec![(x, y, r.clamp(0.8, 1.6)), (mx, my, 0.8), (ex, ey, 0.5)]);
        ends.push((ex, ey));
    }
}

/// The ground's line in each column.
fn surface() -> Vec<i32> {
    (0..WIDE).map(|x| {
        let x = f64::from(x);
        round(f64::from(G) + 1.8 * ((x / 31.0 + 2.9).sin() * 0.6 + (x / 13.0 + 2.3).sin() * 0.3 + (x / 71.0 + 0.9).sin() * 0.7))
    }).collect()
}

/// How much earth is left at a pixel: it wears away into the page, deepest in the middle, first at the corners.
fn earth_left(line: &[i32], x: i32, y: i32) -> f64 {
    let u = f64::from(x - 205) / 223.0;
    let reach = f64::from(HIGH - G - 4) * (1.0 - u.abs().powf(2.6) * if u > 0.0 { 0.62 } else { 0.45 });
    let d = f64::from(y - line[x as usize]) / reach;
    let side = (f64::from(WIDE - x) / 52.0).min(1.0).powf(0.7);
    if d < 1.1 { (1.5 - 1.55 * (d - 0.12).max(0.0).powf(0.85)).max(0.0) * side } else { 0.0 }
}

/// A soil colour as wet as it is: pale and dusty when dry, dark when it is soaked.
fn wetted(ink: u32, wet: f64) -> u32 {
    let step = (wet.clamp(0.0, 1.6) * 4.0).round() / 4.0;
    let light = 1.24 - 0.24 * step.min(1.0) - 0.32 * (step - 1.0).max(0.0);
    let grey = 0.22 * (1.0 - step.min(1.0));
    let mean = lit(ink);
    each(ink, |part| (part * (1.0 - grey) + mean * grey) * light)
}

fn the_ground(sc: &mut Scene, line: &[i32], cut: &Cut, draw: &mut Draw) {
    let kept: Vec<bool> = (0..WIDE * HIGH).map(|n| {
        let (x, y) = (n % WIDE, n / WIDE);
        y >= line[x as usize] && bayer(x, y) * 0.55 + draw.unit() * 0.45 < earth_left(line, x, y)
    }).collect();
    for x in 0..WIDE {
        let fx = f64::from(x);
        let upper = 30.0 + 5.0 * (fx / 23.0).sin() + 3.0 * (fx / 9.0 + 2.0).sin();
        for y in line[x as usize]..HIGH {
            if !kept[(y * WIDE + x) as usize] {
                continue;
            }
            let (d, n) = (y - line[x as usize], draw.unit());
            let deep = f64::from(d);
            let tone = match () {
                _ if d == 0 => SOIL[0],
                _ if deep < upper => if n < 0.07 { SOIL[0] } else if n > 0.93 { SOIL[2] } else { SOIL[1] },
                _ if n < 0.03 => SOIL[1],
                _ if n > 0.975 => SOIL[3],
                _ => if bayer(x, y) < ((deep - upper) / 16.0).min(1.0) { SOIL[2] } else { SOIL[1] },
            };
            // One layer goes into the next over some rows.
            let blur = round((bayer(x + 1, y) - 0.5) * 12.0);
            let layer = DEPTH.iter().filter(|end| d + blur >= **end).count();
            let mut ink = wetted(tone, cut.wet[layer]);
            // Water stands in the pores of a soaked layer.
            if cut.wet[layer] > 1.15 && n > 0.40 && n < 0.40 + 0.05 * (cut.wet[layer] - 0.6) {
                ink = 0x6f8391;
            }
            // The frost goes down as far as the soil is below nothing: it is known at 2, 10 and 30 cm.
            if let Some(cold) = FROST.iter().position(|end| d + blur / 2 < *end).map(|depth| -cut.warm[depth]).filter(|cold| *cold > 0.0) {
                if n > 0.2 && n < 0.24 + (cold * 0.02).min(0.08) {
                    ink = if n < 0.23 { 0xdfe9ee } else { 0x9fb2bd };
                }
            }
            sc.dot(x, y, ink);
        }
    }
    // A dry face opens.
    if cut.wet[0] < 0.3 {
        let draw = &mut Draw::new(32);
        for k in 0..13 {
            let x = 14 + k * 32 + draw.whole(-9, 9);
            let long = draw.within(9.0, 22.0) * (1.2 - 2.0 * cut.wet[0]);
            if let Some(top) = line.get(x as usize) {
                let crack = wander((f64::from(x), f64::from(*top)), PI / 2.0, long, 0.5, 0.2, draw);
                sc.line(&crack, HOLLOW);
            }
        }
    }
    for _ in 0..40 {
        let (x, y, wide, high) = (draw.whole(4, WIDE - 8), draw.whole(G + 40, HIGH - 8), draw.whole(3, 9), draw.whole(2, 5));
        if earth_left(line, x, y) < 0.35 {
            continue;
        }
        for j in 0..high {
            for i in 0..wide {
                if (i != 0 && i != wide - 1) || (j != 0 && j != high - 1) {
                    sc.dot(x + i, y + j, if j == 0 { 0xb2a08e } else if j < high - 1 { 0x927f70 } else { 0x6a564a });
                }
            }
        }
    }
}

/// The neighbour's trees, far: trunks and a haze of twigs, in leaf or bare, and a dark one that never is.
fn the_wood(sc: &mut Scene, back: &[i32], cut: &Cut, draw: &mut Draw) {
    let tones: [u32; 2] = if cut.night { [0x2c2e32, 0x2f3135] } else { [0x585752, 0x504f4b] };
    for k in 0..30 {
        let x = draw.whole(150, WIDE - 4);
        let foot = back[x as usize];
        let high = draw.within(38.0, 78.0);
        if k % 13 == 6 {
            for j in 0..high as i32 {
                let half = (f64::from(j) * 0.24 + f64::from(j % 7) * 0.5) as i32;
                (-half..=half).filter(|i| bayer(x + i, j) < 0.8).for_each(|i| sc.dot(x + i, foot - high as i32 + j, tones[1]));
            }
            continue;
        }
        sc.line(&[(f64::from(x), f64::from(foot)), (f64::from(x) + draw.within(-3.0, 3.0), f64::from(foot) - high)], tones[0]);
        for _ in 0..9 {
            let y = draw.within(0.35, 1.0) * high;
            let turn = draw.of(&[-1.0, 1.0]) * draw.within(0.4, 0.9) - PI / 2.0;
            let twig = wander((f64::from(x), f64::from(foot) - y), turn, (high - y) * 0.5 + 8.0, 0.2, 0.0, draw);
            let tone = draw.of(&tones);
            sc.line(&twig, tone);
            let end = twig[twig.len() - 1];
            let (out, r) = (draw.unit() < cut.wood, draw.whole(3, 7));
            if out {
                for j in -r..=r {
                    for i in -r..=r {
                        if i * i + j * j <= r * r && bayer(x + i, j) < 0.35 + 0.45 * cut.wood {
                            sc.dot(round(end.0) + i, round(end.1) + j, tone);
                        }
                    }
                }
            }
        }
    }
}

fn the_fence(sc: &mut Scene, back: &[i32], night: bool) {
    let [dark, mid, light] = if night { [0x2c2a2a, 0x484441, 0x605b55] } else { [0x706254, 0x968672, 0xb8a890] };
    let foot = |x: i32| back[x as usize];
    for x in 128..WIDE - 12 {
        for rail in [27, 16] {
            [light, mid, dark].iter().zip(0..).for_each(|(ink, k)| sc.dot(x, foot(x) - rail + k, *ink));
        }
    }
    for x in (128..WIDE - 12).step_by(13) {
        for y in 0..33 {
            let head = y == 32;
            for (ink, k) in [if head { dark } else { light }, if head { dark } else { mid }, mid, dark].into_iter().zip(0..) {
                sc.dot(x + k, foot(x) - y, ink);
            }
        }
    }
}

/// A blade, green or asleep; as many draws whichever it is, so that one that wakes moves no other.
fn blade(cut: &Cut, tones: &[usize], draw: &mut Draw) -> u32 {
    let (wakes, tone, dry) = (draw.unit(), draw.of(tones), draw.of(&STRAW));
    if wakes > cut.green { dry } else { GREENS[tone] }
}

/// The grass behind the cut, seen from a little above: it thins out where it goes away.
fn the_lawn(sc: &mut Scene, line: &[i32], cut: &Cut, draw: &mut Draw) {
    let (snow, cover) = ((cut.snow / 5.0).min(1.0), whitened((cut.snow * 1000.0) as i64));
    for x in 0..WIDE {
        let (foot, thin) = (line[x as usize], (f64::from(WIDE - x) / 46.0).min(1.0));
        for y in foot - 14..=foot {
            let v = f64::from(y - foot + 14) / 14.0;
            if bayer(x, y) < v * 2.6 * thin + 0.12 {
                let plain = [if v > 0.72 { 2 } else { 3 }];
                let ink = if draw.unit() < 0.8 { blade(cut, &plain, draw) } else { blade(cut, &[1, 3, 4], draw) };
                let (lies, grey) = (draw.unit(), draw.unit() < 0.18);
                let white = lies < cover;
                sc.dot(x, y, if white { SNOW[usize::from(grey)] } else { ink });
            }
        }
        if draw.unit() < 0.55 * thin {
            let y = draw.whole(foot - 14, foot);
            for k in 0..draw.whole(2, 5) {
                let ink = blade(cut, &[1, 2, 3, 4], draw);
                if snow < 0.7 {
                    sc.dot(x, y - k, ink);
                }
            }
        }
    }
}

fn round_bush(cx: i32, base: i32, half: f64, high: f64, n: i32, draw: &mut Draw) -> Vec<(i32, i32, f64)> {
    (0..n).map(|_| {
        let (u, v) = (draw.within(-1.0, 1.0), draw.unit());
        let top = high * (1.0 - u.abs().powf(2.4)) * (0.9 + 0.1 * (u * 9.0).sin());
        (cx + (u * half) as i32, base - (v * top) as i32, 0.15 + 0.6 * v - 0.25 * u)
    }).collect()
}

fn berries(sc: &mut Scene, spots: &[(i32, i32, f64)], n: usize, draw: &mut Draw) {
    for _ in 0..n {
        let (x, y, _) = draw.of(spots);
        for (dx, dy, ink) in [(0, 0, 0xd65442), (1, 0, 0xb03030), (0, 1, 0xb03030), (1, 1, 0x78222c)] {
            sc.dot(x + dx, y + dy, ink);
        }
    }
}

/// A crown's leaves about the ends of its twigs, as many as are there; those of one twig come and go together.
fn leaves_at(ends: &[(f64, f64)], each: i32, reach: f64, (kept, top): (f64, i32), draw: &mut Draw) -> Vec<(i32, i32, f64)> {
    let mut out = Vec::new();
    for (x, y) in ends {
        for _ in 0..each {
            let (turn, far, stays) = (draw.within(0.0, 2.0 * PI), draw.unit().sqrt() * reach, draw.unit());
            let (dx, dy) = (turn.cos() * far, turn.sin() * far * 0.8);
            let spot = (round(x + dx) - 1, round(y + dy) - 1, 0.42 - (dx + dy) / reach * 0.4);
            if stays < kept && spot.1 > top {
                out.push(spot);
            }
        }
    }
    out
}

fn the_apple(sc: &mut Scene, cut: &Cut, draw: &mut Draw) {
    sc.named("Apple tree");
    let g = f64::from(G);
    let limb = |points: &[(f64, f64, f64)]| points.iter().map(|(x, y, r)| (*x, y + 80.0, *r)).collect::<Limb>();
    let mut trunk = vec![(62.0, g + 5.0, 11.0)];
    trunk.extend(limb(&[(60.0, 146.0, 9.0), (61.0, 110.0, 7.6), (58.0, 78.0, 6.2), (54.0, 52.0, 4.4), (51.0, 32.0, 2.8), (49.0, 16.0, 1.4)]));
    let low = limb(&[(61.0, 104.0, 5.4), (80.0, 92.0, 4.6), (104.0, 86.0, 3.8), (128.0, 84.0, 3.0), (150.0, 79.0, 2.2), (168.0, 70.0, 1.5), (180.0, 64.0, 0.9)]);
    let fork = limb(&[(128.0, 84.0, 2.2), (142.0, 70.0, 1.6), (150.0, 56.0, 1.1), (155.0, 46.0, 0.7)]);
    let left = limb(&[(59.0, 82.0, 4.4), (42.0, 68.0, 3.4), (24.0, 60.0, 2.6), (4.0, 46.0, 1.8), (-6.0, 40.0, 1.4)]);
    let up = limb(&[(56.0, 64.0, 3.8), (72.0, 50.0, 2.9), (86.0, 34.0, 2.0), (95.0, 20.0, 1.1)]);
    let up2 = limb(&[(53.0, 46.0, 2.8), (40.0, 34.0, 1.9), (31.0, 20.0, 1.1)]);
    let mut limbs: Vec<Limb> = [
        vec![(56.0, g + 2.0, 6.0), (36.0, g + 16.0, 4.0), (18.0, g + 24.0, 2.6), (2.0, g + 40.0, 1.4)],
        vec![(62.0, g + 4.0, 6.0), (60.0, g + 30.0, 4.0), (54.0, g + 58.0, 2.4), (57.0, g + 84.0, 1.0)],
        vec![(68.0, g + 2.0, 5.5), (88.0, g + 12.0, 3.4), (106.0, g + 16.0, 2.0), (120.0, g + 26.0, 1.0)],
        vec![(60.0, g + 30.0, 2.4), (40.0, g + 50.0, 1.6), (30.0, g + 72.0, 0.8)],
        vec![(58.0, g + 44.0, 2.0), (74.0, g + 62.0, 1.3), (80.0, g + 78.0, 0.7)],
    ].into();
    let mut ends = vec![(180.0, 144.0), (155.0, 126.0)];
    let mut small = Vec::new();
    for (held, n, long) in [(&low[1..], 9, 17.0), (&fork[..], 4, 12.0), (&left[..], 7, 15.0), (&up[..], 7, 11.0), (&up2[..], 3, 8.0), (&trunk[4..], 4, 8.0)] {
        twigs(held, n, -1.6, long, draw, &mut small, &mut ends);
    }
    // Leaves grow along the limbs as well as at the ends of the twigs, and never low on the trunk.
    let mut leafy = ends.clone();
    for held in [&low[2..], &fork[..], &left[1..], &up[1..], &up2[1..], &trunk[4..]] {
        leafy.extend(held.windows(2).flat_map(|pair| [0.0, 0.5].map(|t| (pair[0].0 + (pair[1].0 - pair[0].0) * t, pair[0].1 + (pair[1].1 - pair[0].1) * t - 5.0))));
    }
    limbs.extend([trunk, low, fork, left, up, up2]);
    limbs.extend(small);
    sc.wood(&limbs);
    let top = sc.top;
    if cut.apple.kept < 0.05 {
        for (x, y) in ends.iter().filter(|(_, y)| *y > f64::from(top) - 2.0) {
            sc.rows(round(*x) - 1, round(*y) - 2, &[".KK.", "KohK", "KooK", ".KK."], &[(b'K', INK), (b'o', 0xb05c36), (b'h', 0xcf8149)]);
        }
    }
    for (x, y) in [(74, 95), (100, 85), (57, 120), (60, 136), (55, 92), (62, 104), (57, 142)] {
        for (i, j, ink) in [(0, 0, 0xb7c7a6), (1, 0, 0xa0bf6e), (0, 1, 0xa0bf6e), (-1, 1, 0xb7c7a6), (2, 1, 0x739a52)] {
            sc.dot(x + i, y + 80 + j, ink);
        }
    }
    let mut crown = Draw::new(6101);
    let spots = leaves_at(&leafy, 13, 10.0, (cut.apple.kept, sc.top), &mut crown);
    sc.foliage(&spots, |own| cut.apple.tones(own));
    let mut petals = Draw::new(6102);
    for (x, y) in &leafy {
        for _ in 0..4 {
            let (dx, dy, open) = (petals.whole(-8, 8), petals.whole(-7, 6), petals.unit());
            let (x, y) = (round(*x) + dx, round(*y) + dy);
            if open < cut.blossom && y > sc.top + 1 {
                sc.rows(x, y, &[".w.", "wpw", ".w."], &[(b'w', 0xf4e9ea), (b'p', 0xdf9fb0)]);
            }
        }
    }
    let mut fruit = Draw::new(6103);
    for _ in 0..cut.apples.clamp(0, 16) {
        let (x, y) = fruit.of(&leafy);
        let (x, y) = (round(x) + fruit.whole(-6, 6), (round(y) + fruit.whole(0, 9)).max(sc.top + 2));
        let inks = if cut.ripe { [(b'K', 0x57193d), (b'r', 0xb0463a), (b'h', 0xe08a6a)] } else { [(b'K', 0x335638), (b'r', 0x8fae58), (b'h', 0xc4d486)] };
        sc.rows(x, y, &[".KK.", "KhrK", "KrrK", ".KK."], &inks);
    }
    sc.name = 0;
    let mut climb = Draw::new(45);
    let mut ivy = Vec::new();
    for k in 0..78 {
        for _ in 0..if k < 40 { 3 } else if k < 62 { 2 } else { 1 } {
            ivy.push(((57.0 + 7.0 * (f64::from(k) / 6.0).sin() + climb.within(-7.0, 5.0)) as i32, G + 1 - k, 0.25 + 0.5 * climb.unit()));
        }
    }
    sc.foliage(&ivy, |_| &GREENS);
}

fn the_hazel(sc: &mut Scene, cut: &Cut, draw: &mut Draw) {
    sc.named("Hazel");
    let (mut limbs, mut ends) = (Vec::new(), Vec::new());
    for k in 0..8 {
        let mut turn = -PI / 2.0 + (f64::from(k) - 4.6) * 0.085;
        let high = draw.within(74.0, 112.0);
        let (mut x, mut y) = (f64::from(374 + k * 4), f64::from(G));
        let mut limb = vec![(x, y - 1.0, 2.1)];
        for q in 0..6 {
            turn += draw.within(-0.1, 0.1);
            (x, y) = (x + turn.cos() * high / 6.0, y + turn.sin() * high / 6.0);
            limb.push((x.min(f64::from(WIDE - 8)), y, 2.0 - f64::from(q) * 0.26));
        }
        twigs(&limb[2..], 4, turn, 15.0, draw, &mut limbs, &mut ends);
        limbs.push(limb);
    }
    sc.wood(&limbs);
    let mut crown = Draw::new(6201);
    let spots = leaves_at(&ends, 16, 11.0, (cut.hazel.kept, sc.top), &mut crown);
    // The page's own column of words is beside it.
    let spots: Vec<_> = spots.into_iter().filter(|spot| spot.0 < WIDE - 6).collect();
    sc.foliage(&spots, |own| cut.hazel.tones(own));
    for (x, y) in &ends {
        let (x, y) = (round(*x), round(*y));
        if let Some((rows, open)) = cut.catkins {
            let tones = if open { [0xb3a650, 0xd6c978, 0x87803a] } else { [0x7a7448, 0x8d8654, 0x5f5a38] };
            for j in 0..rows + crown.whole(0, if open { 4 } else { 1 }) {
                sc.dot(x, y + j, tones[j as usize % 3]);
                sc.dot(x + 1, y + j, if j % 2 == 0 { tones[2] } else { 0x5c5a2c });
            }
        }
        if cut.nuts && crown.unit() < 0.4 {
            sc.rows(x - 1, y + 3, &["gg.", "nng", "nn."], &[(b'g', 0x7c9e54), (b'n', 0xb98050)]);
        }
    }
    sc.name = 0;
}

fn the_heap(sc: &mut Scene, cut: &Cut, draw: &mut Draw) {
    const LEAF: [&[&str]; 2] = [&["....KKKK.", "..KKbbaaK", ".KbbbaKaK", "KbbaKaaK.", "KaKaaaKK.", ".KKKKK...", "K........"],
        &[".KKKK....", "KabbbKK..", "KaabbbbK.", ".KKaKKabK", "...KKaaaK", ".....KKK."]];
    let shades = if cut.heap.1 { [(0xb05c36, 0xcf8149), (0x745344, 0x977359), (0x9a763e, 0xc6a05c), (0x844234, 0xb05c36)] }
        else { [(0x745344, 0x977359), (0x5f473b, 0x7d6250), (0x7f6444, 0x9d8158), (0x64443a, 0x82594a)] };
    let (half, high) = (38.0, f64::from(cut.heap.0));
    let mut spots: Vec<(f64, f64)> = (0..(half * high * 0.16) as i32).map(|_| {
        let u = draw.within(-1.0, 1.0);
        (f64::from(G + 2) - draw.within(0.0, high * (1.0 - u.abs().powf(1.8))), 352.0 + u * half)
    }).collect();
    spots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut tops = [HIGH; WIDE as usize];
    for (y, x) in spots {
        let ((a, b), turned, rows) = (draw.of(&shades), draw.unit() < 0.5, draw.of(&LEAF));
        for (row, j) in rows.iter().zip(0..) {
            for (letter, i) in row.bytes().zip(0..) {
                let ink = match letter { b'K' => 0x4a322e, b'a' => a, b'b' => b, _ => continue };
                let (x, y) = (x as i32 - 4 + if turned { row.len() as i32 - 1 - i } else { i }, y as i32 - 5 + j);
                if y <= G + 2 {
                    sc.dot(x, y, ink);
                    if let Some(top) = tops.get_mut(x as usize) {
                        *top = y.min(*top);
                    }
                }
            }
        }
    }
    for (top, x) in tops.into_iter().zip(0..).filter(|(top, _)| cut.snow > 1.0 && *top < HIGH) {
        for k in 0..1 + (cut.snow / 4.0).min(3.0) as i32 {
            sc.dot(x, top + k, SNOW[usize::from(draw.unit() < 0.2)]);
        }
    }
}

/// Her hollow under the leaves, and herself in it, curled, when she is in.
fn the_hollow(sc: &mut Scene, cut: &Cut, draw: &mut Draw) {
    let (cx, base) = (352, G + 1);
    let inside = cut.hedgehog == Hedgehog::Winter;
    if inside {
        sc.named("Hedgehog in winter");
    }
    for j in -17..3 {
        for i in -19..20 {
            if (f64::from(i) / 19.0).powi(2) + (f64::from(j - 1) / 18.0).powi(2) <= 1.0 {
                sc.dot(cx + i, base + j, 0x2c1e20);
            }
        }
    }
    if !inside {
        return;
    }
    for k in 0..34 {
        let turn = PI * (1.0 + f64::from(k) / 33.0);
        for (q, ink) in [(11.5, 0x6b3a42), (12.5, 0x6b3a42), (13.5, 0xa07268)] {
            sc.fine(f64::from(cx + 1) + turn.cos() * q * 1.05, f64::from(base) + turn.sin() * q * 0.92, ink);
        }
    }
    for j in -10i32..2 {
        for i in -12i32..13 {
            if (f64::from(i) / 12.0).powi(2) + (f64::from(j - 1) / 11.0).powi(2) <= 1.0 {
                let light = (-f64::from(i) - f64::from(j) * 1.3) / 14.0;
                let ink = match (i * 2 + j * 3).rem_euclid(7) {
                    0 if draw.unit() < 0.8 => if light > 0.45 { 0xd6b88c } else { 0xa07268 },
                    1 => 0x3a2028,
                    _ => if light > 0.1 { 0x6b3a42 } else { 0x522c36 },
                };
                sc.dot(cx + 1 + i, base + j, ink);
            }
        }
    }
    sc.rows(cx - 11, base - 3, &["..pp..", ".pppp.", "ppKKpp", "Kppppp", ".pppp."], &[(b'p', 0xe4bf9f), (b'K', 0x2c1e20)]);
    sc.name = 0;
}

const WORKER: [&str; 4] = ["....k", ".K.KK", "KKKK.", "k.k.k"];
const QUEEN: [&str; 4] = [".kkkkkKKKKKK", "....KKKKKKKK", "....KKKK.KK.", ".....k.k.k.."];
const ANT: [(u8, u32); 2] = [(b'k', 0x967e7a), (b'K', 0x766060)];

/// The nest: a room more as it grows, the young in the warm rooms near the face in summer, all of them in the deep ones in
/// winter, but for an hour mild enough for some to be out.
fn the_nest(sc: &mut Scene, line: &[i32], nest: &Nest, warm: &[f64; 3], draw: &mut Draw) {
    let (g, winter) = (f64::from(G), warm[2] < 8.0 && nest.above == 0);
    sc.named(if winter { "Ants deep" } else { "Black garden ants" });
    let rooms = if nest.workers < 300 { 1 } else if nest.workers < 1200 { 3 } else if nest.workers < 3000 { 5 } else { 6 };
    // Each room: its middle, its half width and height, and the way to it.
    let held: [((i32, i32, i32, i32), &[(f64, f64)]); 6] = [
        ((137, G + 30, 9, 4), &[(146.0, 26.0), (138.0, 29.0)]),
        ((166, G + 50, 9, 4), &[(149.0, 40.0), (158.0, 45.0), (164.0, 49.0)]),
        ((138, G + 100, 15, 7), &[(149.0, 40.0), (143.0, 52.0), (146.0, 68.0), (138.0, 84.0), (140.0, 96.0)]),
        ((118, G + 63, 10, 5), &[(143.0, 52.0), (130.0, 58.0), (120.0, 62.0)]),
        ((168, G + 87, 13, 6), &[(146.0, 68.0), (158.0, 76.0), (166.0, 84.0)]),
        ((165, G + 25, 9, 4), &[(148.0, 20.0), (158.0, 23.0)]),
    ];
    let down = |points: &[(f64, f64)]| points.iter().map(|(x, y)| (*x, g + y)).collect::<Vec<_>>();
    sc.gallery(&[(150.0, f64::from(line[150])), (151.0, g + 14.0), (146.0, g + 26.0), (149.0, g + 40.0)]);
    for (_, way) in &held[..rooms] {
        sc.gallery(&down(way));
    }
    for ((cx, cy, rx, ry), _) in &held[..rooms] {
        sc.chamber(*cx, *cy, *rx, *ry, draw);
    }
    let deepest = if rooms > 4 { vec![2, 4] } else if rooms > 2 { vec![2] } else { vec![0] };
    let near: Vec<usize> = if winter { deepest.clone() } else { [0, 5, 1].into_iter().filter(|room| *room < rooms).collect() };
    let busy: Vec<usize> = if winter { deepest.clone() } else { (0..rooms).collect() };
    let ants = ((nest.workers as f64).sqrt() / 3.0).clamp(1.0, 22.0) as usize;
    for k in 0..ants {
        let (cx, cy, rx, ry) = held[busy[k % busy.len()]].0;
        let turn = (k / busy.len()) as i32;
        // In winter one against another at the bottom; else anywhere on a floor.
        let (x, y) = if winter { (cx - rx + 3 + turn % 5 * 5, cy + ry - 5 - turn / 5 * 4) } else { (cx + draw.whole(-rx + 2, rx - 5), cy + ry / 2 - 2 - turn % 2 * 2) };
        sc.rows(x, y, &WORKER, &ANT);
    }
    for k in 0..(nest.brood / 60).clamp(0, 18) as i32 {
        let (cx, cy, rx, ry) = held[near[k as usize % near.len()]].0;
        let (x, y) = (cx + draw.whole(-rx + 3, rx - 3), cy + ry - 2 - k % 3);
        sc.dot(x, y, 0xf1dfb4);
        sc.dot(x + 1, y, 0xd8c096);
    }
    if nest.queen {
        let (cx, cy, _, ry) = held[deepest[0]].0;
        sc.rows(cx - 6, cy - ry + 2, &QUEEN, &[(b'k', 0xb08c78), (b'K', 0x866862)]);
    }
    if nest.workers >= 300 {
        let hill = if nest.workers > 2500 { 4 } else { 3 };
        for i in -hill..=hill as i32 {
            for j in 0..hill - i32::abs(i) / 2 {
                sc.dot(150 + i * 2, line[150] - 1 - j, SOIL[3]);
                sc.dot(151 + i * 2, line[150] - 1 - j, SOIL[2]);
            }
        }
        for k in 0..(nest.above / 60).clamp(0, 9) as i32 {
            let x = 140 + draw.whole(-14, 40) + k % 2;
            sc.dot(x, line[x as usize] - 1, 0x16111a);
            sc.dot(x + 1, line[x as usize] - 1, 0x16111a);
        }
    }
    sc.name = 0;
}

fn the_founder(sc: &mut Scene, draw: &mut Draw) {
    sc.named("Young queen");
    sc.chamber(304, G + 22, 9, 5, draw);
    sc.rows(298, G + 21, &QUEEN, &[(b'k', 0xb08c78), (b'K', 0x866862)]);
    for k in 0..3 {
        sc.dot(309 + k % 2, G + 19 + k, 0xf1dfb4);
    }
    sc.name = 0;
}

/// A mining bee's shaft: a room for each young one, with the bread she left it.
fn the_shaft(sc: &mut Scene, line: &[i32], flying: bool, stage: u8, draw: &mut Draw) {
    sc.named("Mining bees");
    let g = f64::from(G);
    sc.gallery(&[(326.0, f64::from(line[326])), (327.0, g + 18.0), (325.0, g + 40.0), (327.0, g + 58.0)]);
    for (n, (dx, y)) in [(-9, 30), (9, 38), (-9, 48), (8, 60)].into_iter().enumerate() {
        let (cx, cy) = (326 + dx, G + y);
        sc.gallery(&[(326.0, f64::from(cy - 1)), (f64::from(326 + dx / 2), f64::from(cy))]);
        sc.chamber(cx, cy, 5, 3, draw);
        match stage {
            0 if flying && n == 3 => {}
            0 => sc.rows(cx - 2, cy - 1, &[".w..", "yyy.", "yyyy"], &[(b'w', 0xf1dfb4), (b'y', 0xd9a83e)]),
            1 => sc.rows(cx - 2, cy - 1, &["wwy.", "wwwy", ".wwy"], &[(b'w', 0xf1dfb4), (b'y', 0xd9a83e)]),
            2 => sc.rows(cx - 2, cy - 1, &[".www", "wdwd", ".www"], &[(b'w', 0xe6d3b0), (b'd', 0xb99a78)]),
            _ => sc.rows(cx - 2, cy - 1, &[".ggo", "kgko", ".kkk"], &[(b'g', 0xc6b8a8), (b'o', 0xb06a3a), (b'k', 0x4a3a3c)]),
        }
    }
    if flying {
        for i in -4i32..=4 {
            for j in 0..(3 - i32::abs(i) / 2).max(0) {
                if i != 0 {
                    sc.dot(326 + i, line[326] - 1 - j, if (i + j) % 2 == 0 { SOIL[3] } else { SOIL[2] });
                }
            }
        }
    }
    sc.name = 0;
}

/// The beetle in the cold months: shut in with its ball, the way up filled behind it.
fn the_beetle(sc: &mut Scene, draw: &mut Draw) {
    sc.named("Beetle below");
    let (x, y) = (364, G + 34);
    sc.gallery(&[(f64::from(x + 3), f64::from(y - 7)), (f64::from(x + 5), f64::from(y - 14))]);
    sc.chamber(x, y, 13, 7, draw);
    sc.rows(x - 10, y - 3, &["..bbbb..", ".bBbbbd.", "bBbbbbdd", "bbbbbddd", "bbbbdddd", "bbbddddd", ".bddddd.", "..dddd.."], &[(b'B', 0xc8a27a), (b'b', 0x9c7552), (b'd', 0x6f5040)]);
    sc.rows(x - 2, y - 1, &["..KKKKK...", ".KhhKkkKK.", "KhkkKkkkKk", "KkkkKkkkkK", "KKKKKKKKK.", ".k.k..k.k."], &[(b'K', 0x5b5266), (b'k', 0x766a80), (b'h', 0xa79cb2)]);
    sc.name = 0;
}

/// The earthworms: one burrow is always drawn, and a small way for every few more; each is where the water and the warmth send it.
fn the_worms(sc: &mut Scene, line: &[i32], cut: &Cut, draw: &mut Draw) {
    let g = f64::from(G);
    let burrow = [(262.0, f64::from(line[262])), (264.0, g + 16.0), (260.0, g + 34.0), (266.0, g + 54.0), (264.0, g + 72.0)];
    let same = |ink| ink;
    let worms = (cut.worms / 3).clamp(i64::from(cut.worms > 0), 7) as i32;
    if worms == 0 {
        return;
    }
    let out = cut.risen > 2;
    let deep = !out && (cut.wet[0] < 0.35 || cut.warm[0] < 3.0);
    sc.named(if deep { "Earthworm deep" } else if out { "Earthworm out" } else { "Earthworm" });
    sc.gallery(&burrow);
    sc.chamber(276, G + 84, 21, 10, draw);
    let pinks = [0x9c5a52, 0xc98476];
    let body = |sc: &mut Scene, points: &[(f64, f64)]| {
        let under: Vec<(f64, f64)> = points.iter().map(|(x, y)| (*x, y + 1.0)).collect();
        sc.line(&under, pinks[0]);
        sc.line(points, pinks[1]);
    };
    if deep {
        sc.stamp(&shapes::WORM, 260, G + 77, 1.0, false, same);
    } else if out {
        let top = f64::from(line[262]);
        body(sc, &[(263.0, top + 9.0), (262.0, top), (259.0, top - 3.0), (253.0, top - 2.0), (247.0, top - 3.0)]);
    } else {
        for off in [0.0, 1.0] {
            sc.line(&[(261.0 + off, g + 26.0), (260.0 + off, g + 34.0), (263.0 + off, g + 45.0), (265.0 + off, g + 53.0)], pinks[1 - off as usize]);
        }
    }
    // The others, apart from the roots, the nest and the shaft.
    for k in 0..worms - 1 {
        let x = [288, 226, 96, 34, 352, 200][k as usize];
        let down = if deep { 74 + k % 3 * 9 } else { 14 + (k * 11) % 27 };
        let y = f64::from(line[x as usize] + down);
        if earth_left(line, x, y as i32) < 0.75 {
            continue;
        }
        let x = f64::from(x);
        let way = [(x - 7.0, y + 1.0), (x - 2.0, y - 1.0), (x + 4.0, y + 1.0), (x + 10.0, y)];
        sc.gallery(&way);
        body(sc, &way);
    }
    sc.name = 0;
}

fn tuft(sc: &mut Scene, x: i32, y: i32, high: f64, n: i32, cut: &Cut, draw: &mut Draw) {
    for k in 0..n {
        let u = (f64::from(k) - f64::from(n - 1) / 2.0) / (f64::from(n - 1) / 2.0).max(1.0);
        let high = high * (1.0 - 0.35 * u.abs()) * draw.within(0.75, 1.05);
        let ink = blade(cut, &[1, 2, 2, 3, 3, 4], draw);
        for q in 0..high as i32 {
            let t = f64::from(q) / high;
            sc.fine(f64::from(x) + u * (1.5 + f64::from(n) * 0.28) + u * t * t * high * 0.5, f64::from(y - q), if t < 0.85 { ink } else { GREENS[4] });
        }
    }
}

/// The turf on the cut itself, and what flowers in it.
fn the_turf(sc: &mut Scene, line: &[i32], cut: &Cut, draw: &mut Draw) {
    let high = (cut.grass / 13.0).clamp(1.0, 8.0);
    let under = cut.snow > 3.0;
    for x in 0..WIDE {
        let (there, long, lean, dead) = (draw.unit() < 0.9, draw.whole(1, high as i32 + 2), draw.of(&[-1, 0, 0, 1]), draw.unit() < 0.08);
        let green = blade(cut, &[1, 2, 3, 3], draw);
        if there && !under {
            let ink = if dead { 0xa39660 } else { green };
            for k in 0..long {
                sc.dot(x + if k > long / 2 { lean } else { 0 }, line[x as usize] - 1 - k, ink);
            }
        }
    }
    let tall = 0.55 + high / 8.0;
    for (x, long, n) in [(92, 15.0, 9), (108, 10.0, 7), (122, 12.0, 7), (170, 11.0, 7), (182, 8.0, 5), (246, 13.0, 9), (259, 9.0, 6), (276, 12.0, 7), (398, 12.0, 8), (412, 9.0, 6)] {
        tuft(sc, x, line[x as usize] + 1, long * if under { 0.6 } else { tall }, n, cut, draw);
    }
    for x in 0..WIDE {
        if x < WIDE - 14 || draw.unit() < 0.5 {
            for k in 1..3 + draw.whole(0, 3) {
                let ink = if k > 2 { 0x564e36 } else if cut.green > 0.5 { GREENS[(2 - k) as usize] } else { [0x6d5c38, 0x7f6c42][k as usize % 2] };
                sc.dot(x, line[x as usize] + k - 1, ink);
            }
        }
        if under {
            for k in 0..1 + (cut.snow / 5.0).min(5.0) as i32 {
                sc.dot(x, line[x as usize] - k, SNOW[usize::from(k == 0 || draw.unit() < 0.1)]);
            }
        }
    }
    const SNOWDROP: &[&str] = &["..g.", ".wg.", "wwg.", "w.gg", "..gg", ".gg."];
    const ROSETTE: &[&str] = &["..y...y.", ".ycy.ycy", "..y...y.", "g.gg.g.g", ".gGGgGg."];
    const DAISY: &[&str] = &["www", "wyw", ".g.", ".g."];
    const DANDELION: &[&str] = &[".yy.", "yyyy", ".yy.", ".g..", ".g..", "gGg."];
    const CLOVER: &[&str] = &[".ww", "wpw", "ww.", ".g.", "gGg"];
    let inks = [(b'w', 0xf6f2ea), (b'g', GREENS[2]), (b'G', GREENS[3]), (b'y', 0xe2c24e), (b'c', 0xf0dc8c), (b'p', 0xd9a8b8)];
    let places: [(Flower, &str, &[i32], &[&str]); 5] = [
        (Flower::Snowdrop, "Snowdrops", &[36, 42, 84, 90], SNOWDROP), (Flower::Primrose, "Primroses", &[98, 24], ROSETTE),
        (Flower::Daisy, "Daisies", &[128, 134, 252, 268, 283], DAISY), (Flower::Dandelion, "Dandelions", &[112, 176, 262], DANDELION), (Flower::Clover, "Clover", &[122, 170, 246, 279], CLOVER),
    ];
    for (flower, name, columns, rows) in places {
        if cut.open.contains(&flower) {
            sc.named(name);
            for x in columns {
                sc.rows(*x, line[*x as usize] - rows.len() as i32 - draw.whole(0, 2), rows, &inks);
            }
        }
    }
    sc.name = 0;
}

/// Knapweed's colours once it is dry, or before it has flowered.
fn straw(ink: u32) -> u32 {
    const HELD: [u32; 6] = [INK, 0x523a36, 0x745c3e, 0x9a8054, 0xbea570, 0xdac696];
    HELD[((lit(ink) - 30.0) / 28.0).clamp(0.0, 5.0) as usize]
}

fn in_bud(ink: u32) -> u32 {
    let (red, green) = (ink >> 16 & 0xff, ink >> 8 & 0xff);
    if red <= green { ink } else { GREENS[(lit(ink) / 52.0).clamp(0.0, 3.0) as usize] }
}

/// Snow on whatever has only air over it.
fn settle(sc: &mut Scene, line: &[i32], snow: f64, draw: &mut Draw) {
    let caps: Vec<(i32, i32)> = (0..WIDE).flat_map(|x| (1..line[x as usize] - 14).map(move |y| (x, y)))
        .filter(|(x, y)| sc.get(*x, *y).is_some() && sc.get(*x, y - 1).is_none() && sc.get(*x, y + 1).is_some()).collect();
    for (x, y) in caps {
        if draw.unit() < (0.35 + snow / 12.0).min(0.9) {
            let held = at(x, y).map_or(0, |n| sc.names[n]);
            sc.name = held;
            sc.dot(x, y, SNOW[usize::from(draw.unit() < 0.3)]);
        }
    }
    sc.name = 0;
}

fn birds(sc: &mut Scene, line: &[i32], back: &[i32], cut: &Cut) {
    let same = |ink| ink;
    match cut.blackbird {
        Where::Ground(_) => {
            sc.named("Blackbird on the lawn");
            sc.stamp(&shapes::BLACKBIRD, 311, line[309] - 13, 1.0, false, same);
        }
        Where::Hedge => {
            sc.named("Blackbird in the hedge");
            sc.stamp(&shapes::BLACKBIRD, 14, G - 66, 1.0, false, same);
        }
        Where::Away => {}
    }
    match cut.crow {
        Where::Ground(_) => {
            sc.named("Crow on the lawn");
            sc.stamp(&shapes::CROW, 284, line[290] - 17, 1.0, false, same);
        }
        Where::Hedge => {
            sc.named("Crow on the fence");
            sc.stamp(&shapes::CROW, 142, back[150] - 46, 1.0, false, same);
        }
        Where::Away => {}
    }
    if cut.thrush {
        // The blackbird's shape in her colours: brown over, pale and spotted under.
        sc.named("Song thrush");
        let ink = |ink| match ink { 0x2c2832 => 0x8c6f55, 0x544e5e => 0xa88a68, 0xe68a34 => 0xc8a877, _ => 0x5f4636 };
        let foot = line[124];
        sc.rows(110, foot - 5, &[".lll..", "lllmm.", "lmmmmd", "mmmmdd"], &[(b'l', 0xc4b8a8), (b'm', 0x9e9082), (b'd', 0x70625a)]);
        sc.stamp(&shapes::BLACKBIRD, 119, foot - 12, 1.0, true, ink);
        for (x, y) in [(3, 5), (5, 6), (3, 8), (5, 8), (4, 7), (6, 5)] {
            sc.dot(119 + x, foot - 12 + y, if (x + y) % 2 == 0 { 0xf0e4c4 } else { 0x6f5641 });
        }
    }
    sc.name = 0;
}

/// The section as it is: a colour each pixel, or none, and where the things with a name are.
pub fn drawn(cut: &Cut) -> (Vec<Option<u32>>, Vec<(&'static str, [i32; 4])>) {
    let line = surface();
    let back: Vec<i32> = line.iter().map(|y| y - 13).collect();
    let mut sc = Scene::new();
    the_wood(&mut sc, &back, cut, &mut Draw::new(5));
    the_fence(&mut sc, &back, cut.night);
    let far: Vec<Option<u32>> = sc.dots.clone();
    the_lawn(&mut sc, &line, cut, &mut Draw::new(23));
    let ivy = &mut Draw::new(41);
    let mut climbing = Vec::new();
    for x in (132..178).step_by(2) {
        let foot = back[x as usize];
        for y in (foot - 34 + (5.0 * (f64::from(x) / 5.0).sin()) as i32 + i32::abs(x - 152) / 3..foot + 2).step_by(3) {
            if ivy.unit() < 0.8 {
                climbing.push((x, y + 1, 0.2 + 0.5 * ivy.unit()));
            }
        }
    }
    sc.foliage(&climbing, |_| &GREENS);
    let bush = round_bush(20, G + 1, 27.0, 58.0, 620, ivy);
    sc.foliage(&bush, |_| &GREENS);
    if cut.red {
        berries(&mut sc, &bush, 15, ivy);
    }
    the_ground(&mut sc, &line, cut, &mut Draw::new(31));
    the_apple(&mut sc, cut, &mut Draw::new(6));
    if let Some(nest) = &cut.nest {
        the_nest(&mut sc, &line, nest, &cut.warm, &mut Draw::new(8));
    }
    if cut.founder {
        the_founder(&mut sc, &mut Draw::new(9));
    }
    if let Some((flying, stage)) = cut.mining {
        the_shaft(&mut sc, &line, flying, stage, &mut Draw::new(10));
    }
    if cut.beetle {
        the_beetle(&mut sc, &mut Draw::new(12));
    }
    the_worms(&mut sc, &line, cut, &mut Draw::new(11));
    the_hazel(&mut sc, cut, &mut Draw::new(14));
    the_heap(&mut sc, cut, &mut Draw::new(3));
    the_turf(&mut sc, &line, cut, &mut Draw::new(51));
    the_hollow(&mut sc, cut, &mut Draw::new(3));
    if let Some(stage) = cut.knapweed {
        sc.named("Knapweed");
        let ink = [in_bud, |ink| ink, straw][usize::from(stage.min(2))];
        for (step, x, turned) in [(1.0, 284, false), (1.3, 306, true), (1.15, 268, true)] {
            let step = if stage == 0 { step * 1.35 } else { step };
            let high = (shapes::KNAPWEED.rows.len() as f64 / step).ceil() as i32;
            sc.stamp(&shapes::KNAPWEED, x, line[(x + 8) as usize] - high + 2, step, turned, ink);
        }
        sc.name = 0;
    }
    if cut.mushrooms > 0 {
        sc.named("Mushrooms");
        for (x, step) in [(394, 2.6), (404, 3.4), (388, 4.2)] {
            let step = step * 100.0 / cut.mushrooms.clamp(35, 100) as f64;
            let high = (shapes::MUSHROOM.rows.len() as f64 / step).ceil() as i32;
            sc.stamp(&shapes::MUSHROOM, x, line[x as usize] + 1 - high, step, false, |ink| ink);
        }
        sc.name = 0;
    }
    if cut.windfalls > 0 {
        sc.named("Windfalls");
        for x in [92, 106, 78, 118, 100, 84].into_iter().take((cut.windfalls as usize).div_ceil(12).min(6)) {
            sc.rows(x, line[x as usize] - 3, &[".KK.", "KhrK", "KrrK", ".KK."], &[(b'K', 0x57193d), (b'r', 0xa8503a), (b'h', 0xd08a5a)]);
        }
        sc.name = 0;
    }
    if cut.snow > 1.0 {
        settle(&mut sc, &line, cut.snow, &mut Draw::new(61));
    }
    // His place: a ring of stones, and his roots.
    let (px, py) = (192, G - 47);
    for x in [182, 187, 192, 236, 241, 246] {
        sc.rows(x, line[x as usize] - 2, &[".ll.", "lmmd", "mmdd"], &[(b'l', 0xc4b8a8), (b'm', 0x9e9082), (b'd', 0x70625a)]);
    }
    let roots = &mut Draw::new(5);
    let ways: Vec<Vec<(f64, f64)>> = (0..17).map(|k| {
        let u = f64::from(k - 8) / 8.0;
        let long = 36.0 + roots.unit() * 40.0;
        wander((f64::from(px + 20) + u * 9.0, f64::from(G + 20) - u.abs() * 8.0), PI / 2.0 - u, long, 0.32, 0.05, roots)
    }).collect();
    for way in &ways {
        sc.line(&way.iter().map(|(x, y)| (x + 1.0, *y)).collect::<Vec<_>>(), ROOT[0]);
    }
    ways.iter().for_each(|way| sc.line(way, ROOT[1]));
    if cut.night {
        let lives = |name: u8| name > 0 && LIVING.contains(&NAMES[usize::from(name) - 1]);
        for (n, dot) in sc.dots.iter_mut().enumerate() {
            // The fence and the wood have their own colours by night, and who lives in the earth is less in the dark than it.
            if *dot != far[n] {
                let held = lives(sc.names[n]) && dot.is_some_and(|ink| ink != HOLLOW && ink != RIM);
                *dot = dot.map(|ink| if held { each(ink, |part| ((part * 0.8 + 8.0) / 4.0).floor() * 4.0) } else { nightly(ink) });
            }
        }
    }
    let mut held = [WIDE, HIGH, 0, 0];
    for (x, y, letter) in dots(&LARGE, &cut.onion) {
        if let Some(ink) = onion_ink(letter) {
            sc.dot(px + x, py + y, ink);
            held = [held[0].min(px + x), held[1].min(py + y), held[2].max(px + x + 1), held[3].max(py + y + 1)];
        }
    }
    birds(&mut sc, &line, &back, cut);
    if let Hedgehog::Out(young) = cut.hedgehog {
        sc.named("Hedgehog out");
        let dim = |ink| if cut.night { each(ink, |part| part * 0.8 + 8.0) } else { ink };
        sc.stamp(&shapes::HEDGEHOG, 286, line[296] - 15, 1.6, false, dim);
        for k in 0..young as i32 {
            let x = 318 + k * 13;
            sc.stamp(&shapes::HEDGEHOG, x, line[x as usize] - 7, 3.6, false, dim);
        }
        sc.name = 0;
    }
    let mut things = vec![("onion", held)];
    let mut boxes: [Option<[i32; 4]>; NAMES.len()] = [None; NAMES.len()];
    for (n, name) in sc.names.iter().enumerate().filter(|(_, name)| **name > 0) {
        let (x, y) = (n as i32 % WIDE, n as i32 / WIDE);
        let held = &mut boxes[usize::from(*name) - 1];
        let was = held.unwrap_or([x, y, x + 1, y + 1]);
        *held = Some([was[0].min(x), was[1].min(y), was[2].max(x + 1), was[3].max(y + 1)]);
    }
    things.extend(NAMES.iter().zip(boxes).filter_map(|(name, held)| Some((*name, held?))));
    (sc.dots, things)
}

pub(crate) fn crown(year: &Year, leaf: Leaf, place: i64) -> Crown {
    let kept = year.leaf(leaf, place) as f64 / 256.0;
    // They turn one by one, from a few days before the first falls; the green of spring goes the same way. A ginkgo does it at once.
    let gold = if leaf == Leaf::Ginkgo { f64::from(place >= GOLD) } else { ((place - year.turns(leaf).0 + 12) as f64 / 24.0).clamp(0.0, 1.0) };
    let fresh = ((year.leafs(leaf) + 60 - place) as f64 / 30.0).clamp(0.0, 1.0);
    Crown { kept, gold, fresh }
}

/// The box of the apple tree alone, in the section's own dots: its left is past the section's edge.
pub const TREE: [i32; 4] = [-26, 72, 202, 262];

/// The apple tree alone, as the section has it, with a little of its grass: the tree of the low branch.
pub fn tree(cut: &Cut) -> Vec<Option<u32>> {
    let [left, top, right, bottom] = TREE;
    let mut sc = Scene::new();
    (sc.shift, sc.top) = (-left, top + 3);
    let line = surface();
    the_apple(&mut sc, cut, &mut Draw::new(6));
    // Of its roots only what stands out of the grass.
    (0..WIDE).for_each(|x| (line[x as usize] + 3..HIGH).for_each(|y| if let Some(n) = at(x, y) { sc.dots[n] = None; }));
    let grass = &mut Draw::new(71);
    for k in 0..30 {
        let u = f64::from(k - 15) / 15.0;
        tuft(&mut sc, 60 + (u * 58.0) as i32, G + 2, (12.0 - 7.0 * u.abs()) * (0.5 + cut.grass / 200.0).min(1.2), 7, cut, grass);
    }
    if cut.snow > 1.0 {
        settle(&mut sc, &line.iter().map(|y| y + 16).collect::<Vec<_>>(), cut.snow, &mut Draw::new(61));
    }
    if cut.night {
        sc.dots.iter_mut().flatten().for_each(|ink| *ink = nightly(*ink));
    }
    (top..bottom).flat_map(|y| (0..right - left).map(move |x| (y * WIDE + x) as usize)).map(|n| sc.dots[n]).collect()
}

/// The tree as an answer.
pub fn op_tree(request: &Value) -> Answer {
    let (world, garden, year, place, quarter) = lived(request)?;
    Ok(encoded(tree(&cut(&world, &garden, &year, place, quarter, flag(request, "night")?)), &[], TREE[2] - TREE[0], vec![]))
}

/// What the section shows of a garden lived up to a quarter of an hour.
pub fn cut(world: &World, garden: &Garden, year: &Year, place: i64, quarter: i64, night: bool) -> Cut {
    let (kinds, turf, cells) = (&world.plot.kind, &garden.life.turf, &garden.ground.cells);
    let lawn: Vec<usize> = (0..CELLS).filter(|cell| kinds[*cell] == Kind::Lawn).collect();
    let mean = |of: &dyn Fn(usize) -> i64| lawn.iter().map(|cell| of(*cell)).sum::<i64>() as f64 / lawn.len().max(1) as f64;
    let warm = [0, 1, 2].map(|depth| mean(&|cell| cells[cell].warm[depth]) / 2560.0);
    // What grows, comes up in the leaves and digs is what the plot shows of it.
    let plot = wild::of(world, garden, year, place, quarter);
    let open: Vec<Flower> = plot.patches.iter().filter(|one| one.open > IN_FLOWER).map(|one| one.flower).collect();
    let stands = |held: &dyn Fn(&Patch) -> bool| plot.patches.iter().any(|one| one.flower == Flower::Knapweed && held(one));
    let knapweed = if open.contains(&Flower::Knapweed) {
        Some(1)
    } else if stands(&|one| one.past) {
        Some(2)
    } else {
        stands(&|one| one.leafy).then_some(0)
    };
    let small = &garden.insects;
    let nest = small.colonies.iter().zip(&small.above).filter(|(one, _)| one.place > 0 && one.workers > 0).max_by_key(|(one, _)| one.workers);
    let brood = |one: &Colony| one.brood.iter().sum::<i64>();
    let hazel = year.opens(Opens::HazelFlower);
    let tall: Vec<Leaf> = world.plot.plan.trees.iter().map(|tree| tree.kind).filter(|leaf| !leaf.stays()).collect();
    let who = &garden.guests;
    let evening = if quarter < 48 { garden.day - 1 } else { garden.day };
    let now = world.sky.day(garden.day);
    let dark = now.as_ref().is_some_and(|now| hortus::guests::night(now, quarter * 15));
    let rain = now.map_or(0, |now| world.sky.showers(&now)[quarter as usize]);
    let bird = |from: usize| garden.life.birds[from..from + 2].iter().map(|bird| bird.place).max_by_key(|place| match place {
        Where::Ground(_) => 2,
        Where::Hedge => 1,
        Where::Away => 0,
    }).unwrap_or(Where::Away);
    let up = mean(&|cell| (0..16).map(|k| risen(&turf[cell], &cells[cell], kinds[cell], dark, rain, k * 4096 + 2048)).sum::<i64>() * 1000 / 16);
    let worms = mean(&|cell| turf[cell].worms * 1000);
    Cut {
        night, warm,
        wet: [0, 1, 2].map(|layer| mean(&|cell| ground::moisture(kinds[cell], &cells[cell], layer)) / ONE as f64),
        snow: mean(&|cell| cells[cell].snow) / 1000.0,
        grass: mean(&|cell| turf[cell].height()),
        green: mean(&|cell| turf[cell].green) / ONE as f64,
        apple: crown(year, Leaf::Apple, place),
        blossom: year.blossom(place) as f64 / 256.0 * hortus::fruit::flowers(garden.fruit.last) as f64 / 1000.0,
        apples: if place < 165 { 0 } else { (garden.fruit.apples + 9) / 10 },
        ripe: place >= 225,
        windfalls: garden.fruit.fallen / hortus::fruit::BEAKFULS,
        hazel: crown(year, Leaf::Hazel, place),
        catkins: if (hazel - 6..hazel + 34).contains(&place) { Some((6, true)) } else if place > 290 || place < hazel { Some((3, false)) } else { None },
        nuts: (225..300).contains(&place),
        red: !(45..285).contains(&place) && world.plot.plan.hedge.iter().any(|tree| tree.kind == Leaf::Holly),
        wood: tall.iter().map(|leaf| year.leaf(*leaf, place) as f64 / 256.0).sum::<f64>() / tall.len().max(1) as f64,
        heap: if place > 278 { (27, true) } else if place < 75 { (25, false) } else { (22, false) },
        hedgehog: match who.place {
            _ if who.asleep > 0 => Hedgehog::Winter,
            Where::Ground(_) => Hedgehog::Out(if who.behind(evening) { who.young } else { 0 }),
            _ => Hedgehog::Away,
        },
        knapweed, onion: Gnome::of(&garden.onion, garden.day, night), beetle: matches!(plot.beetle, Some((Beetle::Below, _))),
        mushrooms: plot.troops.iter().filter(|one| !one.on_wood).map(|one| (one.grown * 100.0) as i64).max().unwrap_or(0),
        worms: (worms * 16.0 / 1000.0).round() as i64,
        risen: if worms > 0.0 { (100.0 * up / worms).round() as i64 } else { 0 },
        nest: nest.map(|(one, above)| Nest { workers: one.workers, brood: brood(one), queen: one.queen >= 0, above: *above }),
        founder: small.colonies.iter().any(|one| one.place > 0 && one.workers == 0 && one.queen > 0),
        mining: (garden.pollen.holes > 0 && garden.pollen.females > 0).then_some((
            plot.holes.is_some(),
            match place { 0..=74 => 3, 75..=164 => 0, 165..=209 => 1, 210..=259 => 2, _ => 3 },
        )),
        blackbird: bird(BLACKBIRD), crow: bird(CROW), thrush: who.thrush == Where::Hedge, open,
    }
}

/// The garden a request holds, lived up to the quarter it asks for and never to the midnight that closes the day, with its
/// year and its place in it.
pub(crate) fn lived(request: &Value) -> Result<(World, Garden, Year, i64, i64), Refused> {
    let (world, mut garden, quarter) = (protocol::world(request)?, protocol::read(request)?, int(request, "quarter")?);
    if !(0..96).contains(&quarter) {
        return Err(bad("quarter"));
    }
    garden.until(&world, (quarter as usize + 1).min(95)).ok_or_else(|| bad("day"))?;
    let year = garden.in_year(&world).ok_or_else(|| bad("day"))?;
    let place = world.sky.place(garden.day).ok_or_else(|| bad("day"))?;
    Ok((world, garden, year, place, quarter))
}

/// A picture as an answer, with `more` beside it: a number a dot, the table of the colours, the air first, and a box for each thing.
pub(crate) fn encoded(dots: Vec<Option<u32>>, things: &[(&str, [i32; 4])], wide: i32, more: Vec<(&str, Value)>) -> Value {
    let mut palette = vec![0u32];
    let mut pixels = Vec::with_capacity(dots.len());
    for dot in dots {
        pixels.push(match dot {
            None => 0,
            Some(ink) => {
                let known = palette[1..].iter().position(|one| *one == ink).map(|n| n + 1);
                known.unwrap_or_else(|| { palette.push(ink); palette.len() - 1 }) as u8
            }
        });
    }
    let things = things.iter().map(|(name, held)| Value::Arr(std::iter::once(s(name)).chain(held.iter().map(|n| Value::Int(i64::from(*n)))).collect())).collect();
    let mut said = vec![
        ("palette", Value::Arr(palette.iter().map(|ink| Value::Int(i64::from(*ink))).collect())),
        ("pixels", Value::Str(allium::ocj::hex(&pixels))), ("things", Value::Arr(things)), ("wide", Value::Int(i64::from(wide))),
    ];
    said.extend(more);
    said.sort_by_key(|one| one.0);
    obj(said.into_iter().map(|(name, held)| (String::from(name), held)).collect())
}

/// The section as an answer.
pub fn op(request: &Value) -> Answer {
    let (world, garden, year, place, quarter) = lived(request)?;
    let held = cut(&world, &garden, &year, place, quarter, flag(request, "night")?);
    let (dots, things) = drawn(&held);
    let all = |held: Vec<i64>| Value::Arr(held.into_iter().map(Value::Int).collect());
    let whole = |x: f64| x.round() as i64;
    Ok(encoded(dots, &things, WIDE, vec![
        ("nest", all(held.nest.map_or(vec![], |nest| vec![nest.workers, nest.brood]))), ("worms", Value::Int(held.worms)),
        ("warm", all(held.warm.map(|warm| whole(warm * 10.0)).to_vec())), ("wet", all(held.wet.map(|wet| whole(wet * 100.0)).to_vec())),
    ]))
}
