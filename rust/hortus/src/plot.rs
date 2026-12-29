//! The plot: eight metres by six, in squares of 25 cm, drawn once from the
//! garden's seed. Row 0 lies along the low fence on the equator's side, the
//! last row under the hedge on the pole's side, so nothing tall ever stands
//! between the beds and the midday sun, in either half of the world.

use alloc::vec::Vec;

use allium::rng;

pub const WIDE: usize = 32;
pub const DEEP: usize = 24;
pub const CELLS: usize = WIDE * DEEP;
/// The side of a square, in centimetres.
pub const SIDE: i64 = 25;
const DOMAIN: &str = "world.garden.plot";

/// What a square of the plot is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Border,
    Path,
    Bed,
    Lawn,
    Uncut,
    HedgeFoot,
    Hedge,
    Bramble,
    Logs,
}

/// Something that keeps the light off: a crown, in centimetres.
#[derive(Clone, Copy, Debug)]
pub struct Crown {
    pub leaf: Leaf,
    pub x: i64,
    pub y: i64,
    pub radius: i64,
    pub base: i64,
    pub top: i64,
}

/// Whose leaves they are: when they open and fall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    Elder,
    Hazel,
    Apple,
}

impl Leaf {
    /// The share of its full leaf on a day of the year of the northern half, in 256ths.
    pub fn out(self, place: i64) -> i64 {
        let (opens, full, turns, bare) = match self {
            Leaf::Elder => (65, 110, 270, 315),
            Leaf::Hazel => (85, 125, 275, 320),
            Leaf::Apple => (100, 140, 285, 325),
        };
        if place < full {
            ((place - opens) * 256 / (full - opens)).clamp(0, 256)
        } else {
            ((bare - place) * 256 / (bare - turns)).clamp(0, 256)
        }
    }
}

pub struct Plot {
    pub kind: Vec<Kind>,
    /// The height of each square, in millimetres above the lowest a plot can have.
    pub height: Vec<i64>,
    pub crowns: Vec<Crown>,
    /// The four beds' squares, and which of them is the onion's.
    pub beds: [usize; 4],
    pub onion: usize,
}

pub fn at(x: usize, y: usize) -> usize {
    y * WIDE + x
}

impl Plot {
    pub fn drawn(seed: &[u8; 32]) -> Plot {
        let mut draw = rng::Stream::new(&rng::key(seed, DOMAIN, &[0]), DOMAIN, 0);
        let shift = draw.below(3) as usize;
        let onion = draw.below(4) as usize;
        // The wild corner is the one far from the onion; the plan is made for the first side, and turned over for the other.
        let turned = onion < 2;
        let mut kind = Vec::with_capacity(CELLS);
        for y in 0..DEEP {
            for x in 0..WIDE {
                let across = if turned { WIDE - 1 - x } else { x };
                kind.push(match y {
                    18 | 19 if across < 6 => Kind::Logs,
                    20.. if across < 6 => Kind::Bramble,
                    0 | 1 => Kind::Border,
                    2..=4 => Kind::Path,
                    5..=15 => Kind::Lawn,
                    16..=18 => Kind::Uncut,
                    19 | 20 => Kind::HedgeFoot,
                    _ => Kind::Hedge,
                });
            }
        }
        let beds = [0, 1, 2, 3].map(|n| at(4 + shift + 7 * n, 5));
        for bed in beds {
            kind[bed] = Kind::Bed;
        }
        let place = |x: i64| if turned { 800 - x } else { x };
        let mut crowns = alloc::vec![
            Crown { leaf: Leaf::Apple, x: place(262 + 69 * draw.below(3) as i64), y: 500 + 25 * draw.below(2) as i64, radius: 150, base: 120, top: 420 },
            Crown { leaf: Leaf::Elder, x: place(660), y: 460, radius: 110, base: 60, top: 330 },
        ];
        for n in 0..5 {
            crowns.push(Crown { leaf: Leaf::Hazel, x: 80 + 160 * n, y: 575, radius: 90, base: 0, top: 280 });
        }
        Plot { height: relief(seed, &kind), kind, crowns, beds, onion }
    }
}

/// A gentle ground: smooth noise of one metre's grain, four centimetres from hollow to hump, the path trodden a little lower.
fn relief(seed: &[u8; 32], kind: &[Kind]) -> Vec<i64> {
    let key = rng::key(seed, DOMAIN, &[1]);
    let word = key[..8].iter().fold(0u64, |held, byte| (held << 8) | u64::from(*byte));
    let node = |x: usize, y: usize| (rng::noise(word, (y * 64 + x) as u64) >> 48) as i64 * 40 >> 16;
    let mut height = Vec::with_capacity(CELLS);
    for y in 0..DEEP {
        for x in 0..WIDE {
            let (nx, ny, fx, fy) = (x / 4, y / 4, (x % 4) as i64, (y % 4) as i64);
            let low = node(nx, ny) * (4 - fx) + node(nx + 1, ny) * fx;
            let high = node(nx, ny + 1) * (4 - fx) + node(nx + 1, ny + 1) * fx;
            let raised = match kind[at(x, y)] {
                Kind::Path => 0,
                Kind::Bed => 30,
                _ => 15,
            };
            height.push((low * (4 - fy) + high * fy) / 16 + raised);
        }
    }
    height
}
