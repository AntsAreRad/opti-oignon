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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crown {
    pub leaf: Leaf,
    pub x: i64,
    pub y: i64,
    pub radius: i64,
    pub base: i64,
    pub top: i64,
}

/// Whose leaves they are: when they open and fall, and whether they do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    Elder,
    Hazel,
    Apple,
    Hawthorn,
    Blackthorn,
    Holly,
    Oak,
    Hornbeam,
    Beech,
    Ash,
    Maple,
    Birch,
    Aspen,
    Pine,
    Spruce,
    Fir,
    Yew,
    Ginkgo,
}

impl Leaf {
    /// Green all the year.
    pub fn stays(self) -> bool {
        matches!(self, Leaf::Holly | Leaf::Pine | Leaf::Spruce | Leaf::Fir | Leaf::Yew)
    }
}

/// The wood beyond the pole fence: its kind, by the trees that rule it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wood {
    Oak,
    Mixed,
    Ash,
}

/// A tree or a shrub, in centimetres; `grain` is what its drawing is drawn from, `size` in hundredths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tree {
    pub kind: Leaf,
    pub x: i64,
    pub y: i64,
    pub size: i64,
    pub grain: i64,
}

/// What was drawn once, the day the garden began.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The onion grows at the west end, and the whole plan is turned over with it.
    pub turned: bool,
    /// The wood runs along the whole fence, or stands behind its corner far from the onion.
    pub corner: bool,
    pub wood: Wood,
    /// The neighbour's meadow is seen beyond the side fence.
    pub meadow: bool,
    pub trees: Vec<Tree>,
    pub hedge: Vec<Tree>,
    pub apple: Tree,
    pub elder: Tree,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plot {
    pub kind: Vec<Kind>,
    /// The height of each square, in millimetres above the lowest a plot can have.
    pub height: Vec<i64>,
    pub crowns: Vec<Crown>,
    pub plan: Plan,
    /// The four beds' squares, and which of them is the onion's.
    pub beds: [usize; 4],
    pub onion: usize,
}

/// From `low` to `high`, both possible.
fn between(draw: &mut rng::Stream, low: i64, high: i64) -> i64 {
    low + draw.below((high - low + 1) as u64) as i64
}

fn one_of<T: Copy>(draw: &mut rng::Stream, held: &[T]) -> T {
    held[draw.below(held.len() as u64) as usize]
}

impl Plan {
    /// The plan of a garden: everything that grows there is drawn, under a few rules. The wood stands beyond the pole
    /// fence only, with a conifer in it so that no winter is bare; the hedge has a hazel and never the same shrub three
    /// times running; the apple tree stands in the hedge's line and the elder on the onion's side of it, neither within
    /// a metre of the onion's bed.
    pub fn drawn(seed: &[u8; 32], turned: bool) -> Plan {
        let mut draw = rng::Stream::new(&rng::key(seed, DOMAIN, &[2]), DOMAIN, 0);
        let draw = &mut draw;
        let corner = draw.below(10) >= 6;
        let wood = match draw.below(100) {
            0..=34 => Wood::Oak,
            35..=74 => Wood::Mixed,
            _ => Wood::Ash,
        };
        let meadow = draw.below(3) == 0;
        let (tall, needles, most) = match wood {
            Wood::Oak => ([Leaf::Oak, Leaf::Oak, Leaf::Oak, Leaf::Hornbeam], [Leaf::Pine, Leaf::Pine, Leaf::Yew], 2),
            Wood::Mixed => ([Leaf::Beech, Leaf::Oak, Leaf::Beech, Leaf::Maple], [Leaf::Spruce, Leaf::Spruce, Leaf::Fir], 4),
            Wood::Ash => ([Leaf::Ash, Leaf::Maple, Leaf::Ash, Leaf::Beech], [Leaf::Fir, Leaf::Yew, Leaf::Spruce], 2),
        };
        // The corner's grove stands far from the onion.
        let reach = if corner { 310 } else { 800 };
        let mut trees: Vec<Tree> = Vec::new();
        let many = if corner { between(draw, 1, 2) } else { between(draw, 3, 4) };
        for n in 0..many {
            let x = (100 * n + between(draw, 20, 80)) * reach.min(700) / many / 100;
            trees.push(Tree { kind: one_of(draw, &tall), x, y: between(draw, 672, 688), size: between(draw, 82, 115), grain: draw.below(997) as i64 });
        }
        let many = if corner { between(draw, 0, 1) } else { between(draw, 1, 3) };
        for n in 0..many {
            let kind = if draw.below(10) < 7 { Leaf::Birch } else { Leaf::Aspen };
            let x = (100 * n + between(draw, 30, 70)) * reach / many / 100;
            trees.push(Tree { kind, x, y: between(draw, 622, 634), size: between(draw, 85, 120), grain: draw.below(997) as i64 });
        }
        let want = if corner { [1, 1, 2][draw.below(3) as usize] } else { between(draw, most / 2, most) } as usize;
        let mut green: Vec<Tree> = Vec::new();
        for turn in 0..200 {
            if green.len() == want {
                break;
            }
            let (kind, x) = (one_of(draw, &needles), between(draw, 40, reach - 40));
            // Never in a tall tree's trunk; the first finds its place even where the wood is full.
            let free = trees.iter().all(|tree| tree.y < 660 || (tree.x - x).abs() >= 45);
            if green.iter().all(|other| (other.x - x).abs() >= 125) && (free || turn > 150) {
                green.push(Tree { kind, x, y: between(draw, 695, 720), size: between(draw, 80, 120), grain: draw.below(997) as i64 });
            }
        }
        trees.append(&mut green);
        if draw.below(100) < 55 {
            trees.push(Tree { kind: Leaf::Holly, x: between(draw, 50, reach - 30), y: 675, size: between(draw, 80, 120), grain: draw.below(997) as i64 });
        }
        let mut hedge: Vec<Tree> = Vec::new();
        let mut x = between(draw, 190, 240);
        while x < 795 {
            let kind = loop {
                let kind = match draw.below(100) {
                    0..=32 => Leaf::Hazel,
                    33..=59 => Leaf::Hawthorn,
                    60..=84 => Leaf::Blackthorn,
                    _ => Leaf::Holly,
                };
                if hedge.len() < 2 || hedge[hedge.len() - 2..].iter().any(|other| other.kind != kind) {
                    break kind;
                }
            };
            hedge.push(Tree { kind, x, y: 575, size: 100, grain: draw.below(997) as i64 });
            x += between(draw, 100, 145);
        }
        if hedge.iter().all(|shrub| shrub.kind != Leaf::Hazel) {
            // One of them is a hazel: with it in, three alike in a row have no more room than before.
            let here = draw.below(hedge.len() as u64) as usize;
            hedge[here].kind = Leaf::Hazel;
        }
        let apple = Tree { kind: Leaf::Apple, x: between(draw, 320, 470), y: between(draw, 505, 525), size: 100, grain: draw.below(997) as i64 };
        let elder = Tree {
            kind: Leaf::Elder, x: (apple.x + between(draw, 230, 290)).min(700), y: between(draw, 440, 475), size: 100, grain: draw.below(997) as i64,
        };
        let mut plan = Plan { turned, corner, wood, meadow, trees, hedge, apple, elder };
        if turned {
            let all = plan.trees.iter_mut().chain(&mut plan.hedge).chain([&mut plan.apple, &mut plan.elder]);
            all.for_each(|tree| tree.x = 800 - tree.x);
        }
        plan
    }

    /// What of it keeps the light off. A wood's crowns lean a metre over the plot at most.
    fn crowns(&self) -> Vec<Crown> {
        let of = |tree: &Tree, radius: i64, base: i64, top: i64| Crown {
            leaf: tree.kind, x: tree.x, y: tree.y, radius: radius * tree.size / 100, base, top: base + (top - base) * tree.size / 100,
        };
        let mut out = alloc::vec![of(&self.apple, 150, 120, 420), of(&self.elder, 110, 60, 330)];
        for shrub in &self.hedge {
            let (radius, top) = match shrub.kind {
                Leaf::Hazel => (90, 280),
                Leaf::Hawthorn => (75, 240),
                Leaf::Blackthorn => (65, 200),
                _ => (55, 220),
            };
            out.push(of(shrub, radius, 0, top));
        }
        for tree in &self.trees {
            out.push(match tree.kind {
                Leaf::Birch | Leaf::Aspen => of(tree, 95, 200, 700),
                Leaf::Holly | Leaf::Yew => of(tree, 90, 0, 350),
                Leaf::Pine => of(tree, 130, 500, 1000),
                Leaf::Spruce | Leaf::Fir => of(tree, 120, 50, 1000),
                _ => of(tree, 150, 300, 1000),
            });
        }
        out
    }
}

pub fn at(x: usize, y: usize) -> usize {
    y * WIDE + x
}

impl Plot {
    pub fn drawn(seed: &[u8; 32]) -> Plot {
        let mut draw = rng::Stream::new(&rng::key(seed, DOMAIN, &[0]), DOMAIN, 0);
        let shift = draw.below(3) as usize;
        // The onion's bed is an end one, in the open; the wild corner is the one far from it. The plan is made for the
        // first side, and turned over for the other.
        let turned = draw.below(4) < 2;
        let onion = if turned { 0 } else { 3 };
        let plan = Plan::drawn(seed, turned);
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
        Plot { height: relief(seed, &kind), kind, crowns: plan.crowns(), plan, beds, onion }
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
