//! The wild side as the engine lives it: each patch of flowers where it grows and as open as it is, who is at it, the
//! mushrooms, the seedlings, the hedgehog on her square and her young behind her.

use hortus::flora::{kind_of, Flower, EACH, FLOWERS, FULL, PALE, PATCHES, TALL};
use hortus::fungi::Cap;
use hortus::garden::{Garden, World};
use hortus::guests;
use hortus::life::Where;
use hortus::plot::WIDE;
use hortus::year::Year;

use crate::gnome::{self, Beetle};
use crate::low::{self, Bloom};
use crate::pencil::*;

/// A patch as it is to be drawn; shares from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patch {
    pub flower: Flower,
    pub x: f64,
    pub y: f64,
    /// How much of what it has is open, how much of its place it fills.
    pub open: f64,
    pub size: f64,
    /// The share of its plants with two pale copies, and how tall the crowd is.
    pub pale: f64,
    pub tall: f64,
    pub leafy: bool,
    /// Gone to seed lately.
    pub past: bool,
    pub by: [i64; 4],
    pub seed: i32,
    /// The largest of its kind in flower: the one a pointer names.
    pub first: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Troop {
    pub x: f64,
    pub y: f64,
    pub on_wood: bool,
    pub caps: i64,
    pub grown: f64,
}

/// A seedling: its height in metres, and whether it is in leaf.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seedling {
    pub x: f64,
    pub y: f64,
    pub tall: f64,
    pub leafy: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wild {
    pub patches: Vec<Patch>,
    pub troops: Vec<Troop>,
    pub seedlings: Vec<Seedling>,
    /// Where the hedgehog is, which way she goes, and how many follow.
    pub hedgehog: Option<(f64, f64, bool, i64)>,
    pub thrush: bool,
    pub shells: usize,
    pub glowing: usize,
    /// The mining bees' small heaps in the grass, in their weeks.
    pub holes: Option<(f64, f64, i64)>,
    /// What the beetle is at, and how far along the path.
    pub beetle: Option<(Beetle, f64)>,
}

/// The least share of a patch that is open for it to be in flower, in every view.
pub const IN_FLOWER: f64 = 0.15;

/// The share of what a patch has that is open.
pub fn opened(garden: &Garden, slot: usize, year: &Year, place: i64) -> f64 {
    let size = garden.flora.patches[slot].size as f64 / FULL as f64;
    (garden.flora.open(slot, year, place, garden.day) as f64 / 256.0 / size.max(0.05)).min(1.0)
}

/// The day `garden` has come to, `quarter` by `quarter`: what of its wild side a drawing shows.
pub fn of(world: &World, garden: &Garden, year: &Year, place: i64, quarter: i64) -> Wild {
    let turned = world.plot.plan.turned;
    let at = |cell: usize| {
        let (x, y) = ((cell % WIDE) as f64 / 4.0 + 0.125, (cell / WIDE) as f64 / 4.0 + 0.125);
        (if turned { 8.0 - x } else { x }, y)
    };
    let day = garden.day;
    let mut patches: Vec<Patch> = (0..PATCHES).filter(|slot| garden.flora.patches[*slot].place > 0).map(|slot| {
        let (one, flower) = (&garden.flora.patches[slot], kind_of(slot));
        let ((x, y), size) = (at(one.cell()), one.size as f64 / FULL as f64);
        let (opens, long) = (one.opens(flower, year), flower.season(year).1);
        let share = |gene: usize| one.genes[gene] as f64 / 1000.0;
        let ready = !flower.once() || day - one.since >= 200;
        let all_year = matches!(flower, Flower::Primrose | Flower::Daisy | Flower::Foxglove | Flower::Bugloss);
        Patch {
            flower, x, y, size, open: opened(garden, slot, year, place), pale: share(PALE).powi(2), tall: share(TALL),
            leafy: all_year || (opens - 45..opens + long + 25).contains(&place), past: ready && !garden.flora.cut(flower, day) && (opens + long..opens + long + 25).contains(&place),
            by: garden.pollen.now[slot], seed: (one.place * 7 + one.since % 97) as i32, first: false,
        }
    }).collect();
    for flower in FLOWERS {
        let open = patches.iter_mut().filter(|one| one.flower == flower && one.open > IN_FLOWER);
        if let Some(one) = open.max_by(|a, b| a.size.total_cmp(&b.size)) {
            one.first = true;
        }
    }
    let now = world.sky.day(day);
    let dark = now.as_ref().is_some_and(|now| guests::night(now, quarter * 15));
    let who = &garden.guests;
    let evening = if quarter < 48 { day - 1 } else { day };
    Wild {
        patches,
        troops: garden.troops.iter().filter(|one| one.place > 0).map(|one| {
            let (x, y) = at(one.cell());
            Troop { x, y, on_wood: one.cap(&world.plot) == Cap::Tuft, caps: one.caps, grown: one.grown(day) as f64 / 100.0 }
        }).collect(),
        seedlings: garden.saplings.iter().filter(|one| one.place > 0).map(|one| {
            let (x, y) = at(one.cell());
            Seedling { x, y, tall: one.tall as f64 / 1000.0, leafy: year.leaf(one.leaf(), place) > 90 }
        }).collect(),
        hedgehog: match who.place {
            Where::Ground(cell) => {
                let (x, y) = at(cell);
                Some((x, y, quarter % 2 == 1, if who.behind(evening) { who.young } else { 0 }))
            }
            _ => None,
        },
        thrush: who.thrush == Where::Hedge,
        shells: who.shells.clamp(0, 9) as usize,
        glowing: now.filter(|_| dark).map_or(0, |now| guests::glowing(&now, place)) as usize,
        holes: ((75..150).contains(&place) && garden.pollen.holes > 0 && garden.pollen.females > 5).then(|| {
            let (x, y) = at(garden.pollen.holes as usize - 1);
            (x, y, garden.pollen.females)
        }),
        beetle: gnome::beetle(world, garden, quarter),
    }
}

/// The names of the flowers for a pointer, in their order.
pub const NAMES: [&str; FLOWERS.len()] = [
    "Snowdrops", "Primroses", "Daisies", "Dandelions", "White deadnettle", "Viper's bugloss", "Oxeye daisies", "Clover", "Selfheal", "Knapweed", "Foxglove",
];

const FOXGLOVE: [&[&str]; 2] = [
    &["..4.", ".P1.", ".1P.", "PP1.", ".1PP", "PP1.", ".1PP", ".1..", ".12.", "2212"], &[".4..", ".1P.", "P1..", ".1PP", "PP1.", ".1P.", ".1..", "2122"],
];
const ROSETTE: &[&str] = &[".3.2.", "32123"];
const LEAVES: &[&str] = &[".3.", "323"];

/// Where a patch's plants stand about its middle, in pixels: more of them the more of its place it fills.
fn about(one: &Patch, most: usize) -> Vec<(i32, i32, i32)> {
    const SPOTS: [(i32, i32); 7] = [(0, 0), (-5, 1), (4, 2), (-2, -2), (6, -1), (-7, -1), (1, 3)];
    let many = ((one.size * most as f64).ceil() as usize).clamp(1, most.min(SPOTS.len()));
    SPOTS[..many].iter().enumerate().map(|(n, (dx, dy))| {
        let seed = one.seed * 11 + n as i32;
        (dx + (hash(seed, 1, 311) * 3.0) as i32 - 1, dy + (hash(seed, 2, 311) * 2.0) as i32, seed)
    }).collect()
}

/// One patch, standing on its square.
pub fn draw(g: &mut Sheet, one: &Patch, night: bool) {
    let (px, py) = pixel(one.x, one.y);
    if !one.leafy {
        return;
    }
    let grass: Map = if night { low::INK_NIGHT } else { low::INK };
    let most = match one.flower {
        Flower::Bugloss | Flower::Foxglove | Flower::Oxeye | Flower::Knapweed | Flower::Deadnettle => 3,
        _ => 6,
    };
    for (dx, dy, seed) in about(one, most) {
        let (x, y) = (px + dx, py + dy);
        // On open ground only: a flower never grows out of the gravel, a stone or a crown.
        let open = hash(seed, 3, 313) < one.open;
        let pale = hash(seed, 4, 313) < one.pale;
        let high = i32::from(hash(seed, 5, 313) < one.tall);
        let head = |day: Key| if night && [FW, FY].contains(&day) { G3 } else { day };
        let leaf = if night { (G1, G2) } else { (G1, G3) };
        match one.flower {
            Flower::Snowdrop => {
                for i in -1..=1 {
                    g.put(x + i, y, leaf.0);
                    g.put(x + i, y - 1, leaf.1);
                    if open {
                        g.put(x + i, y - 2 - (i & 1), head(FW));
                    }
                }
            }
            Flower::Primrose => {
                low::stamp_with(g, x - 2, y - 1, ROSETTE, grass);
                if open {
                    for (a, b) in [(-1, -2), (0, -1), (1, -2)] {
                        g.put(x + a, y + b, head(if pale { K1 } else { FY }));
                    }
                }
            }
            Flower::Daisy => {
                g.put(x, y, leaf.0);
                g.put(x + 1, y, leaf.1);
                if open {
                    g.put(x, y - 1, head(FW));
                    if pale {
                        g.put(x + 1, y - 1, head(FP));
                    }
                }
            }
            Flower::Dandelion => {
                low::stamp_with(g, x - 1, y, &["313"], grass);
                if open {
                    g.put(x, y - 1 - high, head(FY));
                    g.put(x + 1, y - 1 - high, head(FY));
                    if high > 0 {
                        g.put(x, y - 1, leaf.0);
                    }
                } else if one.past && hash(seed, 6, 313) < 0.6 {
                    [(0, -2), (1, -2), (0, -3), (1, -3)].into_iter().for_each(|(a, b)| g.put(x + a, y + b, head(K1)));
                    g.put(x, y - 1, leaf.0);
                }
            }
            Flower::Deadnettle => {
                low::stand(g, x, y, low::DEADNETTLE, if open && !night { low::FLOWER } else { low::FLOWER_NIGHT }, night);
            }
            Flower::Bugloss => {
                let turn = seed.rem_euclid(3) as usize;
                if one.open > 0.0 {
                    let ink: Map = if pale { &[(b'B', FP), (b'P', FW), (b'1', G1), (b'2', G2)] } else { low::FLOWER };
                    low::stand(g, x, y, low::BUGLOSS[turn], ink, night);
                } else if one.past {
                    low::stand(g, x, y, low::BUGLOSS[turn + 3], low::FLOWER, night);
                } else {
                    low::stamp_with(g, x - 2, y - 1, ROSETTE, grass);
                }
            }
            Flower::Oxeye | Flower::Knapweed => {
                let kind = if one.flower == Flower::Oxeye { Bloom::Oxeye } else { Bloom::Knapweed };
                if open {
                    if pale && kind == Bloom::Knapweed && !night {
                        g.wilt = Some(changed(&[(FP, FW)]));
                    }
                    low::clump(g, x, y - high, kind, 3, i64::from(seed), night, false);
                    g.wilt = None;
                } else if one.past && kind == Bloom::Knapweed {
                    low::stand(g, x, y, low::KNAPWEED_SEED, low::FLOWER, night);
                } else {
                    low::stand(g, x, y, low::TUSSOCKS[seed.rem_euclid(4) as usize], grass, night);
                }
            }
            Flower::Clover => {
                if open {
                    if pale {
                        g.wilt = Some(changed(&[(FP, head(FW))]));
                    }
                    low::clump(g, x, y, Bloom::Clover, 3, i64::from(seed), night, false);
                    g.wilt = None;
                } else {
                    low::stamp_with(g, x - 1, y - 1, LEAVES, grass);
                }
            }
            Flower::Selfheal => {
                g.put(x - 1, y, leaf.1);
                g.put(x, y, leaf.0);
                g.put(x + 1, y, leaf.1);
                if open {
                    g.put(x, y - 1, FB);
                    g.put(x, y - 2, if pale { FP } else { FB });
                }
            }
            Flower::Foxglove => {
                if one.open > 0.0 {
                    let ink: Map = if pale { &[(b'P', FW), (b'4', G4), (b'1', G1), (b'2', G2)] } else { low::FLOWER };
                    low::stand(g, x, y, FOXGLOVE[1 - high as usize], ink, night);
                } else {
                    low::stamp_with(g, x - 2, y - 1, ROSETTE, grass);
                }
            }
        }
    }
}

const BUMBLE: &[&str] = &[".WW.", "YkYW", ".kk."];
const HOVER: &[&str] = &["W.W", ".Y."];

/// Who is at the flowers now: an insect drawn for every few that are there, never more than seven in all.
pub fn visitors(g: &mut Sheet, patches: &[Patch]) {
    let mut left = 7;
    for one in patches.iter().filter(|one| one.open > 0.0) {
        let (px, py) = pixel(one.x, one.y);
        for (who, many) in one.by.into_iter().enumerate() {
            for n in 0..((many + 3) / 4).min(2) as i32 {
                if left == 0 {
                    return;
                }
                left -= 1;
                let seed = one.seed * 5 + who as i32 * 3 + n;
                let (x, y) = (px - 4 + (hash(seed, 7, 317) * 9.0) as i32, py - 6 - (hash(seed, 8, 317) * 4.0) as i32);
                let rows = [low::BEE, BUMBLE, low::BEE, HOVER][who];
                g.stamp(x, y, rows, if who == 2 { &[(b'W', FW), (b'Y', RT), (b'k', BK)] } else { low::BEE_INK });
            }
        }
    }
}

/// A troop: caps shoulder to shoulder on the logs, a ring of pale ones in the leaves.
pub fn troop(g: &mut Sheet, one: &Troop, night: bool) {
    let (px, py) = pixel(one.x, one.y);
    let (cap, middle, foot) = match (one.on_wood, night) {
        (true, false) => (FY, W1, S3),
        (false, false) => (K2, R2, K1),
        _ => (S3, S2, S2),
    };
    let lift = if one.on_wood { 3 } else { 0 };
    for n in 0..one.caps.min(7) as i32 {
        let (x, y) = (px - 5 + n * 3 - (n / 4) * 11, py - lift + (n / 4) * 2 - (hash(n, one.caps as i32, 331) * 2.0) as i32);
        if one.grown < 0.6 {
            g.put(x, y, cap);
            continue;
        }
        g.put(x, y, foot);
        g.put(x - 1, y - 1, cap);
        g.put(x, y - 1, middle);
        g.put(x + 1, y - 1, cap);
        if one.grown >= 1.0 {
            g.put(x, y - 2, cap);
        }
    }
}

/// A young tree: a stem, and leaves by pairs in their season.
pub fn seedling(g: &mut Sheet, one: &Seedling, night: bool) {
    let (px, py) = pixel(one.x, one.y);
    let high = 2 + (one.tall * 9.0) as i32;
    for up in 0..high {
        g.put(px, py - up, if night { S1 } else { S2 });
        if one.leafy && up > 0 {
            let side = if up % 2 == 0 { 1 } else { -1 };
            g.put(px + side, py - up, if night { G2 } else { G3 });
            if high > 5 {
                g.put(px + 2 * side, py - up, if night { G1 } else { G2 });
            }
        }
    }
    if one.leafy {
        g.put(px, py - high, if night { G2 } else { G4 });
    }
}

const YOUNG: &[&str] = &[".vvC.", "vvVVC", "PPVVC", ".PPP."];

/// The hedgehog, and her young in a line behind her.
pub fn hedgehog(g: &mut Sheet, (x, y, right, young): (f64, f64, bool, i64)) {
    let (px, py) = pixel(x, y);
    (2..9).for_each(|dx| g.put(px - 5 + dx, py, G0));
    g.stamp_turned(px - 5, py - 6, low::HEDGEHOG, low::HEDGEHOG_INK, right);
    let back = if right { -1 } else { 1 };
    for n in 1..=young as i32 {
        let at = px + back * (4 + 7 * n) - 2;
        g.stamp_turned(at, py - 3 + (n & 1), YOUNG, low::HEDGEHOG_INK, right);
    }
}

pub fn holes(g: &mut Sheet, (x, y, many): (f64, f64, i64), night: bool) {
    let (px, py) = pixel(x, y);
    for n in 0..(many / 6).clamp(2, 7) as i32 {
        let (a, b) = (px - 8 + (hash(n, 1, 337) * 17.0) as i32, py - 3 + (hash(n, 2, 337) * 7.0) as i32);
        if g.is(a, b, &[G1, G2, G3]) {
            g.put(a, b, if night { S1 } else { S0 });
            g.put(a + 1, b, if night { S2 } else { S3 });
        }
    }
}

const _: () = assert!(PATCHES == EACH * FLOWERS.len());
