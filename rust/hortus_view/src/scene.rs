//! The whole plot put together, from the back to the front.

use std::collections::BTreeSet;

use crate::gnome::Beetle;
use crate::apple;
use crate::look::Look;
use crate::low::{self, Bloom, Plank};
use crate::pencil::*;
use crate::plants::{blackthorn, bramble, elder, hawthorn, hazel, On};
use crate::wood::{self, carpet, ginkgo, holly};
use crate::{look, wild, Kind, Layout};

const DEPTH: i32 = 18;
/// The hedgehog's gap in the pole fence.
const GAP_X: f64 = 1.35;
const GATE_X: (f64, f64) = (4.9, 5.9);
const BAND: (f64, f64) = (4.0, 4.75);
const CLEARING: (f64, f64, f64, f64) = (6.2, 8.0, 0.3, 3.15);
const MARGIN: (f64, f64, f64, f64) = (0.0, 1.5, 4.5, 6.0);

/// What a pointer can name, in the order of their numbers from 1.
pub const NAMES: [&str; 39] = [
    "Apple tree", "Elder", "Hazel", "Hawthorn", "Blackthorn", "Holly", "Wild corner", "Log pile", "Bird bath", "Thrush's stone", "Feeder",
    "Molehills", "Gate", "Song thrush", "Beetle", "Hedgehog", "Glow-worm", "Ant mound", "Long grass", "Pole fence", "Ginkgo", "Neighbour's meadow",
    "Mushrooms", "Seedling", "Mining bees", "Snowdrops", "Primroses", "Daisies", "Dandelions", "White deadnettle", "Viper's bugloss", "Oxeye daisies",
    "Clover", "Selfheal", "Knapweed", "Foxglove", "Beetle waits", "Beetle on its ball", "Beetle below",
];

fn named(name: &str) -> u8 {
    NAMES.iter().position(|one| *one == name).map_or(0, |n| n as u8 + 1)
}

/// What a drawing cannot hold: the plot's small things are drawn again elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crowded {
    Lawn,
    Things,
}

type Work<'a> = Box<dyn Fn(&mut Sheet) + 'a>;

struct Later<'a>(Vec<(f64, f64, f64, u8, Behind, Work<'a>)>);

impl<'a> Later<'a> {
    fn add(&mut self, layer: f64, x: f64, y: f64, bias: f64, name: &str, work: impl Fn(&mut Sheet) + 'a) {
        self.0.push((layer, x - y + bias, x, named(name), Behind::Else, Box::new(work)));
    }

    /// Of the hedge: the apple tree is cleared from it.
    fn hedge(&mut self, layer: f64, x: f64, y: f64, bias: f64, name: &str, work: impl Fn(&mut Sheet) + 'a) {
        self.0.push((layer, x - y + bias, x, named(name), Behind::Hedge, Box::new(work)));
    }

    fn draw(mut self, g: &mut Sheet) {
        self.0.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)));
        for (_, _, _, name, behind, work) in &self.0 {
            (g.name, g.behind) = (*name, *behind);
            work(g);
        }
        (g.name, g.behind) = (0, Behind::Else);
    }
}

fn row_of(x: i32, north: bool, c: f64) -> i32 {
    let across = f64::from(x) + 0.5 - f64::from(OX);
    round(if north { f64::from(OY) + across / 2.0 - K * c } else { f64::from(OY) + K * c - across / 2.0 })
}

fn in_shade(plot: &Layout, x: f64, y: f64) -> bool {
    (x >= 0.0 && y < PLOT_Y) && (y >= PLOT_Y - 1.0 || far(x - plot.apple.0, y - plot.apple.1) < 1.5 || far(x - plot.elder.0, y - plot.elder.1) < 1.2)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lip {
    Meadow,
    Bank,
    Bed,
    Path,
    Grass,
}

fn lip(x: i32, last: i32) -> Lip {
    let (x, y) = place(x, last);
    if x < 0.0 {
        Lip::Meadow
    } else if y >= PLOT_Y {
        Lip::Bank
    } else if on_bed(x, y) {
        Lip::Bed
    } else if on_path(x, y) {
        Lip::Path
    } else {
        Lip::Grass
    }
}

/// The cut under the front edges: humus, subsoil, a few clods and roots.
fn faces(g: &mut Sheet) {
    let columns = g.columns();
    let (from, to) = (ONION_X - 9, ONION_X + 8);
    for (x, _, last) in &columns {
        let (x, last, left) = (*x, *last, *x < BX);
        let lip = lip(x, last);
        let humus = 4 + steps(x, 7, 4.0, 0, 1);
        let pebble = 11 + steps(x, 9, 3.0, -1, 1);
        let base = DEPTH - 3 - steps(x, 13, 5.0, 0, 1);
        let (body, hum, low) = if left { (S2, S1, S1) } else { (S1, S0, S0) };
        for i in 0..DEPTH {
            let side = |a: [Key; 2], b: [Key; 2]| if left { a[i as usize] } else { b[i as usize] };
            let key = match lip {
                _ if i >= 2 => if i < humus { hum } else if i >= base { low } else { body },
                Lip::Grass | Lip::Meadow => side([G2, G1], [HZ, G0]),
                Lip::Bank => side([G1, S1], [HZ, S0]),
                Lip::Path => side([R0, S1], [R0, S1]),
                Lip::Bed => side([S2, S1], [S1, S0]),
            };
            g.put(x, last + 1 + i, key);
        }
        if hash(x.div_euclid(2), 3, 17) < 0.42 && !(from..=to).contains(&x) {
            g.put(x, last + 1 + pebble, if left { S3 } else { S2 });
        }
    }
    for (x, _, last) in &columns {
        if !matches!(lip(*x, *last), Lip::Bed | Lip::Path) && noise(f64::from(*x), 0.0, 2.5, 23) > 0.6 {
            for j in 0..if hash(*x, 1, 29) > 0.6 { 2 } else { 1 } {
                g.put(*x, last + 3 + j, if *x < BX { G1 } else { G0 });
            }
        }
    }
    let (Some(first), Some(end)) = (columns.first(), columns.last()) else { return };
    const CLODS: [&[&str]; 3] = [&["LM", "MD"], &["LM.", "MMD"], &["LM"]];
    let mut draw = Draw::new(5);
    let mut x = first.0 + 3;
    while x < end.0 - 4 {
        if (from - 3..=to + 2).contains(&x) {
            x += 3;
            continue;
        }
        let (deep, clod) = (draw.whole(6, 15), CLODS[draw.whole(0, 3) as usize]);
        let two: &[(i32, i32)] = if draw.unit() < 0.6 { &[(0, 0), (3, 1)] } else { &[(0, 0)] };
        for (dx, dy) in two {
            for (down, row) in clod.iter().enumerate() {
                for (along, ink) in row.bytes().enumerate().filter(|(_, ink)| *ink != b'.') {
                    let at = x + dx + along as i32;
                    if g.first(at) == NH {
                        continue;
                    }
                    let key = match (ink, at < BX) {
                        (b'L', _) | (b'M', true) => S3,
                        (b'M', false) => S2,
                        (_, true) => S1,
                        _ => S0,
                    };
                    g.put(at, g.last(at) + 1 + deep + dy + down as i32, key);
                }
            }
        }
        x += draw.whole(8, 14);
    }
    for (x, _, last) in &columns {
        if hash(*x, 9, 31) < 0.10 {
            g.put(*x, last + DEPTH + 1, if *x < BX { S1 } else { S0 });
        }
    }
    // The wood's roots in the cut, under the strip beyond the pole fence.
    if let Some(from) = columns.iter().find(|(x, _, last)| *x > BX && place(*x, *last).1 >= PLOT_Y).map(|one| one.0) {
        for (start, long, drift) in [(from + 1, 9, -1), (from + 5, 12, 1), (from + 8, 7, 0)] {
            if g.first(start) == NH {
                continue;
            }
            let (y, mut x) = (g.last(start) + 2, start);
            for i in 0..long {
                g.put(x, y + i, if i > 0 { S2 } else { S3 });
                if i % 4 == 3 {
                    x += drift;
                    g.put(x, y + i, S2);
                }
            }
        }
    }
    for (x, _, last) in columns.iter().filter(|(x, _, last)| *x < BX && place(*x, *last).0 < -0.2).step_by(5) {
        for i in 0..3 + (hash(*x, 4, 8) * 3.0) as i32 {
            g.put(x + i / 3, last + 3 + i, S1);
        }
    }
}

fn ground(g: &mut Sheet, plot: &Layout, look: &Look) {
    let columns = g.columns();
    let each = |g: &mut Sheet, f: &dyn Fn(&mut Sheet, i32, i32)| {
        for (x, top, last) in &columns {
            (*top..=*last).for_each(|y| f(g, *x, y));
        }
    };
    each(g, &|g, x, y| {
        let (east, north) = place(x, y);
        let key = if east < 0.0 {
            if grain(x, y, 2.4, 91) < 0.55 { G2 } else { G1 }
        } else if north >= PLOT_Y {
            let n = grain(x, y, 2.2, 77);
            if n < 0.42 { S2 } else if n < 0.7 { G1 } else { HZ }
        } else if on_path(east, north) {
            R1
        } else if on_bed(east, north) {
            S1
        } else if north < 0.5 {
            if grain(x, y, 1.6, 55) < 0.62 { G2 } else { G1 }
        } else if !look.night && in_shade(plot, east, north) {
            G1
        } else {
            G2
        };
        g.put(x, y, key);
    });
    for (x, _, last) in &columns {
        if *x < BX && g.is(*x, *last, &[G2]) {
            g.put(*x, *last, G3);
        }
    }
    each(g, &|g, x, y| {
        if g.is(x, y, &[R1]) && !g.is(x, y - 1, &[R1, R0, R2]) {
            g.put(x, y, R0);
        }
    });
    let mut draw = Draw::new(12);
    for _ in 0..900 {
        let x = draw.whole(0, SKETCH);
        if g.first(x) == NH {
            continue;
        }
        let y = draw.whole(g.first(x), g.last(x) + 1);
        if (-2..=3).all(|dx| (-1..=2).all(|dy| g.is(x + dx, y + dy, &[R1]))) {
            let marks: &[(i32, i32, Key)] = if draw.unit() < 0.6 { &[(0, 0, R2), (1, 0, R2), (1, 1, R0), (2, 1, R0)] } else { &[(0, 0, R0), (1, 0, R0)] };
            marks.iter().for_each(|(dx, dy, key)| g.put(x + dx, y + dy, *key));
        }
    }
    each(g, &|g, x, y| {
        if g.is(x, y, &[R0]) && g.is(x, y - 1, &[G2, G3, G1]) && noise(f64::from(x), 0.0, 2.0, 61) > 0.7 {
            let over = g.get(x, y - 1).unwrap_or(G2);
            g.put(x, y, over);
        }
    });
    let bed: Vec<(i32, i32)> = columns.iter().flat_map(|(x, top, last)| (*top..=*last).map(|y| (*x, y))).filter(|(x, y)| {
        let (east, north) = place(*x, *y);
        on_bed(east, north)
    }).collect();
    let held: BTreeSet<(i32, i32)> = bed.iter().copied().collect();
    for (x, y) in &bed {
        let h = hash(*x, *y, 404);
        if h < 0.08 && held.contains(&(x + 1, *y)) && held.contains(&(x + 1, y + 1)) {
            g.put(*x, *y, S3);
            g.put(x + 1, *y, S2);
            g.put(x + 1, y + 1, S0);
        } else if h < 0.15 {
            g.put(*x, *y, S0);
        } else if h < 0.24 {
            g.put(*x, *y, S2);
        }
    }
    for (x, y) in &bed {
        for (a, b) in [(*x, y - 1), (x - 1, *y)] {
            if held.contains(&(a, b)) || !g.is(a, b, &[G1, G2, G3, R0, R1]) {
                continue;
            }
            let h = hash(*x, *y, 405);
            if h < 0.42 {
                g.put(a, b, if h < 0.28 { G3 } else { G1 });
            }
        }
    }
    if look.litter > 0.0 {
        // Leaves on the grass under the crowns.
        each(g, &|g, x, y| {
            let (east, north) = place(x, y);
            let near = if east >= 0.0 { ((north - 2.2) / 4.8).max(0.0) } else { 0.0 };
            if on_path(east, north) || on_bed(east, north) || hash(x, y, 88) >= near * near * look.litter {
                return;
            }
            let one = hash(x, y, 89);
            g.put(x, y, if look.fresh_litter { [W1, S3, G4, S2, RD][(one * 4.4) as usize] } else { [S2, S3, S3][(one * 2.0) as usize] });
        });
    }
}

type Cells = BTreeSet<(i32, i32)>;

fn footprint(x: i32, y: i32, rows: &[&str]) -> Cells {
    rows.iter().enumerate().flat_map(|(down, row)| {
        row.bytes().enumerate().filter(|(_, ink)| *ink != b'.').map(move |(along, _)| (x + along as i32, y + down as i32))
    }).collect()
}

fn standing(at: (f64, f64), rows: &[&str]) -> Cells {
    let (x, y) = pixel(at.0, at.1);
    footprint(x - rows[0].len() as i32 / 2, y - rows.len() as i32 + 1, rows)
}

/// The lawn: a mark on a fifth of its squares at most, none against the bath, the stone, the feeder or the molehills.
fn lawn(g: &mut Sheet, plot: &Layout, look: &Look, calm: &Cells) -> Result<(), Crowded> {
    const MARKS: [&[(i32, i32, Key)]; 4] = [
        &[(0, 0, G3), (0, -1, G3)], &[(0, 0, G3), (1, -1, G3), (2, 0, G3)], &[(0, 0, G1), (1, 0, G1), (1, -1, G3), (2, -2, G3)],
        &[(0, 0, G1), (1, 0, G1), (2, 0, G1), (0, -1, G3), (1, -2, G3), (2, -1, G3)],
    ];
    let mut avoid = vec![(plot.stone, 0.45), (plot.bath, 0.45), (plot.feeder, 0.35)];
    avoid.extend(plot.ants.map(|at| (at, 0.6)));
    avoid.extend(plot.molehills.iter().map(|at| (*at, 0.35)));
    let middle = |i: i32, j: i32| ((f64::from(i) + 0.5) / 4.0, (f64::from(j) + 0.5) / 4.0);
    let mut cells: Vec<(i32, i32)> = (0..32).flat_map(|i| (0..24).map(move |j| (i, j))).filter(|(i, j)| {
        let (x, y) = middle(*i, *j);
        (PATH_Y.1..BAND.0).contains(&y) && !on_bed(x, y) && !inside(x, y, CLEARING) && !inside(x, y, MARGIN)
            && !avoid.iter().any(|((a, b), r)| far(x - a, y - b) < *r)
    }).collect();
    cells.sort_by_key(|(i, j)| (i - j, *i));
    let free = |g: &Sheet, at: &[(i32, i32)], keys: &[Key]| at.iter().all(|(x, y)| g.is(*x, *y, keys) && !calm.contains(&(*x, *y)));
    let mut marked = 0;
    g.wilt = look.lawn;
    for (i, j) in &cells {
        let (east, north) = middle(*i, *j);
        let (x, y) = pixel(east, north);
        let (x, y) = (x + (hash(*i, *j, 3) * 3.0) as i32 - 1, y + (hash(*i, *j, 4) * 3.0) as i32 - 1);
        let long = grain(*i, *j, 3.2, 101 + plot.seed);
        let clover = grain(*i, *j, 2.6, 202 + plot.seed);
        let r = hash(*i, *j, 303 + plot.seed);
        if plot.wild.is_none() && inside(east, north, (plot.elder.0 + 0.15, 8.0, 3.4, 4.0)) && east + north >= 11.0 {
            // Daisies at the elder's foot; by night they shut.
            if r < 0.6 && free(g, &[(x, y), (x + 1, y), (x, y - 1)], &[G2, G1]) {
                g.put(x, y, G1);
                g.put(x + 1, y, G3);
                g.put(x, y - 1, if look.night { G3 } else { FW });
                marked += 1;
            }
        } else if in_shade(plot, east, north) {
            if r < 0.22 && free(g, &[(x, y), (x + 1, y)], &[G1, G2]) {
                (0..2).for_each(|dx| g.put(x + dx, y, if look.night { G1 } else { HZ }));
                marked += 1;
            }
        } else if clover > 0.70 || (north < 1.9 && east < 2.2) {
            let leaf = [(-1, -2), (0, -2), (1, -2), (-1, -1), (0, -1), (1, -1), (0, 0)].map(|(a, b)| (x + a, y + b));
            if r < 0.34 && free(g, &leaf, &[G2, G3, G1]) {
                g.stamp(x - 1, y - 2, &[".3.", "343", ".0."], &[(b'3', G3), (b'4', G2), (b'0', G0)]);
                marked += 1;
            }
        } else if long > 0.62 {
            let mark = MARKS[(hash(*i, *j, 505) * 4.0) as usize % 4];
            let at: Vec<(i32, i32)> = mark.iter().map(|(dx, dy, _)| (x + dx, y + dy)).collect();
            if r < 0.28 && free(g, &at, &[G2, G3, G1]) {
                mark.iter().for_each(|(dx, dy, key)| g.put(x + dx, y + dy, *key));
                marked += 1;
                if plot.wild.is_none() && hash(*i, *j, 507) < 0.10 && !look.night {
                    g.put(x + 1, y - 2, FB);
                    g.put(x + 1, y - 3, FP);
                }
            }
        } else if r < 0.07 && free(g, &[(x, y), (x + 1, y)], &[G2]) {
            let key = if hash(*i, *j, 606) < 0.6 { G3 } else { G1 };
            (0..2).for_each(|dx| g.put(x + dx, y, key));
            marked += 1;
        }
    }
    g.wilt = None;
    if marked * 5 > cells.len() { Err(Crowded::Lawn) } else { Ok(()) }
}

/// The hedgehog's way through the dew: the grass beaded on both sides of it, the way itself left bare.
fn dew(g: &mut Sheet, calm: &Cells) {
    const WAY: [(f64, f64); 5] = [(GAP_X, 5.97), (1.45, 5.3), (1.8, 5.02), (2.3, 4.9), (2.42, 4.88)];
    let mut on: std::collections::BTreeMap<(i32, i32), i32> = std::collections::BTreeMap::new();
    for two in WAY.windows(2) {
        let (a, b) = (two[0], two[1]);
        let n = (far(b.0 - a.0, b.1 - a.1) / 0.03) as i32 + 1;
        for s in 0..=n {
            let t = f64::from(s) / f64::from(n);
            let (x, y) = pixel(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    let d = dx.abs().max(dy.abs());
                    on.entry((x + dx, y + dy)).and_modify(|held| *held = (*held).min(d)).or_insert(d);
                }
            }
        }
    }
    for ((x, y), d) in on {
        if d > 0 && g.is(x, y, &[G2]) && !calm.contains(&(x, y)) && dither(x, y, [0.0, 0.55, 0.55, 0.3, 0.12][d as usize]) {
            g.put(x, y, G3);
        }
    }
}

type Box4 = (i32, i32, i32, i32);

/// No two of the lawn's round things touch, and nothing tall stands straight under one.
fn apart(plot: &Layout) -> Result<(), Crowded> {
    let foot = |at: (f64, f64), rows: &[&str]| -> Box4 {
        let (x, y) = pixel(at.0, at.1);
        let (wide, high) = (rows[0].len() as i32, rows.len() as i32);
        (x - wide / 2, y - high + 1, x - wide / 2 + wide - 1, y)
    };
    let (sx, sy) = pixel(plot.stone.0, plot.stone.1);
    let mut round = vec![(sx - 5, sy - 10, sx + 4, sy), foot(plot.bath, low::BATH), foot(plot.feeder, low::FEEDER)];
    round.extend(plot.molehills.iter().map(|at| foot(*at, low::MOLEHILL)));
    if let Some(at) = plot.ants {
        let (x, y) = pixel(at.0, at.1);
        round.push((x - 7, y - 4, x + 7, y + 1));
    }
    let mut tall: Vec<Box4> = plot.docks.iter().map(|x| foot((*x, 0.3), low::DOCK)).collect();
    tall.extend(plot.bugloss.iter().map(|(x, n)| foot((*x, PATH_Y.1 + 0.1), low::BUGLOSS[*n])));
    let under = tall.iter().any(|t| round.iter().any(|d| t.0 <= d.2 && d.0 <= t.2 && t.1 <= d.3 + 2 && d.1 <= t.3));
    let touch = round.iter().enumerate().any(|(i, a)| round[i + 1..].iter().any(|b| a.0 - 1 <= b.2 && b.0 - 1 <= a.2 && a.1 - 1 <= b.3 && b.1 - 1 <= a.3));
    if under || touch { Err(Crowded::Things) } else { Ok(()) }
}

pub fn compose(plot: &Layout, look: &Look) -> Result<Sheet, Crowded> {
    apart(plot)?;
    let night = look.night;
    let mut sheet = Sheet::new(if plot.meadow { 2.0 } else { 0.0 });
    let g = &mut sheet;
    let tree = apple::tree(plot, look);
    let mask = tree.mask();
    let opening = if look.opening { apple::opening(g, &mask) } else { Default::default() };
    let tip = g.last(ONION_X) - 1;
    faces(g);
    ground(g, plot, look);
    let (sx, sy) = pixel(plot.stone.0, plot.stone.1);
    let perch = (sx - 5, sy - 1 - low::THRUSH.len() as i32);
    let mut calm = standing(plot.stone, low::STONE);
    calm.extend(footprint(perch.0, perch.1, low::THRUSH));
    calm.extend(standing(plot.bath, low::BATH));
    calm.extend(standing(plot.feeder, low::FEEDER));
    for (x, y) in &plot.molehills {
        let (x, y) = pixel(*x, *y);
        calm.extend(footprint(x - 3, y - 3, low::MOLEHILL));
    }
    let around: Vec<(i32, i32)> = apple::ring(&calm, 2).into_keys().collect();
    calm.extend(around);
    lawn(g, plot, look, &calm)?;
    if look.gold > 0.0 {
        plot.ginkgos.iter().filter(|one| one.tall > 1.0).for_each(|one| carpet(g, one, look.gold));
    }
    g.ground_done();
    let mut later = Later(Vec::new());
    if !night {
        for one in &plot.trees {
            let (x, y) = pixel(one.x, one.y);
            (0..5).for_each(|i| g.shade(x + 2 + i, y + (i + 1) / 2));
        }
    }
    wood::draw(g, look, plot);

    let grass: Map = if night { low::INK_NIGHT } else { low::INK };
    let fern = if night { [(b'3', G2), (b'2', G1), (b'1', G0)] } else { [(b'3', look.ferns[0]), (b'2', look.ferns[1]), (b'1', look.ferns[2])] };
    let nettle = [(b'0', look.nettles[0]), (b'h', look.nettles[1]), (b'1', look.nettles[2]), (b'4', look.nettles[3])];
    // Anything that wilts with the season is drawn through its colours.
    let wilting = |g: &mut Sheet, flora: Option<look::Wilt>, work: &dyn Fn(&mut Sheet)| {
        g.wilt = flora;
        work(g);
        g.wilt = None;
    };
    let stand = move |x: f64, y: f64, rows: &'static [&'static str], ink: Map| {
        let (px, py) = pixel(x, y);
        move |g: &mut Sheet| wilting(g, look.flora_at(px, py), &|g| low::stand(g, px, py, rows, ink, night))
    };
    let bloom = move |x: f64, y: f64, kind: Bloom, n: usize, seed: i64, bees: bool| {
        let (px, py) = pixel(x, y);
        move |g: &mut Sheet| wilting(g, look.flora_at(px, py), &|g| low::clump(g, px, py, kind, n, seed, night, bees))
    };

    let gap = (GAP_X + 0.15, 6.55, 16, 9, 51);
    for (x, y, w, h, seed) in std::iter::once(&gap).chain(&plot.brambles).copied() {
        let (px, py) = pixel(x, y);
        later.hedge(0.0, x, y, 0.0, "", move |g| bramble(g, look, px, py, (w, h), seed, false));
    }
    for (x, y) in plot.ferns.iter().copied() {
        let (px, py) = pixel(x, y);
        later.hedge(0.5, x, y, 0.0, "", move |g| low::stand(g, px, py, low::FERN, &fern, night));
    }

    // The pole fence, with the hedgehog's gap in it.
    let pole = if night { Plank { face: W0, edge: G1, top: W0 } } else { Plank { face: W1, edge: W0, top: W1 } };
    let (xa, xb) = (screen(0.0, PLOT_Y).0 as i32, screen(PLOT_X, PLOT_Y).0 as i32);
    let corner = xb - 2;
    let along = |x: i32| (f64::from(x) + 0.5 - f64::from(OX)) / K - PLOT_Y;
    for x in (xa + 2..corner - 3).step_by(4).filter(|x| (along(*x) - GAP_X).abs() >= 0.3) {
        later.add(1.0, along(x), PLOT_Y, 0.01, "Pole fence", move |g| low::picket(g, x, row_of(x, true, PLOT_Y), pole));
    }
    for x in (xa..corner - 1).filter(|x| (along(*x) - GAP_X).abs() >= 0.27) {
        later.add(1.0, along(x), PLOT_Y, 0.005, "Pole fence", move |g| g.put(x, row_of(x, true, PLOT_Y) - 4, pole.face));
    }
    later.add(1.0, PLOT_X, PLOT_Y, 0.01, "Pole fence", move |g| low::flat_post(g, corner, row_of(corner, true, PLOT_Y), pole));
    for x in plot.posts.iter().copied() {
        let px = screen(x, PLOT_Y).0 as i32;
        later.add(1.0, x, PLOT_Y, 0.02, "Pole fence", move |g| {
            low::post(g, px, row_of(px, true, PLOT_Y), 9, pole);
            low::ivy_post(g, px, row_of(px, true, PLOT_Y), night);
        });
    }
    let gx = screen(GAP_X, PLOT_Y).0 as i32;
    let gy = row_of(gx, true, PLOT_Y);
    later.add(1.2, GAP_X, PLOT_Y, 0.03, "", move |g| {
        let dark = if night { G0 } else { S0 };
        for dx in -1..=1 {
            g.put(gx + dx, gy, dark);
            g.put(gx + dx, gy - 1, dark);
        }
        g.put(gx, gy - 2, dark);
        [-2, 2].into_iter().for_each(|dx| g.put(gx + dx, gy, if night { G2 } else { G1 }));
    });

    for (kind, x) in plot.hedge.iter().copied() {
        let (px, py) = pixel(x, 5.72);
        let (tens, hundreds) = ((x * 10.0) as i64, (x * 100.0) as i64);
        let name = match kind {
            Kind::Hazel => "Hazel",
            Kind::Hawthorn => "Hawthorn",
            Kind::Blackthorn => "Blackthorn",
            _ => "Holly",
        };
        later.hedge(2.0, x, 5.72, 0.03, name, move |g| match kind {
            Kind::Hazel => hazel(g, look, px, py, hundreds),
            Kind::Hawthorn => hawthorn(g, look, px, py, tens),
            Kind::Blackthorn => blackthorn(g, look, px, py, tens),
            _ => {
                let size = ((13 + hundreds % 5) as i32, (17 + hundreds % 6) as i32);
                holly(g, On { x: 0, y: 0, wood: false }, px, py, size.0, size.1, hundreds, look.berries && !night);
            }
        });
    }
    {
        let (mask, opening) = (&mask, &opening);
        later.0.push((2.9, plot.apple.0 - plot.apple.1, plot.apple.0, 0, Behind::Else, Box::new(move |g| apple::clearance(g, mask, opening, night))));
    }

    // The neighbour's post and rail, and his hay meadow where it is seen.
    let (ya, yb) = (screen(0.0, 0.0).0 as i32, screen(0.0, PLOT_Y).0 as i32);
    let posts: Vec<(i32, i32)> = (ya + 1..yb).step_by(10).map(|x| (x, row_of(x, false, 0.0))).collect();
    for (n, (x, foot)) in posts.iter().copied().enumerate() {
        let north = (f64::from(x) + 0.5 - f64::from(OX)) / K;
        later.add(1.5, 0.0, north, 0.01, "", move |g| low::rustic_post(g, x, foot));
        if n > 0 {
            let from = posts[n - 1];
            later.add(1.5, 0.0, north, 0.005, "", move |g| low::rail(g, from, (x, foot), [3, 7], R1));
        }
    }
    let mut draw = Draw::new(120 + plot.seed);
    if plot.meadow {
        let mut spots = Vec::new();
        for j in 0..19 {
            for (c, x) in [-1.62, -1.02, -0.42].into_iter().enumerate() {
                let x = x + 0.16 * draw.unit();
                spots.push((x, 0.1 + 6.8 * f64::from(j) / 19.0 + 0.18 * draw.unit() + 0.12 * c as f64));
            }
        }
        for (n, (x, y)) in spots.into_iter().enumerate() {
            let r = draw.unit();
            let kind = if r < 0.07 { Some(Bloom::Knapweed) } else if r < 0.12 { Some(Bloom::Oxeye) } else if r < 0.16 { Some(Bloom::Clover) } else if r < 0.22 { Some(Bloom::Rattle) } else { None };
            match kind {
                Some(kind) => later.add(0.5, x, y, 0.0, "Neighbour's meadow", bloom(x, y, kind, 3, n as i64, false)),
                None => later.add(0.5, x, y, 0.0, "Neighbour's meadow", stand(x, y, draw.of(&low::MEADOW), grass)),
            }
        }
    }
    later.add(0.4, if plot.meadow { -2.0 } else { 0.0 }, PLOT_Y + BANK, 0.0, "", move |g| {
        let key = if night { G0 } else { G1 };
        for (x, top, _) in g.columns() {
            if place(x, top).0 >= 0.0 {
                continue;
            }
            g.put(x, top, key);
            let h = hash(x, 5, 66);
            if h < 0.55 {
                g.put(x, top - 1, key);
            }
            if h < 0.2 {
                g.put(x, top - 2, key);
            }
            if h > 0.9 && !night {
                g.put(x, top - 2, G3);
            }
        }
    });

    // The front fence and its open gate.
    let open_wood = Plank { face: W1, edge: S3, top: if night { R2 } else { W1 } };
    let (hinge, latch) = (screen(GATE_X.0, 0.0).0 as i32 - 2, screen(GATE_X.1, 0.0).0 as i32);
    let front: Vec<(i32, i32)> = (ya + 2..hinge - 2).step_by(4).map(|x| (x, g.last(x))).collect();
    let (hinge_foot, latch_foot) = (g.last(hinge), g.last(latch));
    for (i, (x, foot)) in front.iter().copied().enumerate() {
        let next = front.get(i + 1).copied().unwrap_or((hinge, hinge_foot));
        let east = (f64::from(x) + 0.5 - f64::from(OX)) / K;
        later.add(3.0, east, 0.0, 0.4, "", move |g| low::rail(g, (x, foot), next, [2, 5], S3));
        if i > 0 {
            later.add(3.0, east, 0.0, 0.5, "", move |g| low::picket(g, x, foot, open_wood));
        } else {
            later.add(3.0, 0.0, 0.0, 0.5, "", move |g| low::post(g, x, foot, 10, open_wood));
        }
    }
    later.add(3.0, GATE_X.0, 0.0, 0.6, "Gate", move |g| low::post(g, hinge, hinge_foot, 10, open_wood));
    later.add(3.0, GATE_X.1, 0.0, 0.6, "Gate", move |g| low::post(g, latch, latch_foot, 10, open_wood));
    if !night {
        for (x, foot) in front.iter().skip(1).copied().chain([(hinge, hinge_foot), (latch, latch_foot)]) {
            (0..4 + x % 2).for_each(|i| g.shade(x + 2 + i, foot + (i + 1) / 2));
        }
    }
    let leaf = g.last(hinge + 2) - 1;
    later.add(3.0, GATE_X.0 + 0.3, 0.3, 0.0, "Gate", move |g| {
        let foot = |c: i32| leaf - (c - hinge - 1).div_euclid(2);
        let (c0, c1) = (hinge + 2, latch - 1);
        if !night {
            (c0..=c1).for_each(|c| g.shade(c + 1, foot(c) + 1));
        }
        for c in c0..=c1 {
            [1, 5].into_iter().for_each(|h| g.put(c, foot(c) - h, S3));
        }
        line(c0 + 2, foot(c0 + 2) - 2, c1 - 2, foot(c1 - 2) - 4).into_iter().for_each(|(x, y)| g.put(x, y, S3));
        for c in [c0, c1 - 1] {
            for i in 0..7 {
                g.put(c, foot(c) - i, W1);
                g.put(c + 1, foot(c + 1) - i, S3);
            }
        }
    });

    // The border along the front fence, and the tufts that hang over the cut.
    let mut draw = Draw::new(33 + plot.seed);
    for x in [0.35, 0.9, 1.5, 2.1, 2.75, 3.35, 3.95, 4.5, 6.3, 6.85] {
        let x = x + draw.within(-0.3, 0.3) * if x < 4.0 { 1.0 } else { 0.2 };
        later.add(3.0, x, 0.17, 0.2, "", stand(x, 0.17, draw.of(&low::TALL), grass));
    }
    for x in plot.docks.iter().copied() {
        later.add(3.0, x, 0.3, 0.25, "", stand(x, 0.3, low::DOCK, low::DOCK_INK));
    }
    for x in (40..BX - 2).step_by(5).chain((BX + 26..181).step_by(6)) {
        let edge = g.last(x);
        let (east, north) = place(x, edge);
        if g.first(x) == NH || (x - ONION_X).abs() < 12 || on_path(east, north) {
            continue;
        }
        let rows = low::TUFTS[(hash(x, 1, 7) * 4.0) as usize % 4];
        later.add(3.0, east, north, 0.9, "", move |g| {
            let wide = rows[0].len() as i32;
            let left = x - wide / 2;
            g.stamp(left, edge - rows.len() as i32 + 1, rows, grass);
            for (dx, n) in [(0, 1 + x % 2), (wide - 2, 1)] {
                (0..n).for_each(|j| g.put(left + dx, edge + 3 + j, if x < BX { G1 } else { HZ }));
            }
            if !night {
                g.shade(left + wide, edge);
            }
        });
    }
    for (x, n) in plot.bugloss.iter().copied().filter(|_| plot.wild.is_none()) {
        later.add(3.0, x, PATH_Y.1 + 0.1, 0.0, "", stand(x, PATH_Y.1 + 0.1, low::BUGLOSS[n], low::FLOWER));
    }

    // The long grass nobody mows close, its flowers in two drifts.
    let mut draw = Draw::new(91 + plot.seed);
    for y in [BAND.1 - 0.12, (BAND.0 + BAND.1) / 2.0, BAND.0 + 0.1] {
        let mut x = 3.0 + 0.25 * draw.unit();
        while x < 7.9 {
            if far(x - plot.elder.0, y - plot.elder.1) < 0.55 || far(x - plot.apple.0, y - plot.apple.1) < 0.45 {
                x += 0.3;
                continue;
            }
            let ink = if !night && in_shade(plot, x, y) { low::INK_SHADE } else { grass };
            let r = draw.unit();
            let seed = (x * 97.0 + y * 13.0) as i64;
            if plot.wild.is_some() {
                later.add(3.0, x, y, 0.0, "Long grass", stand(x, y, draw.of(&low::TUSSOCKS), ink));
            } else if (plot.knapweed.0..plot.knapweed.1).contains(&x) && r < 0.5 {
                later.add(3.0, x, y, 0.0, "Long grass", bloom(x, y, Bloom::Knapweed, 3, seed, true));
            } else if (plot.oxeye.0..plot.oxeye.1).contains(&x) && y < BAND.1 - 0.2 && r < 0.7 {
                later.add(3.0, x, y, 0.0, "Long grass", bloom(x, y, Bloom::Oxeye, 3, seed, true));
            } else if r < 0.06 {
                later.add(3.0, x, y, 0.0, "Long grass", stand(x, y, low::KNAPWEED_SEED, low::FLOWER));
            } else {
                later.add(3.0, x, y, 0.0, "Long grass", stand(x, y, draw.of(&low::TUSSOCKS), ink));
            }
            x += 0.42 + 0.3 * draw.unit();
        }
    }

    // The hedge's foot.
    let mut draw = Draw::new(71 + plot.seed);
    let mut x = 3.1;
    while x < 7.9 {
        if (x - plot.apple.0).abs() < 0.6 || far(x - plot.elder.0, 5.0 - plot.elder.1) < 0.55 {
            x += 0.3;
            continue;
        }
        let y = 5.0 + 0.15 * draw.unit();
        let r = draw.unit();
        let white = (plot.oxeye.0..plot.oxeye.1).contains(&x) || x >= plot.elder.0 + 0.15;
        if r < 0.3 || (r >= 0.7 && !white) {
            let (px, py) = pixel(x, y);
            // By night its ink is the long grass's, and wilts with it.
            later.add(3.0, x, y, 0.05, "", move |g| low::stand(g, px, py, low::FERN, &fern, night));
        } else {
            let (rows, ink) = if r < 0.55 { (low::CAMPION, low::FLOWER) } else if r < 0.7 || plot.wild.is_some() { (low::GARLIC_MUSTARD, low::FLOWER) } else { (low::DEADNETTLE, if night { low::FLOWER_NIGHT } else { low::FLOWER }) };
            later.add(3.0, x, y, 0.05, "", stand(x, y, rows, ink));
        }
        x += 0.45 + 0.35 * draw.unit();
    }

    // The wild corner.
    let (bx, by) = pixel(0.45, 5.2);
    later.add(3.0, 0.45, 5.2, 0.0, "Wild corner", move |g| bramble(g, look, bx, by, (21, 15), 62, true));
    let (lx, ly) = pixel(0.25 + 0.3 * plot.logs, 4.62);
    later.add(3.0, 0.7, 4.62, 0.0, "Log pile", move |g| low::log_pile(g, lx - 2, ly - 2));
    for (x, y) in [(1.05, 5.05), (1.3, 4.8)] {
        let (px, py) = pixel(x, y);
        later.add(3.0, x, y, 0.0, "Wild corner", move |g| low::stamp_with(g, px - 4, py - low::NETTLE.len() as i32 + 1, low::NETTLE, &nettle));
    }
    for (x, y, n) in [(1.45, 4.55, 0), (0.15, 4.3, 1), (0.9, 5.75, 2)] {
        later.add(3.0, x, y, 0.0, "", stand(x, y, low::TUSSOCKS[n], grass));
    }

    let tree = &tree;
    later.add(3.0, plot.apple.0, plot.apple.1, 0.4, "Apple tree", move |g| tree.draw(g, look));
    for one in &plot.ginkgos {
        later.add(3.0, one.x, one.y, 0.3, "Ginkgo", move |g| ginkgo(g, look, one));
    }
    let (ex, ey) = pixel(plot.elder.0, plot.elder.1);
    later.add(3.0, plot.elder.0, plot.elder.1, 0.3, "Elder", move |g| elder(g, look, ex, ey, plot.elder_seed));
    for (x, y) in plot.windfalls.iter().copied() {
        let (px, py) = pixel(x, y);
        later.add(3.0, x, y, 0.02, "", move |g| {
            let (skin, under) = if night { (BH, G0) } else { (look.apple_red, S1) };
            g.put(px, py, skin);
            g.put(px + 1, py, skin);
            g.put(px + 1, py + 1, under);
        });
    }

    // The lawn's things: none of them wilts.
    let still = |at: (f64, f64), rows: &'static [&'static str], ink: Map| {
        let (x, y) = pixel(at.0, at.1);
        move |g: &mut Sheet| low::stand(g, x, y, rows, ink, night)
    };
    later.add(3.0, plot.stone.0, plot.stone.1, 0.0, "Thrush's stone", still(plot.stone, low::STONE, low::STONE_INK));
    let shells = plot.wild.as_ref().map_or(low::SHELLS.len(), |alive| alive.shells);
    if !night {
        later.add(3.0, plot.stone.0, plot.stone.1, 0.01, "", move |g| {
            for (dx, dy, keys) in low::SHELLS.into_iter().take(shells) {
                keys.iter().enumerate().for_each(|(i, key)| g.put(sx + dx + i as i32, sy + dy, *key));
            }
        });
    }
    later.add(3.0, plot.bath.0, plot.bath.1, 0.0, "Bird bath", still(plot.bath, low::BATH, if night { low::BATH_NIGHT } else { low::BATH_DAY }));
    later.add(3.0, plot.feeder.0, plot.feeder.1, 0.0, "Feeder", still(plot.feeder, low::FEEDER, if night { low::FEEDER_NIGHT } else { low::FEEDER_DAY }));
    for (x, y) in plot.molehills.iter().copied() {
        let (px, py) = pixel(x, y);
        later.add(3.0, x, y, 0.0, "Molehills", move |g| g.stamp(px - 3, py - 3, low::MOLEHILL, low::MOLEHILL_INK));
    }
    if let Some((x, y)) = plot.ants {
        let (px, py) = pixel(x, y);
        later.add(3.0, x, y, 0.0, "Ant mound", move |g| low::ant_mound(g, px, py, night));
        if !night {
            later.add(3.0, x, y - 0.5, 0.0, "", move |g| {
                let (from, to) = ((x + 0.07, y - 0.37), (x + 0.6, 1.28));
                for t in [0.0, 0.13, 0.34, 0.47, 0.72, 0.93] {
                    let (px, py) = pixel(from.0 + (to.0 - from.0) * t, from.1 + (to.1 - from.1) * t);
                    let px = px + (hash((t * 100.0) as i32, 1, 77) * 3.0) as i32 - 1;
                    if g.is(px, py, &[G1, G2, G3, G4, HZ, R0, R1, R2, S2, S3]) {
                        g.put(px, py, S0);
                    }
                }
            });
        }
    }
    let mut draw = Draw::new(141 + plot.seed);
    for (n, (dx, dy)) in [(0.5, 0.3), (0.85, 0.5), (0.35, 0.55)].into_iter().enumerate().filter(|_| plot.wild.is_none()) {
        let (x, y) = ((plot.elder.0 + dx).min(7.7), plot.elder.1 - dy);
        later.add(3.0, x, y, 0.0, "", bloom(x, y, Bloom::Oxeye, [4, 3, 3][n], i64::from(draw.whole(0, 999)), true));
    }
    for (x, y) in plot.clovers.iter().copied().filter(|_| plot.wild.is_none()) {
        later.add(3.0, x, y, 0.0, "", bloom(x, y, Bloom::Clover, 3, i64::from(draw.whole(0, 999)), true));
    }
    let (px, py) = pixel(BED.0 - 0.25, BED.2 + 0.2);
    later.add(3.5, BED.0 - 0.25, BED.2 + 0.2, 0.0, "", move |g| {
        (0..5).for_each(|i| g.put(px, py - i, W1));
        g.put(px, py - 5, FW);
        g.put(px + 1, py - 5, FW);
        if !night {
            g.shade(px + 1, py);
        }
    });

    if let Some(alive) = &plot.wild {
        for one in &alive.patches {
            later.add(3.0, one.x, one.y, 0.1, if one.first { wild::NAMES[one.flower as usize] } else { "" }, move |g| wild::draw(g, one, night));
        }
        for one in &alive.troops {
            later.add(3.0, one.x, one.y, if one.on_wood { 0.6 } else { 0.1 }, "Mushrooms", move |g| wild::troop(g, one, night));
        }
        for one in &alive.seedlings {
            later.add(3.0, one.x, one.y, 0.05, "Seedling", move |g| wild::seedling(g, one, night));
        }
        if let Some(at) = alive.holes {
            later.add(2.95, at.0, at.1, 0.0, "Mining bees", move |g| wild::holes(g, at, night));
        }
        if let Some(at) = alive.hedgehog.filter(|_| night) {
            later.add(4.0, at.0, at.1, 0.02, "Hedgehog", move |g| wild::hedgehog(g, at));
        }
    }

    // The creatures the drawing keeps of its own.
    let coat = if night { low::BEETLE_NIGHT } else { low::BEETLE_DAY };
    if let Some((does, along)) = plot.wild.as_ref().and_then(|alive| alive.beetle) {
        // Below, there is only the earth it threw up, beside the path.
        let (x, y) = pixel(along, if does == Beetle::Below { PATH_Y.1 + 0.15 } else { 0.9 });
        let (name, rows, back): (_, &'static [&'static str], _) = match does {
            Beetle::Rolls(back) => ("Beetle", low::BEETLE_ROLLS, !back),
            Beetle::Waits(back) => ("Beetle waits", low::BEETLE_ROLLS, !back),
            // Its stars are there by night alone, and a drawing by day has none.
            Beetle::Looks if !night => ("Beetle waits", low::BEETLE_ROLLS, true),
            Beetle::Looks => ("Beetle on its ball", low::BEETLE_UP, false),
            Beetle::Below => ("Beetle below", low::BURROW, false),
        };
        later.add(4.0, along, 0.9, 0.0, name, move |g| g.stamp_turned(x - 7, y + 1 - rows.len() as i32, rows, coat, back));
    } else if look.beetle {
        let (x, y) = (latch + 4 + 6, g.last(latch + 10) - 3 - 3);
        later.add(4.0, GATE_X.1 + 0.2, 0.9, 0.0, "Beetle", move |g| g.stamp(x, y - 5, low::BEETLE, coat));
    }
    if look.thrush && !night {
        later.add(4.0, plot.stone.0, plot.stone.1, 0.0, "Song thrush", move |g| g.stamp(perch.0, perch.1, low::THRUSH, low::THRUSH_INK));
    }
    if look.hedgehog && night && plot.wild.is_none() {
        dew(g, &calm);
        let (x, y) = pixel(2.75, 4.85);
        later.add(4.0, 2.75, 4.85, 0.02, "Hedgehog", move |g| {
            (2..9).for_each(|dx| g.put(x - 5 + dx, y, G0));
            g.stamp_turned(x - 5, y - 6, low::HEDGEHOG, low::HEDGEHOG_INK, true);
        });
    }
    if look.glow && night {
        for (x, y) in [(3.6, 4.15), (6.0, 4.2), (-0.35, 2.4), (4.9, 4.4)].into_iter().filter(|(x, _)| plot.meadow || *x > 0.0).take(plot.wild.as_ref().map_or(3, |alive| alive.glowing)) {
            let (px, py) = pixel(x, y);
            later.add(4.0, x, y, 0.0, "Glow-worm", move |g| {
                for (a, b) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    if g.is(px + a, py + b, &[G0, G1, G2]) {
                        g.put(px + a, py + b, G3);
                    }
                }
                for (a, b) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    if g.is(px + a, py + b, &[G0, G1, G2, G3]) {
                        g.put(px + a, py + b, G4);
                    }
                }
                g.put(px, py, ST);
            });
        }
    }
    later.draw(g);

    if let (Some(alive), false) = (&plot.wild, night) {
        wild::visitors(g, &alive.patches);
    }
    if look.bees && !night {
        let mut heads: Vec<(i32, i32)> = g.heads.iter().filter(|head| head.0 < ONION_X - 16).copied().collect();
        Draw::new(7).shuffle(&mut heads);
        let mut held: Vec<(i32, i32)> = Vec::new();
        for (x, y) in heads {
            let near = (-1..4).flat_map(|i| (-1..3).map(move |j| (x + 2 + i, y - 3 + j)));
            let busy = |(a, b): (i32, i32)| g.is(a, b, &[FP, FB, FW, FY, RD, BK, W1, S0]) || mask.contains(&(a, b));
            if held.len() >= 4 || held.iter().any(|(a, b)| (x - a).abs() < 14 && (y - b).abs() < 8) || near.into_iter().any(busy) {
                continue;
            }
            held.push((x, y));
            g.stamp(x + 2, y - 3, low::BEE, low::BEE_INK);
        }
    }
    if night {
        // Starlight along the back edges of the block.
        for (x, top, _) in g.columns() {
            if g.is(x, top, &[G2, G1, S2, HZ]) && !mask.contains(&(x, top)) {
                g.put(x, top, G3);
            }
        }
    }
    for (down, row) in low::ROOTS.iter().enumerate() {
        for (across, _) in row.bytes().enumerate().filter(|(_, ink)| *ink == b'x') {
            let (near, middle) = if night { (1, 3) } else { (2, 5) };
            let key = if down < near { RJ } else if down < middle { RB } else { RT };
            g.put(ONION_X - 7 + across as i32, tip + 1 + down as i32, key);
        }
    }
    Ok(sheet)
}
