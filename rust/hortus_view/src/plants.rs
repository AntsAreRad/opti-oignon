//! Crowns, shrubs, trunks and bare branches.

use std::collections::BTreeMap;

use crate::look::{Dress, Look};
use crate::pencil::*;
use crate::Kind;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    High,
    Light,
    Middle,
    Dark,
    Outline,
}

use Role::*;

pub type Mask = BTreeMap<(i32, i32), Role>;
/// The five colours of a crown, from the lit tip to the outline.
pub type Roles = [Key; 5];

#[derive(Clone, Copy)]
pub struct Lobe {
    pub x: f64,
    pub y: f64,
    pub rx: f64,
    pub ry: f64,
    pub lit: bool,
}

pub const fn lobe(x: f64, y: f64, rx: f64, ry: f64, lit: bool) -> Lobe {
    Lobe { x, y, rx, ry, lit }
}

/// A mass of leaves made of lobes, lit from the upper left.
pub fn crown_map(lobes: &[Lobe], seed: i64, rough: f64) -> Mask {
    let mut out = Mask::new();
    for (i, one) in lobes.iter().enumerate() {
        let (x0, x1) = ((one.x - one.rx) as i32 - 2, (one.x + one.rx) as i32 + 3);
        let (y0, y1) = ((one.y - one.ry) as i32 - 2, (one.y + one.ry) as i32 + 3);
        let wide = (x1 - x0) as usize;
        let from = |x: i32, y: i32| ((f64::from(x) + 0.5 - one.x) / one.rx, (f64::from(y) + 0.5 - one.y) / one.ry);
        let mut held = vec![false; wide * (y1 - y0) as usize];
        for y in y0..y1 {
            for x in x0..x1 {
                let (nx, ny) = from(x, y);
                held[(y - y0) as usize * wide + (x - x0) as usize] = far(nx, ny) < 1.0 + rough * (hash(x, y, seed * 31 + i as i64) - 0.5);
            }
        }
        let has = |x: i32, y: i32| (x0..x1).contains(&x) && (y0..y1).contains(&y) && held[(y - y0) as usize * wide + (x - x0) as usize];
        for y in y0..y1 {
            for x in x0..x1 {
                if !has(x, y) {
                    continue;
                }
                let (nx, ny) = from(x, y);
                let light = -(nx + ny) / 2f64.sqrt();
                let near = !has(x - 1, y) || !has(x, y - 1);
                let under = !has(x + 1, y) || !has(x, y + 1);
                let role = if near && light > 0.1 {
                    if one.lit && light > 0.45 { High } else { Light }
                } else if light > 0.62 {
                    Light
                } else if (under && light < -0.1) || light < -0.72 {
                    Dark
                } else {
                    Middle
                };
                out.insert((x, y), role);
            }
        }
    }
    let rim: Vec<(i32, i32)> = out.iter().filter(|((x, y), role)| {
        !out.contains_key(&(*x, y + 1)) || (!out.contains_key(&(x + 1, *y)) && !matches!(role, High | Light))
    }).map(|(cell, _)| *cell).collect();
    for cell in rim {
        out.insert(cell, Outline);
    }
    out
}

pub fn by_depth(lobes: &mut [Lobe]) {
    lobes.sort_by(|a, b| (a.y - 0.45 * a.x).total_cmp(&(b.y - 0.45 * b.x)));
}

/// How a mask is laid: where, whether it is of the wood, and whether by night.
#[derive(Clone, Copy)]
pub struct On {
    pub x: i32,
    pub y: i32,
    pub wood: bool,
}

pub fn blit(g: &mut Sheet, on: On, mask: &Mask, roles: &Roles) {
    for ((x, y), role) in mask {
        lay(g, on, *x, *y, roles[*role as usize]);
    }
}

fn lay(g: &mut Sheet, on: On, x: i32, y: i32, key: Key) {
    if on.wood { g.put_wood(on.x + x, on.y + y, key, false) } else { g.put(on.x + x, on.y + y, key) }
}

/// Branches grown from `starts` through the shape a crown has in leaf: every point of it is reached from the nearest
/// branch below it, and a branch that carries much is two pixels wide. Returns the cells drawn.
pub fn bare(g: &mut Sheet, on: On, mask: &[(i32, i32)], starts: &[(i32, i32)], tones: [Key; 3], seed: i64, apart: f64) -> Vec<(i32, i32)> {
    let [thick, thin, tips] = tones;
    let mut cells = mask.to_vec();
    Draw::new(seed).shuffle(&mut cells);
    let mut left: Vec<(i32, i32)> = Vec::new();
    for (x, y) in cells {
        if left.iter().all(|(a, b)| f64::from((x - a).pow(2) + (y - b).pow(2)) >= apart * apart) {
            left.push((x, y));
        }
    }
    left.sort_unstable();
    let cost = |node: (i32, i32), point: (i32, i32)| {
        let (dx, dy) = (f64::from(point.0 - node.0), f64::from(point.1 - node.1));
        let long = far(dx, dy);
        let long = if long == 0.0 { 0.1 } else { long };
        // A branch climbs as it goes out: level is dear, down is dearer.
        long * if dy < 0.0 { 0.7 + 0.85 * (dx.abs() / long).powi(2) } else { 2.4 + dy / long }
    };
    let mut nodes: Vec<((i32, i32), Option<usize>)> = starts.iter().map(|start| (*start, None)).collect();
    let mut best: Vec<(f64, usize)> = left.iter().map(|point| {
        nodes.iter().enumerate().map(|(i, node)| (cost(node.0, *point), i)).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0.0, 0))
    }).collect();
    while !left.is_empty() {
        let next = (0..left.len()).min_by(|a, b| best[*a].0.total_cmp(&best[*b].0).then(best[*a].1.cmp(&best[*b].1))).unwrap_or(0);
        let (point, (_, up)) = (left.remove(next), best.remove(next));
        nodes.push((point, Some(up)));
        let new = nodes.len() - 1;
        for (other, held) in left.iter().zip(&mut best) {
            let c = cost(point, *other) + 0.5;
            if c < held.0 {
                *held = (c, new);
            }
        }
    }
    let mut load = vec![1; nodes.len()];
    for i in (0..nodes.len()).rev() {
        if let Some(up) = nodes[i].1 {
            load[up] += load[i];
        }
    }
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by_key(|i| load[*i]);
    let mut drawn = std::collections::BTreeSet::new();
    for i in order {
        let ((x, y), Some(up)) = nodes[i] else { continue };
        let (ux, uy) = nodes[up].0;
        let long = (ux - x).abs().max((uy - y).abs()).max(1);
        for s in 0..=long {
            let along = |from: i32, to: i32| round(f64::from(from) + f64::from((to - from) * s) / f64::from(long));
            let (px, py) = (along(x, ux), along(y, uy));
            lay(g, on, px, py, if load[i] <= 1 { tips } else if load[i] <= 6 { thin } else { thick });
            drawn.insert((px, py));
            if load[i] > 16 {
                lay(g, on, px + 1, py, thin);
                drawn.insert((px + 1, py));
            }
        }
    }
    drawn.into_iter().collect()
}

/// The branches a crown has when no leaf hides them.
fn tones(kind: Kind) -> [Key; 3] {
    match kind {
        Kind::Oak | Kind::Maple => [S2, S2, R0],
        Kind::Hornbeam | Kind::Ash | Kind::Beech => [R0, R0, R1],
        Kind::Birch | Kind::Aspen => [R1, R0, R1],
        _ => [S1, S2, R0],
    }
}

/// A crown in the dress of its day: all its leaves, some of them over its branches, or its branches alone.
pub fn dressed(g: &mut Sheet, look: &Look, on: On, mask: &Mask, kind: Kind, summer: &Roles, starts: &[(i32, i32)]) {
    let cells: Vec<(i32, i32)> = mask.keys().copied().collect();
    let edges = |f: fn(&(i32, i32)) -> i32| (cells.iter().map(f).min().unwrap_or(0), cells.iter().map(f).max().unwrap_or(0));
    let ((left, right), (_, foot)) = (edges(|c| c.0), edges(|c| c.1));
    let middle = (left + right).div_euclid(2);
    let starts: Vec<(i32, i32)> = starts.iter().map(|(x, y)| (x - on.x, y - on.y)).collect();
    let seed = cells.len() as i64;
    match look.dress(kind) {
        Dress::Summer => blit(g, on, mask, summer),
        Dress::Bare => {
            let starts = if !starts.is_empty() {
                starts
            } else if kind == Kind::Under {
                (left + 4..right).step_by(9).map(|x| (x, foot)).collect()
            } else {
                vec![(middle - 2, foot), (middle + 2, foot)]
            };
            let apart = if kind.is_tall() { 4.6 } else if kind == Kind::Under { 3.6 } else { 3.0 };
            let grown = bare(g, on, &cells, &starts, look.lit(tones(kind)), seed, apart);
            let near = |x: i32, y: i32| (-1..=1).any(|a| (-1..=1).any(|b| grown.binary_search(&(x + a, y + b)).is_ok()));
            if look.buds && matches!(kind, Kind::Oak | Kind::Ash) {
                // Its buds open last: a haze of small yellow green at the tips.
                for (x, y) in &cells {
                    if hash(*x, *y, 61) < 0.13 && near(*x, *y) {
                        lay(g, on, *x, *y, if hash(*x, *y, 62) < 0.6 { G3 } else { G4 });
                    }
                }
            }
            if look.catkins && kind == Kind::Hazel {
                for (x, y) in grown.iter().step_by(7) {
                    lay(g, on, *x, y + 1, G4);
                    lay(g, on, *x, y + 2, G3);
                }
            }
            if look.haws && kind == Kind::Hawthorn {
                grown.iter().step_by(11).for_each(|(x, y)| lay(g, on, *x, *y, RD));
            }
        }
        Dress::Worn { .. } | Dress::Turning { .. } => {
            let (from, to, done, kept) = match look.dress(kind) {
                Dress::Turning { from, to, done, kept } => (from, to, done, kept),
                Dress::Worn { roles, kept } => (roles, roles, 1.0, kept),
                _ => return,
            };
            if kept < 1.0 {
                let starts = if starts.is_empty() { vec![(middle, foot)] } else { starts };
                bare(g, on, &cells, &starts, look.lit([S2, S2, S2]), seed, 5.0);
            }
            for ((x, y), role) in mask {
                // Leaves go by small tufts, the rim first.
                let rim = if *role == Outline { 0.18 } else { 0.0 };
                if kept < 1.0 && grain(*x, *y, 2.6, 17) * 0.75 + 0.25 * hash(*x, *y, 5) > kept - rim {
                    continue;
                }
                let turned = done >= 1.0 || grain(*x, *y, 5.0, 29) * 0.8 + 0.2 * hash(*x, *y, 31) < done;
                lay(g, on, *x, *y, if turned { to } else { from }[*role as usize]);
            }
        }
    }
    if kind == Kind::Blackthorn && look.thorn_blossom > 0.0 {
        for (x, y) in &cells {
            if hash(*x, *y, 63) < 0.4 * look.thorn_blossom {
                lay(g, on, *x, *y, FW);
            }
        }
    }
    if kind == Kind::Hawthorn && look.may_blossom > 0.0 {
        for ((x, y), role) in mask {
            if *role != Outline && grain(*x, *y, 2.2, 64) > 1.0 - 0.45 * look.may_blossom {
                lay(g, on, *x, *y, FW);
            }
        }
    }
}

pub const UNDER: Roles = [G2, G1, HZ, G0, G0];
const HEDGE: Roles = [G2, G2, G1, HZ, G0];
const HEDGE_NIGHT: Roles = [G2, G1, G0, G0, G0];
pub const NEAR_NIGHT: Roles = [G3, G2, G1, G0, G0];
const SHRUB: Roles = [G3, G2, G1, HZ, G0];
const BRAMBLE: Roles = [G2, G1, HZ, G0, G0];

/// A summer crown by day; by night the wood is one mass, painted over afterwards.
pub fn summer(kind: Kind) -> Roles {
    match kind {
        Kind::Oak | Kind::Hornbeam => SHRUB,
        Kind::Beech => [G3, G3, G2, G1, HZ],
        _ => [G4, G3, G2, G1, HZ],
    }
}

/// A trunk's width, the height of its first branches in metres, and half its crown's width and height.
pub fn shape(kind: Kind) -> (i32, f64, i32, i32) {
    match kind {
        Kind::Oak => (4, 3.1, 27, 22),
        Kind::Hornbeam => (3, 2.9, 22, 20),
        Kind::Ash => (3, 3.3, 23, 22),
        Kind::Maple => (4, 3.0, 25, 20),
        Kind::Beech => (4, 2.9, 26, 23),
        Kind::Birch => (2, 3.4, 9, 19),
        _ => (2, 3.3, 8, 17),
    }
}

pub fn bark(kind: Kind, look: &Look) -> [Key; 3] {
    if look.night {
        return match kind {
            Kind::Birch | Kind::Aspen => [W0, G1, G1],
            Kind::Hornbeam | Kind::Ash | Kind::Beech => [R0, S2, G0],
            _ => [S3, S1, G0],
        };
    }
    match kind {
        Kind::Oak => [S3, S2, S1],
        Kind::Hornbeam => [R1, R0, R0],
        Kind::Ash => [R1, R0, S2],
        Kind::Maple => [R0, S2, S1],
        Kind::Beech => [R1, R1, R0],
        // With no leaves behind it, a birch the colour of the paper would vanish.
        Kind::Birch if look.pale_birch => [K1, K1, K2],
        Kind::Birch => [K2, K3, R1],
        _ => [K3, R1, R0],
    }
}

const HAZEL_RODS: [(i32, i32, i32, i32); 7] =
    [(13, 30, 3, 20), (13, 30, 8, 14), (14, 30, 12, 9), (15, 30, 18, 9), (16, 30, 22, 14), (16, 30, 27, 20), (14, 30, 15, 16)];
const HAZEL_LOBES: [Lobe; 8] = [
    lobe(15.0, 5.0, 7.2, 5.0, true), lobe(23.5, 8.0, 6.0, 5.0, false), lobe(7.0, 8.0, 6.2, 5.2, true), lobe(15.0, 11.5, 5.2, 4.0, false),
    lobe(8.5, 15.0, 5.6, 4.4, true), lobe(22.0, 15.5, 5.8, 4.4, false), lobe(3.8, 20.5, 2.8, 2.2, true), lobe(26.0, 20.0, 2.6, 2.4, false),
];

pub fn hazel(g: &mut Sheet, look: &Look, x: i32, y: i32, seed: i64) {
    let mut draw = Draw::new(seed);
    let lobes: Vec<Lobe> = HAZEL_LOBES.iter().map(|one| Lobe {
        x: one.x + draw.within(-1.8, 1.8), y: one.y + draw.within(-1.2, 1.8),
        rx: one.rx * draw.within(0.82, 1.15), ry: one.ry * draw.within(0.85, 1.15), lit: one.lit,
    }).collect();
    let mask = crown_map(&lobes, seed, 0.13);
    let on = On { x: x - 14, y: y - 30, wood: false };
    for (x0, y0, x1, y1) in HAZEL_RODS {
        line(x0, y0, x1, y1).into_iter().for_each(|(a, b)| g.put(on.x + a, on.y + b, S1));
    }
    dressed(g, look, on, &mask, Kind::Hazel, if look.night { &HEDGE_NIGHT } else { &HEDGE }, &[]);
    if look.night || !look.nuts {
        return;
    }
    // Hazelnuts paling, in pairs on the outer edge, the lit side first.
    let has = |a: i32, b: i32| mask.contains_key(&(a, b));
    let mut spots: Vec<(i32, i32)> = mask.keys().copied()
        .filter(|(a, b)| !(has(a + 1, *b) && has(a - 1, *b) && has(*a, b + 1) && has(*a, b - 1)) && *b > 2 && has(a + 1, *b)).collect();
    let rank = |spot: &(i32, i32)| hash(spot.0, spot.1, 71) - if spot.0 < 15 { 0.4 } else { 0.0 };
    spots.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
    for (a, b) in spaced(&spots, 6) {
        g.put(on.x + a, on.y + b, W1);
        g.put(on.x + a + 1, on.y + b, W1);
        g.put(on.x + a, on.y + b + 1, G1);
    }
}

fn spaced(spots: &[(i32, i32)], most: usize) -> Vec<(i32, i32)> {
    let mut held: Vec<(i32, i32)> = Vec::new();
    for (x, y) in spots {
        if held.len() >= most {
            break;
        }
        if !held.iter().any(|(a, b)| (x - a).abs() < 4 && (y - b).abs() < 3) {
            held.push((*x, *y));
        }
    }
    held
}

fn shrub_lobes(w: i32, h: i32, n: usize, seed: i64) -> Vec<Lobe> {
    let (mut draw, w, h) = (Draw::new(seed), f64::from(w), f64::from(h));
    let mut lobes: Vec<Lobe> = (0..n).map(|_| {
        let x = draw.within(0.25, 0.75) * w;
        let y = draw.within(0.2, 0.62) * h;
        lobe(x, y, draw.within(0.2, 0.3) * w, draw.within(0.16, 0.24) * h, x < w * 0.5 && y < h * 0.45)
    }).collect();
    lobes.sort_by(|a, b| (a.y - 0.4 * a.x).total_cmp(&(b.y - 0.4 * b.x)));
    lobes
}

fn bush(g: &mut Sheet, look: &Look, foot: (i32, i32), size: (i32, i32, usize), seed: i64, kind: Kind, roles: &Roles) -> (On, Mask) {
    let (w, h, n) = size;
    let on = On { x: foot.0 - w / 2, y: foot.1 - h + 1, wood: false };
    for i in 0..2 {
        let top = (f64::from(w) * (0.3 + 0.4 * f64::from(i))) as i32;
        line(w / 2, h - 1, top, (f64::from(h) * 0.45) as i32).into_iter().for_each(|(a, b)| g.put(on.x + a, on.y + b, S1));
    }
    let mask = crown_map(&shrub_lobes(w, h, n, seed), seed, 0.14);
    dressed(g, look, on, &mask, kind, if look.night { &HEDGE_NIGHT } else { roles }, &[]);
    (on, mask)
}

fn fruit(g: &mut Sheet, on: On, mask: &Mask, seed: i64, key: Key, pairs: bool, density: f64) {
    for ((x, y), role) in mask {
        if matches!(role, Middle | Light | Dark) && hash(*x, *y, seed) < density {
            g.put(on.x + x, on.y + y, key);
            if pairs {
                g.put(on.x + x + 1, on.y + y, key);
            }
        }
    }
}

pub fn hawthorn(g: &mut Sheet, look: &Look, x: i32, y: i32, seed: i64) {
    let (on, mask) = bush(g, look, (x, y), (18, 18, 7), seed, Kind::Hawthorn, &HEDGE);
    if !look.night && look.nuts {
        fruit(g, on, &mask, seed + 1, RD, true, 0.03);
    }
}

pub fn blackthorn(g: &mut Sheet, look: &Look, x: i32, y: i32, seed: i64) {
    let (on, mask) = bush(g, look, (x, y), (13, 12, 5), seed, Kind::Blackthorn, &BRAMBLE);
    if !look.night && look.nuts {
        fruit(g, on, &mask, seed + 1, FB, false, 0.06);
    }
}

const UMBELS: [&[&str]; 3] = [&["r..", ".r.", "kHk", ".kk"], &["r..", "Hkk", "k.."], &[".r.", "r..", "kH.", "kkk"]];
const UMBEL: Map = &[(b'r', RD), (b'k', BK), (b'H', BH)];

/// The elder: four stems from one foot, its leaves, and in their time its flat white flowers, then its hanging berries.
pub fn elder(g: &mut Sheet, look: &Look, x: i32, y: i32, seed: i64) {
    let (w, h) = (26, 25);
    let on = On { x: x - w / 2, y: y - h + 1, wood: false };
    for (tx, ty) in [(6, 9), (11, 7), (15, 8), (20, 10)] {
        for (a, b) in line(w / 2, h - 1, tx, ty) {
            g.put(on.x + a, on.y + b, S1);
            if a < w / 2 && !look.night && b > h - 6 {
                g.put(on.x + a - 1, on.y + b, S3);
            }
        }
    }
    let mask = crown_map(&shrub_lobes(w, 19, 10, seed), seed, 0.14);
    dressed(g, look, on, &mask, Kind::Elder, if look.night { &NEAR_NIGHT } else { &SHRUB }, &[]);
    if look.elder_flower > 0.0 {
        // Flat plates of cream flowers, held up to the light.
        let mut tops: Vec<(i32, i32)> = mask.iter().filter(|((a, b), role)| matches!(role, High | Light) && *a > 2 && *a < w - 3 && *b > 1).map(|(cell, _)| *cell).collect();
        tops.sort_by(|a, b| hash(a.0, a.1, seed + 5).total_cmp(&hash(b.0, b.1, seed + 5)));
        for (a, b) in spaced(&tops, 1 + (8.0 * look.elder_flower) as usize) {
            (-1..=1).for_each(|along| g.put(on.x + a + along, on.y + b, FW));
            g.put(on.x + a, on.y + b + 1, K2);
        }
    }
    if look.night || look.umbels == 0 {
        return;
    }
    // Umbels at staggered heights, each hanging from the leaf edge by a red stalk.
    let mut spots: Vec<(i32, i32)> = mask.iter()
        .filter(|((a, b), role)| **role != Dark && *a > 3 && *a < w - 4 && *b > 3 && !mask.contains_key(&(*a, b + 1))).map(|(cell, _)| *cell).collect();
    Draw::new(seed).shuffle(&mut spots);
    let apart = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() >= 6 && a.1 != b.1;
    let mut found = (0..spots.len()).find_map(|i| {
        (i + 1..spots.len()).filter(|j| apart(spots[i], spots[*j])).find_map(|j| {
            (j + 1..spots.len()).find(|k| apart(spots[i], spots[*k]) && apart(spots[j], spots[*k])).map(|k| vec![spots[i], spots[j], spots[k]])
        })
    }).or_else(|| (0..spots.len()).find_map(|i| (i + 1..spots.len()).find(|j| apart(spots[i], spots[*j])).map(|j| vec![spots[i], spots[j]])))
        .or_else(|| spots.first().map(|one| vec![*one])).unwrap_or_default();
    found.sort_unstable();
    for ((a, b), rows) in found.into_iter().zip(UMBELS).take(look.umbels) {
        g.stamp(on.x + a, on.y + b + 1, rows, UMBEL);
    }
}

/// A mound of brambles, its canes arching over and rooting at their tips.
pub fn bramble(g: &mut Sheet, look: &Look, x: i32, y: i32, size: (i32, i32), seed: i64, berries: bool) {
    let (w, h) = size;
    let (fw, fh) = (f64::from(w), f64::from(h));
    let mut draw = Draw::new(seed);
    let on = On { x: x - w / 2, y: y - h + 1, wood: false };
    let mut lobes: Vec<Lobe> = (0..(fw * fh / 9.0) as i32).map(|_| {
        let cx = draw.within(0.1, 0.9) * fw;
        let top = fh * (0.28 + 1.1 * (cx / fw - 0.5).powi(2));
        let cy = draw.within(top, fh - 1.2);
        lobe(cx, cy, draw.within(1.9, 2.9), draw.within(1.4, 2.0), cx < fw * 0.55 && cy < fh * 0.6)
    }).collect();
    by_depth(&mut lobes);
    let mask = crown_map(&lobes, seed, 0.35);
    dressed(g, look, on, &mask, Kind::Bramble, if look.night { &NEAR_NIGHT } else { &BRAMBLE }, &[]);
    let cane = if look.night { G0 } else { S1 };
    for i in 0..3 {
        let sx = fw * (0.3 + 0.2 * f64::from(i)) + draw.within(-1.0, 1.0);
        let ex = sx + if i != 1 { 1.0 } else { -1.0 } * fw * draw.within(0.45, 0.6);
        let (foot, peak) = (fh - 3.0, fh * draw.within(0.62, 0.85));
        let mut points: Vec<(i32, i32)> = Vec::new();
        for s in 0..25 {
            let t = f64::from(s) / 24.0;
            let point = (round(sx + (ex - sx) * t), round(foot - peak * 4.0 * t * (1.0 - t) + 2.0 * t * t));
            if points.last() != Some(&point) {
                points.push(point);
            }
        }
        points.iter().for_each(|(a, b)| g.put(on.x + a, on.y + b, cane));
        for (a, b) in points.iter().skip(3).step_by(4) {
            g.put(on.x + a - 1, on.y + b + 1, G1);
            g.put(on.x + a, on.y + b + 1, if look.night { G0 } else { HZ });
        }
        if let Some((a, b)) = points.last() {
            g.put(on.x + a, on.y + b + 1, cane);
        }
    }
    if look.night || !berries || !look.nuts {
        return;
    }
    let mut spots: Vec<(i32, i32)> = mask.iter().filter(|(_, role)| matches!(role, Middle | Light)).map(|(cell, _)| *cell).collect();
    draw.shuffle(&mut spots);
    for (n, (a, b)) in spaced(&spots, (w * h / 30).max(3) as usize).into_iter().enumerate() {
        let four = if (n + 1) % 4 == 0 { [RD, RD, RD, S1] } else { [BH, S0, S0, S0] };
        for (key, (dx, dy)) in four.into_iter().zip([(0, 0), (1, 0), (0, 1), (1, 1)]) {
            g.put(on.x + a + dx, on.y + b + dy, key);
        }
    }
}
