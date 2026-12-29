//! The plot's apple tree: its wood and its low branch as they were drawn, the crown its own in every garden.
//!
//! The low branch keeps its place and its shape in every plot: it is the one plant that will say something of the machine.

use std::collections::{BTreeMap, BTreeSet};

use crate::look::Look;
use crate::pencil::*;
use crate::plants::{bare, On};
use crate::Layout;

const WOOD: (i32, i32, &[&str]) = (15, 8, &[
    "D..........D", ".D........D.", "..D......D..", "...D....D...", "....LD.D....", "....LMD.....", "....LD......", ".....LMD....", ".....LMD....", ".....MMD....",
    ".....MMD....", ".....LMD....", ".....LMD....", ".....LMD....", ".....LMD....", ".....LMD....", ".....LMD....", ".....LMD....", ".....LMD....", "...DDMMMDD..",
]);
const LOW: (i32, i32, &[&str]) =
    (5, 12, &[".dddd..........", ".dhhhddddd.....", "dhhhhmdhhd.....", "dhhhmmdhhO.....", ".dmmOdhmhOLLL..", "..OO..dOOODDDLL", ".............LD"]);
const CROWN: [(f64, f64, f64); 6] = [(21.0, 6.0, 6.0), (14.0, 9.0, 4.5), (28.0, 8.0, 5.0), (20.0, 11.0, 6.5), (15.0, 13.0, 3.2), (26.0, 13.0, 4.5)];
const APPLES: [(i32, i32); 4] = [(17, 7), (25, 10), (21, 14), (13, 11)];
/// More places for a heavy year, when the first four are taken.
const MORE: [(i32, i32); 8] = [(20, 5), (28, 7), (16, 12), (24, 13), (29, 11), (19, 9), (23, 7), (12, 8)];
/// The trunk's foot in the drawing.
const FOOT: (i32, i32) = (21, 27);

fn speck(x: i32, y: i32, seed: i64) -> f64 {
    let n = (i64::from(x) * 73_856_093) ^ (i64::from(y) * 19_349_663) ^ (seed * 83_492_791);
    let n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) & 0xffff) as f64 / 65536.0
}

/// The tree's pixels in its own drawing: h, m, d and O its leaves, L, M and D its wood, R an apple.
pub struct Tree {
    pub lay: BTreeMap<(i32, i32), u8>,
    pub x: i32,
    pub y: i32,
}

fn crown(blobs: &[(f64, f64, f64)]) -> BTreeMap<(i32, i32), u8> {
    let mut own: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    for (i, (cx, cy, r)) in blobs.iter().enumerate() {
        for y in (cy - r) as i32 - 2..(cy + r) as i32 + 3 {
            for x in (cx - r) as i32 - 2..(cx + r) as i32 + 3 {
                if (f64::from(x) - cx).powi(2) + (f64::from(y) - cy).powi(2) <= r * r + r * 0.6 {
                    own.insert((x, y), i);
                }
            }
        }
    }
    let has = |x: i32, y: i32| own.contains_key(&(x, y));
    own.iter().map(|((x, y), i)| {
        let (cx, cy, r) = blobs[*i];
        let (nx, ny) = ((f64::from(*x) - cx) / r, (f64::from(*y) - cy) / r);
        let v = -(nx * 0.6 + ny * 0.8) + (speck(*x, *y, 61) - 0.5) * 0.32;
        let over = [(-1, 0), (0, -1), (-1, -1)].into_iter().any(|(a, b)| own.get(&(x + a, y + b)).is_some_and(|j| j > i));
        let key = if !has(x + 1, *y) || !has(*x, y + 1) {
            b'O'
        } else if !has(x - 1, *y) || !has(*x, y - 1) || over {
            b'd'
        } else if v > 0.45 {
            b'h'
        } else if v > -0.2 {
            b'm'
        } else {
            b'd'
        };
        ((*x, *y), key)
    }).collect()
}

fn rows(lay: &mut BTreeMap<(i32, i32), u8>, held: (i32, i32, &[&str])) {
    for (down, row) in held.2.iter().enumerate() {
        for (along, ink) in row.bytes().enumerate().filter(|(_, ink)| *ink != b'.') {
            lay.insert((held.0 + along as i32, held.1 + down as i32), ink);
        }
    }
}

pub fn tree(plot: &Layout, look: &Look) -> Tree {
    let mut draw = Draw::new(plot.elder_seed);
    let blobs = CROWN.map(|(x, y, r)| (x + draw.within(-1.6, 1.6), y + draw.within(-1.4, 1.0), r * draw.within(0.86, 1.14)));
    let mut apples: Vec<(i32, i32)> = APPLES.into_iter().filter(|_| draw.unit() < 0.75).collect();
    if look.apples > 4 {
        apples = APPLES.into_iter().chain(MORE).collect();
    }
    let mut lay = BTreeMap::new();
    rows(&mut lay, WOOD);
    let leaves = crown(&blobs);
    lay.extend(leaves.iter().map(|(cell, key)| (*cell, *key)));
    let hang = |cell: &(i32, i32)| look.apples <= 4 || leaves.contains_key(cell);
    lay.extend(apples.into_iter().filter(hang).take(look.apples).map(|cell| (cell, b'R')));
    rows(&mut lay, LOW);
    let (x, y) = pixel(plot.apple.0, plot.apple.1);
    Tree { lay, x: x - FOOT.0, y: y - FOOT.1 }
}

impl Tree {
    /// The pixels it takes on the sheet.
    pub fn mask(&self) -> BTreeSet<(i32, i32)> {
        self.lay.keys().map(|(x, y)| (self.x + x, self.y + y)).collect()
    }

    pub fn draw(&self, g: &mut Sheet, look: &Look) {
        if !look.night {
            (13..30).for_each(|x| g.shade(self.x + x, self.y + 28));
            (16..27).for_each(|x| g.shade(self.x + x, self.y + 29));
        }
        let wood = if look.night { [W0, S3, G0] } else { [S3, BO, S2] };
        let leaf = look.apple.map(|leaf| if look.night { [G3, G2, G1, G0] } else { leaf });
        let there = |x: i32, y: i32| look.apple_kept >= 1.0 || grain(x, y, 2.6, 17) * 0.75 + 0.25 * hash(x, y, 5) <= look.apple_kept;
        let green = |key: u8| b"hmdO".iter().position(|one| *one == key);
        let branches = leaf.is_none() || look.apple_kept < 1.0;
        for ((x, y), key) in &self.lay {
            if let Some(at) = b"LMD".iter().position(|one| one == key) {
                g.put(self.x + x, self.y + y, wood[at]);
            } else if !branches {
                let key = green(*key).and_then(|at| leaf.map(|leaf| leaf[at]));
                g.put(self.x + x, self.y + y, key.unwrap_or(if look.night { BH } else { look.apple_red }));
            }
        }
        if branches {
            let crown: Vec<(i32, i32)> = self.lay.iter().filter(|(_, key)| !b"LMD".contains(key)).map(|(cell, _)| *cell).collect();
            let top = self.lay.iter().filter(|(_, key)| b"LMD".contains(key)).map(|((x, y), _)| (*y, !(19..=22).contains(x), *x)).min().unwrap_or((12, false, 20));
            // From the trunk rather than from a branch as high.
            bare(g, On { x: self.x, y: self.y, wood: false }, &crown, &[(top.2, top.0), (top.2 + 1, top.0)], look.lit([S2, S2, S1]), 9, 2.9);
            for ((x, y), key) in &self.lay {
                let shown = match (green(*key), leaf) {
                    (Some(at), Some(leaf)) if there(*x, *y) => leaf[at],
                    (None, _) if *key == b'R' => if look.night { BH } else { look.apple_red },
                    _ => continue,
                };
                g.put(self.x + x, self.y + y, shown);
            }
        }
        let leaves = || self.lay.iter().filter(|(_, key)| b"hmd".contains(key)).map(|(cell, key)| (*cell, *key));
        if look.apple_blossom > 0.0 {
            // In small knots, pink in bud and white when open.
            for ((x, y), key) in leaves() {
                if grain(x, y, 2.0, 41) > 1.0 - 0.48 * look.apple_blossom && hash(x, y, 42) < 0.8 {
                    let bud = key == b'd' || hash(x, y, 43) < 0.2;
                    g.put(self.x + x, self.y + y, if look.night { G3 } else if bud { FQ } else { FW });
                }
            }
        }
        if look.apple_spots && !look.night {
            for ((x, y), _) in leaves() {
                if grain(x, y, 2.4, 23) > 0.8 && there(x, y) {
                    g.put(self.x + x, self.y + y, S2);
                }
            }
        }
    }
}

/// Every pixel outside a mask within `reach` of it, and how far.
pub fn ring(mask: &BTreeSet<(i32, i32)>, reach: i32) -> BTreeMap<(i32, i32), i32> {
    let mut out: BTreeMap<(i32, i32), i32> = BTreeMap::new();
    for (x, y) in mask {
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let cell = (x + dx, y + dy);
                if !mask.contains(&cell) {
                    let d = dx.abs().max(dy.abs());
                    out.entry(cell).and_modify(|held| *held = (*held).min(d)).or_insert(d);
                }
            }
        }
    }
    out
}

/// A little open air behind the tree's upper left.
pub fn opening(g: &Sheet, mask: &BTreeSet<(i32, i32)>) -> BTreeSet<(i32, i32)> {
    let ends = |f: fn(&(i32, i32)) -> i32| (mask.iter().map(f).min().unwrap_or(0), mask.iter().map(f).max().unwrap_or(0));
    let ((left, right), (top, _)) = (ends(|c| c.0), ends(|c| c.1));
    ring(mask, 4).into_iter().filter(|((x, y), d)| {
        2 * x <= left + right && *y <= top + 9 && *y >= top - 4 && *y < g.first(*x) && *d <= 2 + round(2.0 * grain(*x, *y, 3.0, 808))
    }).map(|(cell, _)| cell).collect()
}

/// The tree stands clear of the wood and the hedge: the air opens behind its upper left, and their leaves go dark round it.
pub fn clearance(g: &mut Sheet, mask: &BTreeSet<(i32, i32)>, opening: &BTreeSet<(i32, i32)>, night: bool) {
    const LEAVES: [Key; 5] = [G1, G2, G3, G4, HZ];
    for (x, y) in opening {
        let who = g.owner(*x, *y);
        if who == Behind::Hedge || (who == Behind::Wood && !g.is_bark(*x, *y)) {
            g.clear(*x, *y);
        }
    }
    let leafy = |g: &Sheet, x: i32, y: i32| g.owner(x, y) != Behind::Else && g.is(x, y, &LEAVES);
    for (x, y) in opening {
        for (a, b) in [(x - 1, *y), (*x, y - 1)] {
            if !opening.contains(&(a, b)) && !mask.contains(&(a, b)) && leafy(g, a, b) {
                g.put(a, b, G0);
            }
        }
    }
    for ((x, y), d) in ring(mask, 2) {
        if !opening.contains(&(x, y)) && leafy(g, x, y) {
            g.put(x, y, if d == 1 || night { G0 } else { HZ });
        }
    }
}
