//! The wood beyond the pole fence: its trees, its evergreens, and the ginkgo that comes by itself.

use crate::look::{Dress, Look};
use crate::pencil::*;
use crate::plants::*;
use crate::{Ginkgo, Kind, Layout, Stand};

const IN_WOOD: On = On { x: 0, y: 0, wood: true };

/// A crown's middle and half its size, from the tree's foot.
fn crown(tree: &Stand) -> (i32, i32, i32, i32, i32) {
    let (_, bole, rx, ry) = shape(tree.kind);
    let (rx, ry) = (round(f64::from(rx) * tree.size), round(f64::from(ry) * tree.size));
    let (x, y) = pixel(tree.x, tree.y);
    (x, y, y - round(bole * 10.0) - ry, rx, ry)
}

fn lobes(tree: &Stand) -> Vec<Lobe> {
    let (x, _, cy, rx, ry) = crown(tree);
    let (x, cy, rx, ry) = (f64::from(x), f64::from(cy), f64::from(rx), f64::from(ry));
    let mut draw = Draw::new(tree.seed * 7 + tree.kind.name().len() as i64);
    if tree.kind.is_pioneer() {
        return (0..12).map(|i| {
            let t = f64::from(i) / 11.0;
            let y = cy - ry + 2.0 * ry * t + draw.within(-1.0, 1.0);
            let wide = rx * (0.45 + 0.55 * (std::f64::consts::PI * (0.12 + 0.95 * t).min(1.0)).sin());
            let at = x + draw.within(-wide, wide) * 0.6;
            lobe(at, y, draw.within(3.4, 5.0), draw.within(2.6, 3.6), at < x && t < 0.75)
        }).collect();
    }
    let mut out: Vec<Lobe> = (0..(rx * ry / 34.0) as i32 + 6).map(|_| {
        let turn = draw.within(0.0, 2.0 * std::f64::consts::PI);
        let d = draw.within(0.02, 0.8).sqrt();
        let (at, y) = (x + turn.cos() * rx * d, cy + turn.sin() * ry * d);
        let s = draw.within(0.85, 1.2);
        lobe(at, y, 0.34 * rx * s, 0.34 * ry * s * 0.9, at < x - rx * 0.1 && y > cy - ry * 0.3)
    }).collect();
    // The crown goes on above the sheet: a tree of fifteen metres leaves it.
    let mut y = cy - ry * 0.55;
    while y > -14.0 {
        for _ in 0..3 {
            let at = x + draw.within(-rx * 0.8, rx * 0.8);
            let up = y + draw.within(-3.0, 3.0);
            out.push(lobe(at, up, 0.34 * rx * draw.within(0.95, 1.2), 0.34 * ry * draw.within(0.85, 1.05), false));
        }
        y -= 9.0;
    }
    out
}

fn trunk(g: &mut Sheet, look: &Look, tree: &Stand, top: i32) {
    let wide = shape(tree.kind).0;
    let (x, y) = pixel(tree.x, tree.y);
    let bark = bark(tree.kind, look);
    let left = x - wide / 2;
    for row in top..=y {
        for i in 0..wide {
            g.put_wood(left + i, row, if i == 0 { bark[0] } else if i == wide - 1 { bark[2] } else { bark[1] }, true);
        }
    }
    if tree.kind == Kind::Birch {
        let mut draw = Draw::new(tree.seed);
        let dash = if look.night { G0 } else { S0 };
        let mut row = y - 1;
        while row > top + 2 {
            row -= draw.whole(3, 6);
            g.put_wood(left + draw.whole(0, 2), row, dash, true);
            if draw.unit() < 0.5 {
                g.put_wood(left + 1, row, dash, true);
            }
        }
    }
    g.put_wood(left - 1, y, bark[1], true);
}

/// Where the branches of a tree start when its leaves are down.
fn starts(tree: &Stand, top: i32) -> [(i32, i32); 3] {
    let x = pixel(tree.x, tree.y).0;
    [(x, top + 1), (x, top + 9), (x, top + 17)]
}

pub fn draw(g: &mut Sheet, look: &Look, plot: &Layout) {
    g.behind = Behind::Wood;
    let before: Vec<Key> = g.pixels().to_vec();
    let mut draw = Draw::new(plot.seed);
    let mut under: Vec<Lobe> = (0..(plot.reach * 2.0) as i32).map(|i| {
        let (x, y) = screen(0.15 + 0.5 * f64::from(i), PLOT_Y + BANK - 0.05);
        let (x, y) = (x + draw.within(-2.0, 2.0), y - draw.within(9.0, 17.0));
        lobe(x, y, draw.within(6.0, 8.5), draw.within(6.5, 9.0), draw.unit() < 0.4)
    }).collect();
    by_depth(&mut under);
    dressed(g, look, IN_WOOD, &crown_map(&under, plot.seed + 5, 0.2), Kind::Under, &UNDER, &[]);
    plot.evergreens.iter().filter(|one| one.kind == Kind::Pine).for_each(|one| evergreen(g, look, one));
    let back: Vec<&Stand> = plot.trees.iter().filter(|tree| !tree.kind.is_pioneer()).collect();
    for tree in &back {
        let (x, _, cy, rx, ry) = crown(tree);
        trunk(g, look, tree, cy);
        let shade = bark(tree.kind, look)[2];
        for (dx, dy) in [((-rx).div_euclid(3), ry / 2), (rx / 3, ry / 3)] {
            line(x, cy + ry, x + dx, cy + dy).into_iter().for_each(|(a, b)| g.put_wood(a, b, shade, true));
        }
    }
    for kind in [Kind::Hornbeam, Kind::Oak, Kind::Ash, Kind::Maple, Kind::Beech] {
        let mut mass: Vec<Lobe> = Vec::new();
        let mut feet = Vec::new();
        for tree in back.iter().filter(|tree| tree.kind == kind) {
            mass.extend(lobes(tree));
            feet.extend(starts(tree, crown(tree).2));
        }
        if !mass.is_empty() {
            by_depth(&mut mass);
            dressed(g, look, IN_WOOD, &crown_map(&mass, plot.seed + kind.name().len() as i64, 0.18), kind, &summer(kind), &feet);
        }
    }
    for n in &plot.ivy {
        ivy(g, &plot.trees[*n]);
    }
    let depth = |one: &&Stand| one.x - one.y;
    let mut green: Vec<&Stand> = plot.evergreens.iter().filter(|one| one.kind != Kind::Pine).collect();
    green.sort_by(|a, b| depth(a).total_cmp(&depth(b)));
    green.into_iter().for_each(|one| evergreen(g, look, one));
    let mut front: Vec<&Stand> = plot.trees.iter().filter(|tree| tree.kind.is_pioneer()).collect();
    front.sort_by(|a, b| depth(a).total_cmp(&depth(b)));
    for tree in front {
        let (_, _, cy, _, ry) = crown(tree);
        trunk(g, look, tree, cy - ry / 2);
        let mut mass = lobes(tree);
        by_depth(&mut mass);
        dressed(g, look, IN_WOOD, &crown_map(&mass, tree.seed, 0.2), tree.kind, &summer(tree.kind), &starts(tree, cy - ry / 2));
    }
    if look.night {
        night(g, &before);
    }
    g.behind = Behind::Else;
}

/// By night the wood is one dark mass, its sky side catching the starlight; only the pale barks keep their own dim colour.
fn night(g: &mut Sheet, before: &[Key]) {
    let now = g.pixels().to_vec();
    let drawn = |x: i32, y: i32| g.owner(x, y) == Behind::Wood;
    let mut to = Vec::new();
    for y in -TOP..NH {
        for x in 0..NW {
            if !drawn(x, y) || g.is_bark(x, y) {
                continue;
            }
            let Some(n) = at(x, y) else { continue };
            let sky = |x: i32, y: i32| !drawn(x, y) && at(x, y).is_some_and(|n| before[n] == AIR);
            let lit = matches!(now[n], G3 | G4) && hash(x, y, 5) < 0.25;
            to.push((x, y, if sky(x - 1, y) || sky(x, y - 1) || lit { G1 } else { G0 }));
        }
    }
    to.into_iter().for_each(|(x, y, key)| g.put(x, y, key));
}

fn ivy(g: &mut Sheet, tree: &Stand) {
    let (x, y) = pixel(tree.x, tree.y);
    let (up, wide, seed) = (26 + (tree.seed % 30) as i32, shape(tree.kind).0, tree.seed);
    for row in y - up..=y {
        let t = f64::from(y - row) / f64::from(up);
        for at in x - wide / 2 - 2..x + wide / 2 + 3 {
            let out = 0.max(x - wide / 2 - at).max(at - (x + wide / 2 - 1));
            let odds = (0.95 - 0.6 * t) * [1.0, 0.55, 0.2][out.min(2) as usize];
            if grain(at, row, 2.0, seed) * 0.6 + 0.4 * hash(at, row, seed) < odds * 0.75 {
                let r = hash(at, row, seed + 1);
                g.put_wood(at, row, if r < 0.2 && at <= x { G2 } else if r < 0.5 { G1 } else if r < 0.85 { HZ } else { G0 }, false);
            }
        }
    }
}

const NEEDLES: Roles = [G2, G1, HZ, G0, G0];

fn evergreen(g: &mut Sheet, look: &Look, one: &Stand) {
    let (x, y) = pixel(one.x, one.y);
    let whole = |from: f64, more: f64| (from + more * one.size) as i32;
    let dim = if look.night { [S1, G0] } else { [S2, S1] };
    let berries = look.berries && !look.night;
    match one.kind {
        Kind::Pine => pine(g, x, y, one.seed, if look.night { [S1, G0] } else { [S3, S2] }),
        Kind::Yew => yew(g, x, y, whole(24.0, 10.0), whole(27.0, 13.0), one.seed, berries),
        Kind::Spruce | Kind::Fir => {
            let tall = whole(42.0, 50.0);
            let slim = if one.kind == Kind::Spruce { 0.17 } else { 0.21 };
            spruce(g, x, y, tall, ((f64::from(tall) * slim) as i32).max(8), one.seed, dim);
        }
        _ => holly(g, IN_WOOD, x, y, whole(15.0, 5.0), whole(27.0, 12.0), one.seed, berries),
    }
}

/// Drooping tiers under one tip, lit from the upper left.
fn spruce(g: &mut Sheet, x: i32, y: i32, tall: i32, wide: i32, seed: i64, trunk: [Key; 2]) {
    let mut draw = Draw::new(seed);
    for row in y - 7..=y {
        (0..2).for_each(|i| g.put_wood(x + i, row, trunk[i as usize], false));
    }
    let (top, skirt) = (y - tall, y - 5);
    let (mut tiers, mut at, mut step) = (Vec::new(), f64::from(top + 3), 4.0f64);
    while at < f64::from(skirt) {
        tiers.push(round(at));
        at += step;
        step = (step + 0.45).min(7.0);
    }
    tiers.push(skirt);
    let mut cells = std::collections::BTreeMap::new();
    for n in (0..tiers.len()).rev() {
        let foot = tiers[n];
        let head = if n == 0 { top } else { tiers[n - 1] - 3 };
        let reach = 1.2 + (f64::from(wide) - 1.2) * (f64::from(foot - top) / f64::from(skirt - top)).powf(0.85);
        let sides = [(-1, reach * draw.within(0.86, 1.08)), (1, reach * draw.within(0.86, 1.08))];
        for row in head..=foot {
            let t = f64::from(row - head + 1) / (f64::from(foot - head) + 1.0);
            for (side, r) in sides {
                let w = (r * t.powf(0.9)) as i32;
                for d in 0..=w {
                    // The tips hang lower than the heart of the tier, in small fingers.
                    let out = f64::from(d) / r.max(1.0);
                    let drop = if row == foot { (1.6 * out * out + if (d + n as i32) % 3 == 0 { 1.0 } else { 0.0 }) as i32 } else { 0 };
                    for low in row..=row + drop {
                        let at = x + side * d;
                        let lit = f64::from(-side) * out;
                        let edge = d >= w - 1;
                        let key = if low >= foot {
                            G0
                        } else if (edge && side < 0) || (lit > 0.25 && (at + 2 * low + n as i32).rem_euclid(4) == 0) {
                            G2
                        } else if lit < -0.35 || low >= foot - 1 {
                            if (at + low).rem_euclid(3) == 0 { G0 } else { HZ }
                        } else if lit > -0.1 {
                            G1
                        } else {
                            HZ
                        };
                        cells.insert((at, low), key);
                    }
                }
            }
        }
    }
    cells.into_iter().for_each(|((a, b), key)| g.put_wood(a, b, key, false));
    g.put_wood(x, top - 1, G2, false);
    g.put_wood(x, top - 2, G2, false);
}

/// A Scots pine: a long bare trunk, orange above, a few flat cushions of needles.
fn pine(g: &mut Sheet, x: i32, y: i32, seed: i64, trunk: [Key; 2]) {
    let mut draw = Draw::new(seed);
    let (lean, top) = (draw.of(&[-5, -3, 3, 5]), draw.whole(18, 40));
    let low = top - 26;
    let bend = |row: i32| {
        let t = f64::from(y - row) / f64::from(y - top);
        (t, x + round(f64::from(lean) * t * t + 1.2 * (3.1 * t).sin()))
    };
    for row in top..=y {
        let (t, at) = bend(row);
        for i in 0..if t < 0.55 { 3 } else { 2 } {
            let key = if t < 0.45 { [S2, S1, S0][i] } else { trunk[i.min(1)] };
            g.put_wood(at + i as i32, row, key, true);
        }
    }
    let on_trunk = |row: i32| if (top..=y).contains(&row) { bend(row).1 } else { x + lean };
    let mut lobes = Vec::new();
    let way = f64::from(draw.of(&[-1, 1]));
    let many = draw.of(&[5usize, 6]);
    for (dx, up, rx, ry) in [(-1.0, 20.0, 11.0, 5.0), (9.0, 29.0, 9.0, 4.0), (-11.0, 33.0, 9.0, 3.9), (4.0, 11.0, 9.0, 4.6), (12.0, 45.0, 7.0, 3.2), (-9.0, 49.0, 6.0, 3.0)].into_iter().take(many) {
        let dx = way * dx * draw.within(0.7, 1.2);
        let up = (up + f64::from(low) + draw.within(-2.0, 2.0)) as i32;
        let (rx, ry) = (rx * draw.within(0.85, 1.15), ry * draw.within(0.9, 1.1));
        let cx = on_trunk(top.max(up + 5)) + round(dx);
        let from = top.max(up + 9);
        line(on_trunk(from), from, cx, up + 1).into_iter().for_each(|(a, b)| g.put_wood(a, b, trunk[1], true));
        for a in [-0.45, 0.0, 0.45] {
            let level = f64::from(up) + draw.within(-0.8, 0.8);
            lobes.push(lobe(f64::from(cx) + a * rx, level, rx * 0.62, ry * draw.within(0.85, 1.1), a < 0.0));
        }
    }
    by_depth(&mut lobes);
    blit(g, IN_WOOD, &crown_map(&lobes, seed, 0.45), &NEEDLES);
}

/// A dense dark cone with small gleams, and its berries in winter.
pub fn holly(g: &mut Sheet, on: On, x: i32, y: i32, w: i32, h: i32, seed: i64, berries: bool) {
    let mut draw = Draw::new(seed);
    let lobes: Vec<Lobe> = (0..9).map(|i| {
        let t = f64::from(i) / 8.0;
        let half = f64::from(w) * (0.12 + 0.36 * t);
        lobe(f64::from(x) + draw.within(-half, half) * 0.7, f64::from(y - h + 3) + t * f64::from(h - 7), (half * 0.72).max(2.6), 3.4, i % 2 == 0)
    }).collect();
    let mask = crown_map(&lobes, seed, 0.5);
    blit(g, on, &mask, &[G3, G1, HZ, G0, G0]);
    if !berries {
        return;
    }
    let mut spots: Vec<(i32, i32)> = mask.iter().filter(|(_, role)| matches!(role, Role::Light | Role::Middle)).map(|(cell, _)| *cell).collect();
    spots.sort_by(|a, b| hash(a.0, a.1, seed).total_cmp(&hash(b.0, b.1, seed)));
    let mut done: Vec<(i32, i32)> = Vec::new();
    for (a, b) in spots {
        if done.len() < 16 && done.iter().all(|(c, d)| (a - c).abs() + (b - d).abs() > 3) {
            done.push((a, b));
            g.put(a, b, RD);
            if done.len() % 2 == 1 {
                g.put(a + 1, b, RD);
            }
        }
    }
}

/// A yew: broad, dark and dense, on a short red-brown trunk.
fn yew(g: &mut Sheet, x: i32, y: i32, w: i32, h: i32, seed: i64, arils: bool) {
    let mut draw = Draw::new(seed);
    for row in y - 6..=y {
        (0..3).for_each(|i| g.put_wood(x - 1 + i, row, if i == 0 { S3 } else { S1 }, false));
    }
    let mut lobes: Vec<Lobe> = (0..12).map(|i| {
        let t = f64::from(i) / 11.0;
        let half = f64::from(w) * 0.5 * (std::f64::consts::PI * (0.16 + 0.62 * t)).sin().powf(0.8);
        let at = f64::from(x) + draw.within(-half, half) * 0.75;
        lobe(at, f64::from(y - h + 4) + t * f64::from(h - 10), (half * 0.62).max(3.2), draw.within(3.6, 5.0), draw.unit() < 0.4)
    }).collect();
    by_depth(&mut lobes);
    let mask = crown_map(&lobes, seed, 0.45);
    blit(g, IN_WOOD, &mask, &NEEDLES);
    if arils {
        for ((a, b), role) in &mask {
            if matches!(role, Role::Light | Role::Middle) && hash(*a, *b, seed + 3) < 0.035 {
                g.put_wood(*a, *b, RD, false);
            }
        }
    }
}

/// The ginkgo: long arms that climb, their leaves in tufts on short spurs; gold in its season, then bare almost at once.
pub fn ginkgo(g: &mut Sheet, look: &Look, one: &Ginkgo) {
    let mut draw = Draw::new(one.seed);
    let (x, y) = pixel(one.x, one.y);
    let (roles, kept) = match look.dress(Kind::Ginkgo) {
        Dress::Bare => ([AIR; 5], 0.0),
        Dress::Summer => ([G4, G3, G2, G1, HZ], 1.0),
        Dress::Worn { roles, kept } => (roles, kept),
        Dress::Turning { from, to, done, kept } => (if done < 0.5 { from } else { to }, kept),
    };
    let tall = round(one.tall * K).max(3);
    let top = y - tall;
    if one.tall < 1.0 {
        (0..tall).for_each(|i| g.put(x, y - i, S3));
        if kept > 0.0 {
            for (dx, dy, tone) in [(-1, 0, 0), (1, 0, 2), (0, 1, 1), (-2, -1, 1), (2, -1, 2)] {
                g.put(x + dx, top - dy, roles[tone]);
            }
        }
        return;
    }
    let high = f64::from(tall);
    let thick = if one.tall < 3.0 { 1.0 } else if one.tall < 7.0 { 2.0 } else { 3.0 };
    let stem = |row: i32| {
        let t = f64::from(y - row) / high;
        x + round(1.6 * (2.2 * t + (one.seed % 5) as f64).sin() * t)
    };
    let first = if one.tall < 4.0 { 0.18 } else { 0.26 };
    let many = ((high / 4.2) as i32).max(4);
    let mut leaves = std::collections::BTreeMap::new();
    for i in 0..many {
        let t = first + (0.97 - first) * (f64::from(i) + draw.within(-0.3, 0.3)) / f64::from(many);
        let side = if i % 2 == 1 { -1 } else { 1 };
        let reach = high * 0.36 * (1.0 - t).powf(0.7) * draw.within(0.7, 1.2) + 1.5;
        let (rise, from) = (draw.within(0.55, 1.0), (f64::from(y) - t * high) as i32);
        for s in 0..=reach as i32 {
            let out = f64::from(s);
            let (px, py) = (stem(from) + side * s, round(f64::from(from) - rise * out - 0.02 * out * out));
            g.put(px, py, if out < reach * 0.5 { R0 } else { S2 });
            if s < 1 || draw.unit() >= 0.8 {
                continue;
            }
            let r = if tall > 45 { 2.3 } else { 1.6 };
            let (cx, cy) = (f64::from(px) + draw.within(-0.6, 0.6), f64::from(py) + draw.within(-1.0, 0.6));
            for ax in -3..=3 {
                for ay in -2..=2 {
                    if far(f64::from(ax) / r, f64::from(ay) / (r * 0.75)) < 1.0 && draw.unit() < 0.86 {
                        let sum: i32 = ax + ay;
                        let tone = if sum <= -2 { 0 } else if sum <= 0 { 1 } else if sum < 2 { 2 } else { 3 };
                        leaves.insert(((cx + f64::from(ax)) as i32, (cy + f64::from(ay)) as i32), tone);
                    }
                }
            }
        }
    }
    for i in 0..tall {
        let wide = round(thick * (1.0 - 0.75 * f64::from(i) / high)).max(1);
        for w in 0..wide {
            g.put(stem(y - i) + w, y - i, if w == 0 && wide > 1 { R1 } else if w < 2 { R0 } else { S2 });
        }
    }
    for ((a, b), tone) in leaves {
        let behind = (top < b && b <= y) && (a - stem(b)).abs() <= 1 && (a + b).rem_euclid(3) != 0;
        if !behind && (kept >= 1.0 || grain(a, b, 2.6, 17) * 0.75 + 0.25 * hash(a, b, 5) <= kept) {
            g.put(a, b, roles[tone]);
        }
    }
}

/// The gold ring it leaves on the grass.
pub fn carpet(g: &mut Sheet, one: &Ginkgo, thick: f64) {
    let reach = 0.25 + one.tall * 0.2;
    for (x, top, last) in g.columns() {
        for y in top..=last {
            let (px, py) = place(x, y);
            let d = far(px - one.x, py - one.y) / reach;
            if d < 1.0 && !on_path(px, py) && !on_bed(px, py) && hash(x, y, one.seed) < 0.75 * thick * (1.0 - d).powf(0.7) {
                g.put(x, y, if hash(x, y, one.seed + 1) < 0.7 { FY } else { G4 });
            }
        }
    }
}
