//! What is seen from the room, through the window: the same plot from the house's side, its far fence at the back. The frame,
//! the sill and what stands on it are the page's; the glass is drawn here, in the few pale tones of things far away.

use allium::ocj::Value;
use hortus::flora::{self, Flower, PATCHES};
use hortus::garden::{Garden, World};
use hortus::life::{Where, CROW};
use hortus::plot::{Kind, Leaf, Tree, WIDE as EAST};
use hortus::protocol::{bad, flag, Answer};
use hortus::sky::{self, ONE};
use hortus::year::Year;

use crate::below::{self, crown, each, encoded, mixed, Crown};
use crate::gnome::Gnome;
use crate::pencil::Draw;
use crate::today::{blossom, misty, whitened};
use crate::wild::{self, IN_FLOWER};

pub const WIDE: i32 = 200;
pub const HIGH: i32 = 150;
/// The panes, from their left and top to their right and bottom: the frame's own drawing is over what is between them.
pub const PANE: [i32; 4] = [32, 14, 168, 102];
/// The rows of the plot's near and far edges.
const NEAR: i32 = 101;
const FAR: i32 = 80;

const SKY: u32 = 0xc6e7e1;
const GREY: u32 = 0xd0dcd8;
const CLOUD: u32 = 0xe6f5f1;
const DUSK: u32 = 0xe6ddcb;
const DROP: u32 = 0xe6f5f1;
const SNOW: [u32; 2] = [0xe9f1ef, 0xd0dfde];
/// Three distances, each its leaf, its turned leaf, its new leaf and its wood.
const TONES: [[u32; 4]; 3] =
    [[0xa4ccc4, 0xcdc39c, 0xb4d4b4, 0xa3b8b2], [0x84ab97, 0xbfa872, 0x9cbf88, 0x87968a], [0x63876e, 0xb08f55, 0x86ab6a, 0x625f52]];
const GRASS: [u32; 2] = [0x6d9171, 0x5d8063];
/// The hedge in flower.
const MAY: u32 = 0xe4e6da;
const LONG: u32 = 0x486852;
const STRAW: [u32; 2] = [0xa8a67e, 0x969a72];
/// The country beyond, in every season.
const BEYOND: u32 = 0xb5d8d1;

struct Glass {
    dots: Vec<Option<u32>>,
    names: Vec<u8>,
    known: Vec<&'static str>,
    name: u8,
}

/// A number from 0 to 1 that is always the same for a place.
fn grain(x: i32, y: i32, of: i64) -> f64 {
    Draw::new(i64::from(x) * 7919 + i64::from(y) * 104_729 + of * 15_485_863).unit()
}

impl Glass {
    fn named(&mut self, name: &'static str) {
        let at = self.known.iter().position(|held| *held == name).unwrap_or_else(|| {
            self.known.push(name);
            self.known.len() - 1
        });
        self.name = at as u8 + 1;
    }

    fn dot(&mut self, x: i32, y: i32, ink: u32) {
        if (PANE[0]..PANE[2]).contains(&x) && (PANE[1]..PANE[3]).contains(&y) {
            let at = (y * WIDE + x) as usize;
            self.dots[at] = Some(ink);
            self.names[at] = self.name;
        }
    }

    fn line(&mut self, from: (f64, f64), to: (f64, f64), ink: u32) {
        let steps = (to.0 - from.0).abs().max((to.1 - from.1).abs()).ceil().max(1.0) as i32;
        for k in 0..=steps {
            let t = f64::from(k) / f64::from(steps);
            self.dot((from.0 + (to.0 - from.0) * t).round() as i32, (from.1 + (to.1 - from.1) * t).round() as i32, ink);
        }
    }

    /// A tree or a bush: its foot, how high and how wide, where its leaves begin, what it wears and how far away it is.
    fn tree(&mut self, foot: (i32, i32), size: (f64, f64), from: f64, wears: &Wears, away: usize) {
        let ((x, y), (high, half), of) = (foot, size, wears.of);
        let wood = TONES[away][3];
        let (fx, fy) = (f64::from(x), f64::from(y));
        if from > 0.05 {
            for w in 0..if away == 2 { 2 } else { 1 } {
                self.line((fx + f64::from(w), fy), (fx + f64::from(w), fy - high * if wears.cone { 0.3 } else { 0.62 }), wood);
            }
        }
        if !wears.cone {
            for k in 0..9 {
                let turn = (f64::from(k) - 4.0) * 0.26 + (grain(k, 1, of) - 0.5) * 0.3;
                let start = fy - high * (from * 0.8 + 0.06 * f64::from(k % 4));
                let long = high * (1.0 - from) * (0.62 + 0.3 * grain(k, 2, of)) * (1.0 - 0.25 * turn.abs());
                let end = (fx + turn.sin() * long.min(half * 1.5), start - turn.cos() * long);
                self.line((fx, start), end, wood);
                let side = if grain(k, 3, of) < 0.5 { -1.0 } else { 1.0 };
                let half_way = ((fx + end.0) / 2.0, (start + end.1) / 2.0);
                self.line(half_way, (half_way.0 + side * long * 0.24, half_way.1 - long * 0.3), wood);
            }
        }
        let (top, bottom) = (y - high as i32, y - (high * from) as i32);
        // A crown is a few round heads, the highest in the middle; a cone is steps, each wider than the one over it.
        let deep = f64::from((bottom - top).max(1));
        let head = half.min(deep / 2.0) * 0.62;
        let heads: Vec<(f64, f64, f64)> = (0..8).map(|k| {
            let u = f64::from(k % 4) / 1.5 - 1.0;
            let up = if k < 4 { 0.62 * (1.0 - u * u) + 0.38 * grain(k, 5, of) } else { 0.3 * grain(k, 5, of) };
            let r = head * (0.8 + 0.4 * grain(k, 6, of));
            (fx + u * (half - r).max(0.0), f64::from(bottom) - r * 0.8 - up * (deep - r * 1.8).max(0.0), r)
        }).collect();
        for row in top..=bottom {
            let t = f64::from(row - top) / deep;
            for i in -(half as i32) - 1..=half as i32 + 1 {
                let (px, py) = (fx + f64::from(i), f64::from(row));
                let lit = if wears.cone {
                    let reach = half * (0.12 + 0.88 * t) * (0.72 + 0.28 * f64::from((row - top) % 5) / 4.0);
                    (f64::from(i).abs() <= reach).then_some(false)
                } else {
                    heads.iter().filter(|(hx, hy, r)| (px - hx).powi(2) + (py - hy).powi(2) <= r * r)
                        .map(|(hx, hy, r)| (px - hx) + 1.4 * (py - hy) < -0.35 * r).reduce(|a, b| a && b)
                };
                let Some(lit) = lit else { continue };
                if grain(x + i, row, of + 2) < wears.bloom * 0.45 {
                    self.dot(x + i, row, MAY);
                    continue;
                }
                // Two dots by two, so that a crown that thins shows the light in it.
                let (gx, gy) = ((x + i).div_euclid(2), row.div_euclid(2));
                if grain(gx, gy, of) < wears.kept {
                    let ink = wears.leaf(grain(gx, gy, of + 1), away);
                    self.dot(x + i, row, if lit && away > 0 { mixed(ink, SKY, 0.24) } else { ink });
                }
            }
        }
    }
}

struct Wears {
    kept: f64,
    gold: f64,
    fresh: f64,
    /// How white it is with flowers.
    bloom: f64,
    cone: bool,
    /// What its shape is drawn from.
    of: i64,
}

impl Wears {
    fn leaf(&self, own: f64, away: usize) -> u32 {
        let [leaf, gold, fresh, _] = TONES[away];
        if own < self.gold { gold } else if own > 1.0 - self.fresh { fresh } else { leaf }
    }
}

/// Where a place of the plot is seen, in metres from its west and from the house's side.
pub fn seen(east: f64, north: f64) -> (i32, i32) {
    let t = north / 6.0;
    ((100.0 + (east - 4.0) * 17.0 * (1.0 - 0.26 * t.min(1.6))).round() as i32, (f64::from(NEAR) - f64::from(NEAR - FAR) * t.min(1.0) - (t - 1.0).max(0.0) * 6.0).round() as i32)
}

/// Dots to a metre there.
fn metre(north: f64) -> f64 {
    10.0 * (1.0 - 0.26 * (north / 6.0).min(1.6))
}

/// The place of the plot a dot of its ground shows.
fn under(x: i32, y: i32) -> Option<usize> {
    let t = f64::from(NEAR - y) / f64::from(NEAR - FAR);
    let (east, north) = (4.0 + f64::from(x - 100) / (17.0 * (1.0 - 0.26 * t)), 6.0 * t);
    let (column, row) = ((east * 4.0).floor() as i32, (north * 4.0).floor() as i32);
    ((0..EAST as i32).contains(&column) && (0..24).contains(&row)).then(|| row as usize * EAST + column as usize)
}

fn middle(cell: usize) -> (f64, f64) {
    ((cell % EAST) as f64 / 4.0 + 0.125, (cell / EAST) as f64 / 4.0 + 0.125)
}

const PETAL: [u32; 11] = [0xf6f2ea, 0xf0dc8c, 0xf6f2ea, 0xe2c24e, 0xeae6d8, 0x7d8cc4, 0xf6f2ea, 0xd9a8b8, 0x957bb4, 0xb0609c, 0xc886a8];

/// The glass as it is at a quarter of an hour, and a box for each thing seen in it.
pub fn drawn(world: &World, garden: &Garden, year: &Year, place: i64, quarter: usize, night: bool) -> Option<(Vec<Option<u32>>, Vec<(&'static str, [i32; 4])>)> {
    let now = world.sky.day(garden.day)?;
    let falls = world.sky.showers(&now)[quarter];
    let dark = hortus::guests::night(&now, quarter as i64 * 15);
    let plan = &world.plot.plan;
    let cells = (WIDE * HIGH) as usize;
    let mut glass = Glass { dots: vec![None; cells], names: vec![0; cells], known: Vec::new(), name: 0 };
    let fog = misty(&now, quarter as i64 * 15, falls);
    let grey = now.cloud >= 68 || falls > 0 || fog;
    let air = if grey { GREY } else { SKY };
    for y in PANE[1]..PANE[3] {
        for x in PANE[0]..PANE[2] {
            // The light low over the trees, where the sky is open.
            let low = !grey && !night && (58..74).contains(&y) && f64::from(y - 56) / 20.0 > below::bayer(x, y) + 0.12;
            glass.dot(x, y, if low { DUSK } else { air });
        }
    }
    let mut clouds = Draw::new(garden.day * 31 + quarter as i64 / 4);
    for _ in 0..(now.cloud / 9).clamp(0, 9) {
        let (x, y, long) = (clouds.whole(PANE[0] - 8, PANE[2] - 4), clouds.whole(17, 50), clouds.whole(12, 24));
        for (row, cut) in [(0, 0), (-1, 2), (-2, 5)] {
            for i in cut..long - cut - i32::from(row < 0) * 2 {
                glass.dot(x + i, y + row, CLOUD);
            }
        }
    }
    let wears = |leaf: Leaf, of: i64| {
        let Crown { kept, gold, fresh } = if leaf.stays() { Crown { kept: 1.0, gold: 0.0, fresh: 0.0 } } else { crown(year, leaf, place) };
        Wears { kept, gold, fresh, bloom: blossom(leaf, year, place), cone: matches!(leaf, Leaf::Pine | Leaf::Spruce | Leaf::Fir | Leaf::Yew), of }
    };
    let at = |tree: &Tree| (tree.x as f64 / 100.0, tree.y as f64 / 100.0);
    for x in PANE[0]..PANE[2] {
        let u = f64::from(x);
        let high = 15.0 + 4.0 * (u * 0.071 + plan.apple.grain as f64 % 7.0).sin() + 2.5 * (u * 0.19).sin() + 1.5 * (u * 0.53).sin();
        (0..high as i32).for_each(|k| glass.dot(x, FAR - 1 - k, BEYOND));
    }
    // The wood beyond the fence, the farthest first.
    let mut wood: Vec<&Tree> = plan.trees.iter().collect();
    wood.sort_by_key(|tree| (-tree.y, tree.x));
    for tree in wood {
        let (east, north) = at(tree);
        let high = if tree.kind == Leaf::Yew { 26.0 } else { 40.0 } * tree.size as f64 / 100.0;
        glass.tree(seen(east, north), (high, high * if tree.kind.stays() { 0.24 } else { 0.36 }), 0.28, &wears(tree.kind, tree.grain), 0);
    }
    for east in 0..17 {
        let ((x, y), rail) = (seen(f64::from(east) / 2.0, 6.0), TONES[0][3]);
        glass.line((f64::from(x), f64::from(y)), (f64::from(x), f64::from(y - 9)), rail);
    }
    let ((left, foot), (right, _)) = (seen(0.0, 6.0), seen(8.0, 6.0));
    for row in [foot - 7, foot - 3] {
        glass.line((f64::from(left), f64::from(row)), (f64::from(right), f64::from(row)), TONES[0][3]);
    }
    // The ground, square by square.
    let (turf, earth, kinds) = (&garden.life.turf, &garden.ground.cells, &world.plot.kind);
    let white = |cell: usize, own: f64| own < whitened(earth[cell].snow);
    for y in FAR..PANE[3] {
        for x in PANE[0]..PANE[2] {
            let own = grain(x, y, 5);
            // The neighbour's ground is as the nearest of the plot's.
            let cell = under(x, y).or_else(|| under(x.clamp(seen(0.0, 5.9).0 + 2, seen(8.0, 5.9).0 - 2), y.min(NEAR)));
            let Some(cell) = cell else { continue };
            let inside = under(x, y).is_some();
            let green = own < turf[cell].green as f64 / ONE as f64;
            let two = usize::from(grain(x, y, 6) < 0.35);
            let ink = match kinds[cell] {
                Kind::Path if inside => [0xc0b6a3, 0xb2a895][two],
                Kind::Bed if inside => [0x786a58, 0x6a5d4d][two],
                _ if !green => STRAW[two],
                Kind::Lawn => GRASS[two],
                _ => [LONG, GRASS[1]][two],
            };
            glass.dot(x, y, if white(cell, own) { SNOW[two] } else { ink });
        }
    }
    // The hedge, the elder and the two that stand before them, the farthest first.
    let mut near: Vec<(&'static str, &Tree)> = plan.hedge.iter().map(|tree| (match tree.kind {
        Leaf::Hazel => "Hazel",
        Leaf::Hawthorn => "Hawthorn",
        Leaf::Blackthorn => "Blackthorn",
        _ => "Holly",
    }, tree)).collect();
    near.push(("Elder", &plan.elder));
    near.sort_by_key(|(_, tree)| (-tree.y, tree.x));
    for (name, tree) in near {
        glass.named(name);
        let (east, north) = at(tree);
        let high = metre(north) * if name == "Elder" { 3.0 } else { 2.4 } * tree.size as f64 / 100.0;
        glass.tree(seen(east, north), (high, high * 0.52), 0.04, &wears(tree.kind, tree.grain), 1);
    }
    for one in garden.ginkgos.iter().filter(|one| one.place > 0) {
        glass.named("Ginkgo");
        let (held, north) = (one.crown(garden.day), middle(one.cell()).1);
        let high = (held.top as f64 / 100.0 * metre(north)).clamp(2.0, 60.0);
        glass.tree(seen(middle(one.cell()).0, north), (high, (high * 0.26).max(1.0)), 0.2, &wears(Leaf::Ginkgo, one.place), 2);
    }
    apple(&mut glass, garden, year, place, &plan.apple);
    glass.name = 0;
    if garden.ground.cells.iter().any(|cell| cell.snow > 1000) {
        // Snow on what stands: the first dot of each column that is not the sky.
        for x in PANE[0]..PANE[2] {
            let bare = |ink: u32| [air, CLOUD, DUSK, BEYOND].contains(&ink);
            let Some(top) = (PANE[1]..FAR).find(|y| glass.dots[(y * WIDE + x) as usize].is_some_and(|ink| !bare(ink))) else { continue };
            glass.name = glass.names[(top * WIDE + x) as usize];
            if grain(x, 0, 9) < 0.75 {
                glass.dot(x, top, SNOW[0]);
            }
        }
        glass.name = 0;
    }
    // Long grass and what is open, on its own square, the farthest first.
    let mut open: Vec<(usize, usize, i64)> = (0..PATCHES).filter(|slot| garden.flora.patches[*slot].place > 0 && wild::opened(garden, *slot, year, place) > IN_FLOWER)
        .map(|slot| (garden.flora.patches[slot].cell(), slot, garden.flora.open(slot, year, place, garden.day))).collect();
    open.sort_by_key(|one| (usize::MAX - one.0, one.1));
    for cell in (0..kinds.len()).rev().filter(|cell| kinds[*cell] == Kind::Uncut && earth[*cell].snow < 2000) {
        let ((east, north), long) = (middle(cell), (turf[cell].height() as f64 / 1000.0 * metre(1.0) * 1.6) as i32);
        let (x, y) = seen(east, north);
        for i in 0..3 {
            let ink = if grain(x + i, y, 7) < turf[cell].green as f64 / ONE as f64 { LONG } else { STRAW[1] };
            (0..long.min(9) - (grain(x + i, y, 8) * 3.0) as i32).for_each(|k| glass.dot(x + i, y - k, ink));
        }
    }
    for (cell, slot, much) in open {
        let flower = flora::kind_of(slot) as usize;
        glass.named(wild::NAMES[flower]);
        let (x, y) = seen(middle(cell).0, middle(cell).1);
        let tall = match flora::FLOWERS[flower] { Flower::Foxglove => 7, Flower::Bugloss | Flower::Oxeye | Flower::Knapweed => 5, Flower::Deadnettle => 2, _ => 1 };
        for k in 0..(1 + much * garden.flora.patches[slot].size / flora::FULL * 7 / 256).clamp(1, 8) as i32 {
            let (i, j) = ((grain(k, slot as i32, 11) * 7.0) as i32 - 3, (grain(k, slot as i32, 12) * f64::from(tall + 2)) as i32 - 1);
            glass.dot(x + i, y - 1 - j, PETAL[flower]);
        }
    }
    onion(&mut glass, world, garden, night);
    beings(&mut glass, garden);
    glass.name = 0;
    // What the air holds between the window and them.
    let veil = if fog { 0.5 } else if falls > 0 { 0.2 } else { 0.0 };
    if veil > 0.0 {
        glass.dots.iter_mut().flatten().for_each(|ink| *ink = mixed(*ink, air, veil));
    }
    if falls > 0 {
        let mut drops = Draw::new(garden.day * 97 + quarter as i64);
        for _ in 0..(24 + falls * 9).min(150) {
            let (x, y) = (drops.whole(PANE[0], PANE[2]), drops.whole(PANE[1], PANE[3]));
            let long = if now.form == sky::SNOW { 1 } else { drops.whole(2, 6) };
            for k in 0..long {
                glass.dot(x, y + k, if now.form == sky::SNOW { 0xf8fbfb } else { DROP });
            }
        }
    }
    if night {
        glass.dots.iter_mut().flatten().for_each(|ink| *ink = each(*ink, |part| part * 0.66));
        if dark {
            glow(&mut glass, &now, place, garden.day);
        }
    }
    let mut boxes: Vec<Option<[i32; 4]>> = vec![None; glass.known.len()];
    for (n, name) in glass.names.iter().enumerate().filter(|(_, name)| **name > 0) {
        let (x, y) = (n as i32 % WIDE, n as i32 / WIDE);
        let was = boxes[usize::from(*name) - 1].unwrap_or([x, y, x + 1, y + 1]);
        boxes[usize::from(*name) - 1] = Some([was[0].min(x), was[1].min(y), was[2].max(x + 1), was[3].max(y + 1)]);
    }
    let things = glass.known.iter().zip(boxes).filter_map(|(name, held)| Some((*name, held?))).collect();
    Some((glass.dots, things))
}

/// The apple tree, with its low branch towards the middle of the plot.
fn apple(glass: &mut Glass, garden: &Garden, year: &Year, place: i64, tree: &Tree) {
    glass.named("Apple tree");
    let (east, north) = (tree.x as f64 / 100.0, tree.y as f64 / 100.0);
    let ((x, y), Crown { kept, gold, fresh }) = (seen(east, north), crown(year, Leaf::Apple, place));
    let high = metre(north) * 4.4 * tree.size as f64 / 100.0;
    let (half, wears) = (high * 0.42, Wears { kept, gold, fresh, bloom: 0.0, cone: false, of: tree.grain });
    glass.tree((x, y), (high, half), 0.42, &wears, 2);
    let side = if east > 4.0 { -1.0 } else { 1.0 };
    let (fork, tip) = ((f64::from(x), f64::from(y) - high * 0.3), (f64::from(x) + side * half * 1.5, f64::from(y) - high * 0.42));
    for w in [0.0, 1.0] {
        glass.line((fork.0, fork.1 + w), (tip.0, tip.1 + w), TONES[2][3]);
    }
    let mut spots = Vec::new();
    for i in -5..=5 {
        for j in -4..=2 {
            if i * i + 3 * j * j < 26 {
                let (x, y) = (tip.0 as i32 - side as i32 * 3 + i, tip.1 as i32 + j);
                let (own, turns) = (grain(x.div_euclid(2), y.div_euclid(2), tree.grain + 2), grain(x.div_euclid(2), y.div_euclid(2), tree.grain + 3));
                if own < wears.kept {
                    let ink = wears.leaf(turns, 2);
                    glass.dot(x, y, if j < -1 { mixed(ink, SKY, 0.24) } else { ink });
                }
                spots.push((x, y));
            }
        }
    }
    for (row, i) in (0..(high * 0.5) as i32).flat_map(|row| (-(half * 0.8) as i32..=(half * 0.8) as i32).map(move |i| (row, i))) {
        spots.push((x + i, y - (high * 0.95) as i32 + row));
    }
    let blossom = year.blossom(place) as f64 / 256.0 * hortus::fruit::flowers(garden.fruit.last) as f64 / 1000.0;
    for (x, y) in &spots {
        if grain(*x, *y, 21) < blossom * 0.4 {
            glass.dot(*x, *y, if grain(*x, *y, 22) < 0.3 { 0xe6b8c0 } else { 0xf4e9ea });
        }
    }
    if place >= 165 {
        let mut fruit = Draw::new(tree.grain + 5);
        for _ in 0..((garden.fruit.apples + 9) / 10).clamp(0, 14) {
            let (x, y) = fruit.of(&spots);
            glass.dot(x, y, if place >= 225 { 0xc96f55 } else { 0xa9c07a });
        }
    }
}

/// The onion in its bed, a few dots of it: its hat as high and as green as it is.
fn onion(glass: &mut Glass, world: &World, garden: &Garden, night: bool) {
    let one = Gnome::of(&garden.onion, garden.day, night);
    let (x, y) = seen(middle(world.plot.beds[world.plot.onion]).0, middle(world.plot.beds[world.plot.onion]).1);
    glass.named("onion");
    let hat = if one.straw > 0.7 { 0xc4b083 } else if one.straw > 0.3 { 0x8f9a6c } else { 0x8fc070 };
    let high = 1 + (one.hat * 4.0).round() as i32;
    for k in 0..if one.stem > 0.0 { high + 1 + (one.stem * 3.0) as i32 } else { 0 } {
        glass.dot(x, y - 3 - k, 0x8fae86);
        if k > high && (one.open || one.seeds) {
            [(-1, 0), (0, 0), (1, 0), (0, -1)].into_iter().for_each(|(i, j)| glass.dot(x + i, y - 3 - k + j, if one.seeds { 0xc4b083 } else { 0xd9cde6 }));
        }
    }
    for k in 0..high {
        let half = (high - k) / 2;
        (-half..=half).for_each(|i| glass.dot(x + i + i32::from(k + 1 == high), y - 3 - k, hat));
    }
    for (row, ink) in [(2, 0xb0647e), (1, 0xb0647e), (0, 0x94506a)] {
        (-2..=2).for_each(|i| glass.dot(x + i, y - row, if row < 2 && i32::abs(i) < 2 - row { 0xe6d8b4 } else { ink }));
    }
}

/// Who is on the grass, where they are.
fn beings(glass: &mut Glass, garden: &Garden) {
    for (n, bird) in garden.life.birds.iter().enumerate() {
        let Where::Ground(cell) = bird.place else { continue };
        glass.named(if n >= CROW { "Crow" } else { "Blackbird" });
        let (x, y) = seen(middle(cell).0, middle(cell).1);
        let rows: &[&str] = if n >= CROW { &[".kk....", "bkkkk..", "..kkkkk", "...kkk.", "...k.k."] } else { &[".kk..", "okkk.", "..kkk", "..k.k"] };
        stamp(glass, x, y, rows, &[(b'k', 0x3a3d42), (b'b', 0x55585c), (b'o', 0xd98f45)]);
    }
    if let Where::Ground(cell) = garden.guests.place {
        glass.named("Hedgehog");
        let (x, y) = seen(middle(cell).0, middle(cell).1);
        stamp(glass, x, y, &[".hhhh.", "hdhdhh", "phhhhh", ".d..d."], &[(b'h', 0x8f7a66), (b'd', 0x6a5748), (b'p', 0xc9ae92)]);
    }
}

fn stamp(glass: &mut Glass, x: i32, y: i32, rows: &[&str], inks: &[(u8, u32)]) {
    for (row, j) in rows.iter().zip(0..) {
        for (letter, i) in row.bytes().zip(0..) {
            if let Some((_, ink)) = inks.iter().find(|(held, _)| *held == letter) {
                glass.dot(x - row.len() as i32 / 2 + i, y - rows.len() as i32 + 1 + j, *ink);
            }
        }
    }
}

fn glow(glass: &mut Glass, now: &sky::Day, place: i64, day: i64) {
    let many = hortus::guests::glowing(now, place);
    if many > 0 {
        glass.named("Glow-worms");
        let mut draw = Draw::new(day / 5);
        for _ in 0..many {
            let (x, y) = (draw.whole(60, 150), draw.whole(FAR + 2, FAR + 12));
            glass.dot(x, y, 0xd8ee8a);
        }
    }
}

pub fn op(request: &Value) -> Answer {
    let (world, garden, year, place, quarter) = below::lived(request)?;
    let (dots, things) = drawn(&world, &garden, &year, place, quarter as usize, flag(request, "night")?).ok_or_else(|| bad("day"))?;
    Ok(encoded(dots, &things, WIDE, vec![]))
}
