//! A garden as it is on a day: its plan laid out, its year put on, and the sheet given as bytes.
//!
//! What the engine decided is taken from it. The rest is the drawing's own and says nothing: where the stone, the bath,
//! the feeder and the small plants stand is drawn from the garden's seed, again until nothing crowds.

use allium::ocj::{obj, s, Value};
use hortus::garden::{Garden, World};
use hortus::life::Where;
use hortus::plot::{Leaf, Tree, WIDE};
use hortus::protocol::{self, bad, flag, int, said, Answer};
use hortus::sky::{Day, Sky};
use hortus::year::{Opens, Year};

use crate::gnome::{dots, Form, Gnome};
use crate::look::{autumn_flora, spring_flora, turned, winter_flora, young, Dress, Look, Wilt, AUTUMN_APPLE, SPRING_APPLE, WINTER_BRAMBLE};
use crate::pencil::*;
use crate::scene::{compose, NAMES};
use crate::{wild, Ginkgo, Kind, Layout, Stand};

/// The onion, as every drawing of the garden has it before one is sown.
const ONION: [&str; 22] = [
    "...........kk....",
    "..........klgk...",
    "........kklkktk..",
    ".......klgk..k...",
    "......klggk......",
    ".....kllggk......",
    "....kllggk.......",
    "...klllggk.......",
    "...kllggggk......",
    "..klllggggk......",
    ".kpgggggggqk.....",
    "kppppppppqqqk....",
    "kpwpkpppqqkqk....",
    "kphpppmpqqhqk....",
    "kppcccccctqqk....",
    "kppcccccctqqk....",
    "kpppcccctqqqk....",
    ".kpdcccctdqk.....",
    ".kpdcccctdqk.....",
    "..kpdcctdqk......",
    "...kkcctkk.......",
    "....kcctk....k...",
];
/// The same, its eyes closed.
const DOZES: [&str; 22] = {
    let mut rows = ONION;
    rows[12] = "kkkpkpppqkkqk....";
    rows
};
pub const SMALL: Form = Form { awake: &ONION, asleep: &DOZES, brim: 10, sides: &[(3, 9)], hat: b"lg", beard: b"ctd", line: b'k', stem: (8, 18, 1, 2) };

fn onion_ink(letter: u8) -> Option<Key> {
    Some(match letter {
        b'k' => OK,
        b'l' => OL,
        b'g' => OG,
        b'p' => OP,
        b'q' => OQ,
        b'w' => OW,
        b'h' => OH,
        b'm' => OM,
        b'c' => RJ,
        b't' => OT,
        b'd' => OD,
        b'1' => OA,
        b'2' => OB,
        b'3' => OC,
        b'4' => OE,
        b'5' => OF,
        b'6' => OI,
        b'7' => OJ,
        b'8' => ON,
        b'9' => OR,
        _ => return None,
    })
}

/// How many times the small things are drawn before the last draw is taken as it is.
const TRIES: i64 = 80;

fn kind(leaf: Leaf) -> Kind {
    match leaf {
        Leaf::Elder => Kind::Elder,
        Leaf::Hazel => Kind::Hazel,
        Leaf::Hawthorn => Kind::Hawthorn,
        Leaf::Blackthorn => Kind::Blackthorn,
        Leaf::Holly => Kind::Holly,
        Leaf::Oak | Leaf::Apple => Kind::Oak,
        Leaf::Hornbeam => Kind::Hornbeam,
        Leaf::Beech => Kind::Beech,
        Leaf::Ash => Kind::Ash,
        Leaf::Maple => Kind::Maple,
        Leaf::Birch => Kind::Birch,
        Leaf::Aspen => Kind::Aspen,
        Leaf::Pine => Kind::Pine,
        Leaf::Spruce => Kind::Spruce,
        Leaf::Fir => Kind::Fir,
        Leaf::Yew => Kind::Yew,
        Leaf::Ginkgo => Kind::Ginkgo,
    }
}

const LEAVES: [(Kind, Leaf); 12] = [
    (Kind::Under, Leaf::Hawthorn), (Kind::Oak, Leaf::Oak), (Kind::Hornbeam, Leaf::Hornbeam), (Kind::Ash, Leaf::Ash), (Kind::Maple, Leaf::Maple),
    (Kind::Beech, Leaf::Beech), (Kind::Birch, Leaf::Birch), (Kind::Aspen, Leaf::Aspen), (Kind::Hazel, Leaf::Hazel), (Kind::Hawthorn, Leaf::Hawthorn),
    (Kind::Blackthorn, Leaf::Blackthorn), (Kind::Elder, Leaf::Elder),
];

/// Where everything stands. The onion is always drawn at the right: a plan that was turned over is turned back here, and
/// the finished sheet turned instead.
pub fn layout(world: &World, garden: &Garden, attempt: i64) -> Layout {
    let plan = &world.plot.plan;
    let across = |x: i64| (if plan.turned { 800 - x } else { x }) as f64 / 100.0;
    let own = world.seed.iter().take(5).fold(0i64, |held, byte| held << 8 | i64::from(*byte));
    let mut draw = Draw::new(own * TRIES + attempt);
    let draw = &mut draw;
    let of = |tree: &Tree| Stand {
        kind: kind(tree.kind), x: across(tree.x), y: tree.y as f64 / 100.0, seed: tree.grain,
        size: if tree.kind.stays() { ((tree.size - 80) as f64 / 40.0).clamp(0.0, 1.0) } else { tree.size as f64 / 100.0 },
    };
    let (evergreens, trees): (Vec<Stand>, Vec<Stand>) = plan.trees.iter().map(of).partition(|tree| !tree.kind.is_tall() && !tree.kind.is_pioneer());
    let reach = if plan.corner { 3.1 } else { 8.0 };
    let (apple, elder) = ((across(plan.apple.x), plan.apple.y as f64 / 100.0), (across(plan.elder.x), plan.elder.y as f64 / 100.0));
    let hedge = plan.hedge.iter().map(|shrub| (kind(shrub.kind), across(shrub.x))).collect();
    let mut some = |odds: &[usize]| draw.of(odds);
    let (hills, docks, clovers, bushes, ferns) = (some(&[1, 2, 2]), some(&[1, 2, 3]), some(&[2, 3, 4]), some(&[1, 2]), some(&[2, 3, 4]));
    let band = (draw.within(3.0, 3.4), draw.within(3.9, 4.6));
    let knapweed = (band.1 + draw.within(0.1, 0.4), band.1 + draw.within(1.2, 1.9));
    let spot = |draw: &mut Draw, x: (f64, f64), y: (f64, f64)| (draw.within(x.0, x.1), draw.within(y.0, y.1));
    let apart = |held: &[(f64, f64)], gap: f64| held.iter().enumerate().all(|(i, a)| held[i + 1..].iter().all(|b| far(a.0 - b.0, a.1 - b.1) >= gap));
    let (mut stone, mut feeder, mut bath, mut molehills) = ((1.3, 3.3), (2.45, 3.6), (4.3, 2.55), vec![(2.2, 2.75)]);
    for _ in 0..200 {
        stone = spot(draw, (0.9, 2.4), (2.8, 3.6));
        feeder = spot(draw, (1.7, 5.6), (3.0, 3.75));
        bath = spot(draw, (2.6, 5.6), (2.1, 3.0));
        let hill = spot(draw, (1.6, 5.2), (2.2, 3.4));
        let beside = (hill.0 + draw.within(0.6, 0.95), hill.1 + draw.within(-0.35, 0.2));
        molehills = [hill, beside][..hills].to_vec();
        let all: Vec<(f64, f64)> = [stone, feeder, bath].into_iter().chain(molehills.iter().copied()).collect();
        if apart(&all, 0.72) && apart(&all[..3], 1.0) {
            break;
        }
    }
    let mut bugloss = Vec::new();
    let mut x = draw.within(0.4, 0.9);
    while x < 5.2 {
        bugloss.push((x, draw.whole(0, 6) as usize));
        x += draw.within(0.6, 1.4);
    }
    let day = garden.day;
    let ginkgos = garden.ginkgos.iter().filter(|one| one.place > 0).map(|one| {
        let (x, y) = ((one.cell() % WIDE) as f64 / 4.0 + 0.125, (one.cell() / WIDE) as f64 / 4.0 + 0.125);
        let x = if plan.turned { 8.0 - x } else { x };
        // After thirty-five years one at the far corner is taller than the sheet: it is drawn as tall as there is room.
        let room = (f64::from(TOP - 6) + screen(x, y).1) / K;
        Ginkgo { x, y, tall: (one.tall(day) as f64 / 100.0).min(room), seed: one.since }
    }).collect();
    // What lies under the crown: some of what fell, a drawn apple for every dozen.
    let down = (garden.fruit.fallen / hortus::fruit::BEAKFULS).clamp(0, 80) as usize;
    let windfalls = [(0.35, 1.45), (0.95, 1.3), (-0.4, 1.3), (0.1, 1.15), (0.7, 1.6), (-0.15, 1.6), (1.2, 1.1)].into_iter().take(down.div_ceil(12))
        .map(|(dx, dy)| (apple.0 + dx + draw.within(-0.2, 0.2), apple.1 - dy + draw.within(-0.1, 0.1))).collect();
    let mut docks: Vec<f64> = (0..docks).map(|_| draw.within(0.6, 4.2)).collect();
    docks.sort_by(f64::total_cmp);
    let at = |n: i32| [0.0, 0.75, 2.0, 3.25, 7.2][n as usize];
    let first = draw.whole(0, 4);
    let posts = vec![at(first), at(draw.whole(first + 1, 5))];
    Layout {
        seed: own % 100_000 * TRIES + attempt, meadow: plan.meadow, reach, hedge, apple, elder, elder_seed: plan.elder.grain + 1, oxeye: band, knapweed,
        ivy: (0..trees.len()).filter(|n| !trees[*n].kind.is_pioneer() && trees[*n].seed % 100 < 35).collect(), trees, evergreens, stone, feeder, bath, molehills,
        ants: None, windfalls, bugloss, docks, clovers: (0..clovers).map(|_| spot(draw, (0.3, 5.1), (1.42, 1.65))).collect(),
        brambles: (0..bushes).map(|_| {
            let (x, y) = spot(draw, if plan.corner { (1.9, 3.2) } else { (4.6, 7.6) }, (6.45, 6.6));
            (x, y, draw.of(&[12, 14, 16]), draw.of(&[8, 9]), i64::from(draw.whole(0, 900)))
        }).collect(),
        ferns: (0..ferns).map(|_| spot(draw, (0.3, reach - 0.4), (6.4, 6.6))).collect(), posts, logs: draw.unit(), ginkgos, wild: None,
    }
}

/// From 0 to 1 between two days.
fn between(place: i64, from: i64, to: i64) -> f64 {
    ((place - from) as f64 / (to - from).max(1) as f64).clamp(0.0, 1.0)
}

/// Up over `rise` days from `from`, then down over as many, open for `long`.
fn hump(place: i64, from: i64, long: i64, rise: i64) -> f64 {
    if !(from..from + long).contains(&place) {
        return 0.0;
    }
    ((place - from + 1).min(from + long - place) as f64 / rise as f64).min(1.0)
}

/// How much of the open ground is white under so many thousandths of a millimetre of snow: none under eight tenths of one. The
/// page whitens the plot by the same rule.
pub fn whitened(snow: i64) -> f64 {
    ((snow as f64 / 50.0 - 14.0) / 100.0).clamp(0.0, 1.0)
}

/// Whether the fog of a day lies now: from two hours before the sun to two and a half after, until something falls. The page's
/// words have the same hours.
pub fn misty(now: &Day, minute: i64, falls: i64) -> bool {
    let rise = Sky::sun_up(now).0;
    now.fog && falls == 0 && (rise - 120..rise + 150).contains(&minute)
}

/// How white a shrub of the hedge is with its flowers.
pub fn blossom(leaf: Leaf, year: &Year, place: i64) -> f64 {
    let (opens, long, rise) = match leaf {
        Leaf::Blackthorn => (Opens::BlackthornFlower, 16, 4),
        Leaf::Hawthorn => (Opens::HawthornFlower, 20, 5),
        Leaf::Elder => (Opens::ElderFlower, 24, 6),
        _ => return 0.0,
    };
    hump(place, year.opens(opens), long, rise)
}

/// The day of the year from which a ginkgo is gold.
pub const GOLD: i64 = 286;

/// What a crown wears: bare, its young leaves coming, its summer green, its last colours going.
fn dress(year: &Year, leaf: Leaf, summer: crate::plants::Roles, colours: [crate::plants::Roles; 2], place: i64) -> Dress {
    let share = year.leaf(leaf, place) as f64 / 256.0;
    if share < 0.06 {
        return Dress::Bare;
    }
    let ((opens, (turn, _)), [first, last]) = ((year.leafs(leaf), year.turns(leaf)), colours);
    if place >= turn - 12 {
        return Dress::Turning { from: summer, to: last, done: between(place, turn - 12, turn + 10), kept: (share * 1.15).min(1.0) };
    }
    if place > opens + 70 {
        return Dress::Summer;
    }
    Dress::Turning { from: first, to: summer, done: between(place, opens + 40, opens + 70), kept: if share >= 1.0 { 1.0 } else { 0.25 + 0.75 * share } }
}

/// The plants' colours through the year: what they are, what they turn to, and how many have.
fn flora(place: i64) -> (Option<Wilt>, Option<(Option<Wilt>, f64)>) {
    let (winter, spring, autumn) = (Some(winter_flora()), Some(spring_flora()), Some(autumn_flora()));
    match place {
        0..=64 => (winter, None),
        65..=94 => (winter, Some((spring, between(place, 65, 95)))),
        95..=139 => (spring, None),
        140..=169 => (spring, Some((None, between(place, 140, 170)))),
        170..=249 => (None, None),
        250..=284 => (None, Some((autumn, between(place, 250, 285)))),
        285..=319 => (autumn, None),
        _ => (autumn, Some((winter, between(place, 320, 350)))),
    }
}

/// What the day makes of the plants.
pub fn look(world: &World, garden: &Garden, year: &Year, place: i64, bees: bool, night: bool) -> Look {
    let mut look = Look::summer(night);
    let opens = |what| year.opens(what);
    for (kind, leaf) in LEAVES {
        let summer = match kind {
            Kind::Under => crate::plants::UNDER,
            Kind::Hazel | Kind::Hawthorn => [G2, G2, G1, HZ, G0],
            Kind::Blackthorn => [G2, G1, HZ, G0, G0],
            Kind::Elder => [G3, G2, G1, HZ, G0],
            _ => crate::plants::summer(kind),
        };
        look.dresses[kind as usize] = dress(year, leaf, summer, [young(kind), turned(kind)], place);
    }
    look.opening = false;
    let gold = year.hard;
    look.dresses[Kind::Ginkgo as usize] = match year.leaf(Leaf::Ginkgo, place) {
        share if share < 16 => Dress::Bare,
        share if place >= GOLD => Dress::Worn { roles: turned(Kind::Ginkgo), kept: share as f64 / 256.0 },
        share => Dress::Worn { roles: young(Kind::Ginkgo), kept: share as f64 / 256.0 },
    };
    look.gold = if place > gold { 1.0 - between(place, gold + 20, gold + 45) } else { 0.0 };
    look.dresses[Kind::Bramble as usize] = match place {
        0..=74 | 335.. => WINTER_BRAMBLE,
        275..=334 => Dress::Turning { from: [G2, G1, HZ, G0, G0], to: turned(Kind::Bramble), done: between(place, 275, 315), kept: 1.0 },
        _ => Dress::Summer,
    };
    let share = year.leaf(Leaf::Apple, place) as f64 / 256.0;
    let falls = year.turns(Leaf::Apple).0;
    look.apple = (share >= 0.06).then_some(if place < opens(Opens::AppleLeaf) + 45 { SPRING_APPLE } else if place < falls + 4 { [G3, G2, G1, G0] } else { AUTUMN_APPLE });
    look.apple_kept = if share >= 1.0 { 1.0 } else { 0.2 + 0.8 * share };
    look.apple_spots = place > falls + 4;
    look.apple_blossom = year.blossom(place) as f64 / 256.0 * hortus::fruit::flowers(garden.fruit.last) as f64 / 1000.0;
    // A drawn apple for every eighty; small and green until August, and then red.
    look.apples = if place < 165 { 0 } else { ((garden.fruit.apples + 79) / 80).clamp(0, 12) as usize };
    look.apple_red = if place < 225 { G4 } else { RD };
    look.thorn_blossom = blossom(Leaf::Blackthorn, year, place);
    look.may_blossom = blossom(Leaf::Hawthorn, year, place);
    look.elder_flower = blossom(Leaf::Elder, year, place);
    look.umbels = if place > opens(Opens::ElderRipe) - 12 && year.leaf(Leaf::Elder, place) > 60 { ((garden.fruit.berries + 299) / 300).clamp(0, 3) as usize } else { 0 };
    look.nuts = (225..300).contains(&place);
    look.haws = !(25..270).contains(&place);
    look.catkins = hump(place, opens(Opens::HazelFlower) - 6, 40, 1) > 0.0;
    look.buds = place < 200 && place > opens(Opens::BeechLeaf) - 5;
    look.berries = !(45..285).contains(&place);
    look.pale_birch = look.dresses[Kind::Birch as usize] == Dress::Summer;
    (look.flora, look.flora_next) = flora(place);
    look.lawn = match place {
        0..=74 | 330.. => Some(changed(&[(FW, G2), (FY, G2), (FP, G2), (FQ, G2)])),
        270..=329 => Some(changed(&[(FP, G3), (FQ, G3)])),
        _ => None,
    };
    let (ferns, nettles) = match place {
        0..=84 | 330.. => ([S3, S2, S1], [S1, S2, S2, AIR]),
        85..=149 => ([G4, G3, G2], [HZ, G1, G2, G3]),
        270..=329 => ([W1, S3, S2], [G0, G1, G2, G4]),
        _ => ([G3, G2, G1], [G0, HZ, G1, G4]),
    };
    (look.ferns, look.nettles) = (ferns, nettles);
    // Leaves on the ground: as many as have left the trees, going by March.
    let tall: Vec<Leaf> = world.plot.plan.trees.iter().map(|tree| tree.kind).filter(|leaf| !leaf.stays()).collect();
    let gone = 1.0 - tall.iter().map(|leaf| year.leaf(*leaf, place) as f64 / 256.0).sum::<f64>() / tall.len().max(1) as f64;
    look.litter = if place > 230 { 0.06 * between(place, 265, 285) + 0.40 * gone * (1.0 - 0.5 * between(place, 330, 366)) } else { 0.2 * (1.0 - between(place, 0, 90)) };
    look.fresh_litter = (230..345).contains(&place);
    look.bees = bees;
    look.thrush = garden.guests.thrush == Where::Hedge;
    look.glow = true;
    look
}

/// A drawing: its colours, what lies open to the weather, and where the things with a name are.
pub struct Picture {
    pub pixels: Vec<Key>,
    /// A letter a pixel: t grass, p gravel, b the onion's earth, a dot for all else.
    pub open: String,
    pub things: Vec<(&'static str, [i32; 4])>,
}

pub fn picture(world: &World, garden: &Garden, look: &Look, quarter: i64) -> Picture {
    let alive = garden.year.as_ref().zip(world.sky.place(garden.day)).map(|(year, place)| wild::of(world, garden, year, place, quarter));
    framed(world, garden, look, alive, Gnome::of(&garden.onion, garden.day, look.night))
}

/// The plot in the summer of the sketch, with the creatures the drawing keeps of its own: what a page shows until the garden
/// has answered.
pub fn still(world: &World, garden: &Garden, night: bool) -> Picture {
    framed(world, garden, &Look::summer(night), None, Gnome::PRIME)
}

fn framed(world: &World, garden: &Garden, look: &Look, alive: Option<wild::Wild>, onion: Gnome) -> Picture {
    let plan = |attempt: i64| Layout { wild: alive.clone(), ..layout(world, garden, attempt) };
    let mut held = compose(&plan(0), look);
    // The same plot whatever the day: the crowding is judged on the summer's drawing, the fullest.
    let summer = Look::summer(false);
    let fits = (0..TRIES).find(|attempt| compose(&layout(world, garden, *attempt), &summer).is_ok());
    if let Some(attempt) = fits.filter(|attempt| *attempt > 0 || held.is_err()) {
        held = compose(&plan(attempt), look);
    }
    let turned = world.plot.plan.turned;
    let Ok(sheet) = held else {
        return Picture { pixels: vec![AIR; (NW * HIGH) as usize], open: ".".repeat((NW * HIGH) as usize), things: Vec::new() };
    };
    let from = |n: i32| if turned { n / NW * NW + NW - 1 - n % NW } else { n };
    let mut pixels: Vec<Key> = (0..NW * HIGH).map(|n| sheet.pixels()[from(n) as usize]).collect();
    let mut open: Vec<u8> = (0..NW * HIGH).map(from).map(|n| {
        let (x, y) = (n % NW, n / NW - TOP);
        let (east, north) = place(x, y);
        let ground = (sheet.first(x)..=sheet.last(x)).contains(&y) && sheet.first(x) < NH && (0.0..PLOT_X).contains(&east) && (0.0..PLOT_Y).contains(&north);
        match () {
            _ if !ground || !sheet.is_open(n as usize) => b'.',
            _ if on_bed(east, north) => b'b',
            _ if on_path(east, north) => b'p',
            _ => b't',
        }
    }).collect();
    // It stands in its corner, turned the same way whichever side the corner is.
    let (left, top) = (if turned { NW - 1 - ONION_X } else { ONION_X } - 6, sheet.last(ONION_X) - ONION.len() as i32);
    let mut held = [NW, HIGH, 0, 0];
    for (x, y, letter) in dots(&SMALL, &onion) {
        let (x, y) = (left + x, top + y);
        if let (Some(key), Some(at)) = (onion_ink(letter), at(x, y)) {
            (pixels[at], open[at]) = (key, b'.');
            held = [held[0].min(x), held[1].min(y + TOP), held[2].max(x + 1), held[3].max(y + TOP + 1)];
        }
    }
    let mut things: Vec<(&'static str, [i32; 4])> = NAMES.iter().zip(1u8..).filter_map(|(name, n)| {
        let [x0, y0, x1, y1] = sheet.box_of(n)?;
        let (y0, y1) = (y0 + TOP, y1 + TOP);
        Some((*name, if turned { [NW - x1, y0, NW - x0, y1] } else { [x0, y0, x1, y1] }))
    }).collect();
    things.push(("onion", held));
    Picture { pixels, open: open.into_iter().map(char::from).collect(), things }
}

fn op_picture(request: &Value) -> Answer {
    let (world, mut garden, quarter) = (protocol::world(request)?, protocol::read(request)?, int(request, "quarter")?);
    if !(0..96).contains(&quarter) {
        return Err(bad("quarter"));
    }
    let bees = garden.bees(&world, quarter as usize).ok_or_else(|| bad("day"))?;
    // Lived up to the quarter asked for, never to the midnight that closes the day.
    garden.until(&world, (quarter as usize + 1).min(95)).ok_or_else(|| bad("day"))?;
    let year = garden.in_year(&world).ok_or_else(|| bad("day"))?;
    garden.year = Some(year.clone());
    let place = world.sky.place(garden.day).ok_or_else(|| bad("day"))?;
    let night = flag(request, "night")?;
    let made = picture(&world, &garden, &look(&world, &garden, &year, place, bees, night), quarter);
    let palette = PALETTE.iter().map(|(day, dark)| Value::Int(i64::from(if night { *dark } else { *day }))).collect();
    let things = made.things.iter().map(|(name, held)| {
        Value::Arr(std::iter::once(s(name)).chain(held.iter().map(|n| Value::Int(i64::from(*n)))).collect())
    }).collect();
    Ok(obj(vec![
        (String::from("open"), Value::Str(made.open)),
        (String::from("palette"), Value::Arr(palette)),
        (String::from("pixels"), Value::Str(allium::ocj::hex(&made.pixels))),
        (String::from("things"), Value::Arr(things)),
        (String::from("turned"), Value::Bool(world.plot.plan.turned)),
        (String::from("wide"), Value::Int(i64::from(NW))),
    ]))
}

/// Answer one request: a picture or the section of the ground here, anything else by the engine.
pub fn call(data: &[u8]) -> Vec<u8> {
    if data.len() > protocol::MAX_BYTES {
        return hortus::call(data);
    }
    match allium::ocj::parse(data, false) {
        Ok(request) if matches!(request.get("op"), Some(Value::Str(op)) if op == "picture") => said(op_picture(&request)),
        Ok(request) if matches!(request.get("op"), Some(Value::Str(op)) if op == "section") => said(crate::below::op(&request)),
        Ok(request) if matches!(request.get("op"), Some(Value::Str(op)) if op == "window") => said(crate::window::op(&request)),
        Ok(request) if matches!(request.get("op"), Some(Value::Str(op)) if op == "tree") => said(crate::below::op_tree(&request)),
        _ => hortus::call(data),
    }
}
