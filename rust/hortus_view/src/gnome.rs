//! The onion as it is on a day, and the beetle at its hour.
//!
//! The onion is the drawing every page has, dot for dot, when its nine leaves are up and its bulb is whole. Its year does the
//! rest: the hat is as high as its leaves are many, goes to straw and leans when they lie down, the bulb is as wide as it is
//! full, and in a year of flowers a stem goes up through the hat. The beetle lives outside the garden's reckoning: nothing
//! meets it, and all it does is true of the moment it is drawn at.

use hortus::garden::{Garden, World};
use hortus::onion::{Onion, Phase, LEAVES, WHOLE};
use hortus::sky::Sky;

use crate::pencil::hash;
use crate::today::misty;

/// How the onion looks; shares from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gnome {
    /// How high its hat is, of the highest; how much of it is straw; how far it leans.
    pub hat: f64,
    pub straw: f64,
    pub leans: f64,
    pub bulb: f64,
    /// The stem of its flowers, of its whole height, and whether they are open.
    pub stem: f64,
    pub open: bool,
    /// Its flowers have gone to seed.
    pub seeds: bool,
    pub asleep: bool,
}

impl Gnome {
    /// In its prime: nine leaves and a whole bulb.
    pub const PRIME: Gnome = Gnome { hat: 1.0, straw: 0.0, leans: 0.0, bulb: 1.0, stem: 0.0, open: false, seeds: false, asleep: false };

    pub fn of(one: &Onion, day: i64, night: bool) -> Gnome {
        let up = 0.4 + 0.6 * one.leaves as f64 / LEAVES as f64;
        let (hat, straw, leans) = match one.phase {
            Phase::Leaf | Phase::Fills => (up, 0.0, 0.0),
            // Three weeks on the ground, from green to straw.
            Phase::Dries => {
                let gone = ((day - one.since) as f64 / 18.0).clamp(0.1, 1.0);
                (1.0 - 0.45 * gone, gone, gone)
            }
            Phase::Rests => (0.4, 1.0, 1.0),
            Phase::Winter => (up, 0.45, 0.35),
        };
        // It goes up with the warmth of the days it fills in, and stands until its leaves are gone.
        let stem = match one.phase {
            _ if one.flowers == 0 => 0.0,
            Phase::Fills => (0.25 + one.warm as f64 / 2200.0).min(1.0),
            _ => 1.0,
        };
        Gnome {
            hat, straw, leans, stem, bulb: one.bulb as f64 / WHOLE as f64,
            open: one.flowers == 2 && one.phase == Phase::Fills, seeds: one.flowers == 2 && one.phase == Phase::Dries, asleep: night || one.phase == Phase::Winter,
        }
    }
}

/// One drawing of it: its rows with its eyes open and closed, the row of its brim, the columns that go from each side as the bulb
/// is emptier, the letters of its hat from light to dark, of its line, and the measure of its stem and flowers.
pub struct Form {
    pub awake: &'static [&'static str],
    pub asleep: &'static [&'static str],
    pub brim: usize,
    pub sides: &'static [(usize, usize)],
    pub hat: &'static [u8],
    pub beard: &'static [u8],
    pub line: u8,
    /// The column of its stem, how high it goes over the brim, how wide it is, and the half width of the ball.
    pub stem: (i32, i32, i32, i32),
}

/// The letters its year adds: straw for each tone of the hat, the stem light and dark, the flowers from light to dark, their hearts.
pub const STRAW: [u8; 3] = *b"123";
pub const STEM: [u8; 2] = *b"45";
pub const BLOOM: [u8; 3] = *b"678";
pub const HEART: u8 = b'9';

/// Its dots from the top left of the drawing in its prime, a letter each; what is over the top has a negative row.
pub fn dots(form: &Form, one: &Gnome) -> Vec<(i32, i32, u8)> {
    let rows = if one.asleep { form.asleep } else { form.awake };
    let wide = rows.iter().map(|row| row.len()).max().unwrap_or(0);
    let gone = ((1.0 - one.bulb) * 2.0 * form.sides.len() as f64).round() as usize;
    let dropped: Vec<usize> = form.sides.iter().take(gone).flat_map(|(left, right)| [*left, *right]).collect();
    let kept: Vec<usize> = (0..wide).filter(|x| !dropped.contains(x)).collect();
    let left = gone.min(form.sides.len()) as i32;
    let high = ((form.brim as f64 * one.hat).round() as usize).max(3);
    let mut held = std::collections::BTreeMap::<(i32, i32), u8>::new();
    stem(form, one, &mut held);
    let mut hat = std::collections::BTreeSet::new();
    for y in 0..high + rows.len() - form.brim {
        let source = if y < high { y * form.brim / high } else { y - high + form.brim };
        // It gives way from its brim up, the more so the higher; a short one does not reach as far aside.
        let up = if y < high { 1.0 - (y as f64 + 0.5) / high as f64 } else { 0.0 };
        let aside = (form.brim as f64 * (one.leans * up * up * 0.3 - (1.0 - one.leans) * (1.0 - one.hat) * up * 0.6)).round() as i32;
        for (at, x) in kept.iter().enumerate() {
            let Some(letter) = rows[source].as_bytes().get(*x).copied().filter(|ink| *ink != b'.') else { continue };
            let dry = form.hat.iter().position(|ink| *ink == letter).filter(|_| hash(*x as i32, source as i32, 41) < one.straw);
            let here = (at as i32 + left + aside, (y + form.brim - high) as i32);
            held.insert(here, dry.map_or(letter, |n| STRAW[n]));
            hat.insert(here);
        }
    }
    // A row that went took a piece of the line with it: the hat has its line again.
    let mended = |y: i32, ink: &u8| if y < form.brim as i32 { form.hat.contains(ink) || STRAW.contains(ink) } else { gone > 0 && !form.beard.contains(ink) };
    let open: Vec<(i32, i32)> = held.iter().filter(|(at, ink)| hat.contains(*at) && mended(at.1, ink))
        .filter(|((x, y), _)| [(1, 0), (-1, 0), (0, -1)].iter().any(|(i, j)| !hat.contains(&(x + i, y + j)))).map(|(at, _)| *at).collect();
    open.into_iter().for_each(|at| { held.insert(at, form.line); });
    held.into_iter().map(|((x, y), ink)| (x, y, ink)).collect()
}

fn stem(form: &Form, one: &Gnome, held: &mut std::collections::BTreeMap<(i32, i32), u8>) {
    if one.stem <= 0.0 {
        return;
    }
    let (column, high, wide, half) = form.stem;
    let (foot, up) = (form.brim as i32 - 1, (f64::from(high) * one.stem) as i32);
    let at = |k: i32| column + (f64::from(k) / f64::from(high) * 2.6).sin().round() as i32 + (one.leans * f64::from(k * k) / f64::from(high * 4)) as i32;
    for k in 0..up {
        for i in 0..wide {
            held.insert((at(k) + i, foot - k), if one.straw > 0.7 { STRAW[1] } else { STEM[usize::from(i * 2 >= wide.max(2))] });
        }
    }
    let (cx, cy) = (at(up) + wide / 2, foot - up);
    if !one.open && !one.seeds {
        // Shut in its papery hood, pointed.
        let long = (half * 2 / 3).max(1);
        for j in -long..=long {
            let r = if j < 0 { (long + j) / 2 } else { (long - j).min(long / 2) };
            (-r..=r).for_each(|i| { held.insert((cx + i, cy + j), BLOOM[usize::from(i > 0) + usize::from(j > 0)]); });
        }
        return;
    }
    let reach = f64::from(half) + 0.35;
    for j in -half..=half {
        for i in -half..=half {
            let far = f64::from(i * i + j * j).sqrt();
            let own = hash(i + 40, j + 40, 77);
            // A ball of many small stars: thin at its edge, and its hearts showing.
            if far <= reach && (far < reach * 0.55 || own < 0.72) {
                let lit = f64::from(i) + 1.4 * f64::from(j) < f64::from(half) * 0.2;
                let ink = if one.seeds { STRAW[usize::from(own < 0.6)] } else if own < 0.16 { HEART } else { BLOOM[if own > 0.8 { 0 } else { 1 } + usize::from(!lit)] };
                held.insert((cx + i, cy + j), ink);
            }
        }
    }
}

/// What the beetle is at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Beetle {
    /// Its ball goes before it, along the path; whether it comes back to the gate.
    Rolls(bool),
    /// It stops where it is: it rains, or it is too cold to move, or dark and cloudy.
    Waits(bool),
    /// On its ball, turning, by night under the stars.
    Looks,
    /// Under the ground with it, until the earth is warm.
    Below,
}

/// Where it sets out, and how far it goes in a quarter of an hour, in metres along the path.
const OUT: f64 = 5.2;
const STEP: f64 = 0.065;
const END: f64 = 7.2;

/// Earth too cold for it, at ten centimetres, in 256ths of a tenth of a degree.
const COLD: i64 = 80 * 256;

/// Whether it rolls in a quarter of a day: in the light, dry, and warm enough to walk.
fn walks(sky: &Sky, day: i64, quarter: usize) -> Option<bool> {
    let now = sky.day(day)?;
    let (rise, set) = Sky::sun_up(&now);
    let minute = quarter as i64 * 15;
    Some((rise + 60..set).contains(&minute) && sky.showers(&now)[quarter] == 0 && sky.warmth(&now, minute, &sky.day((day - 1).max(0))?, &sky.day(day + 1)?) >= 100)
}

/// How far along the path it is at a quarter of a day, and whether it has turned back: as far as leaves it the time to be
/// at the gate again when it can walk no more.
fn along(sky: &Sky, day: i64, quarter: usize) -> Option<(f64, bool)> {
    let went = (0..96).map(|n| walks(sky, day, n)).collect::<Option<Vec<bool>>>()?;
    let count = |until: usize| went[..until].iter().filter(|walked| **walked).count();
    let (gone, all) = (count(quarter), count(96));
    Some(((OUT + gone.min(all - gone) as f64 * STEP).min(END), gone * 2 >= all))
}

/// What it does now, and where on the path.
pub fn beetle(world: &World, garden: &Garden, quarter: i64) -> Option<(Beetle, f64)> {
    let warm = garden.ground.cells[world.plot.beds[world.plot.onion]].warm[1];
    if warm < COLD {
        return Some((Beetle::Below, OUT));
    }
    let (sky, day) = (&world.sky, garden.day);
    let (now, (at, back)) = (sky.day(day)?, along(sky, day, quarter as usize)?);
    let falls = sky.showers(&now)[quarter as usize];
    let stars = hortus::guests::night(&now, quarter * 15) && now.cloud < 40 && falls == 0 && !misty(&now, quarter * 15, falls);
    let does = if walks(sky, day, quarter as usize)? { Beetle::Rolls(back) } else if stars { Beetle::Looks } else { Beetle::Waits(back) };
    Some((does, at))
}
