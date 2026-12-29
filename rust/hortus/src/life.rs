//! The first life of the plot: grass, moss, earthworms, a pair of blackbirds
//! and a pair of crows, and what each does to the others.
//!
//! Nothing here is a scene written beforehand. Rain lifts the worms, worms at
//! the surface bring the blackbird down, a downpour sends it into the hedge, a
//! crow on the lawn sends it off, and what a bird eats is gone from the square
//! where it ate. Plants move once a day, worms once an hour, birds once a
//! quarter of an hour.
//!
//! Figures with a source: the lawn's use of water (FAO-56), growth by light
//! caught (Monteith 1977), some thirteen earthworms a square metre (Darwin
//! 1881), a grown blackbird living the year in 65 of 100 (BTO), a crow in 52,
//! lawns browning four to six weeks without lasting harm. The rest is estimated.

use alloc::vec::Vec;

use allium::rng;

use crate::fruit::{self, Fruit};
use crate::ground::{self, Air, Ground};
use crate::plot::{Kind, Plot, CELLS, WIDE};
use crate::sky::{self, ONE};

const DOMAIN: &str = "world.garden.life";

/// The day's chances: each is addressed by who asks, where and when, so no draw ever moves another.
pub struct Chance(u64);

impl Chance {
    pub fn of(seed: &[u8; 32], day: i64) -> Chance {
        Chance(rng::first_word(&rng::key(seed, DOMAIN, &[day as u64])))
    }

    /// A number from 0 to 65535.
    pub fn at(&self, lane: u64, who: usize, when: usize) -> i64 {
        (rng::noise(self.0, lane << 40 | (who as u64) << 16 | when as u64) >> 48) as i64
    }

    pub fn below(&self, most: i64, lane: u64, who: usize, when: usize) -> i64 {
        self.at(lane, who, when) * most >> 16
    }
}

const WORM_DIES: u64 = 1;
const WORM_BORN: u64 = 2;
const WORM_MOVES: u64 = 3;
const WORM_RISES: u64 = 4;
const BIRD_COMES: u64 = 10;
const BIRD_GOES: u64 = 11;
const BIRD_STEPS: u64 = 12;
const BIRD_TAKES: u64 = 13;
const BIRD_DIES: u64 = 14;
const BIRD_HEIR: u64 = 15;
const BIRD_PLACE: u64 = 16;
const BIRD_FRUIT: u64 = 17;
const BIRD_GENES: u64 = 18;

/// What grows and crawls on one square.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Turf {
    /// Standing grass, in sixteenths of a gram of dry matter a square metre.
    pub grass: i64,
    /// How green it is, Q16: a dry lawn sleeps, brown, and wakes.
    pub green: i64,
    /// What moss covers, Q16.
    pub moss: i64,
    /// Fallen leaves and clippings, as the grass is counted.
    pub litter: i64,
    pub worms: i64,
    pub young: i64,
}

impl Turf {
    /// How high the grass stands, in millimetres.
    pub fn height(&self) -> i64 {
        let grams = self.grass / 16;
        grams * (160 + grams) / 400
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    Away,
    /// In the hedge, out of the rain or out of sight.
    Hedge,
    Ground(usize),
}

pub const BLACKBIRD: usize = 0;
pub const CROW: usize = 2;
pub const BIRDS: usize = 4;

/// One bird, known by its own number for as long as it lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bird {
    pub number: i64,
    /// 0 to 1000: what it has eaten lately, here or elsewhere.
    pub fed: i64,
    /// 0 to 1000: how used it is to the onion's stake.
    pub knows: i64,
    /// The day an heir takes the place, or 0 while the bird lives.
    pub gone: i64,
    pub place: Where,
    /// Two copies of the gene of boldness, 0 or 1 each, one from each parent: how soon it is used to a new thing.
    pub bold: [i64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deed {
    Came,
    Took,
    Sheltered,
    Fled,
    Left,
    Died,
    Heir,
    Mown,
    Flew,
    Landed,
    TookQueen,
    KilledQueen,
    GaveUp,
    Sealed,
    Ended,
    Fell,
    Scythed,
    /// A plant came into leaf, flower or fruit.
    Opened,
    /// The frost took some of the apple's blossom.
    Nipped,
    /// The last petal is down: apples have set, or hardly one.
    Set,
    Barren,
    /// A bird at a fallen apple, a bird at the elder's berries.
    Pecked,
    Berried,
    /// Something came up that nobody planted.
    Arrived,
    /// Bees began a nest.
    Nested,
    /// Mushrooms came up.
    Fruited,
    /// The hedgehog went to its winter's sleep, or came out of it.
    Slept,
    Woke,
    /// The thrush broke a snail on her stone.
    Smashed,
    /// The onion put up the stem of its flowers; its leaves lay down.
    Rose,
    Laid,
}

/// Something that happened: when in the day, who, what, and on which square.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub minute: i64,
    pub who: usize,
    pub deed: Deed,
    pub cell: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Life {
    pub turf: Vec<Turf>,
    pub birds: [Bird; BIRDS],
    pub next: i64,
}

/// A copy of the gene of boldness as the birds around have it: four in ten are of the bold kind.
fn around(chance: &Chance, who: usize, copy: usize) -> i64 {
    i64::from(chance.at(BIRD_GENES, who, 100 + copy) < 26000)
}

fn grassy(kind: Kind) -> bool {
    matches!(kind, Kind::Border | Kind::Lawn | Kind::Uncut | Kind::HedgeFoot)
}

fn soft(kind: Kind) -> bool {
    kind != Kind::Path
}

/// Moves `held` a part of the way to `goal`.
fn towards(held: i64, goal: i64, part: i64) -> i64 {
    held + (goal - held) / part
}

fn apart(a: usize, b: usize) -> i64 {
    let (x, y) = ((a % WIDE).abs_diff(b % WIDE), (a / WIDE).abs_diff(b / WIDE));
    x.max(y) as i64
}

/// The worms of a square that are out at this hour: by night when the soil is mild and moist, by day when rain floods them out.
pub fn risen(turf: &Turf, one: &ground::Cell, kind: Kind, night: bool, rain: i64, chance: i64) -> i64 {
    if turf.worms == 0 || one.snow > 2000 || one.warm[0] < 20 * 256 || ground::moisture(kind, one, 0) < ONE / 2 {
        return 0;
    }
    let share = if rain >= 5 { 300 } else if night { 220 } else if ground::moisture(kind, one, 0) > ONE * 9 / 10 { 45 } else { 6 };
    (turf.worms * share * 64 + chance) >> 16
}

impl Life {
    pub fn opened(plot: &Plot, seed: &[u8; 32]) -> Life {
        let chance = Chance::of(seed, 0);
        let turf = plot.kind.iter().enumerate().map(|(cell, kind)| {
            let grass = match kind {
                Kind::Lawn => 80,
                Kind::Border => 140,
                Kind::Uncut => 220,
                Kind::HedgeFoot => 90,
                _ => 0,
            };
            Turf {
                grass: grass * 16,
                green: ONE,
                moss: if *kind == Kind::Lawn { chance.below(ONE / 5, WORM_MOVES, cell, 0) } else { 0 },
                litter: if soft(*kind) { 40 * 16 } else { 0 },
                worms: if soft(*kind) { chance.below(3, WORM_BORN, cell, 0) } else { 0 },
                young: 0,
            }
        }).collect();
        let bird = |number: i64| Bird { number, fed: 700, knows: 0, gone: 0, place: Where::Away, bold: [0, 1].map(|copy| around(&chance, number as usize, copy)) };
        Life { turf, birds: [bird(1), bird(2), bird(3), bird(4)], next: 5 }
    }

    /// The day opens: who died in the night, who takes the place.
    pub fn dawn(&mut self, day: i64, chance: &Chance, events: &mut Vec<Event>) {
        for who in 0..BIRDS {
            let mate = self.birds[who ^ 1].bold;
            let bird = &mut self.birds[who];
            bird.place = Where::Away;
            if bird.gone > 0 {
                if day >= bird.gone {
                    // As often as not a young one of the pair, with a copy from each; else one from around.
                    let of = |copy: usize| chance.below(2, BIRD_GENES, who, copy) as usize;
                    let bold = if of(0) == 0 { [bird.bold[of(1)], mate[of(2)]] } else { [3, 4].map(|copy| around(chance, who, copy)) };
                    *bird = Bird { number: self.next, fed: 600, knows: 0, gone: 0, place: Where::Away, bold };
                    self.next += 1;
                    events.push(Event { minute: 0, who, deed: Deed::Heir, cell: 0 });
                }
                continue;
            }
            // Out of a hundred thousand a night: 65 blackbirds in a hundred see the year out, 52 crows; hunger trebles it.
            let odds = if who < CROW { 118 } else { 179 } * if bird.fed < 150 { 3 } else { 1 };
            if (chance.at(BIRD_DIES, who, 0) * 65536 + chance.at(BIRD_DIES, who, 1)) / 42950 < odds {
                bird.gone = day + 7 + chance.below(40, BIRD_HEIR, who, 0);
                events.push(Event { minute: 0, who, deed: Deed::Died, cell: 0 });
            }
        }
    }

    /// A quarter of an hour of the birds' day; `feast` is what else than worms and fruit lies on the ground.
    #[allow(clippy::too_many_arguments)]
    pub fn quarter(&mut self, plot: &Plot, ground: &Ground, air: &Air, chance: &Chance, quarter: usize, feast: i64, fruit: &mut Fruit, events: &mut Vec<Event>) {
        let minute = quarter as i64 * 15;
        let (rise, set) = sky::Sky::sun_up(air.now);
        let up = minute >= rise - 30 && minute < set + 20;
        let falls = air.quarters[quarter];
        let night = minute < rise - 30 || minute > set + 20;
        let stake = plot.beds[plot.onion];
        let foot = fruit::foot(plot);
        for who in 0..BIRDS {
            if self.birds[who].gone > 0 {
                continue;
            }
            let crow = who >= CROW;
            let say = |deed, cell| Event { minute, who, deed, cell };
            let mut bird = self.birds[who];
            if !up {
                if bird.place != Where::Away {
                    events.push(say(Deed::Left, 0));
                    bird.place = Where::Away;
                }
                self.birds[who] = bird;
                continue;
            }
            // The day costs more in the cold; the rest of its ground feeds it about what it needs.
            let cold = (100 - air.now.mean).clamp(0, 200) / 40;
            bird.fed = (bird.fed - 6 - cold).max(0);
            match bird.place {
                Where::Away => {
                    bird.fed = (bird.fed + chance.below(2 * (6 + cold) + 4, BIRD_TAKES, who, quarter)).min(1000);
                    let out = self.offered(plot, ground, night, falls, chance, quarter / 4) + feast + fruit.feast();
                    let hunger = 1300 - bird.fed;
                    let rate = if crow { 3 } else { 9 };
                    let odds = (rate * hunger * (20 + out.min(60)) / 40).min(20000) / if falls >= 8 { 6 } else { 1 };
                    if chance.at(BIRD_COMES, who, quarter) < odds {
                        let taste = chance.at(BIRD_FRUIT, who, quarter);
                        let cell = if fruit.fallen > 0 && taste < 26000 && apart(foot, stake) > shy(who, bird.knows) {
                            Some(foot)
                        } else {
                            self.lands(plot, chance, who, quarter, stake, bird.knows)
                        };
                        if !crow && fruit.berries > 0 && taste > 45000 {
                            // It eats in the elder and stays in the leaves.
                            fruit.berries -= fruit.berries.min(8);
                            bird.fed = (bird.fed + 80).min(1000);
                            bird.place = Where::Hedge;
                            events.push(say(Deed::Berried, crate::insects::elder(plot)));
                        } else if let Some(cell) = cell {
                            bird.place = Where::Ground(cell);
                            events.push(say(Deed::Came, cell));
                        }
                    }
                }
                Where::Hedge => {
                    if falls < 4 {
                        let left = chance.at(BIRD_GOES, who, quarter) < 26000;
                        bird.place = match self.lands(plot, chance, who, quarter, stake, bird.knows) {
                            Some(cell) if !left => Where::Ground(cell),
                            _ => Where::Away,
                        };
                        if bird.place == Where::Away {
                            events.push(say(Deed::Left, 0));
                        }
                    }
                }
                Where::Ground(cell) => {
                    let near = |other: usize, reach: i64| matches!(self.birds[other].place, Where::Ground(there) if apart(there, cell) <= reach);
                    if falls >= 8 {
                        bird.place = if crow { Where::Away } else { Where::Hedge };
                        events.push(say(if crow { Deed::Left } else { Deed::Sheltered }, cell));
                    } else if !crow && (CROW..BIRDS).any(|other| near(other, 5)) {
                        bird.place = Where::Hedge;
                        events.push(say(Deed::Fled, cell));
                    } else {
                        // It works its way over the grass and takes what is out within its reach.
                        for turn in 0..3 {
                            let here = match bird.place { Where::Ground(here) => here, _ => cell };
                            let there = step(plot, here, chance.at(BIRD_STEPS, who, quarter * 4 + turn));
                            if apart(there, stake) <= shy(who, bird.knows) {
                                continue;
                            }
                            bird.place = Where::Ground(there);
                            let out = risen(&self.turf[there], &ground.cells[there], plot.kind[there], night, falls, chance.at(WORM_RISES, there, quarter / 4));
                            let sees = if self.turf[there].height() > 150 { 6000 } else { 30000 };
                            if out > 0 && chance.at(BIRD_TAKES, who, 1000 + quarter * 4 + turn) < sees {
                                self.turf[there].worms -= 1;
                                bird.fed = (bird.fed + if crow { 45 } else { 110 }).min(1000);
                                events.push(say(Deed::Took, there));
                            }
                        }
                        if let Where::Ground(here) = bird.place {
                            if fruit.fallen > 0 && apart(here, foot) <= 2 && chance.at(BIRD_FRUIT, who, 1000 + quarter) < 45000 {
                                fruit.fallen -= fruit.fallen.min(3);
                                bird.fed = (bird.fed + if crow { 35 } else { 60 }).min(1000);
                                events.push(say(Deed::Pecked, foot));
                            }
                        }
                        // The stake at its name is a new thing only for so long; seen from the lawn, it wears off, fast then slowly.
                        bird.knows += ((1000 - bird.knows) * [12, 16, 22][(bird.bold[0] + bird.bold[1]).clamp(0, 2) as usize] + chance.at(BIRD_STEPS, who, 1000 + quarter)) >> 16;
                        let leaves = 5000 + bird.fed * 16;
                        if chance.at(BIRD_GOES, who, quarter) < leaves {
                            events.push(say(Deed::Left, 0));
                            bird.place = Where::Away;
                        }
                    }
                }
            }
            self.birds[who] = bird;
        }
    }

    /// How many worms are out on the open grass, seen from above.
    fn offered(&self, plot: &Plot, ground: &Ground, night: bool, falls: i64, chance: &Chance, hour: usize) -> i64 {
        (0..CELLS).filter(|cell| plot.kind[*cell] == Kind::Lawn)
            .map(|cell| risen(&self.turf[cell], &ground.cells[cell], plot.kind[cell], night, falls, chance.at(WORM_RISES, cell, hour)))
            .sum()
    }

    fn lands(&self, plot: &Plot, chance: &Chance, who: usize, quarter: usize, stake: usize, knows: i64) -> Option<usize> {
        (0..8).map(|turn| chance.below(CELLS as i64, BIRD_PLACE, who, quarter * 8 + turn) as usize)
            .find(|cell| plot.kind[*cell] == Kind::Lawn && apart(*cell, stake) > shy(who, knows))
    }

    /// The day is over for what grows and crawls.
    pub fn dusk(&mut self, plot: &Plot, ground: &Ground, air: &Air, chance: &Chance) {
        let now = air.now;
        // Light that reaches the ground, in hundredths of a megajoule a square metre: a quarter of the sun's above the air by a dark day, three quarters by a clear one.
        let light = now.power * 245 / 100 * (now.daylight + 2 * now.sun) / (4 * now.daylight.max(1));
        let mut before: Vec<i64> = Vec::with_capacity(CELLS);
        for (cell, turf) in self.turf.iter_mut().enumerate() {
            let (kind, one) = (plot.kind[cell], &ground.cells[cell]);
            let warm = one.warm[1] / 256;
            before.push(turf.worms);
            if grassy(kind) {
                grow(turf, kind, one, light * air.share[cell] >> 16, warm, air.crowned[cell]);
            }
            crawl(turf, kind, one, warm, chance, cell);
        }
        for (cell, worms) in before.iter().enumerate() {
            // One worm in some four hundred nights changes square.
            if *worms > 0 && self.turf[cell].worms > 0 && chance.at(WORM_MOVES, cell, 1) < 160 * worms {
                let there = step(plot, cell, chance.at(WORM_MOVES, cell, 2));
                self.turf[cell].worms -= 1;
                self.turf[there].worms += 1;
            }
        }
    }

    /// Whoever kept the garden before keeps cutting the lawn, in dry weather, and the long grass once, when summer ends:
    /// he comes at `MOWS`, a quarter of the day.
    pub fn mow(&mut self, plot: &Plot, air: &Air, place: i64, events: &mut Vec<Event>) {
        if air.now.wet {
            return;
        }
        for (kind, high, low, open, deed) in [
            (Kind::Lawn, 85, 62, (80..310).contains(&place), Deed::Mown),
            (Kind::Uncut, 200, 90, (258..300).contains(&place), Deed::Scythed),
        ] {
            let cells: Vec<usize> = (0..CELLS).filter(|cell| plot.kind[*cell] == kind).collect();
            let mean = cells.iter().map(|cell| self.turf[*cell].height()).sum::<i64>() / cells.len().max(1) as i64;
            if open && mean > high {
                for cell in &cells {
                    let turf = &mut self.turf[*cell];
                    let cut = (turf.grass - low * 16).max(0);
                    turf.grass -= cut;
                    turf.litter += cut / 2;
                }
                events.push(Event { minute: MOWS as i64 * 15, who: BIRDS, deed, cell: cells[0] });
            }
        }
    }
}

/// Three in the afternoon.
pub const MOWS: usize = 60;

/// How near the onion's stake a bird dares to go, in squares: a crow keeps well away from a new thing.
pub fn shy(who: usize, knows: i64) -> i64 {
    if who >= CROW { 2 + (1000 - knows) * 8 / 1000 } else { (1000 - knows) * 2 / 1000 }
}

/// A square beside `cell` that is not gravel nor hedge, by a draw; itself when there is none that way.
pub fn step(plot: &Plot, cell: usize, draw: i64) -> usize {
    let (dx, dy) = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)][(draw & 7) as usize];
    let (x, y) = ((cell % WIDE) as i64 + dx, (cell / WIDE) as i64 + dy);
    if x < 0 || y < 0 || x >= WIDE as i64 || y >= (CELLS / WIDE) as i64 {
        return cell;
    }
    let there = y as usize * WIDE + x as usize;
    if matches!(plot.kind[there], Kind::Lawn | Kind::Uncut | Kind::HedgeFoot) { there } else { cell }
}

fn grow(turf: &mut Turf, kind: Kind, one: &ground::Cell, light: i64, warm: i64, crowned: i64) {
    let deep = ground::moisture(kind, one, 1).min(ONE);
    let top = ground::moisture(kind, one, 0).min(ONE);
    let wet = (deep * 3 + top) / 4;
    // Full use of the light down to six tenths of the water gone, then less.
    let eases = (wet * 5 / 2).min(ONE);
    let mild = ((warm - 40).clamp(0, 120) * ONE / 120).min((320 - warm).clamp(0, 60) * ONE / 60);
    let covers = (turf.grass / 16 * ONE / 110).min(ONE * 9 / 10) * turf.green >> 16;
    // One gram of leaf for each megajoule caught; the tall grass shades itself and slows.
    let crowd = ONE - (turf.grass * ONE / (16 * 520)).min(ONE);
    let made = ((light * covers >> 16) * eases >> 16) * mild / 100 * 16 >> 16;
    turf.grass += made * crowd >> 16;
    // It sleeps when it stays dry, and wakes in ten days or so of water and mild weather.
    turf.green = if eases < ONE / 3 { towards(turf.green, ONE / 8, 12) } else if warm > 50 { towards(turf.green, ONE, 9) } else { towards(turf.green, ONE * 3 / 4, 40) };
    // Leaves die and fall, faster in the cold months' damp and when the grass sleeps.
    let dies = turf.grass / if warm < 50 { 420 } else if turf.green < ONE / 2 { 90 } else if turf.grass > 16 * 260 { 70 } else { 160 };
    let kept = turf.grass.min(16 * 30);
    let dies = dies.min(turf.grass - kept);
    turf.grass -= dies;
    turf.litter += dies + crowned / 24;
    // Moss gains where it is damp and dim and the grass is thin, and loses where the sun dries it.
    let damp = top > ONE * 7 / 10;
    let room = (ONE - turf.moss) * (ONE - covers + ONE / 10) >> 16;
    turf.moss += if damp && warm > 10 { room / if crowned > 60 { 260 } else { 700 } } else if top < ONE / 4 { -turf.moss / 200 } else { -turf.moss / 1200 };
    turf.moss = turf.moss.clamp(0, ONE);
}

fn crawl(turf: &mut Turf, kind: Kind, one: &ground::Cell, warm: i64, chance: &Chance, cell: usize) {
    if !soft(kind) {
        return;
    }
    let wet = ground::moisture(kind, one, 1);
    let busy = warm > 40 && warm < 200 && wet > ONE / 3;
    // Mould and frost take the litter slowly wherever it is damp; worms pull it down faster.
    let rots = if warm > 0 && wet > ONE / 6 { (warm + 40) / 12 } else { 0 };
    let eaten = if busy { 9 * turf.worms } else { 0 };
    turf.litter -= turf.litter * (rots + eaten).min(2600) / 2600;
    // One in three years by age, more when the soil dries to dust or freezes deep.
    let odds = if wet < ONE / 12 { 130 } else if one.warm[1] < -10 * 256 { 200 } else { 55 };
    if turf.worms > 0 && chance.at(WORM_DIES, cell, 0) < odds * turf.worms {
        turf.worms -= 1;
    }
    let crowd = 4 + turf.worms + turf.young;
    if busy && turf.worms > 0 && chance.at(WORM_BORN, cell, 1) < 1900 * turf.worms.min(3) * turf.litter.min(1600) / 1600 * 4 / (crowd * crowd / 4) {
        turf.young += 1;
    }
    if busy && turf.young > 0 && chance.at(WORM_BORN, cell, 2) < 400 * turf.young {
        turf.young -= 1;
        turf.worms += 1;
    }
    if turf.young > 0 && chance.at(WORM_DIES, cell, 3) < 130 * turf.young {
        turf.young -= 1;
    }
}
