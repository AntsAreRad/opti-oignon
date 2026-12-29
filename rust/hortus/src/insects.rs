//! The small ones: black garden ants, the elder's aphids and the ladybirds,
//! and what they do to each other.
//!
//! A colony is a queen, her brood, her workers and what they have stored. On a
//! warm still afternoon after rain the winged ones fly, and queens come down on
//! the plot to dig: a bird may take one, the workers of an old nest may find
//! her, she may give up, and a downpour that clears the lawn may save her. Each
//! of those is a chance at every quarter of an hour, never a scene.
//!
//! With a source: flights above 13 degrees and below 6.3 metres a second, on
//! days warmer than the one before (Hart 2018); some six weeks from egg to
//! worker at 24.5 degrees, on the queen's own reserves; four to seven thousand
//! workers in a grown nest; the trail (Beekman, Sumpter and Ratnieks 2001);
//! ladybirds kept off by the ants (Bucher 2026); the aphids' summer fall when
//! they leave the elder (Karley 2004). The rest is estimated.

use alloc::vec::Vec;

use crate::ground::{Air, Ground};
use crate::life::{Bird, Chance, Deed, Event, Where, BIRDS, CROW};
use crate::plot::{Kind, Plot, CELLS, WIDE};
use crate::sky::{self, ONE};

pub const COLONIES: usize = 12;
pub const STAGES: usize = 16;
/// Who an event is of, after the birds and the gardener.
pub const ANTS: usize = 5;
pub const QUEEN: usize = 6;
pub const APHIDS: usize = 7;
/// Tenths of a degree times days, over 12 degrees, from the egg to the worker.
const RAISED: i64 = 5250;
const DIGS: i64 = 3;

const NEST_PLACE: u64 = 20;
const NEST_DIES: u64 = 21;
const QUEEN_COMES: u64 = 22;
const QUEEN_PLACE: u64 = 23;
const QUEEN_STOPS: u64 = 24;
const QUEEN_BIRD: u64 = 25;
const QUEEN_FOUND: u64 = 26;
const LADYBIRD: u64 = 27;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Colony {
    /// Its square, plus one; nothing lives in a place of zero.
    pub place: i64,
    /// Days since the queen sealed her chamber; once she is dead, minus two for a nest that showed and minus one for one
    /// nobody saw.
    pub queen: i64,
    pub workers: i64,
    /// The winged ones waiting for their day.
    pub winged: i64,
    /// Its stores, in sixteenths of what a worker brings home in a good hour.
    pub food: i64,
    /// Ants on the trail to the elder, Q8.
    pub trail: i64,
    /// How far the brood is into its present stage, Q16.
    pub grown: i64,
    pub brood: [i64; STAGES],
}

impl Colony {
    pub fn cell(&self) -> usize {
        (self.place - 1).max(0) as usize
    }

    /// How far its workers go, in squares.
    pub fn reach(&self) -> i64 {
        if self.workers < 20 { 1 } else { 3 + crate::light::root(self.workers) / 5 }
    }

    /// Its ants above ground at an hour of `falls` tenths of a millimetre: none in the cold or under a shower, three in
    /// ten at the most. The face of the earth is cooler than its day before the sun, and warmer in the afternoon.
    fn out(&self, ground: &Ground, air: &Air, hour: usize, falls: i64) -> i64 {
        let swing = (air.now.high - air.now.low) / 2 * SWING[hour] / 100;
        let warm = ground.cells[self.cell()].warm[0] / 256 + swing;
        if falls >= 12 || warm < 90 { 0 } else { self.workers * 3 / 10 * (warm - 80).min(130) / 130 }
    }

    fn raising(&self) -> i64 {
        self.brood.iter().sum()
    }
}

/// How far the surface is from its day's mean at each hour, in hundredths of half the day's range.
const SWING: [i64; 24] = [-55, -65, -75, -85, -95, -100, -85, -55, -20, 15, 50, 75, 90, 100, 100, 90, 70, 45, 20, 0, -15, -25, -35, -45];

/// A nest shows once it is so many.
const SHOWS: i64 = 300;

/// A queen on the ground, digging. She has sealed herself in, or is gone, before the day ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digger {
    pub cell: usize,
    pub dug: i64,
    /// The quarter of an hour she came down in, her own on that day: her chances are drawn by it.
    pub landed: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Insects {
    pub colonies: [Colony; COLONIES],
    /// On the elder's young shoots, on the roots of the dock, and their winter eggs.
    pub aphids: i64,
    pub under: i64,
    pub eggs: i64,
    pub ladybirds: i64,
    /// Young ladybirds by age, and how far into it.
    pub larvae: [i64; 4],
    pub fed: i64,
    pub aged: i64,
    /// The most aphids of this year: a fall is told against it.
    pub most: i64,
    pub queens: Vec<Digger>,
    /// How many ants of each nest are above ground at this hour.
    pub above: [i64; COLONIES],
}

fn squares(a: usize, b: usize) -> i64 {
    let (x, y) = ((a % WIDE).abs_diff(b % WIDE), (a / WIDE).abs_diff(b / WIDE));
    x.max(y) as i64
}

fn digs(kind: Kind) -> bool {
    matches!(kind, Kind::Lawn | Kind::Path | Kind::Border | Kind::Uncut)
}

/// The square the elder stands on.
pub fn elder(plot: &Plot) -> usize {
    let held = &plot.plan.elder;
    (held.y / crate::plot::SIDE) as usize * WIDE + (held.x / crate::plot::SIDE) as usize
}

impl Insects {
    pub fn opened(plot: &Plot, chance: &Chance) -> Insects {
        let mut colonies = [Colony::default(); COLONIES];
        let shrub = elder(plot);
        let mut set = 0;
        // Two or three nests were there before the garden was: one of them by the elder.
        for turn in 0..200 {
            if set >= 2 + (chance.at(NEST_PLACE, 999, 0) >> 15) as usize {
                break;
            }
            let cell = chance.below(CELLS as i64, NEST_PLACE, turn, 1) as usize;
            let apart = colonies[..set].iter().all(|other| squares(other.cell(), cell) > 9);
            if digs(plot.kind[cell]) && !plot.beds.iter().any(|bed| squares(*bed, cell) < 4) && apart && (set > 0 || squares(cell, shrub) < 9) {
                let workers = 1500 + chance.below(3500, NEST_PLACE, turn, 2);
                let mut brood = [0; STAGES];
                brood[8..].fill(workers / 40);
                colonies[set] = Colony { place: cell as i64 + 1, queen: 1500, workers, food: workers * 8, brood, ..Colony::default() };
                set += 1;
            }
        }
        Insects { colonies, aphids: 0, under: 0, eggs: 1200, ladybirds: 6, larvae: [0; 4], fed: 0, aged: 0, most: 0, queens: Vec::new(), above: [0; COLONIES] }
    }

    /// The day opens on what the night has ended: a nest with nobody left, an elder with hardly an aphid.
    pub fn dawn(&mut self, plot: &Plot, place: i64, events: &mut Vec<Event>) {
        for nest in self.colonies.iter_mut().filter(|nest| nest.place > 0 && nest.queen < 0 && nest.workers < 20) {
            if nest.queen == -2 {
                events.push(Event { minute: 0, who: ANTS, deed: Deed::Ended, cell: nest.cell() });
            }
            *nest = Colony::default();
        }
        if place == 1 {
            self.most = 0;
        }
        if place > 165 && self.most > 2000 && self.aphids < 50 {
            events.push(Event { minute: 0, who: APHIDS, deed: Deed::Fell, cell: elder(plot) });
            // Told once a year.
            self.most = 0;
        }
    }

    /// Whether the winged ones fly today, and from which quarter of an hour.
    pub fn flight(&self, air: &Air, before: &sky::Day, recent: bool, place: i64) -> Option<usize> {
        let now = air.now;
        let warm = now.mean >= 170 && now.high >= 220 && now.mean > before.mean + 3;
        let still = now.wind < 45;
        let dry = air.quarters[52..64].iter().all(|falls| *falls == 0);
        ((160..265).contains(&place) && warm && still && dry && recent).then_some(58)
    }

    /// One hour of the ants: how many are out, and how many of those on the trail to the elder.
    pub fn hour(&mut self, plot: &Plot, ground: &Ground, air: &Air, hour: usize) {
        let falls: i64 = air.quarters[4 * hour..4 * hour + 4].iter().sum();
        let shrub = elder(plot);
        for (nest, above) in self.colonies.iter_mut().zip(&mut self.above) {
            *above = 0;
            if nest.place == 0 {
                continue;
            }
            let away = squares(nest.cell(), shrub);
            let out = nest.out(ground, air, hour, falls);
            *above = out;
            let sweet = self.aphids > 150 && away <= nest.reach();
            // Beekman's trail, a step a minute: found by one alone (q), called by the others (r), lost when thin (s = 2).
            // No more of them than there is honeydew for.
            let n = out.min(1200).min(self.aphids / 2) * 256;
            let mut on = nest.trail.min(out * 256);
            for _ in 0..60 {
                let gain = if sweet { (n - on).max(0) * (1311 + 131 * (on >> 8)) >> 17 } else { 0 };
                let lost = on * 512 / (512 + on).max(1);
                on = (on + gain - lost).max(0);
            }
            nest.trail = on;
            let roams = out.min(60 + nest.reach() * nest.reach() * 2);
            nest.food += (roams * 4 / 3 + (on >> 8).min(self.aphids / 20) * 4).min(6400);
        }
    }

    /// The queens of a quarter of an hour: who comes down, who is taken, who gives up, who seals her chamber.
    #[allow(clippy::too_many_arguments)]
    pub fn quarter(&mut self, plot: &Plot, ground: &Ground, air: &Air, birds: &mut [Bird; BIRDS], chance: &Chance, quarter: usize, flight: Option<usize>, events: &mut Vec<Event>) {
        let minute = quarter as i64 * 15;
        let falls = air.quarters[quarter];
        let mut say = |who, deed, cell| events.push(Event { minute, who, deed, cell });
        let held = core::mem::take(&mut self.queens);
        for queen in held {
            let who = queen.landed * 128 + quarter;
            let bird = (0..BIRDS).find(|bird| {
                matches!(birds[*bird].place, Where::Ground(there) if squares(there, queen.cell) <= 6)
                    && falls < 8 && chance.at(QUEEN_BIRD, who, *bird) < 13107
            });
            let warm = ground.cells[queen.cell].warm[0] / 256 > 120;
            let found = warm && falls < 8 && self.colonies.iter().any(|nest| nest.place > 0 && nest.workers > 50 && squares(nest.cell(), queen.cell) <= nest.reach())
                && chance.at(QUEEN_FOUND, who, 0) < 9830;
            if let Some(bird) = bird {
                birds[bird].fed = (birds[bird].fed + 30).min(1000);
                say(bird, Deed::TookQueen, queen.cell);
            } else if found {
                say(ANTS, Deed::KilledQueen, queen.cell);
            } else if chance.at(QUEEN_STOPS, who, 0) < 328 {
                say(QUEEN, Deed::GaveUp, queen.cell);
            } else if queen.dug + 1 >= DIGS {
                if let Some(free) = self.colonies.iter_mut().find(|nest| nest.place == 0) {
                    let mut brood = [0; STAGES];
                    brood[0] = 10;
                    *free = Colony { place: queen.cell as i64 + 1, brood, ..Colony::default() };
                    say(QUEEN, Deed::Sealed, queen.cell);
                }
            } else {
                self.queens.push(Digger { dug: queen.dug + 1, ..queen });
            }
        }
        if let Some(first) = flight {
            if quarter == first {
                for nest in self.colonies.iter_mut().filter(|nest| nest.winged > 0) {
                    nest.winged = 0;
                    say(ANTS, Deed::Flew, nest.cell());
                }
            }
            // They come from every nest around, for two hours and a half; where there is no room left, none comes down.
            let free = self.colonies.iter().filter(|nest| nest.place == 0).count();
            if (first + 1..first + 11).contains(&quarter) && falls == 0 && self.queens.len() < free.min(8) && chance.at(QUEEN_COMES, quarter, 0) < 12000 {
                let cell = (0..6).map(|turn| chance.below(CELLS as i64, QUEEN_PLACE, quarter, turn) as usize)
                    .find(|cell| digs(plot.kind[*cell]) && ground.cells[*cell].pond < 500);
                if let Some(cell) = cell {
                    say(QUEEN, Deed::Landed, cell);
                    self.queens.push(Digger { cell, dug: 0, landed: quarter });
                }
            }
        }
    }

    /// The day is over: laying, growing, dying. `leafed` is the day of the year the elder opened its leaves.
    pub fn dusk(&mut self, ground: &Ground, air: &Air, place: i64, leafed: i64, chance: &Chance) {
        for at in 0..COLONIES {
            if self.colonies[at].place > 0 {
                self.nest(at, ground, place, chance);
            }
        }
        self.shrub(air, place, leafed, chance);
    }

    fn nest(&mut self, at: usize, ground: &Ground, place: i64, chance: &Chance) {
        let others = self.colonies;
        let nest = &mut self.colonies[at];
        let cell = nest.cell();
        // The brood is carried to the warmest of its chambers, some degrees over the soil's mean on a day of sun.
        let warm = (*ground.cells[cell].warm.iter().max().unwrap_or(&0) / 256 + 30).min(300);
        let spare = (nest.food * ONE / (16 * (nest.workers + 4))).min(ONE);
        nest.grown += (warm - 120).max(0) * ONE * STAGES as i64 / RAISED;
        while nest.grown >= ONE {
            nest.grown -= ONE;
            let born = nest.brood[STAGES - 1];
            // A queen alone raises three to six small ones, on what she carries.
            if nest.workers == 0 && born > 0 {
                nest.workers = born.min(3 + chance.below(4, NEST_DIES, at, 5));
                nest.food = 160;
            } else {
                nest.workers += (born * 4 + 1) / 5;
            }
            nest.brood.copy_within(0..STAGES - 1, 1);
            nest.brood[0] = 0;
        }
        if nest.queen >= 0 {
            nest.queen += 1;
            if nest.workers > 0 && (85..245).contains(&place) && warm > 140 {
                nest.brood[0] += (2 + nest.workers / 12).min(52) * spare >> 16;
            }
        }
        let needs = (nest.workers + nest.raising() / 2) * (warm - 60).clamp(4, 140) / 88;
        nest.food = (nest.food - needs).clamp(0, 32 * nest.workers + 320);
        // Three workers in four die within the year, more when the stores are empty or nobody is born to be cared for.
        let dies = nest.workers * if nest.food == 0 || nest.queen < 0 { 6 } else { 3 } * (warm.clamp(40, 200) + 60);
        nest.workers -= (dies + chance.at(NEST_DIES, at, 0) * 2) / 131_072;
        nest.workers = nest.workers.max(0);
        if place == 172 && nest.workers > 2000 && nest.queen >= 0 {
            nest.winged = nest.workers / 40;
        }
        if place == 280 {
            nest.winged = 0;
        }
        // A grown nest leaves no young one beside it; a queen alone may not see the spring.
        let beside = nest.workers < SHOWS && others.iter().enumerate().any(|(other, one)| {
            other != at && one.workers > 1000 && squares(one.cell(), cell) <= one.reach() * 2 / 3
        });
        let ends = if beside { 1300 } else if nest.workers == 0 { 200 } else if nest.workers < 60 { 90 } else { 0 };
        if nest.queen >= 0 && (chance.at(NEST_DIES, at, 1) < ends || (chance.at(NEST_DIES, at, 2) < 12 && nest.queen > 400)) {
            nest.queen = if nest.workers < SHOWS { -1 } else { -2 };
            if nest.workers < SHOWS {
                nest.workers = 0;
            }
        }
    }

    fn shrub(&mut self, air: &Air, place: i64, leafed: i64, chance: &Chance) {
        let now = air.now;
        let warm = now.mean;
        let kept = self.colonies.iter().map(|nest| nest.trail >> 8).sum::<i64>();
        // The winter eggs hatch as the elder opens its leaves.
        if self.eggs > 0 && place > leafed + 5 && place < 160 && warm > 70 {
            let hatch = (self.eggs + 9) / 10;
            self.eggs -= hatch;
            self.aphids += hatch / 4 + 1;
        }
        // Winged ones from the elders around, in May.
        if (115..150).contains(&place) && warm > 100 {
            self.aphids += chance.below(24, LADYBIRD, 2, 0);
        }
        // What the shoots can feed: tender in spring, hard after midsummer, a little again in autumn.
        let room = match place {
            _ if place < leafed => 0,
            0..=165 => 14000,
            166..=215 => 14000 - (place - 165) * 260,
            216..=300 => 1500,
            _ => 0,
        };
        let mild = (warm - 45).clamp(0, 170) * if warm > 250 { 1 } else { 2 } / 2;
        // Up to a quarter more a day at twenty degrees, a sixth of that again when ants keep them.
        let rate = mild * 100 * if kept > 20 { 7 } else { 6 } / 6;
        let births = self.aphids * rate / 65536 * ONE / (ONE + self.aphids * ONE / room.max(200));
        let leaving = if room == 0 { self.aphids } else if place > 140 {
            let crowd = (self.aphids * ONE / room.max(1)).min(2 * ONE);
            self.aphids * (crowd * 9 / 100 + if place > 175 && place < 260 { ONE / 9 } else { 0 }) >> 16
        } else { 0 };
        let hard: i64 = air.quarters.iter().filter(|falls| **falls >= 20).sum();
        let washed = self.aphids * (hard * 3).min(250) / 1000;
        let grown: i64 = self.larvae.iter().sum();
        let wants = (self.ladybirds * 45 + grown * 28) * (warm - 90).clamp(0, 110) / 110;
        // Where the ants keep the shoots, a ladybird finds one aphid where it would have found three.
        let wants = if kept > 20 { wants / 3 } else { wants };
        // Few aphids are hard to find, and a ladybird that finds few looks elsewhere.
        let eaten = (wants * self.aphids / (self.aphids + 900) * self.aphids / (self.aphids + 400)).min(self.aphids / 3);
        self.aphids = (self.aphids + births - leaving - washed - eaten).max(0);
        self.most = self.most.max(self.aphids);
        // Some of those that leave go under the dock's collar, where the ants roof them with earth.
        let under = if (150..285).contains(&place) { 3000 } else { 0 };
        self.under = (self.under + leaving / 25).min(self.under + 200);
        self.under += self.under * (warm - 60).clamp(0, 140) / 1400 * (under - self.under).max(0) / 3000;
        if place > 262 {
            let back = self.under / 12;
            self.under -= back;
            if place < 325 {
                self.eggs = (self.eggs + back / 2 + 2).min(4000);
            }
        }
        // The ladybirds: out with the first warmth, drawn by aphids, laying where there are many and no ants.
        let (come, go) = (chance.at(LADYBIRD, 0, 0), chance.at(LADYBIRD, 0, 1));
        if warm > 110 && (70..290).contains(&place) {
            let drawn = (self.aphids / 40 + if self.under > 0 { 4 } else { 8 }).min(120);
            if come < drawn * 300 && self.ladybirds < 24 {
                self.ladybirds += 1;
            }
            if self.aphids < 100 && go < 9000 && self.ladybirds > 0 {
                self.ladybirds -= 1;
            }
            if self.aphids > 400 && warm > 130 && place < 225 {
                let lays = self.ladybirds * 6;
                self.larvae[0] += if kept > 20 { lays / 4 } else { lays };
            }
            self.fed = if grown == 0 { 0 } else { eaten * ONE / wants.max(1) };
            self.aged += (warm - 100).max(0) * ONE / 550;
            while self.aged >= ONE {
                self.aged -= ONE;
                let emerges = self.larvae[3] / 5;
                self.larvae = [0, self.larvae[0] / 2, self.larvae[1] / 2, self.larvae[2] / 2];
                self.ladybirds = (self.ladybirds + emerges).min(24);
            }
            if self.fed < ONE / 2 && grown > 0 {
                for held in &mut self.larvae {
                    *held -= (*held + 3) / 4;
                }
            }
        } else if place > 300 {
            self.larvae = [0; 4];
            // They winter together under the logs, a dozen at most.
            self.ladybirds = self.ladybirds.min(12) - i64::from(chance.at(LADYBIRD, 1, 0) < 400 && self.ladybirds > 0);
        }
    }

    /// Queens on the ground now: what a hungry bird sees from the hedge.
    pub fn feast(&self) -> i64 {
        self.queens.len() as i64 * 12
    }
}

const _: () = assert!(CROW < BIRDS && BIRDS < ANTS);
