//! The wild flowers of the plot. A patch grows where it has its light and its water and wanes where it has not; it opens
//! with its year, loses its heads to the mower, and sets seed as far as it was visited. What it sets lies in the ground, and
//! some of it comes up another spring.
//!
//! A patch is counted as a crowd: for each of three genes it holds the share of its copies that are of the second kind
//! (early, tall, pale). A new patch is a draw of eight copies from what the ground holds of its kind, so small numbers drift,
//! and what set more seed is there more often. Nothing chooses for them.
//!
//! With a source: where each grows and the months it flowers (the garden's plan names them); that dandelions seed without a
//! visit. The days are tied to those of the plants whose laws are known, and the rates of growing and seeding, estimated.

use alloc::vec::Vec;

use crate::ground::{self, Air, Ground};
use crate::life::{Chance, Deed, Event};
use crate::plot::{Kind, Plot, CELLS, WIDE};
use crate::sky::ONE;
use crate::year::{Opens, Year};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flower {
    Snowdrop,
    Primrose,
    Daisy,
    Dandelion,
    Deadnettle,
    Bugloss,
    Oxeye,
    Clover,
    Selfheal,
    Knapweed,
    Foxglove,
}

pub const FLOWERS: [Flower; 11] = [
    Flower::Snowdrop, Flower::Primrose, Flower::Daisy, Flower::Dandelion, Flower::Deadnettle, Flower::Bugloss, Flower::Oxeye,
    Flower::Clover, Flower::Selfheal, Flower::Knapweed, Flower::Foxglove,
];
/// Who an event is of: this and the flower's number.
pub const FLORA: usize = 29;
/// The most patches of one kind.
pub const EACH: usize = 5;
pub const PATCHES: usize = FLOWERS.len() * EACH;
pub const GENES: usize = 3;
pub const EARLY: usize = 0;
pub const TALL: usize = 1;
pub const PALE: usize = 2;
/// A patch that fills its place.
pub const FULL: i64 = 1000 * 256;
/// The most seed the ground keeps of a kind.
pub const BANK: i64 = 4000;

const OPENING: u64 = 60;
const COMES: u64 = 61;
const WHERE: u64 = 62;
const COPIES: u64 = 63;
const DIES: u64 = 64;

/// One patch; nothing where `place` is 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Patch {
    /// Its square, plus one.
    pub place: i64,
    /// How much of its place it fills, `FULL` at most.
    pub size: i64,
    /// The day it came up.
    pub since: i64,
    /// The flowers it has opened this year, and those of them a visitor reached: days, in 256ths.
    pub offered: i64,
    pub reached: i64,
    /// For each gene, the share of its copies that are of the second kind, in thousandths.
    pub genes: [i64; GENES],
}

/// What the ground holds of one kind's seed, and that seed's genes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bank {
    pub seeds: i64,
    pub genes: [i64; GENES],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flora {
    pub patches: [Patch; PATCHES],
    pub banks: [Bank; FLOWERS.len()],
    /// The days the lawn and the long grass were last cut.
    pub mown: i64,
    pub scythed: i64,
}

impl Flower {
    /// The day it opens in a year, and how many days it goes on.
    pub fn season(self, year: &Year) -> (i64, i64) {
        let of = |what, off| year.opens(what) + off;
        match self {
            Flower::Snowdrop => (of(Opens::SnowdropFlower, 0), 35),
            Flower::Primrose => (of(Opens::SnowdropFlower, 28), 50),
            Flower::Daisy => (of(Opens::DandelionFlower, -25), 205),
            Flower::Dandelion => (of(Opens::DandelionFlower, 0), 32),
            Flower::Deadnettle => (of(Opens::DandelionFlower, -12), 150),
            Flower::Bugloss => (of(Opens::HawthornFlower, 12), 110),
            Flower::Oxeye => (of(Opens::HawthornFlower, 14), 65),
            Flower::Clover => (of(Opens::ElderFlower, -3), 100),
            Flower::Selfheal => (of(Opens::ElderFlower, 12), 85),
            Flower::Knapweed => (of(Opens::ElderFlower, 24), 85),
            Flower::Foxglove => (of(Opens::ElderFlower, 2), 55),
        }
    }

    /// It lives two years: leaves, then flowers, then it is gone.
    pub fn once(self) -> bool {
        matches!(self, Flower::Bugloss | Flower::Foxglove)
    }

    /// It seeds without any visit.
    fn alone(self) -> bool {
        matches!(self, Flower::Dandelion | Flower::Daisy)
    }

    /// Low enough to flower again some days after the mower.
    fn mown(self) -> bool {
        matches!(self, Flower::Daisy | Flower::Dandelion | Flower::Clover | Flower::Selfheal)
    }

    /// Where it grows.
    pub fn stands(self, plot: &Plot, cell: usize) -> bool {
        let kind = plot.kind[cell];
        let edge = cell / WIDE == 5;
        match self {
            Flower::Snowdrop | Flower::Primrose | Flower::Deadnettle | Flower::Foxglove => kind == Kind::HedgeFoot,
            Flower::Oxeye | Flower::Knapweed => kind == Kind::Uncut,
            Flower::Bugloss => kind == Kind::Lawn && edge,
            _ => kind == Kind::Lawn && !edge,
        }
    }

    /// The least light it thrives in, and the least water, in hundredths of all there is.
    fn wants(self) -> (i64, i64) {
        match self {
            Flower::Snowdrop | Flower::Primrose => (8, 25),
            Flower::Deadnettle => (15, 35),
            Flower::Foxglove => (20, 25),
            Flower::Selfheal => (25, 35),
            Flower::Daisy | Flower::Dandelion => (35, 15),
            Flower::Clover => (45, 25),
            Flower::Oxeye | Flower::Knapweed => (40, 12),
            Flower::Bugloss => (50, 4),
        }
    }
}

/// The kind a slot of the patches is kept for.
pub fn kind_of(slot: usize) -> Flower {
    FLOWERS[slot / EACH]
}

impl Patch {
    pub fn cell(&self) -> usize {
        (self.place - 1).max(0) as usize
    }

    /// The day it opens this year: a crowd of early ones a week before one of late ones.
    pub fn opens(&self, flower: Flower, year: &Year) -> i64 {
        flower.season(year).0 + (500 - self.genes[EARLY]) * 8 / 1000
    }
}

impl Flora {
    pub fn opened(plot: &Plot, day: i64, chance: &Chance) -> Flora {
        let mut flora = Flora { patches: [Patch::default(); PATCHES], banks: Default::default(), mown: 0, scythed: 0 };
        for (n, flower) in FLOWERS.into_iter().enumerate() {
            let pool = [0, 1, 2].map(|gene| 200 + chance.below(600, OPENING, n, gene));
            flora.banks[n] = Bank { seeds: 600 + chance.below(1200, OPENING, n, 10), genes: pool };
            let many = 2 + chance.below(3, OPENING, n, 11) as usize;
            for turn in 0..many {
                // One of last year's and one of this: both of the two-year kinds' years are there from the first day.
                let since = day - 370 * (turn as i64 % 2) - 30;
                if let Some(slot) = flora.sown(plot, flower, since, chance, turn) {
                    flora.patches[slot].size = FULL * (400 + chance.below(500, OPENING, n, 20 + turn)) / 1000;
                }
            }
        }
        flora
    }

    pub fn of(&self, flower: Flower) -> &[Patch] {
        let n = flower as usize * EACH;
        &self.patches[n..n + EACH]
    }

    /// The seed of a kind in the ground.
    pub fn bank(&self, flower: Flower) -> i64 {
        self.banks[flower as usize].seeds
    }

    /// A new patch from the ground's seed, beside one of its kind or, now and then, wherever the wind or a foot left it.
    fn sown(&mut self, plot: &Plot, flower: Flower, day: i64, chance: &Chance, turn: usize) -> Option<usize> {
        let n = flower as usize;
        let slot = (n * EACH..(n + 1) * EACH).find(|slot| self.patches[*slot].place == 0)?;
        let who = n * 64 + turn;
        let held: Vec<usize> = self.of(flower).iter().filter(|one| one.place > 0).map(Patch::cell).collect();
        let far = held.is_empty() || flower == Flower::Dandelion || chance.at(WHERE, who, 0) < 9000;
        let place = (1..200).find_map(|n| {
            let cell = if far {
                chance.below(CELLS as i64, WHERE, who, n) as usize
            } else {
                let from = held[chance.below(held.len() as i64, WHERE, who, 0) as usize];
                let (dx, dy) = (chance.below(9, WHERE, who, n) - 4, chance.below(5, WHERE, who, 1000 + n) - 2);
                let (x, y) = ((from % WIDE) as i64 + dx, (from / WIDE) as i64 + dy);
                if !(0..WIDE as i64).contains(&x) || !(0..(CELLS / WIDE) as i64).contains(&y) {
                    return None;
                }
                y as usize * WIDE + x as usize
            };
            let clear = |other: &Patch| other.place == 0 || (other.cell() % WIDE).abs_diff(cell % WIDE).max((other.cell() / WIDE).abs_diff(cell / WIDE)) >= 2;
            (flower.stands(plot, cell) && self.patches.iter().all(clear)).then_some(cell)
        })?;
        let pool = self.banks[n].genes;
        let genes = [0, 1, 2].map(|gene| {
            (0..8).filter(|copy| {
                let second = chance.below(1000, COPIES, who, gene * 100 + copy) < pool[gene];
                // One copy in two hundred comes out as the other kind.
                second != (chance.at(COPIES, who, 1000 + gene * 100 + copy) < 328)
            }).count() as i64 * 125
        });
        self.patches[slot] = Patch { place: place as i64 + 1, size: FULL / 12, since: day, genes, ..Patch::default() };
        Some(slot)
    }

    /// Whether the scythe has taken this year's stems of a tall flower.
    pub fn cut(&self, flower: Flower, day: i64) -> bool {
        matches!(flower, Flower::Oxeye | Flower::Knapweed) && self.scythed > 0 && day - self.scythed < 150
    }

    /// How many of its flowers a patch has open on a day, in 256ths of what fills its place.
    pub fn open(&self, slot: usize, year: &Year, place: i64, day: i64) -> i64 {
        let (one, flower) = (&self.patches[slot], kind_of(slot));
        if one.place == 0 || (flower.once() && day - one.since < 200) || day - one.since < 60 {
            return 0;
        }
        let long = flower.season(year).1;
        let at = place - one.opens(flower, year);
        if !(0..long).contains(&at) {
            return 0;
        }
        let share = (at + 1).min(long - at).min(6) * 256 / 6;
        // The heads the mower took come back within ten days; the tall ones wait for another year.
        let back = if flower.mown() { (day - self.mown).clamp(0, 10) * 256 / 10 } else { 256 };
        let gone = self.cut(flower, day);
        if gone { 0 } else { share * back / 256 * one.size / FULL }
    }

    /// What opens this morning, told once a kind.
    pub fn opening(&self, year: &Year, place: i64, day: i64, events: &mut Vec<Event>) {
        for (n, flower) in FLOWERS.into_iter().enumerate() {
            let slots = n * EACH..(n + 1) * EACH;
            let ready = |slot: &usize| {
                let one = &self.patches[*slot];
                one.place > 0 && day - one.since >= if flower.once() { 200 } else { 60 }
            };
            let first = slots.filter(ready).min_by_key(|slot| (self.patches[*slot].opens(flower, year), *slot));
            if let Some(slot) = first.filter(|slot| self.patches[*slot].opens(flower, year) == place) {
                events.push(Event { minute: crate::fruit::MORNING as i64 * 15, who: FLORA + n, deed: Deed::Opened, cell: self.patches[slot].cell() });
            }
        }
    }

    /// The day is over: `reached` is what its visitors reached of each patch's flowers, in 256ths of a day of them all.
    #[allow(clippy::too_many_arguments)]
    pub fn dusk(&mut self, plot: &Plot, ground: &Ground, air: &Air, year: &Year, place: i64, day: i64, reached: &[i64; PATCHES], chance: &Chance) {
        for slot in 0..PATCHES {
            if self.patches[slot].place == 0 {
                continue;
            }
            let flower = kind_of(slot);
            let open = self.open(slot, year, place, day);
            let one = &mut self.patches[slot];
            let cell = one.cell();
            if open > 0 {
                one.offered += 256;
                one.reached += reached[slot].min(256);
            }
            if (90..275).contains(&place) {
                let (light, water) = flower.wants();
                let has = |held: i64, want: i64| (held * 100 / ONE * 1000 / want.max(1)).min(1300);
                let fit = has(air.share[cell], light).min(has(ground::moisture(plot.kind[cell], &ground.cells[cell], 1), water));
                let goal = FULL * (fit - 300).clamp(0, 1000) / 1000;
                // A season to fill a place it likes, as long to leave one it does not.
                one.size += (goal - one.size) / if goal > one.size { 110 } else { 220 };
            }
            let (opens, long) = (one.opens(flower, year), flower.season(year).1);
            if place == (opens + long).min(340) && one.offered > 0 {
                let share = if flower.alone() { 1000 } else { one.reached * 1000 / one.offered };
                let set = one.size / 256 * share / 1000;
                let bank = &mut self.banks[slot / EACH];
                if set > 0 {
                    for (held, new) in bank.genes.iter_mut().zip(one.genes) {
                        *held = (*held * bank.seeds + new * set) / (bank.seeds + set);
                    }
                    bank.seeds = (bank.seeds + set).min(BANK);
                }
                (one.offered, one.reached) = (0, 0);
                if flower.once() && day - one.since >= 200 {
                    *one = Patch::default();
                    continue;
                }
            }
            // Dwindled to nothing, or old: a patch of a kind that stays lives ten years or so.
            if one.size < FULL / 20 && day - one.since > 200 || (!flower.once() && chance.at(DIES, slot, 0) < 18) {
                *one = Patch::default();
            }
        }
        for (n, flower) in FLOWERS.into_iter().enumerate() {
            // A third of the seed is eaten or dead within the year, and a little comes with birds and feet.
            let bank = &mut self.banks[n];
            bank.seeds -= (bank.seeds * 72 + chance.at(DIES, 200 + n, 0)) >> 16;
            bank.seeds = bank.seeds.max(20);
            if (65..125).contains(&place) && chance.at(COMES, n, 0) < 60 + bank.seeds {
                self.sown(plot, flower, day, chance, 0);
            }
        }
    }
}
