//! Who comes to the flowers: honeybees from a hive nearby, bumblebees that may have their nest here, mining bees of the
//! lawn, hoverflies. They come when it is warm and dry enough for each, share themselves among what is open as each prefers,
//! and what they reach is what sets seed. A nest lives on what its bees bring; the young of the hoverflies eat aphids.
//!
//! With a source: honeybees want some eleven degrees and bumblebees some six, read in the sun (Corbet 1993); a bumblebee's
//! queen starts her nest from April, its workers fly until October; the tawny mining bee flies from March to May and nests in
//! numbers in short grass; a hoverfly's young eats up to four hundred aphids. How many come and how fast a nest grows are
//! estimated.

use alloc::vec::Vec;

use crate::flora::{kind_of, Flora, Flower, PATCHES};
use crate::ground::Air;
use crate::life::{Chance, Deed, Event};
use crate::plot::{Kind, Plot, CELLS};

pub const VISITORS: usize = 4;
pub const HONEYBEE: usize = 0;
pub const BUMBLEBEE: usize = 1;
pub const MINING: usize = 2;
pub const HOVERFLY: usize = 3;
/// Who an event is of: this and the visitor's number.
pub const POLLEN: usize = 40;

/// The quarter a queen settles in: three in the afternoon.
pub const SETTLES: usize = 60;
const COMES: u64 = 70;
const NEST: u64 = 71;
const NEST_PLACE: u64 = 72;
const BORN: u64 = 73;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pollen {
    /// The bumblebees' nest: its square plus one, its workers, and the young queens that winter near.
    pub nest: i64,
    pub workers: i64,
    pub queens: i64,
    /// The mining bees' ground: its square plus one, their females, and the hours of flight they had this spring.
    pub holes: i64,
    pub females: i64,
    pub hours: i64,
    /// The young of the hoverflies on the elder.
    pub grubs: i64,
    /// Visitors at each patch in the quarter just lived; and what the day's have reached. Neither is kept.
    pub now: [[i64; VISITORS]; PATCHES],
    pub reached: [i64; PATCHES],
}

impl Default for Pollen {
    fn default() -> Pollen {
        Pollen { nest: 0, workers: 0, queens: 0, holes: 0, females: 0, hours: 0, grubs: 0, now: [[0; VISITORS]; PATCHES], reached: [0; PATCHES] }
    }
}

/// How much a visitor likes a flower, 0 to 4: the long tongues have the deep ones to themselves.
fn likes(who: usize, flower: Flower) -> i64 {
    let of: [i64; VISITORS] = match flower {
        Flower::Snowdrop => [3, 1, 0, 0],
        Flower::Primrose => [0, 3, 1, 1],
        Flower::Daisy => [1, 0, 1, 3],
        Flower::Dandelion => [3, 2, 4, 3],
        Flower::Deadnettle => [0, 4, 0, 0],
        Flower::Bugloss => [3, 4, 0, 1],
        Flower::Oxeye => [1, 1, 0, 4],
        Flower::Clover => [3, 4, 0, 1],
        Flower::Selfheal => [1, 4, 0, 0],
        Flower::Knapweed => [2, 4, 0, 3],
        Flower::Foxglove => [0, 4, 0, 0],
    };
    of[who]
}

/// The day of the year each flies, and how many come from around at their most, for a plot in full flower.
fn around(who: usize, place: i64) -> i64 {
    let (from, to, most) = [(40, 300, 14), (62, 285, 6), (75, 145, 2), (90, 300, 7)][who];
    if !(from..to).contains(&place) { 0 } else { most * (place - from + 5).min(to - place).min(40) / 40 }
}

impl Pollen {
    pub fn opened(plot: &Plot, chance: &Chance) -> Pollen {
        let holes = short(plot, chance);
        Pollen { queens: 2 + chance.below(4, NEST, 0, 1), holes: holes.map_or(0, |cell| cell as i64 + 1), females: 8 + chance.below(20, NEST, 0, 2), ..Pollen::default() }
    }

    /// Whether a kind flies at a warmth, under a sky, in a rain.
    pub fn flies(who: usize, warm: i64, falls: i64, wind: i64) -> bool {
        // Bumblebees go on through a drizzle.
        let (least, rain, most) = [(120, 0, 80), (70, 1, 100), (110, 0, 70), (100, 0, 70)][who];
        warm >= least && falls <= rain && wind < most
    }

    /// Whether a bumblebee is out in a quarter: her nest lives on it.
    pub fn out(&self, air: &Air, warm: i64, quarter: usize) -> bool {
        let (rise, set) = crate::sky::Sky::sun_up(air.now);
        (rise + 45..set - 30).contains(&(quarter as i64 * 15)) && Pollen::flies(BUMBLEBEE, warm, air.quarters[quarter], air.now.wind)
    }

    /// A quarter of an hour of flight. `open` is what each patch has open, `warm` the air, `beside` the blossom of the trees.
    pub fn quarter(&mut self, open: &[i64; PATCHES], air: &Air, warm: i64, place: i64, chance: &Chance, quarter: usize) {
        self.now = [[0; VISITORS]; PATCHES];
        let minute = quarter as i64 * 15;
        let (rise, set) = crate::sky::Sky::sun_up(air.now);
        if !(rise + 45..set - 30).contains(&minute) {
            return;
        }
        for who in 0..VISITORS {
            if !Pollen::flies(who, warm, air.quarters[quarter], air.now.wind) {
                continue;
            }
            let drawn: Vec<i64> = open.iter().enumerate().map(|(slot, open)| open * likes(who, kind_of(slot))).collect();
            let all: i64 = drawn.iter().sum();
            if all == 0 {
                continue;
            }
            if who == MINING && (75..145).contains(&place) {
                self.hours += 1;
            }
            let own = match who {
                BUMBLEBEE => self.workers / 8 + i64::from(self.workers == 0 && self.nest > 0),
                MINING => if (75..145).contains(&place) { self.females / 4 } else { 0 },
                _ => 0,
            };
            // The more there is open the more of them come, and never more than there are.
            let come = (around(who, place) + own) * all / (all + 1500);
            for (slot, drawn) in drawn.iter().enumerate().filter(|(_, drawn)| **drawn > 0) {
                let here = ((come * drawn * 65536 / all) + chance.at(COMES, slot * VISITORS + who, quarter)) >> 16;
                self.now[slot][who] = here;
                // A visitor does some two hundred flowers in a quarter: twenty quarters of one do a full patch.
                self.reached[slot] += here * 256 * 13 / open[slot].max(16);
            }
        }
    }

    /// In the afternoon of a day she could fly, a queen of the spring may find a hole.
    pub fn settles(&mut self, plot: &Plot, flown: i64, warm: i64, place: i64, chance: &Chance, events: &mut Vec<Event>) {
        if (80..135).contains(&place) && self.nest == 0 && warm > 80 && flown > 6 && chance.at(NEST, 0, 0) < 400 * (self.queens + 4).min(12) {
            let found = (0..64).map(|n| chance.below(CELLS as i64, NEST_PLACE, 0, n) as usize).find(|cell| matches!(plot.kind[*cell], Kind::Uncut | Kind::HedgeFoot | Kind::Bramble));
            if let Some(cell) = found {
                (self.nest, self.workers) = (cell as i64 + 1, 0);
                events.push(Event { minute: SETTLES as i64 * 15, who: POLLEN + BUMBLEBEE, deed: Deed::Nested, cell });
            }
        }
    }

    /// The day is over for their nests. `flowers` is all that was open, the trees' blossom included.
    pub fn dusk(&mut self, plot: &Plot, flowers: i64, flown: i64, place: i64, aphids: &mut i64, chance: &Chance) {
        if self.nest > 0 {
            // Fed by the hours flown and by what was open, here and over the fence.
            let brought = (flown * (flowers + 500) / 900).min(60);
            let born = if place < 235 { (self.workers + 6) * brought / 900 } else { 0 };
            self.workers += born + i64::from(chance.at(BORN, 0, 0) < brought * 600);
            self.workers -= (self.workers * (1900 + self.workers * 6) + chance.at(BORN, 0, 1)) >> 16;
            self.workers = self.workers.clamp(0, 220);
            if place == 230 {
                self.queens = self.workers / 9;
            }
            if place >= 285 || (place > 240 && self.workers == 0) {
                (self.nest, self.workers) = (0, 0);
            }
        }
        if place == 60 {
            // A winter takes most of the young queens.
            self.queens = (self.queens * 20000 + chance.at(BORN, 1, 0)) >> 16;
        }
        if place == 150 {
            // A mild dry spring fills the ground with cells, a wet one leaves few; more come from the gardens around.
            self.females = (self.females * (300 + self.hours * 2).min(1500) / (1000 + self.females * 12) + chance.below(6, BORN, 2, 0)).min(120);
            self.hours = 0;
            if self.holes == 0 || self.females < 3 {
                self.holes = short(plot, chance).map_or(0, |cell| cell as i64 + 1);
            }
        }
        // They are many from June on, and lay where the aphids are; each grub eats some three hundred of them in its ten days.
        let lays = if place < 160 { 0 } else { around(HOVERFLY, place) * (*aphids / 400).min(8) * flown.min(30) };
        self.grubs += (lays * 65536 / 900 + chance.at(BORN, 3, 1)) >> 16;
        *aphids -= (self.grubs * 30).min(*aphids);
        self.grubs -= (self.grubs * 6500 + chance.at(BORN, 3, 0)) >> 16;
        self.grubs = self.grubs.max(0);
        self.reached = [0; PATCHES];
    }
}

/// A square of short grass in the open, for the mining bees.
fn short(plot: &Plot, chance: &Chance) -> Option<usize> {
    (0..64).map(|n| chance.below(CELLS as i64, NEST_PLACE, 1, n) as usize).find(|cell| plot.kind[*cell] == Kind::Lawn && (7..13).contains(&(cell / crate::plot::WIDE)))
}

/// All the flowers open, in 256ths of a full patch.
pub fn opened(flora: &Flora, year: &crate::year::Year, place: i64, day: i64) -> [i64; PATCHES] {
    core::array::from_fn(|slot| flora.open(slot, year, place, day))
}
