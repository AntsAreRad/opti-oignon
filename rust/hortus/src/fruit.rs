//! What the apple tree and the elder bear, and who eats it.
//!
//! The apples left by the frost and the bees hang until the end of summer and
//! come down a few at a time, more in a wind; what lies in the grass feeds the
//! blackbirds and the crows, and rots. The elder's berries are the
//! blackbirds': they strip it in some weeks.
//!
//! An old apple tree bears one year and rests the next: the seeds of a heavy
//! crop keep the buds of the next spring from turning to flowers. How much, how many there are, how fast they
//! fall and rot, and what one is worth to a bird are estimated.

use alloc::vec::Vec;

use crate::ground::Air;
use crate::life::{Chance, Deed, Event};
use crate::plot::{at, Plot, SIDE};
use crate::sky::Sky;
use crate::year::{nipped, Opens, Year, BLOSSOM};

/// The plants an event names: the apple tree, then the elder, then what opens, in the order of `year::OPENS`.
pub const APPLE: usize = 8;
pub const ELDER: usize = 9;
pub const PLANTS: usize = 10;
/// The apples of a whole crop on a small tree, the beakfuls in one, the elder's berries by the beakful.
const WHOLE: i64 = 160;
pub const BEAKFULS: i64 = 10;
const BERRIES: i64 = 700;
const FALLS: u64 = 40;
const BEARS: u64 = 41;

/// What hangs and what lies, today.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fruit {
    pub apples: i64,
    /// Beakfuls of apple in the grass.
    pub fallen: i64,
    pub berries: i64,
    /// The last crop, in thousandths of a whole one: what the next spring's flowers pay for.
    pub last: i64,
}

/// The flowers a tree opens after a crop, in thousandths of its most.
pub fn flowers(last: i64) -> i64 {
    1000 - (last - 300).max(0) * 9 / 10
}

/// The square of the long grass the apples come down on.
pub fn foot(plot: &Plot) -> usize {
    at((plot.plan.apple.x / SIDE) as usize, 18)
}

impl Fruit {
    /// The morning's news of the plants: what opened, what the frost took, what has set.
    pub fn morning(&mut self, held: &Sky, year: &Year, air: &Air, place: i64, chance: &Chance, cells: [usize; 2], events: &mut Vec<Event>) -> Option<()> {
        let mut say = |who, deed, cell| events.push(Event { minute: MORNING as i64 * 15, who, deed, cell });
        for what in year.opening(place) {
            say(PLANTS + what, Deed::Opened, 0);
        }
        let opens = year.opens(Opens::AppleFlower);
        let open = (opens..opens + BLOSSOM).contains(&place);
        if open && nipped(air.now.low, true) > 0 {
            say(APPLE, Deed::Nipped, cells[0]);
        }
        if place == opens + BLOSSOM {
            let came = year.crop(held)?;
            self.last = came.crop * flowers(self.last) / 1000;
            self.apples = WHOLE * self.last / 1000;
            say(APPLE, if self.last < 100 { Deed::Barren } else { Deed::Set }, cells[0]);
        }
        if place == year.opens(Opens::ElderRipe) {
            self.berries = BERRIES * 3 / 4 + chance.below(BERRIES / 2, BEARS, 0, 0);
        }
        Some(())
    }

    /// The day is over: what came down, what rotted.
    pub fn dusk(&mut self, air: &Air, place: i64, chance: &Chance) {
        if place > 235 && self.apples > 0 {
            // A few in a hundred a day by October, twice that in a strong wind; none hangs at Christmas.
            let share = (place - 235).min(80) * 40 * if air.now.wind >= 70 { 2 } else { 1 };
            let down = if place > 345 { self.apples } else { (self.apples * share + chance.at(FALLS, 0, 0)) >> 16 };
            self.apples -= down;
            self.fallen += down * BEAKFULS;
        } else if place < 60 {
            self.apples = 0;
        }
        self.fallen -= (self.fallen * (air.now.mean + 40).clamp(5, 200) / 4000 + 1).min(self.fallen);
        if place > 285 || place < 100 {
            self.berries -= (self.berries / 12 + 1).min(self.berries);
        }
    }

    /// What of it a bird sees from the hedge.
    pub fn feast(&self) -> i64 {
        (self.fallen / BEAKFULS).min(20) + (self.berries / 40).min(15)
    }
}

/// Eight in the morning, when the night's work shows.
pub const MORNING: usize = 32;
