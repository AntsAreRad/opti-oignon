//! The rare arrival: a ginkgo, from a seed a crow let fall. It is never in the
//! opening plan; on any day one may come up, in three years of two hundred, and
//! a plot holds two at most. It says nothing of the machine.
//!
//! With a source: that birds, crows perhaps, sow it (Manual of the Alien Plants
//! of Belgium), and that it keeps its gold until the first hard frost, then
//! drops nearly all of it at once (the tree the University of New Hampshire has
//! followed since the 1970s). Its height by age is estimated: some years of
//! hardly growing, then forty centimetres a year or so.

use alloc::vec::Vec;

use crate::life::{Chance, Deed, Event};
use crate::plot::{Crown, Kind, Leaf, Plot, CELLS, SIDE, WIDE};

/// Who an event is of.
pub const GINKGO: usize = 28;
pub const MOST: usize = 2;
const COMES: u64 = 50;
const WHERE: u64 = 51;
/// Of 2^32 draws, those that bring one on a given day: 1.5 % a year.
const ODDS: i64 = (1i64 << 32) * 15 / 1000 * 100 / 36525;

/// One tree: its square plus one, and the day it came up; nothing where the square is 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ginkgo {
    pub place: i64,
    pub since: i64,
}

impl Ginkgo {
    pub fn cell(&self) -> usize {
        (self.place - 1).max(0) as usize
    }

    /// How tall it is on a day, in centimetres.
    pub fn tall(&self, day: i64) -> i64 {
        let years = (day - self.since).max(0) * 100 / 36525;
        let months = (day - self.since).max(0) * 1200 / 36525;
        if years < 4 { 15 + months * 2 } else { (111 + (months - 48) * 40 / 12).min(1500) }
    }

    pub fn crown(&self, day: i64) -> Crown {
        let tall = self.tall(day);
        let (x, y) = ((self.cell() % WIDE) as i64 * SIDE + SIDE / 2, (self.cell() / WIDE) as i64 * SIDE + SIDE / 2);
        Crown { leaf: Leaf::Ginkgo, x, y, radius: (tall * 3 / 20).min(180), base: tall / 5, top: tall }
    }
}

/// Where one may stand: grass nobody mows close, two metres and a half from any bed and never between a bed and the sun,
/// out of the other trees' trunks.
pub fn may_stand(plot: &Plot, cell: usize) -> bool {
    let (x, y) = ((cell % WIDE) as i64 * SIDE + SIDE / 2, (cell / WIDE) as i64 * SIDE + SIDE / 2);
    let clear = |ox: i64, oy: i64, reach: i64| (x - ox).pow(2) + (y - oy).pow(2) >= reach * reach;
    matches!(plot.kind[cell], Kind::Lawn | Kind::Uncut) && y > 350
        && plot.beds.iter().all(|bed| clear((bed % WIDE) as i64 * SIDE + SIDE / 2, (bed / WIDE) as i64 * SIDE + SIDE / 2, 250))
        && clear(plot.plan.apple.x, plot.plan.apple.y, 150)
        && clear(plot.plan.elder.x, plot.plan.elder.y, 125)
}

/// Whether one comes up today.
pub fn arrives(held: &mut [Ginkgo; MOST], plot: &Plot, day: i64, chance: &Chance, events: &mut Vec<Event>) {
    if chance.at(COMES, 0, 0) * 65536 + chance.at(COMES, 0, 1) >= ODDS {
        return;
    }
    let apart = |cell: usize| held.iter().all(|one| one.place == 0 || (one.cell() % WIDE).abs_diff(cell % WIDE) >= 6);
    let found = (0..64).map(|turn| chance.below(CELLS as i64, WHERE, turn, 0) as usize).find(|cell| may_stand(plot, *cell) && apart(*cell));
    if let (Some(cell), Some(free)) = (found, held.iter_mut().find(|one| one.place == 0)) {
        *free = Ginkgo { place: cell as i64 + 1, since: day };
        events.push(Event { minute: 0, who: GINKGO, deed: Deed::Arrived, cell });
    }
}
