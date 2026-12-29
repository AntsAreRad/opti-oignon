//! The mushrooms: the part that shows of what rots the log pile and the leaves. They take nothing of their own from the
//! litter, whose rate already counts their work. They come up some days after good rain, where it is damp and there is
//! something left to rot; they say nothing of the machine, and never stand on the onion's bed or about the apple tree's foot.
//!
//! With a source: sulphur tufts on dead wood from April to the first heavy frosts (First Nature); that warmth and rain
//! govern when the autumn's come up (Kauserud 2008). The millimetres, the days between the rain and them and the days they
//! last are estimated: no figure was found.

use alloc::vec::Vec;

use crate::ground::{self, Ground};
use crate::life::{Chance, Deed, Event, Turf};
use crate::plot::{Kind, Plot, CELLS, WIDE};
use crate::sky::{Sky, ONE};
use crate::year::Year;

pub const FUNGI: usize = 44;
pub const TROOPS: usize = 6;
const COMES: u64 = 80;
const WHERE: u64 = 81;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    /// On the logs.
    Tuft,
    /// In the leaves.
    Funnel,
}

/// One troop: its square plus one, the day it came up, how many caps. Nothing where `place` is 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Troop {
    pub place: i64,
    pub since: i64,
    pub caps: i64,
}

impl Troop {
    pub fn cell(&self) -> usize {
        (self.place - 1).max(0) as usize
    }

    pub fn cap(&self, plot: &Plot) -> Cap {
        if plot.kind[self.cell()] == Kind::Logs { Cap::Tuft } else { Cap::Funnel }
    }

    /// How far it is grown on a day, in hundredths: up in four days.
    pub fn grown(&self, day: i64) -> i64 {
        ((day - self.since + 1) * 25).clamp(0, 100)
    }
}

/// Whether a square is within a metre and a half of the apple tree: nothing comes up there.
fn by_the_apple(plot: &Plot, cell: usize) -> bool {
    let middle = |at: usize| at as i64 * 25 + 12;
    let (east, north) = (middle(cell % WIDE) - i64::from(plot.plan.apple.x), middle(cell / WIDE) - i64::from(plot.plan.apple.y));
    east * east + north * north < 150 * 150
}

/// The rain from ten days ago to four days ago, in tenths of a millimetre.
pub fn soaked(sky: &Sky, day: i64) -> Option<i64> {
    (4..=10).map(|away| sky.day((day - away).max(0)).map(|now| now.rain)).sum()
}

#[allow(clippy::too_many_arguments)]
pub fn dawn(held: &mut [Troop; TROOPS], sky: &Sky, plot: &Plot, ground: &Ground, turf: &[Turf], year: &Year, place: i64, day: i64, chance: &Chance, events: &mut Vec<Event>) -> Option<()> {
    let now = sky.day(day)?;
    for one in held.iter_mut().filter(|one| one.place > 0) {
        // Twelve days, or the first night that freezes them through.
        if day - one.since > 12 || now.low <= -30 {
            *one = Troop::default();
        }
    }
    let frozen = place >= year.hard;
    if frozen || now.low < 0 || !(40..=170).contains(&now.mean) || soaked(sky, day)? < 150 {
        return Some(());
    }
    // The autumn is theirs; on the wood some come from April.
    let odds = |cap| match cap {
        Cap::Tuft => if place > 240 { 9000 } else if place > 100 { 1200 } else { 0 },
        Cap::Funnel => if place > 262 { 9000 } else { 0 },
    };
    for (who, cap) in [Cap::Tuft, Cap::Funnel].into_iter().enumerate() {
        if chance.at(COMES, who, 0) >= odds(cap) {
            continue;
        }
        let clear = |cell: usize| held.iter().all(|one| one.place == 0 || one.cell().abs_diff(cell) > 1);
        let found = (0..160).map(|n| chance.below(CELLS as i64, WHERE, who, n) as usize).find(|cell| {
            let kind = plot.kind[*cell];
            let there = match cap {
                Cap::Tuft => kind == Kind::Logs,
                Cap::Funnel => matches!(kind, Kind::HedgeFoot | Kind::Uncut) && turf[*cell].litter > 20 * 16,
            };
            there && !by_the_apple(plot, *cell) && clear(*cell) && ground::moisture(kind, &ground.cells[*cell], 0) > ONE * 55 / 100
        });
        if let (Some(cell), Some(free)) = (found, held.iter().position(|one| one.place == 0)) {
            held[free] = Troop { place: cell as i64 + 1, since: day, caps: 3 + chance.below(6, WHERE, who, 900) };
            events.push(Event { minute: 0, who: FUNGI, deed: Deed::Fruited, cell });
        }
    }
    Some(())
}
