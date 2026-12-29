//! Trees that sow themselves: from the wood and the hedge, by the wind, a jay, a mouse or a blackbird. In the lawn the first
//! cut has them; under the hedge they wait in the shade for years, and one that reaches its height is a shrub of the hedge.
//!
//! With a source: who carries what (Kollmann and Pirl 1995, Jordano and Schupp 2000, the garden's plan names them). How many
//! come up, how fast they grow and how many are eaten are estimated.

use alloc::vec::Vec;

use crate::ground::Air;
use crate::life::{Chance, Deed, Event};
use crate::plot::{Kind, Leaf, Plot, CELLS};
use crate::sky::ONE;

pub const SAPLING: usize = 49;
pub const SAPLINGS: usize = 10;
const COMES: u64 = 100;
const WHAT: u64 = 101;
const WHERE: u64 = 102;
const DIES: u64 = 103;

/// What can come up, in the order its number is kept: the last three by a bird.
pub const SOWN: [Leaf; 9] = [Leaf::Birch, Leaf::Maple, Leaf::Ash, Leaf::Oak, Leaf::Beech, Leaf::Hazel, Leaf::Elder, Leaf::Hawthorn, Leaf::Holly];

/// One seedling: its square plus one, what it is, the day it came up, its height in millimetres.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sapling {
    pub place: i64,
    pub kind: i64,
    pub since: i64,
    pub tall: i64,
}

impl Sapling {
    pub fn cell(&self) -> usize {
        (self.place - 1).max(0) as usize
    }

    pub fn leaf(&self) -> Leaf {
        SOWN[self.kind.clamp(0, SOWN.len() as i64 - 1) as usize]
    }
}

/// Whether a parent stands near: in the wood, in the hedge, or on the plot.
fn near(plot: &Plot, leaf: Leaf) -> bool {
    let plan = &plot.plan;
    plan.trees.iter().chain(&plan.hedge).any(|tree| tree.kind == leaf) || leaf == Leaf::Elder
}

/// The most a seedling stands, in millimetres.
const HIGH: i64 = 1500;

pub fn dawn(held: &mut [Sapling; SAPLINGS], plot: &Plot, place: i64, day: i64, chance: &Chance, events: &mut Vec<Event>) {
    if !(95..150).contains(&place) || chance.at(COMES, 0, 0) >= 3600 {
        return;
    }
    let near: Vec<usize> = (0..SOWN.len()).filter(|n| near(plot, SOWN[*n])).collect();
    let what = near[chance.below(near.len() as i64, WHAT, 0, 0) as usize];
    let clear = |cell: usize| held.iter().all(|one| one.place == 0 || one.cell().abs_diff(cell) > 1);
    // A bird drops its seeds under the perch, the wind anywhere.
    let bird = what >= 6;
    let found = (0..100).map(|n| chance.below(CELLS as i64, WHERE, 0, n) as usize).find(|cell| {
        clear(*cell) && match plot.kind[*cell] {
            Kind::HedgeFoot => true,
            Kind::Uncut | Kind::Lawn | Kind::Border => !bird,
            _ => false,
        }
    });
    if let (Some(cell), Some(free)) = (found, held.iter().position(|one| one.place == 0)) {
        held[free] = Sapling { place: cell as i64 + 1, kind: what as i64, since: day, tall: 40 };
        events.push(Event { minute: 0, who: SAPLING, deed: Deed::Arrived, cell });
    }
}

/// The day is over: they grow by their light, the mower has those in its way, and the rest is thinned.
pub fn dusk(held: &mut [Sapling; SAPLINGS], plot: &Plot, air: &Air, place: i64, cut: [bool; 2], chance: &Chance) {
    for (who, one) in held.iter_mut().enumerate().filter(|(_, one)| one.place > 0) {
        let kind = plot.kind[one.cell()];
        let mown = (cut[0] && kind == Kind::Lawn) || (cut[1] && kind == Kind::Uncut);
        // Mice, slugs and the shade take six in ten the first year, fewer as they grow.
        let odds = if one.tall < 200 { 150 } else { 25 };
        if mown || chance.at(DIES, who, 0) < odds {
            *one = Sapling::default();
            continue;
        }
        if (115..245).contains(&place) {
            // Four hundred millimetres a year in full light, a fifth of it in deep shade.
            let light = air.share[one.cell()].max(ONE / 5);
            one.tall += (light * 400 / 130 + chance.at(DIES, who, 1)) >> 16;
        }
        // Cut back with the hedge from there on.
        one.tall = one.tall.min(HIGH);
    }
}
