//! The ground: the water and the warmth of each square, hour by hour.
//!
//! Water is counted in micrometres (a tenth of a millimetre of rain is a
//! hundred), and none is made or lost: what falls is held on the leaves, in the
//! snow, in a puddle or in one of three layers of soil, or it has gone back to
//! the air, down past the roots or over the fence. A square that is offered more
//! than it can drink keeps a puddle, which runs to its lowest neighbour: that is
//! all a flood is here, and nobody draws it.
//!
//! The soil's room and thirst are FAO-56's for a sandy loam; the thirst of the
//! air is Hargreaves's. The warmth of the soil follows the air's by a lag for
//! each depth, fitted on the same station as the sky.

use alloc::vec::Vec;

use crate::light;
use crate::plot::{at, Crown, Kind, Leaf, Plot, CELLS, DEEP, WIDE};
use crate::sky::{self, Day, Sky, ONE};
use crate::year::Year;

/// Water: for each layer, from the top, what it holds dry to a plant, when it has drained, and full.
struct Soil {
    dry: [i64; 3],
    drained: [i64; 3],
    full: [i64; 3],
    /// What it can drink in an hour.
    drinks: i64,
}

const LOAM: Soil = Soil { dry: [11000, 33000, 66000], drained: [23000, 69000, 138000], full: [43000, 129000, 258000], drinks: 25000 };
/// The path: gravel over the same soil, trodden hard.
const GRAVEL: Soil = Soil { dry: [2000, 33000, 66000], drained: [8000, 66000, 138000], full: [35000, 105000, 258000], drinks: 9000 };
/// The part of what is over its hold that a layer lets down in an hour.
const LETS_DOWN: [i64; 3] = [4, 12, 24];
/// What a square keeps standing before it runs.
const STANDS: i64 = 1500;
/// Lags of the soil's warmth behind the air's in a day, and its gain, in 256ths: at 2, 10 and 30 cm.
const LAG: [i64; 3] = [128, 102, 60];
const GAIN: [i64; 3] = [289, 297, 284];
const OFFSET: [i64; 3] = [3, 1, 4];

/// One square's own state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cell {
    pub leaf: i64,
    pub snow: i64,
    pub pond: i64,
    pub soil: [i64; 3],
    /// Tenths of a degree, times 256, at 2, 10 and 30 cm.
    pub warm: [i64; 3],
}

impl Cell {
    fn holds(&self) -> i64 {
        self.leaf + self.snow + self.pond + self.soil.iter().sum::<i64>()
    }
}

/// Where a day's water went, summed over the plot, in micrometres times squares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub fell: i64,
    pub to_air: i64,
    pub drunk: i64,
    pub down: i64,
    pub over: i64,
}

impl Ledger {
    pub fn add(&mut self, other: &Ledger) {
        self.fell += other.fell;
        self.to_air += other.to_air;
        self.drunk += other.drunk;
        self.down += other.down;
        self.over += other.over;
    }
}

/// The air over the plot for one day, and what the crowns make of it.
pub struct Air<'a> {
    pub now: &'a Day,
    pub quarters: [i64; sky::QUARTERS],
    /// Each square's share of the day's light, Q16, and each hour's.
    pub share: Vec<i64>,
    pub hours: [i64; 24],
    pub crowned: Vec<i64>,
    /// What the air would drink of open wet grass that day, in micrometres.
    pub thirst: i64,
}

impl<'a> Air<'a> {
    pub fn over(crowns: &[Crown], held: &Sky, year: &Year, now: &'a Day, sine: &[i64]) -> Option<Air<'a>> {
        let place = held.place(now.day)?;
        let (share, hours) = light::day(crowns, year, now, place, held.south, sine);
        Some(Air { now, quarters: held.showers(now), share, hours, crowned: crowned(crowns, year, place), thirst: thirst(now) })
    }
}

pub struct Ground {
    pub cells: Vec<Cell>,
}

fn soil(kind: Kind) -> &'static Soil {
    if kind == Kind::Path { &GRAVEL } else { &LOAM }
}

/// The share of a square its low plants cover, in 256ths, and what their leaves can keep of a shower.
pub fn cover(kind: Kind) -> (i64, i64) {
    match kind {
        Kind::Path => (8, 50),
        Kind::Bed => (0, 0),
        Kind::Logs => (60, 900),
        Kind::Border => (170, 500),
        Kind::Lawn => (225, 600),
        Kind::Uncut => (240, 1100),
        Kind::HedgeFoot => (190, 700),
        Kind::Hedge | Kind::Bramble => (235, 1400),
    }
}

/// The thirst of the air for a day, in micrometres (Hargreaves; `power` is the sun's above the air, in hundredths of a millimetre).
pub fn thirst(now: &Day) -> i64 {
    let warm = (now.mean + 178).max(0);
    23 * now.power * warm * light::root((now.high - now.low) * 1000) / 1_000_000
}

impl Ground {
    /// The ground as it lies when it has drained, at the warmth of the day it opens on.
    pub fn drained(plot: &Plot, now: &Day) -> Ground {
        let cells = plot.kind.iter()
            .map(|kind| Cell { soil: soil(*kind).drained, warm: [now.mean * 256; 3], ..Cell::default() })
            .collect();
        Ground { cells }
    }

    pub fn holds(&self) -> i64 {
        self.cells.iter().map(Cell::holds).sum()
    }

    /// One hour passes over the ground.
    pub fn hour(&mut self, plot: &Plot, air: &Air, hour: usize) -> Ledger {
        let mut ledger = Ledger::default();
        let now = air.now;
        let falls: i64 = air.quarters[4 * hour..4 * hour + 4].iter().sum::<i64>() * 100;
        let (rain, white) = match now.form {
            sky::SNOW => (0, falls),
            sky::SLEET => (falls - falls / 2, falls / 2),
            _ => (falls, 0),
        };
        let melts = now.mean.max(0) * sky::MELT * 10 / 24;
        for cell in 0..CELLS {
            let wants = (air.thirst * air.hours[hour] >> 16) * air.share[cell] >> 16;
            self.one(plot.kind[cell], cell, rain, white, melts, wants, air.crowned[cell], &mut ledger);
        }
        if self.cells.iter().any(|one| one.pond > STANDS) {
            self.run(plot, &mut ledger);
        }
        ledger
    }

    /// The day is over: the soil's warmth moves towards the air's.
    pub fn close(&mut self, air: &Air) {
        let mean = air.now.mean;
        for (one, light) in self.cells.iter_mut().zip(&air.share) {
            for depth in 0..3 {
                // What the soil has over the air it owes to the sun: a shaded square has less of it.
                let over = mean * (GAIN[depth] - 256) + OFFSET[depth] * 256;
                let goal = mean * 256 + if over > 0 { over * light >> 16 } else { over };
                // Under snow the frost comes in slowly.
                let lag = if one.snow > 8000 && goal < one.warm[depth] { LAG[depth] / 4 } else { LAG[depth] };
                one.warm[depth] += (goal - one.warm[depth]) * lag / 256;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn one(&mut self, kind: Kind, cell: usize, rain: i64, white: i64, melts: i64, wants: i64, crowned: i64, ledger: &mut Ledger) {
        let (covers, keeps) = cover(kind);
        let earth = soil(kind);
        let one = &mut self.cells[cell];
        ledger.fell += rain + white;
        one.snow += white;
        let melted = one.snow.min(melts);
        one.snow -= melted;
        let caught = rain.min((keeps + 6 * crowned) - one.leaf).max(0);
        one.leaf += caught;
        one.pond += rain - caught + melted;
        // What stands is drunk, as fast as the soil can and as far as it has room; frozen soil drinks a fifth.
        let drinks = if one.warm[0] < 0 { earth.drinks / 5 } else { earth.drinks };
        let mut taken = one.pond.min(drinks);
        for layer in 0..2 {
            let room = (earth.full[layer] - one.soil[layer]).clamp(0, taken);
            one.soil[layer] += room;
            one.pond -= room;
            taken -= room;
        }
        // The air drinks the leaves first, then what stands, then the bare soil, then through the plants.
        let mut left = wants;
        for wet in [&mut one.leaf, &mut one.pond] {
            let gone = left.min(*wet);
            *wet -= gone;
            left -= gone;
            ledger.to_air += gone;
        }
        let bare = left * (256 - covers) / 256;
        let floor = earth.dry[0] / 2;
        let gone = (bare * (one.soil[0] - floor).max(0) / (earth.drained[0] - floor)).min(bare).min((one.soil[0] - floor).max(0));
        one.soil[0] -= gone;
        ledger.to_air += gone;
        // Low plants drink from the two upper layers, a crown from the two lower ones.
        let low = left - bare;
        for (layer, part) in [(0, low / 2), (1, low - low / 2 + left * crowned / 1024), (2, left * crowned / 512)] {
            let easy = (earth.drained[layer] - earth.dry[layer]) * 6 / 10;
            let there = (one.soil[layer] - earth.dry[layer]).max(0);
            let gone = (part * there.min(easy) / easy).min(there);
            one.soil[layer] -= gone;
            ledger.drunk += gone;
        }
        for layer in 0..3 {
            let over = (one.soil[layer] - earth.drained[layer]).max(0) / LETS_DOWN[layer];
            let moved = if layer < 2 { over.min(earth.full[layer + 1] - one.soil[layer + 1]).max(0) } else { over };
            one.soil[layer] -= moved;
            if layer < 2 {
                one.soil[layer + 1] += moved;
            } else {
                ledger.down += moved;
            }
        }
    }

    /// Puddles run to the lowest of the four squares beside them, half the step at a time; the plot's front is open.
    fn run(&mut self, plot: &Plot, ledger: &mut Ledger) {
        for _ in 0..4 {
            let level: Vec<i64> = self.cells.iter().zip(&plot.height).map(|(one, height)| one.pond + height * 1000).collect();
            let mut moves: Vec<(usize, Option<usize>, i64)> = Vec::new();
            for y in 0..DEEP {
                for x in 0..WIDE {
                    let cell = at(x, y);
                    let stands = self.cells[cell].pond - STANDS;
                    if stands <= 0 {
                        continue;
                    }
                    let mut lowest = (level[cell], None);
                    for (there, beside) in [(x > 0, cell.wrapping_sub(1)), (x + 1 < WIDE, cell + 1), (y > 0, cell.wrapping_sub(WIDE)), (y + 1 < DEEP, cell + WIDE)] {
                        if there && level[beside] < lowest.0 {
                            lowest = (level[beside], Some(beside));
                        }
                    }
                    if y == 0 {
                        moves.push((cell, None, stands / 2));
                    } else if let (lower, Some(beside)) = lowest {
                        moves.push((cell, Some(beside), stands.min((level[cell] - lower) / 2)));
                    }
                }
            }
            for (from, to, much) in moves {
                self.cells[from].pond -= much;
                match to {
                    Some(to) => self.cells[to].pond += much,
                    None => ledger.over += much,
                }
            }
        }
    }
}

/// How much of a square a crown in leaf stands over, in 256ths.
fn crowned(crowns: &[Crown], year: &Year, place: i64) -> Vec<i64> {
    let side = crate::plot::SIDE;
    let out = |leaf: Leaf| year.leaf(leaf, place);
    (0..CELLS)
        .map(|cell| {
            let (x, y) = ((cell % WIDE) as i64 * side + side / 2, (cell / WIDE) as i64 * side + side / 2);
            let over = |crown: &&Crown| (x - crown.x).pow(2) + (y - crown.y).pow(2) < crown.radius * crown.radius;
            crowns.iter().filter(over).map(|crown| out(crown.leaf)).max().unwrap_or(0)
        })
        .collect()
}

/// Q16 of a layer's drinkable water that is there: 0 when a plant finds none, 65536 when it has drained.
pub fn moisture(kind: Kind, one: &Cell, layer: usize) -> i64 {
    let earth = soil(kind);
    ((one.soil[layer] - earth.dry[layer]) * ONE / (earth.drained[layer] - earth.dry[layer])).max(0)
}
