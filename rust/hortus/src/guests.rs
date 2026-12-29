//! Those who pass: the hedgehog, by night only, some autumns with her young behind her; the song thrush, who breaks snails on
//! her stone after rain; the snails; the glow-worms of a warm June.
//!
//! The hedgehog comes through the gap in the fence, works the grass quarter by quarter, takes the worms that are out, and may
//! leave at any of them. She is out from an hour after the sun has set to an hour before it rises, never else, and sleeps the
//! cold months. Her young are two or three from their first night to their last, some ten nights on.
//!
//! With a source: the night, the winter's sleep from late October to January and its end from mid March to May, two or three
//! young weaned, ten nights behind their mother, some two years of life (British Hedgehog Preservation Society, People's Trust
//! for Endangered Species, Pro Igel, Rasmussen 2019). How often one passes is estimated.

use alloc::vec::Vec;

use crate::ground::{Air, Ground};
use crate::life::{self, Chance, Deed, Event, Turf, Where};
use crate::plot::{Kind, Plot, CELLS, WIDE};
use crate::sky::{Day, Sky, ONE};

pub const HEDGEHOG: usize = 45;
pub const YOUNG: usize = 46;
pub const THRUSH: usize = 47;

const COMES: u64 = 90;
const STEPS: u64 = 91;
const TAKES: u64 = 92;
const GOES: u64 = 93;
const SLEEPS: u64 = 94;
const LITTER: u64 = 95;
const DIES: u64 = 96;
const SNAIL: u64 = 97;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guests {
    /// The hedgehog's number, what it has eaten (0 to 1000), and whether it sleeps the winter.
    pub number: i64,
    pub fed: i64,
    pub asleep: i64,
    pub place: Where,
    /// Two copies of the gene of boldness, 0 or 1 each: a bold one comes more often and stays longer.
    pub bold: [i64; 2],
    /// The first night her young are out this year, a day, and how many they are; 0 when there are none.
    pub litter: i64,
    pub young: i64,
    pub thrush: Where,
    pub snails: i64,
    /// The shells about the stone.
    pub shells: i64,
}

/// The square of the gap in the pole fence: at the wild corner's side, whichever that is.
pub fn gap(plot: &Plot) -> usize {
    let across = if plot.plan.turned { WIDE - 6 } else { 5 };
    20 * WIDE + across
}

/// Whether a minute is in the hedgehog's night.
pub fn night(now: &Day, minute: i64) -> bool {
    let (rise, set) = Sky::sun_up(now);
    minute < rise - 60 || minute >= set + 60
}

fn grass(plot: &Plot, cell: usize) -> bool {
    matches!(plot.kind[cell], Kind::Lawn | Kind::Uncut | Kind::HedgeFoot | Kind::Border)
}

impl Guests {
    pub fn opened(place: i64, chance: &Chance) -> Guests {
        let bold = [0, 1].map(|copy| i64::from(chance.at(LITTER, 0, 10 + copy) < 26000));
        Guests { number: 1, fed: 600, asleep: i64::from(!(90..315).contains(&place)), place: Where::Away, bold, litter: 0, young: 0, thrush: Where::Away, snails: 60, shells: 3 }
    }

    /// Whether her young are with her on the night a day opens or closes.
    pub fn behind(&self, day: i64) -> bool {
        self.litter > 0 && (self.litter..self.litter + 10).contains(&day)
    }

    pub fn dawn(&mut self, air: &Air, place: i64, day: i64, chance: &Chance, events: &mut Vec<Event>) {
        if self.litter > 0 && day > self.litter + 10 {
            // The hours after their last midnight are still that night's. They go their own way, all of them: how many they are never falls.
            (self.litter, self.young) = (0, 0);
        }
        let mean = air.now.mean;
        if self.asleep == 0 && self.litter == 0 && (place > 300 || place < 60) {
            // It goes when the cold has come to stay, by early January at the latest.
            let odds = if mean < 50 { 7000 } else if mean < 90 { 1800 } else { 200 };
            if chance.at(SLEEPS, 0, 0) < odds || place < 10 {
                self.asleep = 1;
                events.push(Event { minute: 0, who: HEDGEHOG, deed: Deed::Slept, cell: 0 });
            }
        } else if self.asleep == 1 && (74..=135).contains(&place) && (place > 130 || chance.at(SLEEPS, 0, 1) < if mean > 80 { 5000 } else { 900 }) {
            self.asleep = 0;
            events.push(Event { minute: 0, who: HEDGEHOG, deed: Deed::Woke, cell: 0 });
        }
        if place == 230 && self.asleep == 0 && chance.at(LITTER, 0, 0) < 26000 {
            // A year in two or three there is a nest within reach: the first night out falls between late August and late October.
            self.litter = day + 10 + chance.below(55, LITTER, 0, 1);
            self.young = 2 + i64::from(chance.at(LITTER, 0, 2) < 32768);
        }
        if self.litter == 0 && chance.at(DIES, 0, 0) < 90 {
            // Another passes from now on. One copy of its gene is the old one's, as often as not its young's.
            let came = usize::from(chance.at(DIES, 0, 1) < 32768);
            self.bold = [self.bold[came], i64::from(chance.at(DIES, 0, 2) < 26000)];
            self.number += 1;
            (self.fed, self.place) = (600, Where::Away);
        }
    }

    /// A quarter of the night for the hedgehog, of the day for the thrush.
    #[allow(clippy::too_many_arguments)]
    pub fn quarter(&mut self, plot: &Plot, ground: &Ground, air: &Air, turf: &mut [Turf], day: i64, chance: &Chance, quarter: usize, events: &mut Vec<Event>) {
        let minute = quarter as i64 * 15;
        let falls = air.quarters[quarter];
        self.walks(plot, ground, air, turf, day, chance, quarter, events);
        // The thrush: in the light, on the damp mornings when the snails are about.
        let (rise, set) = Sky::sun_up(air.now);
        let damp = crate::ground::moisture(Kind::HedgeFoot, &ground.cells[gap(plot)], 0) > ONE * 6 / 10;
        let open = (rise..set - 30).contains(&minute) && falls < 5 && air.now.mean > 20;
        self.thrush = match self.thrush {
            Where::Away if open && self.snails > 8 && chance.at(COMES, 1, quarter) < if damp { 40 + self.snails * 16 } else { 10 + self.snails * 4 } => {
                events.push(Event { minute, who: THRUSH, deed: Deed::Came, cell: 0 });
                Where::Hedge
            }
            Where::Hedge if !open || chance.at(GOES, 1, quarter) < 24000 => Where::Away,
            Where::Hedge => {
                if chance.at(TAKES, 1, quarter) < 30000 {
                    self.snails -= 1;
                    self.shells = (self.shells + 1).min(9);
                    events.push(Event { minute, who: THRUSH, deed: Deed::Smashed, cell: 0 });
                }
                Where::Hedge
            }
            held => held,
        };
    }

    #[allow(clippy::too_many_arguments)]
    fn walks(&mut self, plot: &Plot, ground: &Ground, air: &Air, turf: &mut [Turf], day: i64, chance: &Chance, quarter: usize, events: &mut Vec<Event>) {
        let minute = quarter as i64 * 15;
        let falls = air.quarters[quarter];
        let dark = night(air.now, minute);
        // The night after a midnight is the day before's.
        let evening = if minute < 720 { day - 1 } else { day };
        let behind = self.behind(evening);
        let say = |deed, cell| Event { minute, who: if behind { YOUNG } else { HEDGEHOG }, deed, cell };
        match self.place {
            Where::Ground(cell) if !dark => {
                self.place = Where::Away;
                events.push(say(Deed::Left, cell));
            }
            _ if !dark || self.asleep == 1 => self.place = Where::Away,
            Where::Ground(cell) => {
                let mut here = cell;
                for turn in 0..4 {
                    let there = life::step(plot, here, chance.at(STEPS, 0, quarter * 4 + turn));
                    if grass(plot, there) {
                        here = there;
                    }
                    let out = life::risen(&turf[here], &ground.cells[here], plot.kind[here], true, falls, chance.at(TAKES, 2, quarter * 4 + turn));
                    if out > 0 && chance.at(TAKES, 0, quarter * 4 + turn) < 36000 {
                        turf[here].worms -= 1;
                        self.fed = (self.fed + 60).min(1000);
                        events.push(say(Deed::Took, here));
                    } else if self.snails > 5 && chance.at(TAKES, 3, quarter * 4 + turn) < 900 {
                        self.snails -= 1;
                        self.fed = (self.fed + 40).min(1000);
                    }
                }
                self.place = Where::Ground(here);
                let calm = 1 + self.bold[0] + self.bold[1];
                if chance.at(GOES, 0, quarter) < (9000 + self.fed * 12) / calm.min(2) {
                    self.place = Where::Away;
                    events.push(say(Deed::Left, here));
                }
            }
            _ => {
                let wet = crate::ground::moisture(Kind::Lawn, &ground.cells[CELLS / 2], 0) > ONE * 7 / 10;
                let warm = air.now.mean > 40;
                let bold = 2 + self.bold[0] + self.bold[1];
                let odds = 260 * bold * if wet { 2 } else { 1 } * if behind { 3 } else { 1 } / if warm { 1 } else { 4 };
                if chance.at(COMES, 0, quarter) < odds {
                    let cell = gap(plot);
                    self.place = Where::Ground(cell);
                    events.push(say(Deed::Came, cell));
                }
            }
        }
    }

    pub fn dusk(&mut self, air: &Air, place: i64, chance: &Chance) {
        self.fed = (self.fed - if self.asleep == 1 { 2 } else { 45 } + chance.below(80, TAKES, 9, 0)).clamp(0, 1000);
        // Snails: two a square metre of the margins; they breed in the damp of the warm months.
        let mild = (80..290).contains(&place) && air.now.mean > 70;
        if mild {
            let room = (110 - self.snails).max(0);
            self.snails += (room * if air.now.wet { 1700 } else { 400 } + chance.at(SNAIL, 0, 0)) >> 16;
        }
        self.snails -= (self.snails * 160 + chance.at(SNAIL, 0, 1)) >> 16;
        self.snails = self.snails.max(4);
        // The rain and the mower scatter the shells.
        if self.shells > 0 && chance.at(SNAIL, 0, 2) < 4500 {
            self.shells -= 1;
        }
    }
}

/// How many glow-worms are alight on a night: from mid June to early August, when it stays warm and dry.
pub fn glowing(now: &Day, place: i64) -> i64 {
    if !(160..222).contains(&place) || now.low < 85 || now.rain > 30 { 0 } else { (1 + (now.low - 85) / 25 + now.day % 2).min(4) }
}
