//! The garden's year: which day each plant opens, turns and falls, and what
//! the blossom of the apple tree comes to. All of it follows from the sky
//! alone, so nothing of it is kept: any year can be asked again.
//!
//! A plant opens when the warmth above a base, added up from a day of the
//! year, reaches a sum; the laws were fitted on sixty years of observers' dates
//! near Potsdam (`tables/year_v1.json`, `scripts/hortus_author_year.py`). A
//! warm end of summer keeps the leaves a little longer.
//!
//! Figures with a source: those laws; blossom killed by frost, a tenth at -2.2
//! degrees and nine tenths at -3.9 when open, -2.8 and -6.1 in the bud before
//! it (Washington State University); two to eight blossoms in a hundred make a
//! whole crop (Penn State). The first leaves of the elder and the hazel, the days a
//! flower lasts and the bees' wants are estimated.

use alloc::vec::Vec;

use allium::ocj;

use crate::plot::Leaf;
use crate::sky::{self, Day, Sky, ONE};

static TABLE: &str = include_str!("../../../opti_oignon/hortus/tables/year_v1.json");

/// What opens, in the order an event names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opens {
    HazelFlower,
    SnowdropFlower,
    ElderLeaf,
    HazelLeaf,
    AppleLeaf,
    MapleFlower,
    BlackthornFlower,
    DandelionFlower,
    BirchLeaf,
    BeechLeaf,
    OakLeaf,
    AshLeaf,
    AppleFlower,
    SpruceShoot,
    PineShoot,
    HawthornFlower,
    ElderFlower,
    ElderRipe,
}

pub const OPENS: [&str; 18] = [
    "hazel_flower", "snowdrop_flower", "elder_leaf", "hazel_leaf", "apple_leaf", "maple_flower", "blackthorn_flower",
    "dandelion_flower", "birch_leaf", "beech_leaf", "oak_leaf", "ash_leaf", "apple_flower", "spruce_shoot", "pine_shoot",
    "hawthorn_flower", "elder_flower", "elder_ripe",
];
const TURNS: [&str; 7] = ["birch_turn", "beech_turn", "oak_turn", "birch_fall", "beech_fall", "oak_fall", "apple_fall"];
/// The days the apple's blossom lasts, from its first flower: the observers count ten to its end.
pub const BLOSSOM: i64 = 10;
/// The days before it when the buds show colour and fear the frost.
const BUDS: i64 = 8;

/// The laws, read once for a garden.
pub struct Laws {
    opens: [[i64; 3]; OPENS.len()],
    turns: [[i64; 3]; TURNS.len()],
    weeks: [i64; 2],
}

fn few<const N: usize>(value: Option<&ocj::Value>) -> Option<[i64; N]> {
    sky::row(value)?.try_into().ok()
}

impl Laws {
    pub fn read() -> Option<Laws> {
        let file = ocj::parse(TABLE.as_bytes(), true).ok()?;
        let (opens, turns) = (file.get("opens")?, file.get("turns")?);
        let mut laws = Laws { opens: [[0; 3]; OPENS.len()], turns: [[0; 3]; TURNS.len()], weeks: few(file.get("weeks"))? };
        for (law, name) in laws.opens.iter_mut().zip(OPENS) {
            *law = few(opens.get(name))?;
        }
        for (law, name) in laws.turns.iter_mut().zip(TURNS) {
            *law = few(turns.get(name))?;
        }
        Some(laws)
    }
}

/// One year of one sky. Every day in it is a place of the year of the northern half, as `Sky::place` counts them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Year {
    /// The day it begins, and how many it has.
    pub first: i64,
    pub days: i64,
    pub opens: [i64; OPENS.len()],
    turns: [i64; TURNS.len()],
    /// The first hard frost of its autumn.
    pub hard: i64,
}

/// A hard frost, in tenths of a degree.
const HARD: i64 = -22;

impl Year {
    /// The year `day` lies in.
    pub fn of(held: &Sky, laws: &Laws, day: i64) -> Option<Year> {
        // 29 February keeps its place in the years that have none, so the first day is one of two.
        let away = held.place(day)?;
        let first = (day - away..=day).find(|day| *day >= 0 && held.place(*day).is_some_and(|place| place < 2))?;
        let mut year = Year { first, days: 0, opens: [365; OPENS.len()], turns: [0; TURNS.len()], hard: 345 };
        let (mut sums, mut late, mut weeks) = ([0i64; OPENS.len()], 0, 0);
        let mut before = -1;
        for day in first..first + 366 {
            let Some(place) = held.place(day).filter(|place| *place > before) else { break };
            before = place;
            year.days += 1;
            let now = held.day(day)?;
            let warm = now.mean;
            if place > 280 && place < year.hard && now.low <= HARD {
                year.hard = place;
            }
            for ((sum, law), open) in sums.iter_mut().zip(&laws.opens).zip(&mut year.opens) {
                if *open == 365 && place >= law[1] {
                    *sum += (warm - law[0]).max(0);
                    if *sum >= law[2] {
                        *open = place;
                    }
                }
            }
            if (laws.weeks[0]..laws.weeks[1]).contains(&place) {
                late += warm;
                weeks += 1;
            }
        }
        // A garden opened late in a sky's first year has no weeks to read: the mean day stands.
        for (turn, law) in year.turns.iter_mut().zip(&laws.turns) {
            let off = if weeks > 0 { (late / weeks - law[1]) * law[2] / 256 } else { 0 };
            *turn = (law[0] + off).clamp(laws.weeks[1] + 1, 345);
        }
        Some(year)
    }

    pub fn holds(&self, day: i64) -> bool {
        (self.first..self.first + self.days).contains(&day)
    }

    pub fn opens(&self, what: Opens) -> i64 {
        self.opens[what as usize]
    }

    /// What opens on a place of the year.
    pub fn opening(&self, place: i64) -> impl Iterator<Item = usize> + '_ {
        (0..OPENS.len()).filter(move |what| self.opens[*what] == place && place < 365)
    }

    /// The day a tree's leaves turn, then the day they are down. Where nobody wrote a kind's dates down it follows one
    /// whose dates are known, some days away (estimated): the birch for the shrubs, the ash, the maple and the aspen, the
    /// beech for the hornbeam.
    pub fn turns(&self, leaf: Leaf) -> (i64, i64) {
        let [birch, beech, oak, birch_down, beech_down, oak_down, apple_down] = self.turns;
        match leaf {
            Leaf::Elder => (birch - 9, birch_down + 7),
            Leaf::Hazel => (birch - 4, birch_down + 12),
            Leaf::Hawthorn => (birch - 6, birch_down + 10),
            Leaf::Blackthorn => (birch - 2, birch_down + 12),
            Leaf::Apple => (apple_down - 15, apple_down + 16),
            Leaf::Oak => (oak, oak_down + 20),
            Leaf::Beech | Leaf::Hornbeam => (beech, beech_down + 18),
            // The ash drops its leaves early, nearly green.
            Leaf::Ash => (birch - 4, birch_down + 4),
            Leaf::Maple | Leaf::Birch | Leaf::Aspen => (birch, birch_down + 14),
            // Gold, then down within some days of the first hard frost.
            Leaf::Ginkgo => (self.hard, self.hard + 3),
            Leaf::Holly | Leaf::Pine | Leaf::Spruce | Leaf::Fir | Leaf::Yew => (366, 400),
        }
    }

    /// The day a tree's first leaf opens; estimated like `turns` where nobody wrote it down.
    pub fn leafs(&self, leaf: Leaf) -> i64 {
        match leaf {
            Leaf::Elder => self.opens(Opens::ElderLeaf),
            Leaf::Hazel => self.opens(Opens::HazelLeaf),
            Leaf::Apple => self.opens(Opens::AppleLeaf),
            Leaf::Hawthorn => self.opens(Opens::HazelLeaf) - 6,
            Leaf::Blackthorn => self.opens(Opens::BlackthornFlower) + 8,
            Leaf::Oak => self.opens(Opens::OakLeaf),
            Leaf::Beech => self.opens(Opens::BeechLeaf),
            Leaf::Hornbeam => self.opens(Opens::BirchLeaf) + 3,
            Leaf::Ash => self.opens(Opens::AshLeaf),
            Leaf::Maple => self.opens(Opens::MapleFlower) + 8,
            Leaf::Birch => self.opens(Opens::BirchLeaf),
            Leaf::Aspen => self.opens(Opens::BirchLeaf) + 5,
            Leaf::Ginkgo => self.opens(Opens::BeechLeaf),
            Leaf::Holly | Leaf::Pine | Leaf::Spruce | Leaf::Fir | Leaf::Yew => -400,
        }
    }

    /// The share of its full leaf a plant has on a place of the year, in 256ths.
    pub fn leaf(&self, leaf: Leaf, place: i64) -> i64 {
        if leaf.stays() {
            return 256;
        }
        let grows = if leaf == Leaf::Elder { 45 } else { 40 };
        let (turn, bare) = self.turns(leaf);
        let out = ((place - self.leafs(leaf)) * 256 / grows).clamp(0, 256);
        out.min(((bare - place) * 256 / (bare - turn)).clamp(0, 256))
    }

    /// How open the apple's blossom is on a place of the year, in 256ths.
    pub fn blossom(&self, place: i64) -> i64 {
        let at = place - self.opens(Opens::AppleFlower);
        if !(0..BLOSSOM).contains(&at) { 0 } else { (at + 1).min(BLOSSOM - at).min(4) * 64 }
    }
}

/// What a night takes of the apple's blossom, in thousandths.
pub fn nipped(low: i64, open: bool) -> i64 {
    let (tenth, most) = if open { (-22, -39) } else { (-28, -61) };
    if low > tenth { 0 } else { (100 + 800 * (tenth - low) / (tenth - most)).min(1000) }
}

/// The quarters of an hour of a day when bees can fly: sun up, twelve degrees, no rain, no strong wind.
pub fn flies(held: &Sky, now: &Day, falls: &[i64; sky::QUARTERS], before: &Day, after: &Day) -> [bool; sky::QUARTERS] {
    let (rise, set) = Sky::sun_up(now);
    let mut out = [false; sky::QUARTERS];
    if now.wind < 80 {
        for (quarter, flies) in out.iter_mut().enumerate() {
            let minute = quarter as i64 * 15;
            *flies = falls[quarter] == 0 && (rise + 60..set - 30).contains(&minute) && held.warmth(now, minute, before, after) >= 120;
        }
    }
    out
}

/// What the apple's blossom came to, told on the day the last petal falls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Crop {
    /// The blossom the frost left, in thousandths.
    pub spared: i64,
    /// Its share the bees could visit, in thousandths.
    pub visited: i64,
    /// The fruit it can set on a tree in full flower, in thousandths of a whole crop.
    pub crop: i64,
}

impl Year {
    pub fn crop(&self, held: &Sky) -> Option<Crop> {
        let opens = self.opens(Opens::AppleFlower);
        // The day a place of this year is: after 28 February, one less in a year without the 29th.
        let day = |place: i64| (self.first + place - 2..=self.first + place).find(|day| held.place(*day) == Some(place));
        // One tenth of the flowers opens each day, and each is good for the bees that day.
        let mut left: Vec<i64> = alloc::vec![100; BLOSSOM as usize];
        let mut seen: Vec<i64> = alloc::vec![0; BLOSSOM as usize];
        for place in opens - BUDS..opens + BLOSSOM {
            let Some(at) = day(place) else { continue };
            let now = held.day(at)?;
            // What the frost takes of a flower it takes of its fruit, visited or not.
            for (turn, (alive, seen)) in left.iter_mut().zip(&mut seen).enumerate() {
                let taken = nipped(now.low, place >= opens + turn as i64);
                *alive -= *alive * taken / 1000;
                *seen = (*seen - *seen * taken / 1000).min(*alive);
            }
            let turn = place - opens;
            if turn >= 0 {
                let flown = flies(held, &now, &held.showers(&now), &held.day((at - 1).max(0))?, &held.day(at + 1)?);
                // Four hours of flight reach every flower that is open.
                let share = flown.iter().filter(|flies| **flies).count().min(16) as i64;
                seen[turn as usize] = left[turn as usize] * share / 16;
            }
        }
        let (spared, visited) = (left.iter().sum(), seen.iter().sum::<i64>());
        // Half the blossom visited in time is a whole crop: two to eight set in a hundred are enough (the half is estimated).
        Some(Crop { spared, visited, crop: (visited * 2).min(1000) })
    }
}

const _: () = assert!(ONE == 1 << 16);
