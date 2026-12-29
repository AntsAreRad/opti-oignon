//! The onion of this garden, in its own bed: its leaves, its bulb, its rests and its flowers, a day at a time.
//!
//! With a source: a leaf for so much warmth, a bulb that fills when the days are long, leaves that lie down when it is full, a
//! rest after, and a stem of flowers for a bulb large enough that has had its winter (Brewster 2008). It sleeps through the
//! winter, as the being's own engine has it. The numbers between are estimated. It drinks from its bed as the bed is, and
//! changes nothing in the garden: with another onion, or none, it is the same garden.

use alloc::vec::Vec;

use crate::ground::{moisture, Air, Ground};
use crate::life::{Deed, Event};
use crate::plot::Kind;
use crate::sky::ONE;

pub const ONION: usize = 50;
/// Numbers it keeps.
pub const KEPT: usize = 7;

/// Where it is in its year, in the order of its number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    /// Its leaves are gone and its bulb is whole: the rest after the summer.
    #[default]
    Rests,
    Leaf,
    /// The days are long: what its leaves make goes to the bulb, or to the flowers first.
    Fills,
    /// Its leaves have lain down, and dry.
    Dries,
    /// Asleep, from the first day of winter until the ground is warm.
    Winter,
}

pub const PHASES: [Phase; 5] = [Phase::Rests, Phase::Leaf, Phase::Fills, Phase::Dries, Phase::Winter];

/// The places of the year out of winter: from March to the end of November.
const AWAKE: core::ops::Range<i64> = 59..334;
/// The day long enough for the bulb, in minutes.
const LONG: i64 = 930;
/// Warmth over five degrees, in tenths of a degree and day: for a leaf, for a bulb, for one that flowers, for its flowers to open.
const ONE_LEAF: i64 = 700;
const FULL: i64 = 6000;
const SEEDS: i64 = 9000;
const OPEN: i64 = 2200;
/// Days of cold, and how large a bulb, for flowers; what they take of it.
const COLD: i64 = 60;
const LARGE: i64 = 700;
const TAKES: i64 = 350;
/// Days: its leaves dry, it rests.
const DRIES: i64 = 21;
const RESTS: i64 = 50;
/// Thousandths: the most leaves, and the largest bulb.
pub const LEAVES: i64 = 9000;
pub const WHOLE: i64 = 1000;

/// `since` is the day its phase began, `warm` the warmth since; `leaves` in thousandths of a leaf, `bulb` in thousandths of the
/// largest it can be; `cold` the days of cold it has had; `flowers` 1 when their stem is up, 2 when they are open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Onion {
    pub phase: Phase,
    pub since: i64,
    pub warm: i64,
    pub leaves: i64,
    pub bulb: i64,
    pub cold: i64,
    pub flowers: i64,
}

impl Onion {
    /// As a garden opens: planted the autumn before, asleep or in leaf by the season.
    pub fn opened(place: i64, day: i64) -> Onion {
        let phase = if AWAKE.contains(&place) { Phase::Leaf } else { Phase::Winter };
        Onion { phase, since: day, leaves: 2000, bulb: 650, cold: if place < AWAKE.start { place + 25 } else { 0 }, ..Onion::default() }
    }

    /// What it has come to by this morning.
    pub fn dawn(&mut self, air: &Air, ground: &Ground, bed: usize, place: i64, day: i64, events: &mut Vec<Event>) {
        let here = &ground.cells[bed];
        let (rested, awake) = (day - self.since, AWAKE.contains(&place));
        let (next, said) = match self.phase {
            Phase::Rests | Phase::Leaf if !awake => (Phase::Winter, Some(Deed::Slept)),
            Phase::Winter if awake && here.warm[1] > 50 * 256 => (Phase::Leaf, Some(Deed::Woke)),
            // Cooler and moist: what it puts up now stands until the winter.
            Phase::Rests if rested >= RESTS && air.now.mean < 170 && moisture(Kind::Bed, here, 1) > ONE / 2 => (Phase::Leaf, Some(Deed::Woke)),
            Phase::Leaf if place < 200 && air.now.daylight >= LONG && self.leaves >= 3000 => {
                self.flowers = i64::from(self.cold >= COLD && self.bulb >= LARGE);
                self.cold = 0;
                (Phase::Fills, (self.flowers == 1).then_some(Deed::Rose))
            }
            Phase::Fills if self.warm >= if self.flowers > 0 { SEEDS } else { FULL } || place > 270 => (Phase::Dries, Some(Deed::Laid)),
            Phase::Dries if rested >= DRIES => {
                (self.leaves, self.flowers) = (0, 0);
                (Phase::Rests, None)
            }
            held => {
                if held == Phase::Fills && self.flowers == 1 && self.warm >= OPEN {
                    self.flowers = 2;
                    events.push(Event { minute: 0, who: ONION, deed: Deed::Opened, cell: bed });
                }
                return;
            }
        };
        (self.phase, self.since, self.warm) = (next, day, 0);
        events.extend(said.map(|deed| Event { minute: 0, who: ONION, deed, cell: bed }));
    }

    /// What the day gave it.
    pub fn dusk(&mut self, air: &Air, ground: &Ground, bed: usize) {
        let warm = (air.now.mean - 50).max(0);
        let dry = moisture(Kind::Bed, &ground.cells[bed], 0) < ONE / 4 && moisture(Kind::Bed, &ground.cells[bed], 1) < ONE / 4;
        let grown = if dry { warm / 2 } else { warm };
        self.warm += warm;
        self.cold += i64::from((0..100).contains(&air.now.mean));
        match self.phase {
            Phase::Leaf | Phase::Fills => self.leaves = (self.leaves + grown * 1000 / ONE_LEAF).min(LEAVES),
            // The frost takes what stands, a little at a time.
            Phase::Winter => self.leaves = (self.leaves - 25).max(0),
            _ => {}
        }
        if self.phase == Phase::Fills {
            // In a year of flowers the bulb gives before it is given to.
            let gives = if self.flowers > 0 { -(TAKES * warm + SEEDS / 2) / SEEDS } else { (600 * grown * self.leaves / LEAVES + FULL / 2) / FULL };
            self.bulb = (self.bulb + gives).clamp(200, WHOLE);
        }
    }

    pub fn numbers(&self) -> [i64; KEPT] {
        let phase = PHASES.iter().position(|one| *one == self.phase).unwrap_or(0) as i64;
        [phase, self.since, self.warm, self.leaves, self.bulb, self.cold, self.flowers]
    }

    /// The onion those numbers say, or nothing.
    pub fn from_numbers(said: &[i64]) -> Option<Onion> {
        let &[phase, since, warm, leaves, bulb, cold, flowers] = said else { return None };
        let phase = *PHASES.get(usize::try_from(phase).ok()?)?;
        let held = (0..crate::sky::DAYS_END).contains(&since) && (0..=1 << 24).contains(&warm) && (0..=LEAVES).contains(&leaves) && (0..=WHOLE).contains(&bulb);
        (held && (0..=1 << 24).contains(&cold) && (0..=2).contains(&flowers)).then_some(Onion { phase, since, warm, leaves, bulb, cold, flowers })
    }
}
