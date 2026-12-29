//! A garden: its sky, its plot, its ground and its life, carried from one day to the next.

use alloc::vec::Vec;

use crate::ground::{Air, Cell, Ground, Ledger};
use crate::insects::{Colony, Insects, COLONIES, STAGES};
use crate::life::{Bird, Chance, Event, Life, Turf, Where, BIRDS, MOWS};
use crate::plot::{Plot, CELLS};
use crate::sky::{self, Sky};

/// Numbers a square keeps, and a bird.
const SQUARE: usize = 15;
const BIRD: usize = 5;
const HEAD: usize = 2;
/// Numbers a nest keeps, and all the other insects together.
const NEST: usize = 7 + STAGES;
const SMALL: usize = 11;
const KNOWN: usize = HEAD + BIRDS * BIRD + COLONIES * NEST + SMALL;
pub const NUMBERS: usize = KNOWN + CELLS * SQUARE;

/// What does not change while a garden lives.
pub struct World {
    pub seed: [u8; 32],
    pub sky: Sky,
    pub plot: Plot,
    sine: Vec<i64>,
}

impl World {
    pub fn new(seed: &[u8; 32], identity: &[u8; 16], south: bool) -> Option<World> {
        Some(World { seed: *seed, sky: Sky::new(seed, identity, south)?, plot: Plot::drawn(seed), sine: sky::waves()? })
    }
}

/// What changes. `day` is the next to be lived, from its midnight.
pub struct Garden {
    pub day: i64,
    pub ground: Ground,
    pub life: Life,
    pub insects: Insects,
}

/// What a day, or the part of it asked for, left behind.
pub struct Passed {
    pub ledger: Ledger,
    pub events: Vec<Event>,
}

impl Garden {
    pub fn opened(world: &World, day: i64) -> Option<Garden> {
        let now = world.sky.day(day)?;
        Some(Garden { day, ground: Ground::drained(&world.plot, &now), life: Life::opened(&world.plot, &world.seed), insects: Insects::opened(&world.plot, &Chance::of(&world.seed, 1)) })
    }

    /// Lives one whole day.
    pub fn live(&mut self, world: &World) -> Option<Passed> {
        self.until(world, 96)
    }

    /// Lives the first `quarters` of the day; the state belongs to a day only when all 96 have passed.
    pub fn until(&mut self, world: &World, quarters: usize) -> Option<Passed> {
        let now = world.sky.day(self.day)?;
        let air = Air::over(&world.plot, &world.sky, &now, &world.sine)?;
        let chance = Chance::of(&world.seed, self.day);
        let mut passed = Passed { ledger: Ledger::default(), events: Vec::new() };
        self.life.dawn(self.day, &chance, &mut passed.events);
        let place = world.sky.place(self.day)?;
        self.insects.dawn(&world.plot, place, &mut passed.events);
        let before = world.sky.day((self.day - 1).max(0))?;
        let recent = (1..4).any(|away| world.sky.wet((self.day - away).max(0)) == Some(true));
        let flight = self.insects.flight(&air, &before, recent, place);
        for quarter in 0..quarters.min(96) {
            if quarter % 4 == 0 {
                passed.ledger.add(&self.ground.hour(&world.plot, &air, quarter / 4));
                self.insects.hour(&world.plot, &self.ground, &air, quarter / 4);
            }
            if quarter == MOWS {
                self.life.mow(&world.plot, &air, place, &mut passed.events);
            }
            self.life.quarter(&world.plot, &self.ground, &air, &chance, quarter, self.insects.feast(), &mut passed.events);
            self.insects.quarter(&world.plot, &self.ground, &air, &mut self.life.birds, &chance, quarter, flight, &mut passed.events);
        }
        if quarters >= 96 {
            self.ground.close(&air);
            self.life.dusk(&world.plot, &self.ground, &air, &chance);
            self.insects.dusk(&self.ground, &air, place, &chance);
            self.day += 1;
        }
        Some(passed)
    }

    /// Some quarters of the day for the queens alone, the birds staying where they are: an experiment on one of them,
    /// with the draws of another day for each `turn`.
    pub fn dig(&mut self, world: &World, quarters: core::ops::Range<usize>, turn: i64) -> Option<Vec<Event>> {
        let now = world.sky.day(self.day)?;
        let air = Air::over(&world.plot, &world.sky, &now, &world.sine)?;
        let (chance, mut events) = (Chance::of(&world.seed, 100_000 + turn), Vec::new());
        for quarter in quarters {
            self.insects.quarter(&world.plot, &self.ground, &air, &mut self.life.birds, &chance, quarter, None, &mut events);
        }
        Some(events)
    }

    pub fn numbers(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(NUMBERS);
        out.extend([self.day, self.life.next]);
        for bird in &self.life.birds {
            let place = match bird.place {
                Where::Away => -2,
                Where::Hedge => -1,
                Where::Ground(cell) => cell as i64,
            };
            out.extend([bird.number, bird.fed, bird.knows, bird.gone, place]);
        }
        for nest in &self.insects.colonies {
            out.extend([nest.place, nest.queen, nest.workers, nest.winged, nest.food, nest.trail, nest.grown]);
            out.extend(nest.brood);
        }
        let small = &self.insects;
        out.extend([small.aphids, small.under, small.eggs, small.ladybirds, small.fed, small.aged, small.most]);
        out.extend(small.larvae);
        for (one, turf) in self.ground.cells.iter().zip(&self.life.turf) {
            out.extend([one.leaf, one.snow, one.pond]);
            out.extend(one.soil);
            out.extend(one.warm);
            out.extend([turf.grass, turf.green, turf.moss, turf.litter, turf.worms, turf.young]);
        }
        out
    }

    /// The garden those numbers say, or nothing if they are not a garden's.
    pub fn from_numbers(held: &[i64]) -> Option<Garden> {
        if held.len() != NUMBERS || !(0..sky::DAYS_END).contains(&held[0]) || held[1] < 0 {
            return None;
        }
        let (birds, squares) = held[HEAD..].split_at(BIRDS * BIRD);
        let (nests, squares) = squares.split_at(COLONIES * NEST);
        let (small, squares) = squares.split_at(SMALL);
        let whole = |n: &i64| (0..=1 << 24).contains(n);
        if !small.iter().all(whole) || nests.chunks_exact(NEST).any(|said| {
            said[0] > CELLS as i64 || !(said[1] == -1 || said[1] == -2 || whole(&said[1])) || !whole(&said[0]) || !said[2..].iter().all(whole)
        }) {
            return None;
        }
        let mut colonies = [Colony::default(); COLONIES];
        for (nest, said) in colonies.iter_mut().zip(nests.chunks_exact(NEST)) {
            let mut brood = [0; STAGES];
            brood.copy_from_slice(&said[7..]);
            *nest = Colony { place: said[0], queen: said[1], workers: said[2], winged: said[3], food: said[4], trail: said[5], grown: said[6], brood };
        }
        let insects = Insects {
            colonies, aphids: small[0], under: small[1], eggs: small[2], ladybirds: small[3], fed: small[4], aged: small[5], most: small[6],
            larvae: [small[7], small[8], small[9], small[10]], queens: Vec::new(), above: [0; COLONIES],
        };
        let mut known = [Bird { number: 0, fed: 0, knows: 0, gone: 0, place: Where::Away }; BIRDS];
        for (bird, said) in known.iter_mut().zip(birds.chunks_exact(BIRD)) {
            let place = match said[4] {
                -2 => Where::Away,
                -1 => Where::Hedge,
                cell if (0..CELLS as i64).contains(&cell) => Where::Ground(cell as usize),
                _ => return None,
            };
            if !(0..=1000).contains(&said[1]) || !(0..=1000).contains(&said[2]) || said[0] < 0 || said[3] < 0 {
                return None;
            }
            *bird = Bird { number: said[0], fed: said[1], knows: said[2], gone: said[3], place };
        }
        let (mut cells, mut turf) = (Vec::with_capacity(CELLS), Vec::with_capacity(CELLS));
        for said in squares.chunks_exact(SQUARE) {
            let water = said[..6].iter().chain(&said[9..15]);
            if water.into_iter().any(|n| !(0..=1 << 30).contains(n)) || said[6..9].iter().any(|n| n.abs() > 1 << 20) {
                return None;
            }
            if said[10] > sky::ONE || said[11] > sky::ONE || said[13] > 1000 || said[14] > 1000 {
                return None;
            }
            cells.push(Cell { leaf: said[0], snow: said[1], pond: said[2], soil: [said[3], said[4], said[5]], warm: [said[6], said[7], said[8]] });
            turf.push(Turf { grass: said[9], green: said[10], moss: said[11], litter: said[12], worms: said[13], young: said[14] });
        }
        Some(Garden { day: held[0], ground: Ground { cells }, life: Life { turf, birds: known, next: held[1] }, insects })
    }
}
