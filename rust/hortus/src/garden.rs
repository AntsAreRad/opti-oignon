//! A garden: its sky, its plot, its ground and its life, carried from one day to the next.

use alloc::vec::Vec;

use crate::flora::{self, Bank, Flora, Patch, FLOWERS, PATCHES};
use crate::fruit::{self, Fruit};
use crate::fungi::{self, Troop, TROOPS};
use crate::ginkgo::{self, Ginkgo};
use crate::ground::{Air, Cell, Ground, Ledger};
use crate::guests::Guests;
use crate::insects::{Colony, Insects, COLONIES, STAGES};
use crate::life::{Bird, Chance, Deed, Event, Life, Turf, Where, BIRDS, MOWS};
use crate::onion::{self, Onion};
use crate::plot::{Crown, Plot, CELLS};
use crate::pollen::{self, Pollen};
use crate::saplings::{self, Sapling, SAPLINGS, SOWN};
use crate::sky::{self, Sky};
use crate::year::{self, Laws, Year};

/// Numbers a square keeps, and a bird.
const SQUARE: usize = 15;
const BIRD: usize = 7;
const HEAD: usize = 2;
/// Numbers a nest keeps, and all the other insects together.
const NEST: usize = 7 + STAGES;
const SMALL: usize = 11;
const BORNE: usize = 4 + 2 * ginkgo::MOST;
const KNOWN: usize = HEAD + BIRDS * BIRD + COLONIES * NEST + SMALL + BORNE;
/// Numbers a patch of flowers keeps, the seed of a kind, a troop of mushrooms, a seedling; the bees, and those who pass.
const PATCH: usize = 5 + flora::GENES;
const SEEDS: usize = 1 + flora::GENES;
const TROOP: usize = 3;
const SEEDLING: usize = 4;
const BEES: usize = 7;
const PASSING: usize = 11;
const WILD: usize = PATCHES * PATCH + FLOWERS.len() * SEEDS + 2 + BEES + TROOPS * TROOP + PASSING + SAPLINGS * SEEDLING;
pub const NUMBERS: usize = KNOWN + WILD + onion::KEPT + CELLS * SQUARE;

/// What does not change while a garden lives.
pub struct World {
    pub seed: [u8; 32],
    pub sky: Sky,
    pub plot: Plot,
    pub laws: Laws,
    sine: Vec<i64>,
}

impl World {
    pub fn new(seed: &[u8; 32], identity: &[u8; 16], south: bool) -> Option<World> {
        Some(World { seed: *seed, sky: Sky::new(seed, identity, south)?, plot: Plot::drawn(seed), laws: Laws::read()?, sine: sky::waves()? })
    }
}

/// What changes. `day` is the next to be lived, from its midnight.
pub struct Garden {
    pub day: i64,
    pub ground: Ground,
    pub life: Life,
    pub insects: Insects,
    pub fruit: Fruit,
    pub ginkgos: [Ginkgo; ginkgo::MOST],
    pub flora: Flora,
    pub pollen: Pollen,
    pub troops: [Troop; TROOPS],
    pub guests: Guests,
    pub saplings: [Sapling; SAPLINGS],
    pub onion: Onion,
    /// The year of the day last lived, found again when it is missing: it follows from the sky.
    pub year: Option<Year>,
}

/// What a day, or the part of it asked for, left behind.
pub struct Passed {
    pub ledger: Ledger,
    pub events: Vec<Event>,
}

impl Garden {
    pub fn opened(world: &World, day: i64) -> Option<Garden> {
        let (now, chance) = (world.sky.day(day)?, Chance::of(&world.seed, 1));
        Some(Garden {
            day, ground: Ground::drained(&world.plot, &now), life: Life::opened(&world.plot, &world.seed), insects: Insects::opened(&world.plot, &chance),
            fruit: Fruit { last: 500, ..Fruit::default() }, ginkgos: Default::default(), flora: Flora::opened(&world.plot, day, &chance),
            pollen: Pollen::opened(&world.plot, &chance), troops: Default::default(), guests: Guests::opened(world.sky.place(day)?, &chance),
            saplings: Default::default(), onion: Onion::opened(world.sky.place(day)?, day), year: None,
        })
    }

    /// Lives one whole day.
    pub fn live(&mut self, world: &World) -> Option<Passed> {
        self.until(world, 96)
    }

    /// Lives the first `quarters` of the day; the state belongs to a day only when all 96 have passed.
    pub fn until(&mut self, world: &World, quarters: usize) -> Option<Passed> {
        let now = world.sky.day(self.day)?;
        let year = self.in_year(world)?;
        let air = Air::over(&self.crowns(world), &world.sky, &year, &now, &world.sine)?;
        let chance = Chance::of(&world.seed, self.day);
        let mut passed = Passed { ledger: Ledger::default(), events: Vec::new() };
        self.life.dawn(self.day, &chance, &mut passed.events);
        ginkgo::arrives(&mut self.ginkgos, &world.plot, self.day, &chance, &mut passed.events);
        let place = world.sky.place(self.day)?;
        self.insects.dawn(&world.plot, place, &mut passed.events);
        let before = world.sky.day((self.day - 1).max(0))?;
        fungi::dawn(&mut self.troops, &world.sky, &world.plot, &self.ground, &self.life.turf, &year, place, self.day, &chance, &mut passed.events)?;
        self.guests.dawn(&air, place, self.day, &chance, &mut passed.events);
        saplings::dawn(&mut self.saplings, &world.plot, place, self.day, &chance, &mut passed.events);
        let bed = world.plot.beds[world.plot.onion];
        self.onion.dawn(&air, &self.ground, bed, place, self.day, &mut passed.events);
        let after = world.sky.day(self.day + 1)?;
        let mut open = pollen::opened(&self.flora, &year, place, self.day);
        let (mut flown, mut cut) = (0, [false; 2]);
        let recent = (1..4).any(|away| world.sky.wet((self.day - away).max(0)) == Some(true));
        let flight = self.insects.flight(&air, &before, recent, place);
        for quarter in 0..quarters.min(96) {
            if quarter % 4 == 0 {
                passed.ledger.add(&self.ground.hour(&world.plot, &air, quarter / 4));
                self.insects.hour(&world.plot, &self.ground, &air, quarter / 4);
            }
            if quarter == fruit::MORNING {
                self.flora.opening(&year, place, self.day, &mut passed.events);
                let cells = [fruit::foot(&world.plot), crate::insects::elder(&world.plot)];
                self.fruit.morning(&world.sky, &year, &air, place, &chance, cells, &mut passed.events)?;
            }
            if quarter == MOWS {
                let told = passed.events.len();
                self.life.mow(&world.plot, &air, place, &mut passed.events);
                for event in &passed.events[told..] {
                    match event.deed {
                        Deed::Mown => (self.flora.mown, cut[0]) = (self.day, true),
                        _ => (self.flora.scythed, cut[1]) = (self.day, true),
                    }
                }
                if cut != [false; 2] {
                    open = pollen::opened(&self.flora, &year, place, self.day);
                }
            }
            let warm = world.sky.warmth(&now, quarter as i64 * 15, &before, &after);
            self.pollen.quarter(&open, &air, warm, place, &chance, quarter);
            flown += i64::from(self.pollen.out(&air, warm, quarter));
            if quarter == pollen::SETTLES {
                self.pollen.settles(&world.plot, flown, now.mean, place, &chance, &mut passed.events);
            }
            self.life.quarter(&world.plot, &self.ground, &air, &chance, quarter, self.insects.feast(), &mut self.fruit, &mut passed.events);
            self.guests.quarter(&world.plot, &self.ground, &air, &mut self.life.turf, self.day, &chance, quarter, &mut passed.events);
            self.insects.quarter(&world.plot, &self.ground, &air, &mut self.life.birds, &chance, quarter, flight, &mut passed.events);
        }
        if quarters >= 96 {
            self.ground.close(&air);
            self.life.dusk(&world.plot, &self.ground, &air, &chance);
            self.insects.dusk(&self.ground, &air, place, year.opens(year::Opens::ElderLeaf), &chance);
            self.fruit.dusk(&air, place, &chance);
            self.flora.dusk(&world.plot, &self.ground, &air, &year, place, self.day, &self.pollen.reached, &chance);
            let flowers = open.iter().sum::<i64>() + year.blossom(place) * 4;
            self.pollen.dusk(&world.plot, flowers, flown, place, &mut self.insects.aphids, &chance);
            self.guests.dusk(&air, place, &chance);
            self.onion.dusk(&air, &self.ground, bed);
            saplings::dusk(&mut self.saplings, &world.plot, &air, place, cut, &chance);
            self.day += 1;
        }
        self.year = Some(year);
        Some(passed)
    }

    /// Every crown over the plot today: those of its plan, and what came since.
    pub fn crowns(&self, world: &World) -> Vec<Crown> {
        let came = self.ginkgos.iter().filter(|one| one.place > 0).map(|one| one.crown(self.day));
        world.plot.crowns.iter().copied().chain(came).collect()
    }

    /// Whether bees are at the apple's blossom in a quarter of the day to be lived.
    pub fn bees(&mut self, world: &World, quarter: usize) -> Option<bool> {
        let year = self.in_year(world)?;
        let open = year.blossom(world.sky.place(self.day)?) > 0;
        let at = |day: i64| world.sky.day(day.max(0));
        let now = at(self.day)?;
        let flown = open && year::flies(&world.sky, &now, &world.sky.showers(&now), &at(self.day - 1)?, &at(self.day + 1)?)[quarter.min(95)];
        self.year = Some(year);
        Some(flown)
    }

    /// The year of the day to be lived.
    pub fn in_year(&mut self, world: &World) -> Option<Year> {
        match self.year.take() {
            Some(year) if year.holds(self.day) => Some(year),
            _ => Year::of(&world.sky, &world.laws, self.day),
        }
    }

    /// Some quarters of the day for the queens alone, the birds staying where they are: an experiment on one of them,
    /// with the draws of another day for each `turn`.
    pub fn dig(&mut self, world: &World, quarters: core::ops::Range<usize>, turn: i64) -> Option<Vec<Event>> {
        let now = world.sky.day(self.day)?;
        let year = self.in_year(world)?;
        let air = Air::over(&self.crowns(world), &world.sky, &year, &now, &world.sine)?;
        let (chance, mut events) = (Chance::of(&world.seed, 100_000 + turn), Vec::new());
        for quarter in quarters {
            self.insects.quarter(&world.plot, &self.ground, &air, &mut self.life.birds, &chance, quarter, None, &mut events);
        }
        self.year = Some(year);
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
            out.extend([bird.number, bird.fed, bird.knows, bird.gone, place, bird.bold[0], bird.bold[1]]);
        }
        for nest in &self.insects.colonies {
            out.extend([nest.place, nest.queen, nest.workers, nest.winged, nest.food, nest.trail, nest.grown]);
            out.extend(nest.brood);
        }
        let small = &self.insects;
        out.extend([small.aphids, small.under, small.eggs, small.ladybirds, small.fed, small.aged, small.most]);
        out.extend(small.larvae);
        out.extend([self.fruit.apples, self.fruit.fallen, self.fruit.berries, self.fruit.last]);
        self.ginkgos.iter().for_each(|one| out.extend([one.place, one.since]));
        for one in &self.flora.patches {
            out.extend([one.place, one.size, one.since, one.offered, one.reached]);
            out.extend(one.genes);
        }
        for bank in &self.flora.banks {
            out.push(bank.seeds);
            out.extend(bank.genes);
        }
        out.extend([self.flora.mown, self.flora.scythed]);
        let bees = &self.pollen;
        out.extend([bees.nest, bees.workers, bees.queens, bees.holes, bees.females, bees.hours, bees.grubs]);
        self.troops.iter().for_each(|one| out.extend([one.place, one.since, one.caps]));
        let at = |place: Where| match place {
            Where::Away => -2,
            Where::Hedge => -1,
            Where::Ground(cell) => cell as i64,
        };
        let who = &self.guests;
        out.extend([who.number, who.fed, who.asleep, at(who.place), who.bold[0], who.bold[1], who.litter, who.young, at(who.thrush), who.snails, who.shells]);
        self.saplings.iter().for_each(|one| out.extend([one.place, one.kind, one.since, one.tall]));
        out.extend(self.onion.numbers());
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
        let (borne, squares) = squares.split_at(BORNE);
        let (wild, squares) = squares.split_at(WILD);
        let (said, squares) = squares.split_at(onion::KEPT);
        let onion = Onion::from_numbers(said)?;
        let (flora, pollen, troops, guests, saplings) = wild_of(wild)?;
        let whole = |n: &i64| (0..=1 << 24).contains(n);
        if !small.iter().chain(borne).all(whole) || borne[3] > 1000 || borne[4] > CELLS as i64 || borne[6] > CELLS as i64 || nests.chunks_exact(NEST).any(|said| {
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
        let mut known = [Bird { number: 0, fed: 0, knows: 0, gone: 0, place: Where::Away, bold: [0; 2] }; BIRDS];
        for (bird, said) in known.iter_mut().zip(birds.chunks_exact(BIRD)) {
            let place = match said[4] {
                -2 => Where::Away,
                -1 => Where::Hedge,
                cell if (0..CELLS as i64).contains(&cell) => Where::Ground(cell as usize),
                _ => return None,
            };
            if !(0..=1000).contains(&said[1]) || !(0..=1000).contains(&said[2]) || said[0] < 0 || said[3] < 0 || said[5..].iter().any(|copy| !(0..=1).contains(copy)) {
                return None;
            }
            *bird = Bird { number: said[0], fed: said[1], knows: said[2], gone: said[3], place, bold: [said[5], said[6]] };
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
        Some(Garden { day: held[0], ground: Ground { cells }, life: Life { turf, birds: known, next: held[1] }, insects, fruit: Fruit { apples: borne[0], fallen: borne[1], berries: borne[2], last: borne[3] }, ginkgos: [Ginkgo { place: borne[4], since: borne[5] }, Ginkgo { place: borne[6], since: borne[7] }], flora, pollen, troops, guests, saplings, onion, year: None })
    }
}

type Wild = (Flora, Pollen, [Troop; TROOPS], Guests, [Sapling; SAPLINGS]);

/// The flowers, the bees, the mushrooms, those who pass and the seedlings those numbers say.
fn wild_of(said: &[i64]) -> Option<Wild> {
    let (patches, rest) = said.split_at(PATCHES * PATCH);
    let (banks, rest) = rest.split_at(FLOWERS.len() * SEEDS);
    let (cuts, rest) = rest.split_at(2);
    let (bees, rest) = rest.split_at(BEES);
    let (troops, rest) = rest.split_at(TROOPS * TROOP);
    let (who, seedlings) = rest.split_at(PASSING);
    let place = |n: i64| (0..=CELLS as i64).contains(&n);
    let share = |held: &[i64]| held.iter().all(|n| (0..=1000).contains(n));
    let count = |held: &[i64]| held.iter().all(|n| (0..=1 << 24).contains(n));
    let mut flora = Flora { patches: [Patch::default(); PATCHES], banks: [Bank::default(); FLOWERS.len()], mown: cuts[0], scythed: cuts[1] };
    // The day a thing came up may lie before the first of all: a garden opens with last year's plants.
    let since = |n: i64| (-1000..sky::DAYS_END).contains(&n);
    for (one, said) in flora.patches.iter_mut().zip(patches.chunks_exact(PATCH)) {
        if !place(said[0]) || !(0..=flora::FULL).contains(&said[1]) || !since(said[2]) || !count(&said[3..5]) || !share(&said[5..]) {
            return None;
        }
        *one = Patch { place: said[0], size: said[1], since: said[2], offered: said[3], reached: said[4], genes: [said[5], said[6], said[7]] };
    }
    for (one, said) in flora.banks.iter_mut().zip(banks.chunks_exact(SEEDS)) {
        if !(0..=flora::BANK).contains(&said[0]) || !share(&said[1..]) {
            return None;
        }
        *one = Bank { seeds: said[0], genes: [said[1], said[2], said[3]] };
    }
    if !count(cuts) || !count(bees) || !place(bees[0]) || !place(bees[3]) {
        return None;
    }
    let pollen = Pollen { nest: bees[0], workers: bees[1], queens: bees[2], holes: bees[3], females: bees[4], hours: bees[5], grubs: bees[6], ..Pollen::default() };
    let mut caps = [Troop::default(); TROOPS];
    for (one, said) in caps.iter_mut().zip(troops.chunks_exact(TROOP)) {
        if !place(said[0]) || !count(said) || said[2] > 20 {
            return None;
        }
        *one = Troop { place: said[0], since: said[1], caps: said[2] };
    }
    let at = |n: i64| match n {
        -2 => Some(Where::Away),
        -1 => Some(Where::Hedge),
        cell if (0..CELLS as i64).contains(&cell) => Some(Where::Ground(cell as usize)),
        _ => None,
    };
    let one = |n: i64| (0..=1).contains(&n);
    if !count(&who[..3]) || !share(&who[1..2]) || !one(who[2]) || !one(who[4]) || !one(who[5]) || !count(&who[6..8]) || who[7] > 3 || !count(&who[9..]) {
        return None;
    }
    let guests = Guests {
        number: who[0], fed: who[1], asleep: who[2], place: at(who[3])?, bold: [who[4], who[5]], litter: who[6], young: who[7], thrush: at(who[8])?, snails: who[9],
        shells: who[10],
    };
    let mut saplings = [Sapling::default(); SAPLINGS];
    for (one, said) in saplings.iter_mut().zip(seedlings.chunks_exact(SEEDLING)) {
        if !place(said[0]) || !(0..SOWN.len() as i64).contains(&said[1]) || !count(said) {
            return None;
        }
        *one = Sapling { place: said[0], kind: said[1], since: said[2], tall: said[3] };
    }
    Some((flora, pollen, caps, guests, saplings))
}
