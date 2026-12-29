//! Contracts of the plot's wild side: its flowers and their genes, the bees, the mushrooms, those who pass, the seedlings.

use hortus::flora::{kind_of, Flower, EACH, EARLY, FLOWERS, FULL, PALE, PATCHES};
use hortus::fungi::{soaked, FUNGI};
use hortus::garden::{Garden, World, NUMBERS};
use hortus::guests::{night, HEDGEHOG, THRUSH, YOUNG};
use hortus::life::{Deed, Where};
use hortus::plot::{Kind, CELLS, WIDE};
use hortus::pollen::{Pollen, BUMBLEBEE, HONEYBEE};
use hortus::saplings::{Sapling, SAPLING, SOWN};
use hortus::sky::Sky;

const FIRST: i64 = 20454;

fn world(n: u8) -> World {
    World::new(&[n; 32], &[n; 16], false).expect("a world")
}

fn opened(world: &World) -> Garden {
    Garden::opened(world, FIRST).expect("a garden")
}

/// Every one of `gardens` on threads of its own, two or three at a time: whole years take their time.
fn each<T: Send>(gardens: std::ops::Range<u8>, lives: impl Fn(u8) -> T + Sync) -> Vec<T> {
    let next = std::sync::Mutex::new(gardens);
    let run = || {
        let mut out = Vec::new();
        loop {
            let taken = next.lock().expect("the list").next();
            match taken {
                Some(n) => out.push(lives(n)),
                None => return out,
            }
        }
    };
    std::thread::scope(|scope| {
        let held: Vec<_> = (0..3).map(|_| scope.spawn(run)).collect();
        held.into_iter().flat_map(|one| one.join().expect("a garden's laws")).collect()
    })
}

/// WF1 -- EACH FLOWER GROWS WHERE ITS KIND DOES AND OPENS IN ITS SEASON, never on the path, a bed or the logs; every kind is
/// seen in flower again within the years, those that die of their flowering included.
#[test]
fn wf1_a_place_and_a_season() {
    let seen = each(1..7, |n| {
        let (world, mut flowered) = (world(n), [0; FLOWERS.len()]);
        let mut garden = opened(&world);
        for _ in 0..6 * 365 {
            garden.live(&world).expect("a day");
            let (year, place) = (garden.in_year(&world).expect("a year"), world.sky.place(garden.day).expect("a place"));
            for slot in 0..PATCHES {
                let (one, flower) = (garden.flora.patches[slot], kind_of(slot));
                if one.place == 0 {
                    continue;
                }
                // Said here again, not asked of the flower: what stands in the long grass is not in the lawn.
                let home: &[Kind] = match flower {
                    Flower::Snowdrop | Flower::Primrose | Flower::Deadnettle | Flower::Foxglove => &[Kind::HedgeFoot],
                    Flower::Oxeye | Flower::Knapweed => &[Kind::Uncut],
                    _ => &[Kind::Lawn],
                };
                assert!(home.contains(&world.plot.kind[one.cell()]), "{flower:?} on {:?}", world.plot.kind[one.cell()]);
                assert!((0..=FULL).contains(&one.size));
                let open = garden.flora.open(slot, &year, place, garden.day);
                assert!((0..=256).contains(&open));
                if open > 0 {
                    let (from, long) = flower.season(&year);
                    assert!((from - 4..from + 4 + long).contains(&place), "{flower:?} open on {place}, its season from {from}");
                    flowered[slot / EACH] += 1;
                }
            }
        }
        flowered
    });
    for (n, flower) in FLOWERS.iter().enumerate() {
        assert!(seen.iter().filter(|one| one[n] > 60).count() >= 5, "{flower:?} hardly flowers: {:?}", seen.iter().map(|one| one[n]).collect::<Vec<_>>());
    }
}

/// WF2 -- THE MOWER TAKES THE HEADS OF THE LAWN'S FLOWERS, and they come back; those of the long grass wait for its one cut.
#[test]
fn wf2_cut_and_back() {
    let world = world(3);
    let mut garden = opened(&world);
    let (mut cuts, mut back, mut tall) = (0, 0, 0);
    for _ in 0..3 * 365 {
        let told = garden.live(&world).expect("a day").events;
        let day = garden.day - 1;
        let (year, place) = (garden.in_year(&world).expect("a year"), world.sky.place(day).expect("a place"));
        let open = |on: i64, at: i64| (0..PATCHES).filter(|slot| kind_of(*slot) == Flower::Clover).map(|slot| garden.flora.open(slot, &year, at, on)).sum::<i64>();
        if told.iter().any(|event| event.deed == Deed::Mown) {
            assert_eq!(open(day, place), 0, "clover in flower under the mower");
            cuts += 1;
            back += i32::from(open(day + 10, place + 10) > 0);
        }
        if told.iter().any(|event| event.deed == Deed::Scythed) {
            assert_eq!(garden.flora.scythed, day);
        }
        // Its one cut falls after their season; one in the middle of it would leave none standing that year.
        let mut cut = garden.flora.clone();
        cut.scythed = day;
        for slot in (0..PATCHES).filter(|slot| matches!(kind_of(*slot), Flower::Oxeye | Flower::Knapweed)) {
            tall += i32::from(garden.flora.open(slot, &year, place, day) > 0);
            assert_eq!(cut.open(slot, &year, place, day), 0, "a tall flower stands after the scythe");
        }
    }
    assert!(cuts > 8 && back > 2 && tall > 100, "{cuts} cuts, {back} of them flowered over, {tall} tall ones");
}

/// WF3 -- NO VISIT, NO SEED: a clover nobody reaches adds nothing to the ground, one that is reached does; a dandelion seeds
/// alone.
#[test]
fn wf3_a_visit_makes_the_seed() {
    let sown = |visited: bool, flower: Flower| {
        each_sum(visited, flower)
    };
    let (with, without) = (sown(true, Flower::Clover), sown(false, Flower::Clover));
    assert!(with > 2 * without.max(1), "clover: {with} seeds with bees, {without} without");
    let (with, without) = (sown(true, Flower::Dandelion), sown(false, Flower::Dandelion));
    assert!(without * 10 > with * 9, "dandelions: {with} with bees, {without} without");
}

fn each_sum(visited: bool, flower: Flower) -> i64 {
    (1..5u8).map(|n| {
        let world = world(n);
        let mut garden = opened(&world);
        let mut gained = 0;
        for _ in 0..340 {
            garden.flora.banks[flower as usize].seeds = 20;
            if !visited {
                garden.flora.patches.iter_mut().for_each(|one| one.reached = 0);
            }
            garden.live(&world).expect("a day");
            gained += garden.flora.bank(flower) - 20;
        }
        gained
    }).sum()
}

/// WF4 -- A CROWD'S GENES ARE ITS PARENTS': where every copy in the ground is of one kind the new patches are nearly all of it,
/// a copy in some hundreds apart; left alone, small gardens drift from one another.
#[test]
fn wf4_genes_are_handed_on() {
    let held = each(1..9, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let mut born = Vec::new();
        for _ in 0..4 * 365 {
            let before = garden.flora.patches;
            for (bank, one) in garden.flora.banks.iter_mut().zip(garden.flora.patches.chunks_exact_mut(EACH)) {
                bank.genes[PALE] = 0;
                one.iter_mut().for_each(|patch| patch.genes[PALE] = 0);
            }
            garden.live(&world).expect("a day");
            let new = garden.flora.patches.iter().zip(before).filter(|(now, was)| now.place > 0 && (now.place != was.place || now.since != was.since));
            born.extend(new.map(|(now, _)| now.genes[PALE]));
        }
        (born, garden.flora.banks[Flower::Knapweed as usize].genes[EARLY])
    });
    let born: Vec<i64> = held.iter().flat_map(|one| one.0.clone()).collect();
    let odd = born.iter().map(|share| share / 125).sum::<i64>();
    assert!(born.len() > 100 && odd > 0 && odd * 60 < born.len() as i64 * 8, "{odd} new copies in {} patches", born.len());
    let (least, most) = (held.iter().map(|one| one.1).min().expect("one"), held.iter().map(|one| one.1).max().expect("one"));
    assert!(most - least > 150, "eight gardens, one crowd: {least} to {most}");
}

/// WP1 -- WHO FLIES, AND WHEN: nobody by night, in the rain beyond a drizzle or in the cold; only to what is open; a bumblebee
/// before a honeybee can; the deadnettle for the long tongues alone.
#[test]
fn wp1_bees_have_their_weather() {
    let seen = each(1..5, |n| {
        let (world, mut seen, mut early) = (world(n), 0, 0);
        let mut garden = opened(&world);
        for _ in 0..365 {
            let kept = garden.numbers();
            let now = world.sky.day(garden.day).expect("a day");
            let falls = world.sky.showers(&now);
            let (rise, set) = Sky::sun_up(&now);
            for quarter in [8usize, 28, 36, 44, 52, 64, 90] {
                let mut part = Garden::from_numbers(&kept).expect("its numbers");
                part.until(&world, quarter + 1).expect("a part");
                let (year, place) = (part.in_year(&world).expect("a year"), world.sky.place(part.day).expect("a place"));
                let mut by = [0i64; 4];
                for (slot, here) in part.pollen.now.iter().enumerate() {
                    let all: i64 = here.iter().sum();
                    if all > 0 {
                        assert!(part.flora.open(slot, &year, place, part.day) > 0, "at a closed flower");
                        assert!((rise..set).contains(&(quarter as i64 * 15)) && falls[quarter] <= 1, "out at {quarter}, {} falling", falls[quarter]);
                        if kind_of(slot) == Flower::Deadnettle {
                            assert_eq!(all, here[BUMBLEBEE], "a short tongue in a deadnettle");
                        }
                    }
                    (0..4).for_each(|who| by[who] += here[who]);
                }
                seen += i64::from(by.iter().sum::<i64>() > 0);
                early += i64::from(by[BUMBLEBEE] > 0 && by[HONEYBEE] == 0);
            }
            garden.live(&world).expect("a day");
        }
        (seen, early)
    });
    assert!(seen.iter().all(|one| one.0 > 200 && one.1 > 10), "{seen:?}");
    assert!(Pollen::flies(BUMBLEBEE, 80, 0, 20) && !Pollen::flies(HONEYBEE, 80, 0, 20) && !Pollen::flies(BUMBLEBEE, 60, 0, 20));
}

/// WP2 -- A NEST LIVES ON THE FLOWERS: the same spring without any raises fewer workers; it begins in spring, ends in autumn,
/// and leaves young queens.
#[test]
fn wp2_the_nest_lives_on_the_flowers() {
    let raised = |bare: bool| -> i64 {
        (1..7u8).map(|n| {
            let world = world(n);
            let mut garden = opened(&world);
            let (mut most, mut nested) = (0, false);
            for _ in 0..365 {
                let place = world.sky.place(garden.day).expect("a place");
                if bare {
                    garden.flora.patches.iter_mut().for_each(|one| one.size = 0);
                }
                if place == 100 {
                    (garden.pollen.nest, garden.pollen.workers) = (650, 0);
                }
                garden.live(&world).expect("a day");
                most = most.max(garden.pollen.workers);
                nested |= garden.pollen.nest > 0;
                assert!(garden.pollen.nest == 0 || (80..=286).contains(&place), "a nest on {place}");
            }
            assert!(nested && garden.pollen.queens <= 24);
            most
        }).sum()
    };
    let (with, without) = (raised(false), raised(true));
    assert!(with > 120 && with * 4 > without * 5, "{with} workers with flowers, {without} without");
}

/// WM1 -- A MUSHROOM FOLLOWS THE RAIN: up on the logs or in the leaves, never elsewhere, after good rain and no frost, and gone
/// within a fortnight; most autumns bring some and a dry one may bring none. It takes nothing from the litter.
#[test]
fn wm1_mushrooms_follow_the_rain() {
    let years = each(1..9, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let mut years = Vec::new();
        for _ in 0..4 {
            let mut came = 0;
            for _ in 0..365 {
                let day = garden.day;
                let mut other = Garden::from_numbers(&garden.numbers()).expect("its numbers");
                let told = garden.live(&world).expect("a day").events;
                for event in told.iter().filter(|event| event.deed == Deed::Fruited) {
                    assert!(event.who == FUNGI && matches!(world.plot.kind[event.cell], Kind::Logs | Kind::HedgeFoot | Kind::Uncut));
                    let (x, y) = ((event.cell % WIDE) as i64 * 25 + 12, (event.cell / WIDE) as i64 * 25 + 12);
                    let (east, north) = (x - i64::from(world.plot.plan.apple.x), y - i64::from(world.plot.plan.apple.y));
                    assert!(east * east + north * north > 140 * 140, "mushrooms at the apple tree's foot, {east} {north}");
                    assert!(soaked(&world.sky, day).expect("a day") >= 150 && world.sky.day(day).expect("a day").low >= 0);
                    came += 1;
                }
                if came == 1 && !garden.troops.iter().all(|one| one.place == 0) {
                    other.troops = Default::default();
                    other.live(&world).expect("a day");
                    let left = |of: &Garden| of.life.turf.iter().map(|one| one.litter).collect::<Vec<_>>();
                    assert_eq!(left(&garden), left(&other), "the litter eaten twice");
                }
                assert!(garden.troops.iter().all(|one| one.place == 0 || day - one.since <= 12), "an old mushroom");
            }
            years.push(came);
        }
        years
    });
    let all: Vec<i32> = years.concat();
    let some = all.iter().filter(|came| **came > 0).count();
    assert!(some * 10 >= all.len() * 7 && all.iter().any(|came| *came < 2) && all.iter().all(|came| *came < 25), "{all:?}");
}

/// WH1 -- THE HEDGEHOG IS OUT BY NIGHT ONLY, from an hour after sunset to an hour before sunrise, on the grass, and never in her
/// winter's sleep; she comes many nights and not all, and what she takes is gone.
#[test]
fn wh1_by_night_only() {
    let nights = each(1..7, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let (mut nights, mut slept) = (0, 0);
        for _ in 0..3 * 365 {
            let now = world.sky.day(garden.day).expect("a day");
            let sleeps = garden.guests.asleep == 1;
            slept += i32::from(sleeps);
            let place = world.sky.place(garden.day).expect("a place");
            assert!(!sleeps || !(136..300).contains(&place), "asleep on {place}");
            let told = garden.live(&world).expect("a day").events;
            let hers: Vec<_> = told.iter().filter(|event| [HEDGEHOG, YOUNG].contains(&event.who)).collect();
            for event in hers.iter().filter(|event| matches!(event.deed, Deed::Came | Deed::Took)) {
                assert!(night(&now, event.minute), "out at {}, the sun up from {:?}", event.minute, Sky::sun_up(&now));
                assert!(garden.guests.asleep == 0 && !matches!(world.plot.kind[event.cell], Kind::Bed | Kind::Path), "{:?}", world.plot.kind[event.cell]);
            }
            nights += i32::from(hers.iter().any(|event| event.deed == Deed::Came));
        }
        for quarter in [24usize, 40, 56, 70] {
            let mut part = Garden::from_numbers(&garden.numbers()).expect("its numbers");
            part.guests.place = Where::Ground(CELLS / 2);
            let now = world.sky.day(part.day).expect("a day");
            part.until(&world, quarter + 1).expect("a part");
            if !night(&now, quarter as i64 * 15) {
                assert_eq!(part.guests.place, Where::Away, "seen by day");
            }
        }
        (nights, slept)
    });
    assert!(nights.iter().all(|one| (90..500).contains(&one.0) && (240..600).contains(&one.1)), "{nights:?}");
}

/// WH2 -- HER YOUNG, SOME AUTUMNS: two or three behind her, ten nights at the most, from late August to early November; how many
/// they are never falls while they are seen; some years in every garden, never every year.
#[test]
fn wh2_her_young() {
    let gardens = each(1..9, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let mut years = 0;
        let mut seen: Option<(i64, i64)> = None;
        for _ in 0..12 * 365 {
            let day = garden.day;
            let behind = garden.guests.behind(day);
            if behind {
                let (first, many) = *seen.get_or_insert((day, garden.guests.young));
                let place = world.sky.place(day).expect("a place");
                assert!((2..=3).contains(&many) && garden.guests.young == many && day - first < 10 && (238..=305).contains(&place), "{many} on {place}");
            } else if seen.take().is_some() {
                years += 1;
            }
            if garden.guests.behind(day - 1) {
                // The hours after a midnight are still the night before's: all of them are there.
                let many = garden.guests.young;
                let mut part = Garden::from_numbers(&garden.numbers()).expect("its numbers");
                part.until(&world, 8).expect("a part of the night");
                assert!((2..=3).contains(&many) && part.guests.young == many && part.guests.behind(day - 1), "gone at midnight, on {day}");
            }
            garden.live(&world).expect("a day");
        }
        years
    });
    assert!(gardens.iter().all(|years| (1..=9).contains(years)), "{gardens:?} years of twelve");
}

/// WH3 -- THE THRUSH AND THE SNAILS: one snail less for each she breaks, by day, and the snails are there the next year.
#[test]
fn wh3_the_thrush_and_the_snails() {
    let held = each(1..7, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let (mut broken, mut counted) = (0, 0);
        for _ in 0..4 * 365 {
            let now = world.sky.day(garden.day).expect("a day");
            let (rise, set) = Sky::sun_up(&now);
            let morning = garden.numbers();
            for event in garden.live(&world).expect("a day").events.iter().filter(|event| event.who == THRUSH) {
                assert!((rise..set).contains(&event.minute));
                broken += i32::from(event.deed == Deed::Smashed);
                if event.deed == Deed::Smashed && counted < 20 {
                    let left = |quarters: i64| {
                        let mut part = Garden::from_numbers(&morning).expect("its own numbers");
                        part.until(&world, quarters as usize).expect("a part of the day");
                        part.guests.snails
                    };
                    assert_eq!(left(event.minute / 15) - 1, left(event.minute / 15 + 1), "a snail broken is still there");
                    counted += 1;
                }
            }
            assert!((4..=130).contains(&garden.guests.snails) && (0..=9).contains(&garden.guests.shells));
        }
        broken
    });
    assert!(held.iter().all(|broken| (80..800).contains(broken)), "{held:?}");
}

/// WS1 -- A SEEDLING HAS A PARENT NEAR, and the lawn's go with the next cut; under the hedge some are there years later.
#[test]
fn ws1_seedlings() {
    let old = each(1..9, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let (mut came, mut old, mut gone, mut days) = (0, 0, 0, 0);
        for _ in 0..8 * 365 {
            let before = garden.saplings;
            let told = garden.live(&world).expect("a day").events;
            came += told.iter().filter(|event| event.who == SAPLING).count();
            let cut = told.iter().any(|event| event.deed == Deed::Mown);
            for one in garden.saplings.iter().filter(|one| one.place > 0) {
                let (kind, leaf) = (world.plot.kind[one.cell()], one.leaf());
                assert!(!(cut && kind == Kind::Lawn), "a seedling the mower missed");
                let plan = &world.plot.plan;
                assert!(SOWN.contains(&leaf) && (leaf == hortus::plot::Leaf::Elder || plan.trees.iter().chain(&plan.hedge).any(|tree| tree.kind == leaf)), "{leaf:?} of no parent");
                old = old.max(garden.day - one.since);
            }
            // One that has grown tall goes on standing there: what takes it is what takes the others.
            for (one, now) in before.iter().zip(&garden.saplings).filter(|(one, _)| one.tall >= 1490) {
                (days, gone) = (days + 1, gone + usize::from(now.place != one.place));
            }
        }
        let mut big = garden;
        let foot = world.plot.kind.iter().position(|kind| *kind == Kind::HedgeFoot).expect("a hedge foot");
        big.saplings.iter_mut().for_each(|one| *one = Sapling::default());
        big.saplings[0] = Sapling { place: foot as i64 + 1, kind: 0, since: big.day - 1500, tall: 1499 };
        (0..90).for_each(|_| drop(big.live(&world).expect("a day")));
        gone += usize::from(big.saplings[0].place == 0);
        (came, old, gone, days)
    });
    // One in seven in a year, as the others; not all of them in a night.
    let (gone, days) = old.iter().fold((0, 0), |held, one| (held.0 + one.2, held.1 + one.3));
    assert!(days > 1000 && gone * 1000 < days, "{gone} tall ones gone in {days} days");
    assert!(old.iter().all(|one| one.0 >= 8) && old.iter().filter(|one| one.1 > 730).count() >= 4, "{old:?}");
}

/// WG3 -- A PART OF A DAY IS ITS BEGINNING: what is told at any hour is what the whole day tells of the hours before it, word
/// for word and in the order of the clock; nothing still to come, and nothing the hours never showed.
#[test]
fn wg3_nothing_of_what_is_to_come() {
    let told = each(1..7, |n| {
        let world = world(n);
        let mut garden = opened(&world);
        let mut deeds = Vec::new();
        for _ in 0..2 * 365 {
            let kept = garden.numbers();
            let whole = garden.live(&world).expect("a day").events;
            assert!(whole.windows(2).all(|two| two[0].minute <= two[1].minute), "out of the clock's order: {whole:?}");
            for quarters in [1usize, 13, 28, 33, 50, 61, 95] {
                let part = Garden::from_numbers(&kept).expect("its numbers").until(&world, quarters).expect("a part").events;
                let so_far = whole.iter().filter(|event| event.minute < quarters as i64 * 15).count();
                assert_eq!(part, whole[..so_far], "after {quarters} quarters");
            }
            deeds.extend(whole.iter().map(|event| event.deed));
        }
        [Deed::Opened, Deed::Fruited, Deed::Nested, Deed::Came].map(|deed| deeds.iter().filter(|one| **one == deed).count())
    });
    assert!((0..4).all(|at| told.iter().map(|one| one[at]).sum::<usize>() > 0), "{told:?}");
}

/// WG1 -- THE WILD SIDE IS READ BACK WHOLE, and numbers that are nobody's are refused.
#[test]
fn wg1_read_back_or_refused() {
    let world = world(5);
    let mut garden = opened(&world);
    for _ in 0..500 {
        garden.live(&world).expect("a day");
    }
    let held = garden.numbers();
    assert_eq!(held.len(), NUMBERS);
    let mut again = Garden::from_numbers(&held).expect("its numbers");
    assert_eq!(again.numbers(), held);
    garden.live(&world).expect("a day");
    again.live(&world).expect("a day");
    assert_eq!(again.numbers(), garden.numbers(), "the same day from the numbers");
    let start = held.windows(8).position(|eight| {
        let one = &garden.flora.patches[0];
        eight[0] == one.place && eight[2] == one.since && eight[5..] == one.genes
    }).expect("the first patch");
    for (away, wrong) in [(0, CELLS as i64 + 1), (1, FULL + 1), (5, 1001), (0, -1)] {
        let mut broken = held.clone();
        broken[start + away] = wrong;
        assert!(Garden::from_numbers(&broken).is_none(), "{wrong} at {away} of a patch");
    }
}

/// WG2 -- A BIRD'S BOLDNESS IS HANDED ON: where both of a pair are bold the young they leave are, an heir from around may not
/// be; and the bold ones are used to the stake sooner.
#[test]
fn wg2_boldness_is_handed_on() {
    let used = |bold: i64| -> i64 {
        each(1..5, |n| {
            let world = world(n);
            let mut garden = opened(&world);
            for _ in 0..500 {
                garden.life.birds.iter_mut().for_each(|bird| bird.bold = [bold; 2]);
                garden.live(&world).expect("a day");
            }
            garden.life.birds.iter().filter(|bird| bird.gone == 0).map(|bird| bird.knows).sum::<i64>()
        }).into_iter().sum()
    };
    let (shy, bold) = (used(0), used(1));
    assert!(bold * 5 > shy * 6, "{shy} and {bold}");
    let (mut heirs, mut of_two) = (0, 0);
    for n in 1..5 {
        let world = world(n);
        let mut garden = opened(&world);
        for _ in 0..5 * 365 {
            garden.life.birds.iter_mut().for_each(|bird| bird.bold = [1; 2]);
            for event in garden.live(&world).expect("a day").events.iter().filter(|event| event.deed == Deed::Heir) {
                heirs += 1;
                of_two += i32::from(garden.life.birds[event.who].bold == [1; 2]);
            }
        }
    }
    // Half are theirs, and of the others one in six has two bold copies.
    assert!(heirs > 20 && of_two * 100 > heirs * 40 && of_two * 100 < heirs * 80, "{of_two} of {heirs}");
}
