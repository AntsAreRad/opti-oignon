//! The small ones' laws: the queen that digs and what may stop her, the nest
//! that lives longer than its workers, and the elder's three.

use hortus::garden::{Garden, World};
use hortus::insects::{elder, Colony, Digger, ANTS, QUEEN};
use hortus::life::{Deed, Event, Where, BIRDS, BLACKBIRD, CROW};
use hortus::plot::{at, WIDE};

const FIRST: i64 = 20454;

fn world(n: u8) -> World {
    World::new(&[n; 32], &[n; 16], false).expect("a world")
}

/// Several gardens lived side by side, three at a time.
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

/// GI1 -- A QUEEN WHO LANDS HAS ONE END, on the same day: she seals her chamber, gives up, or is taken by a bird or by
/// the workers of a nest that reaches there; and the winged ones fly on warm afternoons alone.
#[test]
fn gi1_every_queen_has_one_end() {
    let counts = each(1..7, |n| {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let mut ends = [0usize; 5];
        for _ in 0..4 * 365 {
            let now = world.sky.day(garden.day).expect("a day");
            let nests = garden.insects.colonies;
            let rained = (1..4).any(|away| world.sky.wet(garden.day - away) == Some(true));
            let events = garden.live(&world).expect("a day").events;
            let of = |deed: Deed| events.iter().filter(move |event| event.deed == deed).count();
            let landed = of(Deed::Landed);
            let ended = [of(Deed::Sealed), of(Deed::TookQueen), of(Deed::KilledQueen), of(Deed::GaveUp)];
            assert_eq!(ended.iter().sum::<usize>(), landed, "{landed} landed, {ended:?}");
            if landed + of(Deed::Flew) > 0 {
                assert!(rained, "a flight after three dry days");
                assert!(now.mean >= 170 && now.wind < 45, "a flight at {} tenths, wind {}", now.mean, now.wind);
            }
            for event in events.iter().filter(|event| event.deed == Deed::KilledQueen) {
                let near = |nest: &Colony| {
                    let (x, y) = ((nest.cell() % WIDE).abs_diff(event.cell % WIDE), (nest.cell() / WIDE).abs_diff(event.cell / WIDE));
                    nest.place > 0 && x.max(y) as i64 <= nest.reach()
                };
                assert!(event.who == ANTS && nests.iter().any(near), "killed by nobody");
            }
            for (held, more) in ends.iter_mut().zip([landed].iter().chain(&ended)) {
                *held += more;
            }
        }
        ends
    });
    let whole = counts.iter().fold([0; 5], |held, one| [0, 1, 2, 3, 4].map(|k| held[k] + one[k]));
    assert!(whole.iter().all(|times| *times > 0) && whole[1] < whole[0] * 9 / 10, "{whole:?}");
}

fn dug(world: &World, day: i64, set: impl Fn(&mut Garden, usize), quarters: std::ops::Range<usize>) -> [usize; 4] {
    let mut ends = [0; 4];
    // Three hundred queens, each on her own day's draws, at the same hour.
    for turn in 0..300 {
        let cell = at(16, 9);
        let mut garden = Garden::opened(world, day).expect("a garden");
        garden.insects.colonies = Default::default();
        for one in &mut garden.ground.cells {
            one.warm = [200 * 256; 3];
        }
        garden.insects.queens = vec![Digger { cell, dug: 0, landed: 0 }];
        set(&mut garden, cell);
        let events = garden.dig(world, quarters.clone(), turn).expect("an afternoon");
        for event in events {
            match event.deed {
                Deed::Sealed => ends[0] += 1,
                Deed::TookQueen => ends[1] += 1,
                Deed::KilledQueen => ends[2] += 1,
                Deed::GaveUp => ends[3] += 1,
                _ => {}
            }
        }
    }
    ends
}

/// A day of the first years with no rain from two to four, or with a downpour then.
fn afternoon(world: &World, wet: bool) -> i64 {
    (FIRST..FIRST + 3000).find(|day| {
        let now = world.sky.day(*day).expect("a day");
        let falls = world.sky.showers(&now);
        now.mean > 150 && if wet { falls[61..64].iter().all(|one| *one >= 8) } else { !now.wet }
    }).expect("such a day")
}

/// GI2 -- ALONE SHE NEARLY ALWAYS SUCCEEDS; A BIRD BY HER, OR AN OLD NEST, HALVES IT; AND A DOWNPOUR SAVES HER from both.
#[test]
fn gi2_the_queen_and_the_rain() {
    let world = world(2);
    let (dry, wet) = (afternoon(&world, false), afternoon(&world, true));
    let bird = |garden: &mut Garden, cell: usize| garden.life.birds[BLACKBIRD].place = Where::Ground(cell + 1);
    let nest = |garden: &mut Garden, cell: usize| {
        garden.insects.colonies[0] = Colony { place: cell as i64 + 4, queen: 900, workers: 3000, food: 9000, ..Colony::default() };
    };
    let hours = 61..64;
    let alone = dug(&world, dry, |_, _| {}, hours.clone());
    assert!(alone[0] >= 290 && alone[1] + alone[2] == 0, "{alone:?}");
    let watched = dug(&world, dry, bird, hours.clone());
    assert!((120..=190).contains(&watched[0]) && watched[1] > 100, "{watched:?}");
    let found = dug(&world, dry, nest, hours.clone());
    assert!((150..=215).contains(&found[0]) && found[2] > 80, "{found:?}");
    let both = |garden: &mut Garden, cell: usize| {
        bird(garden, cell);
        nest(garden, cell);
    };
    let lost = dug(&world, dry, both, hours.clone());
    assert!((60..=130).contains(&lost[0]), "{lost:?}");
    let saved = dug(&world, wet, both, hours);
    assert!(saved[0] >= 290, "the rain did not save her: {saved:?}");
}

/// GI3 -- A NEST GROWS BY ITS OWN BROOD: no worker without one, some six weeks to the first, a dozen or some at the
/// first winter, thousands when old; it ends within three years of its queen, and another takes the ground. That a queen
/// died alone under the ground is told to nobody.
#[test]
fn gi3_a_nests_life() {
    let seen = each(1..7, |n| {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let (mut first, mut grown, mut ended, mut old_ones) = (Vec::new(), 0, 0, 0);
        let (mut since, mut most, mut orphan) = ([None; 12], [0; 12], [0; 12]);
        for _ in 0..14 * 365 {
            let before = garden.insects.colonies;
            let events = garden.live(&world).expect("a day").events;
            for event in events.iter().filter(|event| event.deed == Deed::Ended) {
                let at = before.iter().position(|nest| nest.place == event.cell as i64 + 1).expect("the nest that ends");
                assert!(most[at] >= 300, "the end of a nest nobody saw: {}", most[at]);
            }
            for (at, (old, new)) in before.iter().zip(&garden.insects.colonies).enumerate() {
                if new.place != old.place {
                    ended += usize::from(old.place > 0);
                    orphan[at] = 0;
                    old_ones += i32::from(most[at] > 2500);
                    most[at] = 0;
                    since[at] = (new.place > 0).then_some(garden.day);
                    continue;
                }
                assert!(new.workers <= old.workers + old.brood.iter().sum::<i64>(), "workers out of no brood");
                assert!(old.queen >= 0 || new.brood[0] <= old.brood[0], "a dead queen lays");
                if let Some(day) = since[at].filter(|_| old.workers == 0 && new.workers > 0) {
                    first.push(garden.day - day);
                    assert!((1..=6).contains(&new.workers));
                }
                if since[at].is_some_and(|day| garden.day - day > 700) && new.workers > 2500 && old.workers <= 2500 {
                    grown += 1;
                }
                assert!(new.workers < 12000);
                orphan[at] += i32::from(new.place > 0 && new.queen < 0);
                assert!(orphan[at] < 3 * 365, "{} workers three years after their queen", new.workers);
                most[at] = most[at].max(new.workers);
            }
        }
        (first, grown, ended, old_ones)
    });
    let mut first: Vec<i64> = seen.iter().flat_map(|one| one.0.clone()).collect();
    first.sort_unstable();
    let middle = first[first.len() / 2];
    assert!(first.len() > 20 && first[0] >= 30 && (38..=90).contains(&middle), "{} first workers, after {middle} days", first.len());
    assert!(seen.iter().map(|one| one.1).sum::<i32>() >= 3, "no young nest ever took an old one's ground");
    assert!(seen.iter().all(|one| one.2 > 5));
    let old_ones: i32 = seen.iter().map(|one| one.3).sum();
    // Six gardens are few: over forty-eight, the plan drawn at random changed nothing (245 old nests ended before it, 247 after).
    assert!((2..=16).contains(&old_ones), "{old_ones} old nests ended in 84 years of gardens");
}

/// GI4 -- THE ELDER'S APHIDS COME IN SPRING, FALL AFTER MIDSUMMER AND ARE BACK THE NEXT YEAR, every year, in every garden;
/// ladybirds and ants each change how many there are.
#[test]
fn gi4_the_elders_three() {
    each(1..7, |n| {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for year in 0..8 {
            let (mut spring, mut late) = (0, 0);
            for day in 0..365 {
                garden.live(&world).expect("a day");
                assert!(garden.insects.aphids < 30_000 && garden.insects.ladybirds <= 24);
                match day {
                    90..=190 => spring = spring.max(garden.insects.aphids),
                    225..=250 => late = late.max(garden.insects.aphids),
                    _ => {}
                }
            }
            assert!(spring > 100 && late * 4 < spring, "garden {n}, year {year}: {spring} then {late}");
            // Those of the dock come back in autumn to lay on the elder.
            assert!(spring < 3000 || garden.insects.eggs > 100, "garden {n}, year {year}: {} eggs after {spring}", garden.insects.eggs);
        }
    });
    // The same spring with and without each of the two.
    let peak = |n: u8, set: fn(&mut Garden)| {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let mut most = 0;
        for _ in 0..200 {
            set(&mut garden);
            garden.live(&world).expect("a day");
            most += garden.insects.aphids;
        }
        most
    };
    let (mut with, mut free, mut bare) = (0, 0, 0);
    for n in 1..7 {
        with += peak(n, |garden| garden.insects.ladybirds = 8);
        free += peak(n, |garden| {
            garden.insects.ladybirds = 0;
            garden.insects.larvae = [0; 4];
        });
        bare += peak(n, |garden| {
            garden.insects.ladybirds = 8;
            garden.insects.colonies = Default::default();
        });
    }
    assert!(free > with * 5 / 4, "ladybirds change nothing: {with} with, {free} without");
    assert!(with > bare * 5 / 4, "ants change nothing: {with} with, {bare} without");
}

/// GI5 -- WHAT AN EVENT NAMES EXISTS: a bird's deed is a bird's, a queen's a queen's, the aphids' fall is at the elder.
#[test]
fn gi5_what_an_event_names_exists() {
    let world = world(4);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let shrub = elder(&world.plot);
    let (mut fell, mut big, mut most) = (0, 0, 0);
    for day in 0..5 * 365 {
        most = if day % 365 == 0 { 0 } else { most.max(garden.insects.aphids) };
        big += i32::from(day % 365 == 300 && most > 2500);
        let events: Vec<Event> = garden.live(&world).expect("a day").events;
        for event in &events {
            match event.deed {
                Deed::TookQueen => assert!(event.who < BIRDS && CROW < BIRDS),
                Deed::Landed | Deed::Sealed | Deed::GaveUp => assert_eq!(event.who, QUEEN),
                Deed::Flew | Deed::KilledQueen | Deed::Ended => assert_eq!(event.who, ANTS),
                Deed::Fell => {
                    assert_eq!(event.cell, shrub);
                    assert!(garden.insects.aphids < 80, "{} aphids, and it says they are gone", garden.insects.aphids);
                    fell += 1;
                }
                _ => {}
            }
        }
    }
    assert!(big > 0 && fell >= big && fell <= 5, "the fall is told {fell} times in five years, {big} of them full of aphids");
}

/// GI6 -- WHO IS SEEN IS OUT: no ant above ground under a shower nor in the cold, and more of them by a warm afternoon than
/// before the sun of the same day.
#[test]
fn gi6_out_and_in() {
    let world = world(5);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut showers, mut warmer, mut winter) = (0, 0, 0);
    for day in 0..365 {
        let kept = garden.numbers();
        let now = world.sky.day(garden.day).expect("a day");
        let falls = world.sky.showers(&now);
        let above = |hour: usize| {
            let mut seen = Garden::from_numbers(&kept).expect("its numbers");
            seen.until(&world, 4 * hour + 1).expect("a part");
            seen.insects.above.iter().sum::<i64>()
        };
        if let Some(hour) = (0..24).find(|hour| falls[4 * hour..4 * hour + 4].iter().sum::<i64>() >= 12) {
            assert_eq!(above(hour), 0, "out in the rain, day {day} at {hour}");
            showers += 1;
        } else if (150..240).contains(&day) && !now.wet {
            // After a hot night they are all out already.
            let (dawn, noon) = (above(5), above(14));
            assert!(noon >= dawn, "fewer at two than at five, day {day}");
            warmer += i32::from(noon > dawn * 5 / 4);
        } else if now.high < 20 {
            assert_eq!(above(14), 0, "out in the frost, day {day}");
            winter += 1;
        }
        garden.live(&world).expect("a day");
    }
    assert!(showers > 20 && warmer > 20 && winter > 5, "{showers} {warmer} {winter}");
}
