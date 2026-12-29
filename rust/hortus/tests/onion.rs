//! Contracts of the onion: its year, and that it takes nothing from the garden.

use hortus::garden::{Garden, World, NUMBERS};
use hortus::life::{Deed, Event};
use hortus::onion::{Onion, Phase, KEPT, LEAVES, ONION, WHOLE};

const FIRST: i64 = 20454;

fn world(n: u8) -> World {
    World::new(&[n; 32], &[n; 16], false).expect("a world")
}

/// Every one of `gardens` on a thread of its own.
fn each<T: Send>(gardens: &[u8], lives: impl Fn(u8) -> T + Sync) -> Vec<T> {
    std::thread::scope(|scope| {
        let held: Vec<_> = gardens.iter().map(|n| scope.spawn(|| lives(*n))).collect();
        held.into_iter().map(|one| one.join().expect("a garden's laws")).collect()
    })
}

/// ON1 -- ITS YEAR IS AN ONION'S: asleep all winter and never in summer, its bulb filled only by long days, a rest of seven
/// weeks at least before a new leaf, flowers only after a winter's cold for a large bulb, a stem before them, and never a death.
/// Each turn of its year is told once.
#[test]
fn on1_an_onions_year() {
    let flowered = each(&[3, 7, 41], |n| {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let (mut before, mut years, mut slept) = (garden.onion, Vec::new(), 0);
        for _ in 0..6 * 365 {
            let passed = garden.live(&world).expect("a day");
            let (now, day) = (garden.onion, garden.day - 1);
            let place = world.sky.place(day).expect("a place");
            let told: Vec<Deed> = passed.events.iter().filter(|one| one.who == ONION).map(|one| one.deed).collect();
            assert!(now.bulb >= 200 && now.bulb <= WHOLE && (0..=LEAVES).contains(&now.leaves), "{day}: {now:?}");
            assert_eq!(now.phase == Phase::Winter, !(59..334).contains(&place) || now.phase == Phase::Winter && place < 110, "{day}: {now:?}");
            let light = world.sky.day(day).expect("a day").daylight;
            assert!(now.bulb <= before.bulb || now.phase == Phase::Fills && light >= 870, "{day}: a bulb filled in {light} minutes of day");
            let turn = (before.phase, now.phase);
            let want = match turn {
                (Phase::Leaf | Phase::Rests, Phase::Winter) => { slept += 1; vec![Deed::Slept] }
                (Phase::Winter, Phase::Leaf) => vec![Deed::Woke],
                (Phase::Rests, Phase::Leaf) => { assert!(day - before.since >= 50, "{day}: no rest"); vec![Deed::Woke] }
                (Phase::Leaf, Phase::Fills) if now.flowers == 1 => {
                    assert!(before.cold >= 60 && before.bulb >= 700, "{day}: flowers of {before:?}");
                    years.push(day);
                    vec![Deed::Rose]
                }
                (Phase::Fills, Phase::Dries) => vec![Deed::Laid],
                (Phase::Leaf, Phase::Fills) | (Phase::Dries, Phase::Rests) => vec![],
                (one, other) if one == other => if now.flowers > before.flowers { assert_eq!((before.flowers, now.flowers), (1, 2)); vec![Deed::Opened] } else { vec![] },
                _ => panic!("{day}: {turn:?}"),
            };
            assert_eq!(told, want, "{day}: {before:?} to {now:?}");
            before = now;
        }
        assert_eq!(slept, 6, "a winter without its sleep");
        years
    });
    for years in &flowered {
        assert!((2..=4).contains(&years.len()) && years.windows(2).all(|two| two[1] - two[0] > 500), "flowers on {years:?}");
    }
}

/// ON2 -- IT TAKES NOTHING: with another onion it is the same garden, number for number and event for event; and its own
/// numbers say it again, those no onion can have refused.
#[test]
fn on2_the_same_garden_with_another_onion() {
    let world = world(5);
    let mut one = Garden::opened(&world, FIRST).expect("a garden");
    let again = |garden: &Garden| Garden::from_numbers(&garden.numbers()).expect("its numbers");
    let mut other = again(&one);
    other.onion = Onion { phase: Phase::Fills, leaves: LEAVES, bulb: WHOLE, flowers: 2, ..other.onion };
    let mut differed = 0;
    for _ in 0..400 {
        let told = [&mut one, &mut other].map(|garden| garden.live(&world).expect("a day").events.into_iter().filter(|event| event.who != ONION).collect::<Vec<Event>>());
        assert_eq!(told[0], told[1], "day {}", one.day);
        differed += i64::from(one.onion != other.onion);
        let mut alike = again(&other);
        alike.onion = one.onion;
        assert_eq!(one.numbers(), alike.numbers(), "day {}", one.day);
    }
    assert!(differed > 20, "the two onions are one");
    assert_eq!(Garden::from_numbers(&one.numbers()).expect("its numbers").onion, one.onion);
    assert_eq!(one.numbers().len(), NUMBERS);
    let said = one.onion.numbers();
    for (at, wrong) in [(0, 5), (0, -1), (3, LEAVES + 1), (4, WHOLE + 1), (5, -1), (6, 3)] {
        let mut held: [i64; KEPT] = said;
        held[at] = wrong;
        assert!(Onion::from_numbers(&held).is_none(), "{at}: {wrong}");
    }
}

/// ON3 -- THE RARE YEARS KEEP THE SAME LAWS: one still at rest on the first of December sleeps as the others do, and a bulb a
/// day short of its cold, or a thousandth too small, fills instead of flowering.
#[test]
fn on3_the_rare_years() {
    let world = world(3);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let mut asked = [0; 2];
    while asked[1] == 0 {
        let (day, place) = (garden.day, world.sky.place(garden.day).expect("a place"));
        let from = |onion: Onion| {
            let mut other = Garden::from_numbers(&garden.numbers()).expect("its numbers");
            other.onion = onion;
            let told = other.live(&world).expect("a day").events.into_iter().filter(|one| one.who == ONION).map(|one| one.deed).collect::<Vec<Deed>>();
            (other.onion, told)
        };
        let light = world.sky.day(day).expect("a day").daylight;
        if place < 180 && light >= 935 && asked[0] == 0 {
            for (cold, bulb, flowers) in [(60, 700, 1), (59, 1000, 0), (90, 699, 0)] {
                let (now, told) = from(Onion { phase: Phase::Leaf, since: day - 60, warm: 0, leaves: 5000, bulb, cold, flowers: 0 });
                assert_eq!((now.phase, now.flowers), (Phase::Fills, flowers), "{cold} days of cold, a bulb of {bulb}");
                assert_eq!(told, if flowers == 1 { vec![Deed::Rose] } else { vec![] });
            }
            asked[0] = 1;
        }
        if place == 334 {
            let (now, told) = from(Onion { phase: Phase::Rests, since: day - 10, leaves: 0, bulb: 900, ..Onion::default() });
            assert_eq!((now.phase, told), (Phase::Winter, vec![Deed::Slept]));
            asked[1] = 1;
        }
        garden.live(&world).expect("a day");
    }
    assert_eq!(asked, [1, 1]);
}
