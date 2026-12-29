//! The garden's own laws, over whole years: nothing made of nothing, nothing
//! that depends on who looks, and each of the first interactions, both ways.

use hortus::garden::{Garden, World};
use hortus::ground;
use hortus::life::{shy, Deed, Event, Where, BIRDS, BLACKBIRD, CROW};
use hortus::plot::{at, Kind, Plot, CELLS, SIDE, WIDE};
use hortus::sky::ONE;

const FIRST: i64 = 20454;

fn world(n: u8) -> World {
    World::new(&[n; 32], &[n; 16], n % 2 == 1).expect("a world")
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

fn whole(world: &World, garden: &mut Garden) -> Vec<Event> {
    garden.live(world).expect("a day").events
}

/// GV1 -- NO WATER IS MADE OR LOST: what fell is held, breathed out, drunk, drained or run off, to the micrometre.
#[test]
fn gv1_no_water_is_made_or_lost() {
    for n in 1..5 {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let mut fell = 0;
        for _ in 0..730 {
            let before = garden.ground.holds();
            let passed = garden.live(&world).expect("a day").ledger;
            let gone = passed.to_air + passed.drunk + passed.down + passed.over;
            assert_eq!(before + passed.fell, garden.ground.holds() + gone, "day {}", garden.day);
            fell += passed.fell;
        }
        assert!(fell / CELLS as i64 > 400_000, "two years with {} um of rain", fell / CELLS as i64);
    }
}

/// GV2 -- A GARDEN PUT AWAY AND TAKEN OUT AGAIN LIVES THE SAME DAYS, and a visit changes none of them: what is seen at an
/// hour is the beginning of the day as it will be told.
#[test]
fn gv2_put_away_or_looked_at_it_lives_the_same_days() {
    let world = world(3);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    for day in 0..400 {
        let kept = garden.numbers();
        let whole = garden.live(&world).expect("a day");
        // One day in 23, and every day the gardener comes: what he does is seen the same afternoon.
        let cut = whole.events.iter().any(|event| event.who == BIRDS);
        if day % 23 == 0 || cut {
            let mut again = Garden::from_numbers(&kept).expect("its numbers");
            assert_eq!(again.numbers(), kept);
            for quarter in [1, 37, 50, 88, 95] {
                let mut seen = Garden::from_numbers(&kept).expect("its numbers");
                let part = seen.until(&world, quarter).expect("a part").events;
                assert_eq!(part[..], whole.events[..part.len()], "seen at {quarter}");
                assert!(whole.events[part.len()..].iter().all(|event| event.minute >= quarter as i64 * 15));
                assert_eq!(seen.day, again.day, "a visit does not turn the day");
            }
            let mut late = Garden::from_numbers(&kept).expect("its numbers");
            assert_eq!(late.until(&world, 95).expect("a part").events.iter().any(|event| event.who == BIRDS), cut, "he came and nobody saw it");
            assert_eq!(again.live(&world).expect("a day").events, whole.events);
            assert_eq!(again.numbers(), garden.numbers());
        }
    }
}

/// GV3 -- THE ONION'S PLACE IS OPEN: no crown over any of the four beds nor a metre round them, none to the equator's
/// side of them, and the wild corner lies at the far end from the onion.
#[test]
fn gv3_the_beds_lie_in_the_open() {
    for n in 0..=255u8 {
        let plot = Plot::drawn(&[n; 32]);
        assert_eq!(plot.kind.iter().filter(|kind| **kind == Kind::Bed).count(), 4);
        for bed in plot.beds {
            let (x, y) = ((bed % WIDE) as i64 * SIDE + SIDE / 2, (bed / WIDE) as i64 * SIDE + SIDE / 2);
            for crown in &plot.crowns {
                let away = (x - crown.x).pow(2) + (y - crown.y).pow(2);
                assert!(away > (crown.radius + 100).pow(2), "seed {n}: a crown over a bed's clearing");
                assert!(crown.y - crown.radius > y, "seed {n}: a crown on the sun's side");
            }
        }
        let onion = plot.beds[plot.onion] % WIDE;
        let wild: Vec<usize> = (0..CELLS).filter(|cell| plot.kind[*cell] == Kind::Bramble).map(|cell| cell % WIDE).collect();
        assert!(wild.iter().all(|x| x.abs_diff(onion) >= WIDE / 3), "seed {n}");
    }
}

/// GV4 -- THE EARTH DARKENS UNDER THE RAIN AND PALES IN THE SUN, hour by hour, and pales later in the shade of the crowns.
#[test]
fn gv4_the_earth_darkens_and_pales() {
    let world = world(1);
    let bed = world.plot.beds[world.plot.onion];
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut darker, mut paler) = (0, 0);
    let (mut sun, mut shade) = (0, 0);
    let shaded = (0..CELLS).filter(|cell| world.plot.kind[*cell] == Kind::Lawn);
    let shaded = shaded.max_by_key(|cell| cell / WIDE).expect("a lawn");
    for _ in 0..365 {
        let now = world.sky.day(garden.day).expect("a day");
        let wet = |garden: &Garden, cell: usize| ground::moisture(world.plot.kind[cell], &garden.ground.cells[cell], 0);
        let before = wet(&garden, bed);
        whole(&world, &mut garden);
        let after = wet(&garden, bed);
        if now.rain >= 60 && now.form == hortus::sky::RAIN && before < ONE * 6 / 10 {
            assert!(after > before, "six millimetres and the earth no darker, day {}", now.day);
            darker += 1;
        }
        if !now.wet && now.sun * 2 > now.daylight && now.mean > 120 && before > ONE / 4 {
            assert!(after < before, "a bright dry day and the earth no paler, day {}", now.day);
            paler += 1;
        }
        if now.mean > 120 {
            sun += wet(&garden, at(16, 8));
            shade += wet(&garden, shaded);
        }
    }
    assert!(darker >= 3 && paler >= 10, "{darker} {paler}");
    assert!(shade > sun, "the shade dries no faster than the open");
}

/// GV5 -- RAIN BRINGS THE WORMS UP AND THE WORMS BRING THE BIRDS DOWN: a worm is taken far oftener by the hour on days
/// after rain than in a dry spell, and every worm taken is one worm less, whoever took it.
#[test]
fn gv5_rain_worms_and_birds() {
    let (mut damp, mut dry, mut damp_days, mut dry_days) = (0, 0, 0, 0);
    for n in 1..7 {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for _ in 0..730 {
            let now = world.sky.day(garden.day).expect("a day");
            let held: i64 = garden.life.turf.iter().map(|turf| turf.worms).sum();
            let kept = garden.numbers();
            let events = whole(&world, &mut garden);
            // The day's last quarter is lived after the count.
            let taken = |birds: bool| events.iter().filter(|event| event.deed == Deed::Took && event.minute < 1425 && (!birds || event.who < BIRDS)).count() as i64;
            let took = taken(true);
            let mut late = Garden::from_numbers(&kept).expect("its numbers");
            late.until(&world, 95).expect("the evening");
            assert_eq!(held - taken(false), late.life.turf.iter().map(|turf| turf.worms).sum::<i64>(), "a worm made or lost by day");
            let water = ground::moisture(Kind::Lawn, &garden.ground.cells[at(16, 8)], 1);
            if now.mean > 60 && water > ONE * 8 / 10 {
                damp += took;
                damp_days += 1;
            } else if now.mean > 60 && water < ONE / 10 {
                dry += took;
                dry_days += 1;
            }
        }
    }
    assert!(damp_days > 200 && dry_days > 200, "{damp_days} {dry_days}");
    assert!(damp * dry_days > 5 * dry * damp_days, "{damp} in {damp_days} damp days, {dry} in {dry_days} dry ones");
}

/// GV6 -- A DOWNPOUR EMPTIES THE LAWN, A CROW SENDS THE BLACKBIRD INTO THE HEDGE, and a crow never sets foot by the
/// onion's stake: it comes nearer only as the seasons make the stake an old thing.
#[test]
fn gv6_downpour_crow_and_stake() {
    let (mut sheltered, mut fled, mut nearer) = (0, 0, 0);
    for n in 1..7 {
        let world = world(n);
        let stake = world.plot.beds[world.plot.onion];
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for _ in 0..900 {
            let now = world.sky.day(garden.day).expect("a day");
            let falls = world.sky.showers(&now);
            let knows = garden.life.birds;
            for event in whole(&world, &mut garden) {
                match event.deed {
                    Deed::Sheltered => {
                        assert!(event.who < CROW && falls[event.minute as usize / 15] >= 8);
                        sheltered += 1;
                    }
                    Deed::Fled => {
                        assert!(event.who < CROW);
                        fled += 1;
                    }
                    Deed::Came | Deed::Took if event.who < BIRDS => {
                        assert!(falls[event.minute as usize / 15] < 8 || event.deed == Deed::Came);
                        let away = (event.cell % WIDE).abs_diff(stake % WIDE).max((event.cell / WIDE).abs_diff(stake / WIDE)) as i64;
                        // What it knew this morning, and at most a day more.
                        let bold = shy(event.who, (knows[event.who].knows + 100).min(1000));
                        assert!(away > bold, "bird {} at {away} of the stake, day {}", event.who, now.day);
                    }
                    _ => {}
                }
            }
            nearer = nearer.max(garden.life.birds[CROW].knows);
        }
    }
    assert!(sheltered > 20 && fled > 50, "{sheltered} {fled}");
    assert!(nearer > 100, "no crow ever got used to anything: {nearer}");
}

/// GV7 -- THE LAWN SLEEPS IN A DROUGHT AND WAKES AFTER IT, by its own water: brown when the soil is dry, green a month on.
#[test]
fn gv7_the_lawn_sleeps_and_wakes() {
    let nights = each(1..7, |n| {
        let (mut slept, mut woke) = (0, 0);
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let (cell, mut brown) = (at(16, 9), false);
        for _ in 0..6 * 365 {
            whole(&world, &mut garden);
            let green = garden.life.turf[cell].green;
            let water = ground::moisture(Kind::Lawn, &garden.ground.cells[cell], 1);
            if !brown && green < ONE * 3 / 10 {
                assert!(water < ONE / 3, "brown with its feet wet");
                (brown, slept) = (true, slept + 1);
            } else if brown && green > ONE * 9 / 10 {
                (brown, woke) = (false, woke + 1);
            }
        }
        assert!(garden.life.turf[cell].grass > 16 * 20, "a lawn that died of thirst");
        (slept, woke)
    });
    let (slept, woke) = nights.iter().fold((0, 0), |held, one| (held.0 + one.0, held.1 + one.1));
    assert!((6..=60).contains(&slept) && slept - woke <= 6 && woke * 10 >= slept * 7, "{slept} {woke}");
}

/// GV8 -- NOTHING RUNS AWAY AND NOTHING DIES OUT: ten years of six gardens keep their worms, their moss and their birds
/// within what such a garden holds.
#[test]
fn gv8_ten_years_hold_together() {
    let died: usize = each(1..7, |n| {
        let mut died = 0;
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for year in 0..10 {
            for _ in 0..365 {
                died += whole(&world, &mut garden).iter().filter(|event| event.deed == Deed::Died && event.who < CROW).count();
            }
            let worms: i64 = garden.life.turf.iter().map(|turf| turf.worms).sum();
            // Forty-eight square metres, and Darwin's thirteen to each.
            assert!((250..=1700).contains(&worms), "garden {n}, year {year}: {worms} worms");
            let lawn = || (0..CELLS).filter(|cell| world.plot.kind[*cell] == Kind::Lawn).map(|cell| garden.life.turf[cell]);
            let moss = lawn().map(|turf| turf.moss).sum::<i64>() / lawn().count() as i64;
            assert!((ONE / 50..=ONE / 2).contains(&moss), "garden {n}, year {year}: moss {moss}");
        }
        died
    }).into_iter().sum();
    // Sixty-five grown blackbirds in a hundred see the next year.
    let share = 100 * died / (6 * 10 * 2);
    assert!((22..=48).contains(&share), "{share} in a hundred died a year");
}

/// GV9 -- WHAT IS NOT A GARDEN IS REFUSED, and birds asleep are nowhere on the lawn.
#[test]
fn gv9_numbers_that_are_no_garden() {
    let world = world(2);
    let garden = Garden::opened(&world, FIRST).expect("a garden");
    let kept = garden.numbers();
    assert!(Garden::from_numbers(&kept[1..]).is_none());
    for (place, number) in [(0, -1), (0, 1 << 40), (3, 1001), (6, CELLS as i64), (6, -3), (22, -5), (kept.len() - 2, 5000)] {
        let mut wrong = kept.clone();
        wrong[place] = number;
        assert!(Garden::from_numbers(&wrong).is_none(), "{number} at {place}");
    }
    // The fullest garden that is still read lives on for a year without a number going astray.
    let mut full = Garden::from_numbers(&kept).expect("its numbers");
    for turf in &mut full.life.turf {
        (turf.worms, turf.young) = (1000, 1000);
    }
    let mut full = Garden::from_numbers(&full.numbers()).expect("a full garden");
    for _ in 0..365 {
        full.live(&world).expect("a day");
    }
    let mut night = Garden::from_numbers(&kept).expect("its numbers");
    night.until(&world, 8).expect("two in the morning");
    assert!(night.life.birds[BLACKBIRD..].iter().all(|bird| bird.place == Where::Away));
}
