//! The year under the sky: what opens when, what the frost takes, what the birds eat (GY1 to GY7).

use hortus::fruit::{flowers, Fruit, APPLE, BEAKFULS, PLANTS};
use hortus::garden::{Garden, World};
use hortus::life::{Deed, BIRDS};
use hortus::plot::Leaf;
use hortus::year::{nipped, Opens, Year, BLOSSOM, OPENS};

/// 1 January 2026.
const OPENED: i64 = 20454;

fn world(n: u8) -> World {
    World::new(&[n; 32], &[n; 16], false).expect("a world")
}

/// The years of some skies, thirty each, side by side.
fn years(skies: std::ops::Range<u8>) -> Vec<Vec<Year>> {
    std::thread::scope(|threads| {
        let held: Vec<_> = skies.map(|n| threads.spawn(move || {
            let world = world(n);
            (0..30).map(|turn| Year::of(&world.sky, &world.laws, OPENED + turn * 366).expect("a year")).collect::<Vec<Year>>()
        })).collect();
        held.into_iter().map(|one| one.join().expect("a sky")).collect()
    })
}

fn mean_and_spread(days: &[i64]) -> (f64, f64) {
    let mean = days.iter().sum::<i64>() as f64 / days.len() as f64;
    (mean, (days.iter().map(|day| (*day as f64 - mean).powi(2)).sum::<f64>() / days.len() as f64).sqrt())
}

/// The table's own record of the real days: `"name": [years, mean, spread in tenths]`.
fn observed(name: &str) -> (f64, f64) {
    let table = include_str!("../../../opti_oignon/hortus/tables/year_v1.json");
    let from = &table[table.find("\"observed\"").expect("observed")..table.find("\"opens\"").expect("opens")];
    let row = &from[from.find(&format!("\"{name}\"")).expect("a plant")..];
    let row: Vec<f64> = row[row.find('[').expect("[") + 1..row.find(']').expect("]")].split(',').map(|n| n.trim().parse().expect("a number")).collect();
    (row[1], row[2] / 10.0)
}

#[test]
fn gy1_the_plants_open_when_the_real_ones_do() {
    let skies = years(0..8);
    for what in 0..OPENS.len() {
        if ["elder_leaf", "hazel_leaf"].contains(&OPENS[what]) {
            continue;
        }
        let days: Vec<i64> = skies.iter().flatten().map(|year| year.opens[what]).collect();
        let ((mean, spread), (real, real_spread)) = (mean_and_spread(&days), observed(OPENS[what]));
        eprintln!("{:18} {mean:5.1} ({spread:4.1})  real {real:5.1} ({real_spread:4.1})", OPENS[what]);
        assert!((mean - real).abs() <= 6.0, "{} opens on {mean:.1}, the real ones on {real}", OPENS[what]);
        assert!(spread > real_spread * 0.5 && spread < real_spread * 1.8, "{}: {spread:.1} days of spread, the real ones {real_spread}", OPENS[what]);
    }
}

#[test]
fn gy2_a_mild_spring_opens_early() {
    // The warmth of the year alone moves the days: the earliest apple blossoms stand in warmer springs than the latest.
    let world = world(3);
    let mut held: Vec<(i64, i64)> = (0..40).map(|turn| {
        let year = Year::of(&world.sky, &world.laws, OPENED + turn * 366).expect("a year");
        let warm = (60..110).map(|day| world.sky.day(year.first + day).expect("a day").mean).sum::<i64>() / 50;
        (year.opens(Opens::AppleFlower), warm)
    }).collect();
    held.sort_unstable();
    let warm = |part: &[(i64, i64)]| part.iter().map(|one| one.1).sum::<i64>() / part.len() as i64;
    assert!(warm(&held[..10]) > warm(&held[30..]) + 10, "{} and {}", warm(&held[..10]), warm(&held[30..]));
}

#[test]
fn gy3_one_year_whichever_day_asks() {
    for south in [false, true] {
        let world = World::new(&[5; 32], &[5; 16], south).expect("a world");
        let mut day = OPENED;
        for _ in 0..5 {
            let year = Year::of(&world.sky, &world.laws, day).expect("a year");
            assert!(year.holds(day) && (365..=366).contains(&year.days), "{} days", year.days);
            for other in [year.first, year.first + 1, year.first + 59, year.first + 60, year.first + 200, year.first + year.days - 1] {
                assert_eq!(Year::of(&world.sky, &world.laws, other).as_ref(), Some(&year), "asked on {}", other - year.first);
            }
            assert!(!year.holds(year.first - 1) && !year.holds(year.first + year.days));
            day = year.first + year.days;
        }
    }
}

#[test]
fn gy4_leaves_come_turn_and_fall() {
    for year in years(0..3).iter().flatten() {
        for leaf in [Leaf::Elder, Leaf::Hazel, Leaf::Apple] {
            let shares: Vec<i64> = (0..366).map(|place| year.leaf(leaf, place)).collect();
            let top = shares.iter().position(|share| *share == 256).expect("a full crown");
            assert!(shares[..top].windows(2).all(|two| two[0] <= two[1]), "{leaf:?} opens once");
            let last = shares.iter().rposition(|share| *share == 256).expect("a full crown");
            assert!(shares[last..].windows(2).all(|two| two[0] >= two[1]) && last > top + 60, "{leaf:?} falls once");
            assert!(shares[0] == 0 && shares[345] == 0, "{leaf:?} is bare in winter");
        }
        assert!(year.opens(Opens::ElderLeaf) < year.opens(Opens::AppleLeaf) && year.opens(Opens::AppleLeaf) < year.opens(Opens::AppleFlower));
    }
}

#[test]
fn gy5_frost_and_bees_make_the_crop() {
    assert_eq!((nipped(-21, true), nipped(-22, true), nipped(-39, true), nipped(-60, true)), (0, 100, 900, 1000));
    assert_eq!((nipped(-22, false), nipped(-28, false), nipped(-61, false)), (0, 100, 900));
    let (mut frosted, mut whole) = (0, 0);
    for n in 0..6 {
        let world = world(n);
        for turn in 0..30 {
            let year = Year::of(&world.sky, &world.laws, OPENED + turn * 366).expect("a year");
            let came = year.crop(&world.sky).expect("a crop");
            assert!((0..=1000).contains(&came.spared) && came.visited <= came.spared && (0..=1000).contains(&came.crop));
            let opens = year.opens(Opens::AppleFlower);
            let coldest = (opens..opens + BLOSSOM).map(|place| world.sky.day(year.first + place).expect("a day").low).min().expect("a night");
            if coldest <= -39 {
                assert!(came.spared <= 400, "a night at {coldest} and {} left", came.spared);
            }
            frosted += i32::from(came.spared < 950);
            whole += i32::from(came.crop >= 900);
        }
    }
    // By the nights of Potsdam and the observers' days, frost took a twentieth or more in one spring of 33 (1991-2024), and
    // in three of the 30 before.
    eprintln!("of 180 springs: {frosted} frosted, {whole} good for a whole crop");
    assert!((2..=20).contains(&frosted) && whole >= 120, "{frosted} frosted, {whole} whole");
    // What a flower lost to a late frost had been visited or not: none of it bears.
    let world = world(1);
    let year = Year::of(&world.sky, &world.laws, OPENED).expect("a year");
    let came = year.crop(&world.sky).expect("a crop");
    assert!(came.visited <= came.spared && came.crop <= came.visited * 2);
}

#[test]
fn gy6_the_fruit_feeds_the_birds() {
    let (mut pecked, mut berried) = (0, 0);
    for n in 0..4 {
        let world = world(n);
        let mut garden = Garden::opened(&world, OPENED).expect("a garden");
        garden.fruit = Fruit::default();
        for _ in 0..3 * 365 {
            let place = world.sky.place(garden.day).expect("a place");
            let before = garden.fruit;
            let passed = garden.live(&world).expect("a day");
            let set = passed.events.iter().any(|event| event.deed == Deed::Set || event.deed == Deed::Barren);
            assert!(set || garden.fruit.apples <= before.apples, "apples come from blossom only");
            let down = (before.apples - garden.fruit.apples).max(0) * BEAKFULS;
            assert!(garden.fruit.fallen <= before.fallen + down, "nothing lies that did not fall");
            if (60..90).contains(&place) {
                assert_eq!((garden.fruit.apples, garden.fruit.berries), (0, 0), "none in spring, {place}");
            }
            for event in &passed.events {
                pecked += i32::from(event.deed == Deed::Pecked);
                berried += i32::from(event.deed == Deed::Berried);
                if event.deed == Deed::Pecked || event.deed == Deed::Berried {
                    assert!(event.who < BIRDS && before.fallen + before.apples + before.berries > 0);
                }
                if event.deed == Deed::Nipped {
                    assert!(event.who == APPLE && world.sky.day(garden.day - 1).expect("a day").low <= -22);
                }
                if event.deed == Deed::Opened && event.who < PLANTS + hortus::year::OPENS.len() {
                    let year = Year::of(&world.sky, &world.laws, garden.day - 1).expect("a year");
                    assert_eq!(year.opens[event.who - PLANTS], place);
                }
            }
        }
    }
    eprintln!("{pecked} times at the apples, {berried} at the berries, in twelve years");
    assert!(pecked > 100 && berried > 100, "{pecked} and {berried}");
}

#[test]
fn gy8_the_apple_tree_rests_after_a_heavy_crop() {
    assert_eq!((flowers(0), flowers(300), flowers(1000)), (1000, 1000, 370));
    let world = world(4);
    let mut garden = Garden::opened(&world, OPENED).expect("a garden");
    let mut crops = Vec::new();
    for _ in 0..12 * 365 {
        if garden.live(&world).expect("a day").events.iter().any(|event| event.deed == Deed::Set || event.deed == Deed::Barren) {
            crops.push(garden.fruit.last);
        }
    }
    eprintln!("{crops:?}");
    assert_eq!(crops.len(), 12, "one a year");
    let turns = crops.windows(2).filter(|two| (two[0] > 640) != (two[1] > 640)).count();
    assert!(turns >= 6, "it bears and rests: {crops:?}");
}

#[test]
fn gy7_the_year_is_found_again() {
    // Nothing of the year is put away: a garden read back lives the same days.
    let world = world(2);
    let mut garden = Garden::opened(&world, OPENED + 200).expect("a garden");
    for _ in 0..20 {
        garden.live(&world).expect("a day");
    }
    let mut again = Garden::from_numbers(&garden.numbers()).expect("read back");
    assert!(again.year.is_none() && garden.year.is_some());
    for _ in 0..200 {
        garden.live(&world).expect("a day");
        again.live(&world).expect("a day");
    }
    assert_eq!(garden.numbers(), again.numbers());
}
