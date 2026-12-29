//! One garden, four drawings: what one of them shows, the others do not deny (VA1 to VA6).

use hortus::flora::{Flower, FLOWERS};
use hortus::garden::{Garden, World};
use hortus::ginkgo::Ginkgo;
use hortus::life::{risen, Where};
use hortus::plot::{Kind, Leaf, CELLS};
use hortus::year::Year;
use hortus::{guests, sky::Sky};
use hortus_view::below::{self, cut, Cut};
use hortus_view::look::{turned, Dress};
use hortus_view::{today, wild, window};

const FIRST: i64 = 20454;
type Dots = Vec<Option<u32>>;

fn world(n: u32) -> World {
    let mut seed = [7u8; 32];
    seed[..4].copy_from_slice(&n.to_le_bytes());
    World::new(&seed, &[1; 16], false).expect("a world")
}

struct Now {
    garden: Garden,
    year: Year,
    place: i64,
    quarter: i64,
    cut: Cut,
}

impl Now {
    fn section(&self) -> (Dots, Vec<&'static str>) {
        let (dots, things) = below::drawn(&self.cut);
        (dots, things.into_iter().map(|one| one.0).collect())
    }

    fn window(&self, world: &World) -> (Dots, Vec<&'static str>) {
        let (dots, things) = window::drawn(world, &self.garden, &self.year, self.place, self.quarter as usize, false).expect("a glass");
        (dots, things.into_iter().map(|one| one.0).collect())
    }
}

fn of(world: &World, garden: &Garden, quarter: i64) -> Now {
    let mut garden = Garden::from_numbers(&garden.numbers()).expect("its own numbers");
    garden.until(world, quarter as usize + 1).expect("a part of a day");
    let (year, place) = (garden.in_year(world).expect("a year"), world.sky.place(garden.day).expect("a place"));
    let cut = cut(world, &garden, &year, place, quarter, false);
    Now { garden, year, place, quarter, cut }
}

/// Every so many days of some years of a garden, at a quarter of the hour.
fn days(n: u32, long: i64, each: i64, quarters: &[i64], mut look: impl FnMut(&World, Now)) {
    let world = world(n);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    for day in 0..long {
        if day % each == 0 {
            quarters.iter().for_each(|quarter| look(&world, of(&world, &garden, *quarter)));
        }
        garden.live(&world).expect("a day");
    }
}

fn count(dots: &Dots, inks: &[u32]) -> usize {
    dots.iter().flatten().filter(|ink| inks.contains(ink)).count()
}

/// VA1 -- SNOW LIES IN ALL OF THEM OR IN NONE: under the plot's own eight tenths of a millimetre no ground is white anywhere, and
/// as much of it is in each of them as it deepens.
#[test]
fn va1_snow_lies_in_all_or_in_none() {
    let world = world(1);
    let garden = Garden::opened(&world, FIRST + 100).expect("a garden");
    let white = |much: i64| {
        let mut now = of(&world, &garden, 52);
        now.garden.ground.cells.iter_mut().for_each(|cell| cell.snow = much);
        now.cut = cut(&world, &now.garden, &now.year, now.place, now.quarter, false);
        // The grass behind the cut and the near ground, clear of what stands and of its snow.
        let part = |dots: Dots, rows: std::ops::Range<i32>, wide: i32, inks: &[u32]| count(&dots[(rows.start * wide) as usize..(rows.end * wide) as usize].to_vec(), inks) as f64;
        [part(now.section().0, 240..246, below::WIDE, &[0xe8ecec, 0xc6d0d6]), part(now.window(&world).0, 90..100, window::WIDE, &[0xe9f1ef, 0xd0dfde])]
    };
    for much in [0, 450, 700] {
        assert_eq!(white(much), [0.0, 0.0], "{much}: white, and the plot is not");
    }
    let whole = white(6000);
    for much in [1500, 3000, 4500] {
        let (share, held) = ((much as f64 / 50.0 - 14.0) / 100.0, white(much));
        let part = [held[0] / whole[0], held[1] / whole[1]];
        assert!(part.iter().all(|part| (part - share).abs() < 0.12), "{much}: {part:?} for {share}");
    }
}

/// VA2 -- THE WORMS ARE OUT WHEN THE LAWN'S ARE: by the engine's own rule, the same that feeds the birds.
#[test]
fn va2_the_worms_are_out_when_the_lawn_s_are() {
    let mut met = [0; 2];
    for n in [1, 2, 3] {
        days(n, 400, 5, &[30, 52, 90], |world, now| {
            let (kinds, turf, cells) = (&world.plot.kind, &now.garden.life.turf, &now.garden.ground.cells);
            let air = world.sky.day(now.garden.day).expect("a day");
            let (dark, rain) = (guests::night(&air, now.quarter * 15), world.sky.showers(&air)[now.quarter as usize]);
            let lawn: Vec<usize> = (0..CELLS).filter(|cell| kinds[*cell] == Kind::Lawn).collect();
            let most = |chance: i64| lawn.iter().map(|cell| risen(&turf[*cell], &cells[*cell], kinds[*cell], dark, rain, chance)).sum::<i64>();
            // As many as come up at the odds of the hour, over sixteen draws.
            let out = (0..16).map(|k| most(k * 4096 + 2048)).sum::<i64>() as f64 / 16.0;
            let all = lawn.iter().map(|cell| turf[*cell].worms).sum::<i64>() as f64;
            let told = now.section().1.contains(&"Earthworm out");
            if out > all * 0.06 && all > 60.0 {
                assert!(told, "{n}, {}, {}: {out} of {all} are out", now.garden.day, now.quarter);
                met[0] += 1;
            } else if most(65535) == 0 {
                assert!(!told, "{n}, {}, {}: none is out", now.garden.day, now.quarter);
                met[1] += 1;
            }
        });
    }
    assert!(met.iter().all(|many| *many > 20), "{met:?}");
}

/// VA3 -- THE ANTS OF THE WARM HOUR ARE AWAKE IN THEIR NEST, and the young ones are somewhere in it all year.
#[test]
fn va3_the_ants_of_the_warm_hour_are_awake() {
    let (mut mild, mut cold) = (0, 0);
    days(1, 500, 3, &[20, 52], |_, now| {
        let Some(nest) = now.cut.nest else { return };
        let (dots, told) = now.section();
        if now.cut.warm[2] < 8.0 {
            assert_eq!(told.contains(&"Black garden ants"), nest.above > 0, "{}, {}: {} above", now.garden.day, now.quarter, nest.above);
            mild += i32::from(nest.above > 0);
        }
        if nest.brood >= 120 {
            let without = below::drawn(&Cut { nest: Some(below::Nest { brood: 0, ..nest }), ..now.cut.clone() }).0;
            assert!(dots != without, "{}: the young are nowhere", now.garden.day);
            cold += i32::from(now.cut.warm[2] < 8.0 && nest.above == 0);
        }
    });
    assert!(mild > 3 && cold > 10, "{mild} {cold}");
}

/// VA4 -- FOG IS A THING OF THE MORNING: the window is veiled from two hours before the sun to two and a half after, as the
/// page says it, and never at one o'clock under an open sky.
#[test]
fn va4_fog_is_a_thing_of_the_morning() {
    const SKY: u32 = 0xc6e7e1;
    let mut met = [0; 2];
    let world = world(1);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    for _ in 0..700 {
        let air = world.sky.day(garden.day).expect("a day");
        if air.fog && air.cloud < 68 {
            let (falls, rise) = (world.sky.showers(&air), Sky::sun_up(&air).0);
            for quarter in [rise / 15, 52] {
                if falls[quarter as usize] > 0 {
                    continue;
                }
                let fog = (rise - 120..rise + 150).contains(&(quarter * 15));
                let open = count(&of(&world, &garden, quarter).window(&world).0, &[SKY]) > 0;
                assert_eq!(open, !fog, "{}, {quarter}", garden.day);
                met[usize::from(fog)] += 1;
            }
        }
        garden.live(&world).expect("a day");
    }
    assert!(met.iter().all(|many| *many > 2), "{met:?}");
}

/// VA5 -- A CROWN HAS ONE COLOUR A DAY: a ginkgo turns in the window when it turns on the plot, and what whitens a shrub there
/// whitens it here.
#[test]
fn va5_a_crown_has_one_colour_a_day() {
    const GOLD: u32 = 0xb08f55;
    const MAY: u32 = 0xe4e6da;
    let world = world(1);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let cell = (0..CELLS).find(|cell| world.plot.kind[*cell] == Kind::Lawn && cell / 32 == 12).expect("a lawn");
    let (mut gold, mut green, mut may) = (0, 0, 0);
    for day in 0..365 {
        // What falls and the fog are over every colour alike.
        let air = world.sky.day(garden.day).expect("a day");
        if day % 2 == 0 && world.sky.showers(&air)[48] == 0 && !air.fog {
            garden.ginkgos[0] = Ginkgo { place: cell as i64 + 1, since: garden.day - 9000, ..garden.ginkgos[0] };
            let now = of(&world, &garden, 48);
            let look = today::look(&world, &now.garden, &now.year, now.place, false, false);
            let dots = now.window(&world).0;
            let bare = { let mut other = of(&world, &garden, 48); other.garden.ginkgos[0].place = 0; other.window(&world).0 };
            let only: Vec<u32> = dots.iter().zip(&bare).filter(|(a, b)| a != b).filter_map(|(a, _)| *a).collect();
            let turns = matches!(look.dresses[hortus_view::Kind::Ginkgo as usize], Dress::Worn { roles, .. } if roles == turned(hortus_view::Kind::Ginkgo));
            let worn = now.year.leaf(Leaf::Ginkgo, now.place) > 128;
            if worn {
                assert_eq!(only.iter().filter(|ink| **ink == GOLD).count() > 3, turns, "{}: {turns}", now.place);
                if turns { gold += 1 } else { green += 1 }
            }
            let shrub = |kind: Leaf| world.plot.plan.hedge.iter().any(|tree| tree.kind == kind);
            let white = count(&dots, &[MAY]) > 3;
            let want = (look.thorn_blossom > 0.5 && shrub(Leaf::Blackthorn)) || (look.may_blossom > 0.5 && shrub(Leaf::Hawthorn)) || look.elder_flower > 0.5;
            assert!(!want || white, "{}: in flower on the plot and not in the window", now.place);
            let some = look.thorn_blossom + look.may_blossom + look.elder_flower > 0.0;
            assert!(some || !white, "{}: in flower in the window only", now.place);
            may += i32::from(want);
        }
        garden.live(&world).expect("a day");
    }
    assert!(gold > 3 && green > 20 && may > 3, "{gold} {green} {may}");
}

/// VA6 -- WHAT GROWS AND WHO DIGS IS SHOWN BY ONE RULE: a flower that is open, a head gone to seed, a troop in the leaves and
/// not on the logs, the bees' heap of earth, are in the section on the days they are on the plot.
#[test]
fn va6_what_grows_is_shown_by_one_rule() {
    const HERE: [(&str, Flower); 5] = [
        ("Snowdrops", Flower::Snowdrop), ("Primroses", Flower::Primrose), ("Daisies", Flower::Daisy), ("Dandelions", Flower::Dandelion), ("Clover", Flower::Clover),
    ];
    let (mut logs, mut heaps, mut seeds, mut scythed) = (0, 0, 0, 0);
    for n in [1, 2, 3, 4] {
        days(n, 730, 4, &[52], |world, now| {
            let plot = wild::of(world, &now.garden, &now.year, now.place, now.quarter);
            let (told, seen) = (now.section().1, now.window(world).1);
            let open = |flower: Flower| plot.patches.iter().any(|one| one.flower == flower && one.open > 0.15);
            let at = format!("{n}, {}", now.garden.day);
            for (name, flower) in HERE {
                assert_eq!(told.contains(&name), open(flower), "{at}: {name}");
            }
            for flower in FLOWERS {
                assert!(open(flower) || !seen.contains(&wild::NAMES[flower as usize]), "{at}: {flower:?}, in the window only");
            }
            let knapweed = |held: &dyn Fn(&wild::Patch) -> bool| plot.patches.iter().any(|one| one.flower == Flower::Knapweed && held(one));
            assert_eq!(now.cut.knapweed == Some(1), open(Flower::Knapweed), "{at}");
            assert_eq!(now.cut.knapweed == Some(2), knapweed(&|one| one.past) && !open(Flower::Knapweed), "{at}: seed heads");
            assert!(now.cut.knapweed.is_none() || knapweed(&|one| one.leafy), "{at}: knapweed on no day the plot has it");
            let cut = now.garden.flora.scythed > 0 && now.garden.day - now.garden.flora.scythed < 60;
            assert!(!cut || !knapweed(&|one| one.past), "{at}: seed heads after the scythe");
            assert_eq!(told.contains(&"Mushrooms"), plot.troops.iter().any(|one| !one.on_wood), "{at}: mushrooms");
            assert_eq!(now.cut.mining.is_some_and(|(flying, _)| flying), plot.holes.is_some(), "{at}: the bees' heap");
            assert!(!told.contains(&"Hedgehog out") || matches!(now.garden.guests.place, Where::Ground(_)), "{at}");
            assert!(now.garden.guests.asleep == 1 || told.iter().all(|name| !name.starts_with("Hedgehog") || *name == "Hedgehog out"), "{at}: nobody knows where she sleeps by day");
            logs += i32::from(!plot.troops.is_empty() && plot.troops.iter().all(|one| one.on_wood));
            heaps += i32::from(plot.holes.is_some());
            seeds += i32::from(now.cut.knapweed == Some(2));
            scythed += i32::from(cut);
        });
    }
    assert!(logs > 2 && heaps > 10 && seeds + scythed > 5, "{logs} {heaps} {seeds} {scythed}");
}
