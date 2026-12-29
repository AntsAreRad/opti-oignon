//! The plot through the room's window: that it is the same garden, seen from the house (VG1 to VG5).

use std::collections::{BTreeMap, BTreeSet};

use hortus::flora::{kind_of, PATCHES};
use hortus::garden::{Garden, World};
use hortus::life::{Where, CROW};
use hortus::plot::{Leaf, WIDE as EAST};
use hortus::sky;
use hortus_view::wild;
use hortus_view::window::{drawn, seen, HIGH, PANE, WIDE};

const FIRST: i64 = 20454;
type Dots = Vec<Option<u32>>;
type Things = BTreeMap<&'static str, [i32; 4]>;

fn world(n: u32) -> World {
    let mut seed = [7u8; 32];
    seed[..4].copy_from_slice(&n.to_le_bytes());
    World::new(&seed, &[1; 16], false).expect("a world")
}

fn of(world: &World, garden: &Garden, quarter: usize, night: bool) -> (Garden, Dots, Things) {
    let mut now = Garden::from_numbers(&garden.numbers()).expect("its own numbers");
    now.until(world, quarter + 1).expect("a part of a day");
    let (year, place) = (now.in_year(world).expect("a year"), world.sky.place(now.day).expect("a place"));
    let (dots, things) = drawn(world, &now, &year, place, quarter, night).expect("a glass");
    now.year = Some(year);
    (now, dots, things.into_iter().collect())
}

/// Within so many dots of a place of the plot.
fn near(held: &[i32; 4], cell: usize, by: i32) -> bool {
    let (x, y) = seen((cell % EAST) as f64 / 4.0 + 0.125, (cell / EAST) as f64 / 4.0 + 0.125);
    (held[0] - by..held[2] + by).contains(&x) && (held[1] - by..held[3] + by).contains(&y)
}

/// VG1 -- WHO IS SEEN IS WHO IS THERE, WHERE IT IS: each flower that is open, each bird on the grass, the hedgehog, the shrubs of
/// this plot's own plan, read from the garden; and nothing else has a name.
#[test]
fn vg1_who_is_seen_is_who_is_there() {
    let mut told = BTreeSet::new();
    for n in [1, 2, 3] {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for day in 0..400 {
            if day % 9 == 4 {
                for (quarter, night) in [(34, false), (92, true)] {
                    let (now, _, things) = of(&world, &garden, quarter, night);
                    let (year, place) = (now.year.as_ref().expect("a year"), world.sky.place(now.day).expect("a place"));
                    let mut want: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
                    for slot in (0..PATCHES).filter(|slot| now.flora.patches[*slot].place > 0 && wild::opened(&now, *slot, year, place) > wild::IN_FLOWER) {
                        want.entry(wild::NAMES[kind_of(slot) as usize]).or_default().push(now.flora.patches[slot].cell());
                    }
                    for (who, bird) in now.life.birds.iter().enumerate() {
                        if let Where::Ground(cell) = bird.place {
                            want.entry(if who >= CROW { "Crow" } else { "Blackbird" }).or_default().push(cell);
                        }
                    }
                    if let Where::Ground(cell) = now.guests.place {
                        want.entry("Hedgehog").or_default().push(cell);
                    }
                    for (name, cells) in &want {
                        // One may stand behind another, never elsewhere.
                        let Some(held) = things.get(name) else { continue };
                        assert!(cells.iter().any(|cell| near(held, *cell, 4)), "{n}, {day}: {name} is elsewhere");
                        told.insert(*name);
                    }
                    let hidden = want.keys().filter(|name| !things.contains_key(*name)).count();
                    assert!(hidden <= 1, "{n}, {day}: {hidden} of {want:?} are not seen");
                    let shrubs: BTreeSet<&str> = world.plot.plan.hedge.iter().map(|tree| match tree.kind {
                        Leaf::Hazel => "Hazel", Leaf::Hawthorn => "Hawthorn", Leaf::Blackthorn => "Blackthorn", _ => "Holly",
                    }).chain(["Elder", "Apple tree"]).collect();
                    for name in things.keys() {
                        assert!(want.contains_key(name) || shrubs.contains(name) || *name == "Glow-worms" || *name == "onion" || *name == "Ginkgo", "{n}, {day}: {name} is not there");
                    }
                    let glow = hortus::guests::glowing(&world.sky.day(now.day).expect("a day"), place) > 0 && night;
                    assert_eq!(things.contains_key("Glow-worms"), glow, "{n}, {day}");
                    assert_eq!(things.contains_key("Ginkgo"), now.ginkgos.iter().any(|one| one.place > 0), "{n}, {day}");
                }
            }
            garden.live(&world).expect("a day");
        }
    }
    assert!(told.len() > 9 && told.contains("Blackbird") && told.contains("Hedgehog"), "{told:?}");
}

/// VG2 -- THE GLASS IS FULL AND NOTHING IS OUT OF IT, its colours few enough for a byte.
#[test]
fn vg2_the_glass_is_full() {
    let world = world(4);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    for day in 0..365 {
        if day % 5 == 0 {
            for night in [false, true] {
                let (_, dots, things) = of(&world, &garden, 40 + day % 50, night);
                for (n, dot) in dots.iter().enumerate() {
                    let (x, y) = (n as i32 % WIDE, n as i32 / WIDE);
                    let inside = (PANE[0]..PANE[2]).contains(&x) && (PANE[1]..PANE[3]).contains(&y);
                    assert_eq!(dot.is_some(), inside, "{day}: {x}, {y}");
                }
                assert!(dots.iter().flatten().collect::<BTreeSet<_>>().len() < 256);
                assert!(things.values().all(|held| held[0] >= PANE[0] && held[2] <= PANE[2] && held[1] >= PANE[1] && held[3] <= PANE[3]) && HIGH > PANE[3]);
            }
        }
        garden.live(&world).expect("a day");
    }
}

/// VG3 -- THE WEATHER IS THAT OF THE QUARTER: drops when it rains, flakes when it snows, white ground under snow, and none of it
/// in a dry quarter of the same day.
#[test]
fn vg3_the_weather_is_that_of_the_quarter() {
    const DROP: u32 = 0xe6f5f1;
    const FLAKE: u32 = 0xf8fbfb;
    let (mut rain, mut snow, mut white) = (0, 0, 0);
    let world = world(5);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let low = |dots: &Dots, ink: u32| dots[(74 * WIDE) as usize..].iter().filter(|dot| **dot == Some(ink)).count();
    for day in 0..365 {
        let now = world.sky.day(garden.day).expect("a day");
        let falls = world.sky.showers(&now);
        let of_day = |falling: bool| (30..80).find(|quarter| (falls[*quarter] > 0) == falling);
        if let (true, Some(wet), Some(dry)) = (now.rain > 0, of_day(true), of_day(false)) {
            let ((_, wet, _), (_, dry, _)) = (of(&world, &garden, wet, false), of(&world, &garden, dry, false));
            assert_eq!((low(&dry, DROP), low(&dry, FLAKE)), (0, 0), "{day}: it falls in a dry quarter");
            if now.form == sky::SNOW {
                assert!(low(&wet, FLAKE) > 4, "{day}: no flake");
                snow += 1;
            } else {
                assert!(low(&wet, DROP) > 8, "{day}: no drop");
                rain += 1;
            }
        }
        if garden.ground.cells.iter().all(|cell| cell.snow > 4000) && now.rain == 0 && !now.fog {
            let dots = of(&world, &garden, 40, false).1;
            let ground: Vec<u32> = dots[(90 * WIDE) as usize..(100 * WIDE) as usize].iter().flatten().copied().collect();
            assert!(ground.iter().filter(|ink| [0xe9f1ef, 0xd0dfde].contains(*ink)).count() * 3 > ground.len() * 2, "{day}: the snow does not lie");
            white += 1;
        }
        garden.live(&world).expect("a day");
    }
    assert!(rain > 50 && snow > 2 && white > 0, "{rain} {snow} {white}");
}

/// VG4 -- NO DAY DRAWS IT AGAIN: under the same sky little changes from one day to the next, and no crown moves.
#[test]
fn vg4_no_day_draws_it_again() {
    let world = world(2);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut before, mut large, mut counted) = (None::<(bool, Dots)>, 0, 0);
    for _ in 0..365 {
        let now = world.sky.day(garden.day).expect("a day");
        let open = now.cloud < 68 && !now.fog && now.rain == 0;
        let dots = of(&world, &garden, 40, false).1;
        if let Some((true, was)) = before.filter(|_| open) {
            // The rows the wood, the hedge and the apple tree stand in.
            let rows = (52 * WIDE) as usize..(78 * WIDE) as usize;
            let changed = was[rows.clone()].iter().zip(&dots[rows]).filter(|(a, b)| a != b).count();
            counted += 1;
            large += usize::from(changed * 100 > 12 * 26 * 136);
        }
        before = Some((open, dots));
        garden.live(&world).expect("a day");
    }
    assert!(counted > 60 && large <= 3, "{large} days of {counted} change much");
}

/// VG5 -- THE NEAR IS LOW AND WIDE, THE FAR IS HIGH AND NARROW, and east is at the right whichever way the plan is turned.
#[test]
fn vg5_the_near_is_low_and_wide() {
    let wide = |north: f64| seen(8.0, north).0 - seen(0.0, north).0;
    assert!(wide(0.0) > wide(3.0) && wide(3.0) > wide(6.0) && wide(6.0) > wide(8.0));
    assert!(seen(4.0, 0.0).1 > seen(4.0, 3.0).1 && seen(4.0, 3.0).1 > seen(4.0, 6.0).1 && seen(4.0, 6.0).1 > seen(4.0, 8.0).1);
    let mut sides = BTreeSet::new();
    for n in 0..8 {
        let world = world(n);
        let garden = Garden::opened(&world, FIRST).expect("a garden");
        let (held, tree) = (of(&world, &garden, 40, false).2["Apple tree"], world.plot.plan.apple);
        let foot = seen(tree.x as f64 / 100.0, tree.y as f64 / 100.0).0;
        assert!((held[0]..held[2]).contains(&foot), "{n}: the tree is not over its foot");
        sides.insert((tree.x > 400, world.plot.plan.turned));
    }
    assert!(sides.len() > 1, "one side only");
}
