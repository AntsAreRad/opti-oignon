//! The ground cut open: that it shows what the garden has, where the water and the cold send it (VB1 to VB7).

use hortus::flora::{kind_of, Flower, PATCHES};
use hortus::garden::{Garden, World};
use hortus::life::Where;
use hortus::fungi::Cap;
use hortus_view::below::{cut, drawn, tree, Cut, Nest, HIGH, TREE, WIDE};
use hortus_view::wild::{opened, IN_FLOWER};

const FIRST: i64 = 20454;
/// The row of the grass, a little under it.
const G: i32 = 258;
type Dots = Vec<Option<u32>>;

fn world(n: u32) -> World {
    let mut seed = [7u8; 32];
    seed[..4].copy_from_slice(&n.to_le_bytes());
    World::new(&seed, &[1; 16], false).expect("a world")
}

fn of(world: &World, garden: &Garden, quarter: usize, night: bool) -> (Garden, Cut) {
    let mut now = Garden::from_numbers(&garden.numbers()).expect("its own numbers");
    now.until(world, quarter + 1).expect("a part of a day");
    let (year, place) = (now.in_year(world).expect("a year"), world.sky.place(now.day).expect("a place"));
    let held = cut(world, &now, &year, place, quarter as i64, night);
    (now, held)
}

fn june() -> Cut {
    let world = world(1);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    (0..170).for_each(|_| { garden.live(&world).expect("a day"); });
    Cut { wet: [1.0; 3], warm: [15.0; 3], ..of(&world, &garden, 48, false).1 }
}

fn lit(ink: u32) -> f64 {
    f64::from((ink >> 16 & 0xff) + (ink >> 8 & 0xff) + (ink & 0xff))
}

fn light(dots: &Dots, rows: std::ops::Range<i32>) -> f64 {
    let held: Vec<f64> = rows.flat_map(|y| (300..312).map(move |x| (y * WIDE + x) as usize)).filter_map(|n| dots[n])
        .map(lit).collect();
    held.iter().sum::<f64>() / held.len() as f64
}

fn count(dots: &Dots, rows: std::ops::Range<i32>, inks: &[u32]) -> usize {
    dots[(rows.start * WIDE) as usize..(rows.end * WIDE) as usize].iter().flatten().filter(|ink| inks.contains(ink)).count()
}

fn has(things: &[(&str, [i32; 4])], name: &str) -> bool {
    things.iter().any(|(held, _)| *held == name)
}

/// VB1 -- THE EARTH SHOWS ITS WATER, layer by layer: dry it is pale and open, soaked it is dark.
#[test]
fn vb1_the_earth_shows_its_water() {
    let june = Cut { founder: false, mining: None, ..june() };
    for (layer, rows) in [G + 1..G + 8, G + 22..G + 38, G + 56..G + 80].into_iter().enumerate() {
        let with = |water: f64| {
            let mut wet = [0.9; 3];
            wet[layer] = water;
            light(&drawn(&Cut { wet, ..june.clone() }).0, rows.clone())
        };
        let (dry, moist, soaked) = (with(0.4), with(1.0), with(1.6));
        assert!(dry > moist * 1.05 && moist > soaked * 1.05, "layer {layer}: {dry} {moist} {soaked}");
    }
    let cracks = |water: f64| count(&drawn(&Cut { wet: [water, 0.9, 0.9], ..june.clone() }).0, G..G + 14, &[0x2e2020]);
    assert!(cracks(0.0) > cracks(0.35) + 60, "a dry face does not open");
}

/// VB2 -- THE FROST GOES AS DEEP AS IT IS COLD, and snow lies on the grass and not in the earth.
#[test]
fn vb2_the_frost_goes_as_deep_as_it_is_cold() {
    let june = june();
    let ice = |warm: [f64; 3], rows| count(&drawn(&Cut { warm, ..june.clone() }).0, rows, &[0xdfe9ee, 0x9fb2bd]);
    assert_eq!(ice([1.0; 3], 0..HIGH), 0);
    assert!(ice([-3.0, 1.0, 2.0], G..G + 6) > 20 && ice([-3.0, 1.0, 2.0], G + 16..HIGH) == 0);
    assert!(ice([-3.0, -2.0, 1.0], G + 12..G + 18) > 40 && ice([-3.0, -2.0, 1.0], G + 34..HIGH) == 0);
    assert!(ice([-5.0, -4.0, -2.0], G + 30..G + 36) > 40 && ice([-5.0, -4.0, -2.0], G + 56..HIGH) == 0);
    let snow = |much: f64, rows| count(&drawn(&Cut { snow: much, ..june.clone() }).0, rows, &[0xe8ecec, 0xc6d0d6]);
    assert_eq!(snow(0.0, 0..HIGH), 0);
    assert!(snow(8.0, 200..G) > 3000 && snow(8.0, G + 2..HIGH) == 0, "{} {}", snow(8.0, 200..G), snow(8.0, G + 2..HIGH));
}

/// VB3 -- WHO IS DRAWN IS WHO IS THERE: at every season, by day and by night, each name is a thing the engine has, read from
/// the garden and not from the drawing's own list; and what is there is drawn.
#[test]
fn vb3_who_is_drawn_is_who_is_there() {
    let mut seen = std::collections::BTreeSet::new();
    for n in [1, 2, 3] {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for day in 0..500 {
            if day % 9 == 4 {
                for (quarter, night) in [(34, false), (92, true)] {
                    let (now, held) = of(&world, &garden, quarter, night);
                    let (dots, things) = drawn(&held);
                    let told = |name: &str| has(&things, name);
                    let who = &now.guests;
                    let nests = now.insects.colonies.iter().filter(|one| one.place > 0);
                    assert_eq!(told("Hedgehog in winter"), who.asleep > 0, "{n}, {day}");
                    assert_eq!(told("Hedgehog out"), matches!(who.place, Where::Ground(_)), "{n}, {day}");
                    assert_eq!(told("Black garden ants") || told("Ants deep"), nests.clone().any(|one| one.workers > 0), "{n}, {day}");
                    assert_eq!(told("Young queen"), nests.clone().any(|one| one.workers == 0 && one.queen > 0), "{n}, {day}");
                    assert_eq!(told("Mushrooms"), now.troops.iter().any(|one| one.place > 0 && one.cap(&world.plot) == Cap::Funnel), "{n}, {day}");
                    assert_eq!(told("Mining bees"), now.pollen.holes > 0 && now.pollen.females > 0, "{n}, {day}");
                    assert_eq!(told("Song thrush"), who.thrush == Where::Hedge, "{n}, {day}");
                    let bird = |from: usize, place: fn(&Where) -> bool| now.life.birds[from..from + 2].iter().any(|bird| place(&bird.place));
                    assert_eq!(told("Blackbird on the lawn"), bird(0, |place| matches!(place, Where::Ground(_))), "{n}, {day}");
                    assert_eq!(told("Crow on the lawn"), bird(2, |place| matches!(place, Where::Ground(_))), "{n}, {day}");
                    let year = now.year.clone().or_else(|| Garden::from_numbers(&garden.numbers()).and_then(|mut one| one.in_year(&world))).expect("a year");
                    let place = world.sky.place(now.day).expect("a place");
                    let open = |flower: Flower| (0..PATCHES).any(|slot| kind_of(slot) == flower && now.flora.patches[slot].place > 0 && opened(&now, slot, &year, place) > IN_FLOWER);
                    for (name, flower) in [("Snowdrops", Flower::Snowdrop), ("Primroses", Flower::Primrose), ("Daisies", Flower::Daisy), ("Dandelions", Flower::Dandelion), ("Clover", Flower::Clover)] {
                        assert_eq!(told(name), open(flower), "{n}, {day}: {name}");
                    }
                    assert!(!told("Knapweed") || (0..PATCHES).any(|slot| kind_of(slot) == Flower::Knapweed && now.flora.patches[slot].place > 0));
                    assert_eq!(told("Windfalls"), now.fruit.fallen >= hortus::fruit::BEAKFULS, "{n}, {day}");
                    // The head of the page is over the first rows, and a picture has a byte for each colour.
                    assert!(dots[..(WIDE * 88) as usize].iter().all(Option::is_none), "{n}, {day}: under the title");
                    let colours: std::collections::BTreeSet<u32> = dots.iter().flatten().copied().collect();
                    assert!(colours.len() < 256, "{} colours", colours.len());
                    assert!(things.iter().all(|(_, [x0, y0, x1, y1])| 0 <= *x0 && x0 < x1 && *x1 <= WIDE && 0 <= *y0 && y0 < y1 && *y1 <= HIGH));
                    seen.extend(things.iter().map(|one| one.0));
                }
            }
            garden.live(&world).expect("a day");
        }
    }
    let rare = ["Hedgehog out", "Blackbird in the hedge", "Crow on the lawn", "Crow on the fence", "Song thrush"];
    let never: Vec<&str> = hortus_view::below::NAMES.into_iter().filter(|name| !seen.contains(name) && !rare.contains(name)).collect();
    assert!(never.is_empty(), "never seen: {never:?}");
}

/// VB4 -- THE SMALL GO WHERE THE WATER AND THE WARMTH SEND THEM: the worm to the bottom in the cold and in the dry, up on a wet
/// mild night; the ants to their deep rooms in the cold, their young in the warm ones near the face; a larger nest has more rooms.
#[test]
fn vb4_the_small_go_where_it_suits_them() {
    let june = Cut { mining: None, founder: false, night: false, ..june() };
    let of = |held: &Cut, name: &str| drawn(held).1.into_iter().find(|(one, _)| *one == name).map(|(_, held)| held);
    for held in [Cut { warm: [1.0; 3], risen: 0, ..june.clone() }, Cut { wet: [0.1, 0.5, 0.9], risen: 0, ..june.clone() }] {
        assert!(of(&held, "Earthworm deep").is_some() && of(&held, "Earthworm").is_none());
    }
    assert!(of(&Cut { risen: 0, ..june.clone() }, "Earthworm").is_some());
    let up = of(&Cut { risen: 9, ..june.clone() }, "Earthworm out").expect("a worm out");
    assert!(up[1] < G - 4, "{up:?} is not over the grass's foot");
    assert!(["Earthworm", "Earthworm deep", "Earthworm out"].iter().all(|name| of(&Cut { worms: 0, ..june.clone() }, name).is_none()));
    let nest = june.nest.expect("a nest");
    let ants = |held: &Cut, rows| count(&drawn(held).0, rows, &[0x967e7a, 0x766060]);
    let (warm, cold) = (Cut { ..june.clone() }, Cut { warm: [4.0, 5.0, 6.0], nest: Some(Nest { above: 0, ..nest }), ..june.clone() });
    assert!(ants(&warm, G..G + 70) > 20 && ants(&cold, G..G + 70) == 0 && ants(&cold, G + 70..HIGH) > 100);
    let rooms = |workers: i64| {
        let held = Cut { worms: 0, nest: Some(Nest { workers, ..nest }), ..june.clone() };
        count(&drawn(&held).0, G..HIGH, &[0x2e2020])
    };
    assert!(rooms(40) < rooms(800) && rooms(800) < rooms(2500) && rooms(2500) < rooms(5000));
}

/// VB5 -- NO DAY DRAWS IT AGAIN: from one day to the next little changes, and the same garden is the same picture.
#[test]
fn vb5_no_day_draws_it_again() {
    let world = world(2);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut before, mut most, mut large) = (drawn(&of(&world, &garden, 40, false).1).0, 0, 0);
    for _ in 0..365 {
        garden.live(&world).expect("a day");
        let held = of(&world, &garden, 40, false).1;
        let now = drawn(&held).0;
        assert_eq!(now, drawn(&held).0);
        // The earth's own shade goes by steps with its water: what is counted is all that stands on it.
        let changed = (0..(248 * WIDE) as usize).filter(|n| now[*n] != before[*n]).count();
        let whole = now[..(248 * WIDE) as usize].iter().flatten().count();
        most = most.max(changed * 100 / whole);
        large += usize::from(changed * 100 / whole > 12);
        before = now;
    }
    assert!(large <= 3 && most < 20, "{large} days change much, {most} in a hundred at the most");
}

/// VB6 -- BY NIGHT IT IS THE SAME PLACE, DARKER, and those who live in the earth are easier to see than what they are in.
#[test]
fn vb6_by_night_it_is_the_same_place() {
    let june = june();
    let (day, night) = (drawn(&june).0, drawn(&Cut { night: true, ..june.clone() }).0);
    let moved = day.iter().zip(&night).filter(|(a, b)| a.is_some() != b.is_some()).count();
    assert!(moved < 200, "{moved} dots come or go");
    assert!(light(&night, G + 4..G + 60) < light(&day, G + 4..G + 60) * 0.7);
    // How much of its light a thing keeps: the worm, which is what is gone when there is none, and the earth.
    let with = |worms: i64, night: bool| drawn(&Cut { night, worms, risen: 0, ..june.clone() }).0;
    let (there, gone) = (with(20, false), with(0, false));
    let worm: Vec<usize> = (0..there.len()).filter(|n| there[*n] != gone[*n]).collect();
    let part = |dots: &Dots| worm.iter().map(|n| lit(dots[*n].expect("a worm"))).sum::<f64>();
    let (kept, earth) = (part(&with(20, true)) / part(&there), light(&night, G + 4..G + 60) / light(&day, G + 4..G + 60));
    assert!(worm.len() > 20 && kept > earth + 0.1, "{} dots keep {kept}, the earth {earth}", worm.len());
}

/// VB7 -- THE TREE OF THE LOW BRANCH IS THE SECTION'S OWN: dot for dot where both are drawn, whole on its four sides, bare when
/// the other is, and it changes as little from one day to the next.
#[test]
fn vb7_the_tree_of_the_low_branch() {
    let [left, top, right, bottom] = TREE;
    let world = world(1);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut before, mut most) = (None::<Dots>, 0);
    let mut worn = Vec::new();
    for day in 0..365 {
        let held = of(&world, &garden, 40, false).1;
        let alone = tree(&held);
        assert_eq!(alone.len() as i32, (right - left) * (bottom - top));
        let at = |x: i32, y: i32| alone[((y - top) * (right - left) + x - left) as usize];
        assert!((left..right).all(|x| at(x, top).is_none()) && (top..bottom).all(|y| at(left, y).is_none() && at(right - 1, y).is_none()), "{day}: cut");
        if day % 30 == 5 && held.snow < 0.1 {
            let both = drawn(&held).0;
            let same = (110..G - 70).flat_map(|y| (0..170).map(move |x| (x, y))).filter(|(x, y)| at(*x, *y).is_some());
            assert!(same.clone().count() > 2000 && same.clone().all(|(x, y)| both[(y * WIDE + x) as usize] == at(x, y)), "{day}: another tree");
            worn.push((held.apple.kept, alone.iter().flatten().count()));
        }
        if let Some(before) = before {
            most = most.max(before.iter().zip(&alone).filter(|(a, b)| a != b).count() * 100 / alone.iter().flatten().count());
        }
        before = Some(alone);
        garden.live(&world).expect("a day");
    }
    let of = |full: bool| worn.iter().filter(|(kept, _)| if full { *kept > 0.95 } else { *kept < 0.05 }).map(|one| one.1).collect::<Vec<_>>();
    assert!(of(true).iter().min() > of(false).iter().max().map(|most| most + 1500).as_ref(), "{worn:?}");
    assert!(most < 25, "{most} in a hundred in a day");
}
