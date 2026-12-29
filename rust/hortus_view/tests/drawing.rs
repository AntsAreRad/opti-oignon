//! The garden drawn: what the sketch fixed, how one day follows another, and that what it says of the ground is so
//! (VW1 to VW8).

use hortus::flora::{kind_of, PATCHES};
use hortus::garden::{Garden, World};
use hortus::ginkgo::{may_stand, Ginkgo};
use hortus::life::Where;
use hortus::plot::{Kind, WIDE};
use hortus_view::look::Look;
use hortus_view::pencil::{AIR, HIGH, NW, TOP};
use hortus_view::scene::compose;
use hortus_view::today::{self, Picture};
use hortus_view::wild;

const FIRST: i64 = 20454;

fn world(n: u32) -> World {
    let mut seed = [7u8; 32];
    seed[..4].copy_from_slice(&n.to_le_bytes());
    World::new(&seed, &[1; 16], false).expect("a world")
}

/// The day `garden` has come to, lived up to a quarter: eight in the morning, or eleven at night. The garden itself stays
/// at its midnight.
fn at(world: &World, garden: &Garden, night: bool) -> (Garden, i64) {
    let mut now = Garden::from_numbers(&garden.numbers()).expect("its own numbers");
    let quarter = if night { 92 } else { 32 };
    now.until(world, quarter + 1).expect("a part of a day");
    now.year = Some(now.in_year(world).expect("a year"));
    (now, quarter as i64)
}

fn drawn(world: &World, garden: &mut Garden, night: bool) -> Picture {
    let (now, quarter) = at(world, garden, night);
    let place = world.sky.place(now.day).expect("a place");
    let look = today::look(world, &now, now.year.as_ref().expect("a year"), place, false, night);
    today::picture(world, &now, &look, quarter)
}

fn named(picture: &Picture, name: &str) -> bool {
    picture.things.iter().any(|(held, _)| *held == name)
}

/// VW1 -- THE APPROVED DRAWINGS STAY: one plot in its four seasons, to the pixel.
#[test]
fn vw1_the_approved_drawings_stay() {
    let world = world(1);
    let garden = Garden::opened(&world, FIRST).expect("a garden");
    let summer = Look::summer(false);
    let fits = (0..80).map(|attempt| today::layout(&world, &garden, attempt)).find(|plan| compose(plan, &summer).is_ok()).expect("a layout");
    let marks = ["winter", "spring", "summer", "autumn"].map(|season| {
        let sheet = compose(&fits, &Look::drawn(season)).expect("a sheet");
        // The sheet they were approved on: what is above it and beside it came after, and moved nothing on it.
        let sketch = (0..190).flat_map(|y| (0..200).map(move |x| (x, y)));
        sketch.map(|(x, y)| sheet.get(x, y).expect("a pixel")).fold(0xcbf2_9ce4_8422_2325u64, |held, key| (held ^ u64::from(key)).wrapping_mul(0x0100_0000_01b3))
    });
    assert_eq!(marks, [0x94e0_7999_3970_4127, 0x8b41_321e_7f3e_9d1d, 0xd1da_b66b_bd5f_5f62, 0xbc18_5fbe_b8df_4039], "{marks:#x?}");
}

/// VW2 -- NO DAY DRAWS THE GARDEN AGAIN: from one midnight to the next few pixels change, all the year round, and the
/// year comes back to its winter.
#[test]
fn vw2_the_year_passes_little_by_little() {
    for n in [1, 2] {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let first = drawn(&world, &mut garden, false).pixels;
        let (mut last, mut most, mut far) = (first.clone(), 0, 0);
        let apart = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        for _ in 0..365 {
            garden.live(&world).expect("a day");
            let now = drawn(&world, &mut garden, false).pixels;
            (most, far) = (most.max(apart(&last, &now)), far.max(apart(&first, &now)));
            last = now;
        }
        assert!(most < 3200, "{n}: {most} pixels in a night");
        assert!(far > 6000, "{n}: the summer is the winter's, but for {far} pixels");
        assert!(apart(&first, &last) < 900, "{n}: {} pixels from one winter to the next", apart(&first, &last));
    }
}

/// VW3 -- WHAT IT SAYS IS OPEN IS WHAT THE ENGINE HAS THERE: gravel on the path's squares, earth on the onion's bed,
/// whichever corner the plot is seen from; and nothing is open where a thing stands.
#[test]
fn vw3_the_open_ground_is_the_engines() {
    let (mut turned, mut straight) = (0, 0);
    for n in 0..24 {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let picture = drawn(&world, &mut garden, false);
        *(if world.plot.plan.turned { &mut turned } else { &mut straight }) += 1;
        let (mut right, mut wrong) = (0, 0);
        for (at, kind) in picture.open.bytes().enumerate().filter(|(_, kind)| *kind != b'.') {
            assert_ne!(picture.pixels[at], AIR, "{n}: open air");
            let (x, y) = (at as i32 % NW, at as i32 / NW - TOP);
            let x = if world.plot.plan.turned { NW - 1 - x } else { x };
            let (across, down) = ((f64::from(x) + 0.5 - 35.0) / 10.0, (f64::from(y) + 0.5 - 128.0) / 5.0);
            let (east, deep) = (((across + down) * 2.0) as usize, ((across - down) * 2.0) as usize);
            let east = if world.plot.plan.turned { WIDE - 1 - east } else { east };
            let there = world.plot.kind[deep * WIDE + east];
            let same = match kind {
                b'p' => there == Kind::Path,
                b'b' => there == Kind::Bed,
                _ => !matches!(there, Kind::Path | Kind::Bed),
            };
            *(if same { &mut right } else { &mut wrong }) += 1;
        }
        // A square's edge crosses a pixel here and there.
        assert!(right > 2000 && wrong * 12 < right, "{n}: {wrong} pixels of another ground for {right}");
    }
    assert!(turned > 4 && straight > 4, "{turned} turned, {straight} not");
}

/// VW4 -- EVERY GARDEN CAN BE DRAWN: the small things find a place that crowds nothing.
#[test]
fn vw4_nothing_crowds() {
    let summer = Look::summer(false);
    for n in 0..250 {
        let world = world(n);
        let garden = Garden::opened(&world, FIRST).expect("a garden");
        assert!((0..40).any(|attempt| compose(&today::layout(&world, &garden, attempt), &summer).is_ok()), "{n} crowds");
    }
}

/// VW5 -- ONLY WHAT IS THERE IS DRAWN: no leaf in January but the evergreens', the apples while the tree has any, the
/// hedgehog by night and out of its winter, a ginkgo once one has come up.
#[test]
fn vw5_only_what_is_there() {
    let world = world(1);
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut seen, mut hidden) = ([0usize; 4], 0);
    for place in 0..365 {
        let (year, at) = (garden.in_year(&world).expect("a year"), world.sky.place(garden.day).expect("a place"));
        if place % 6 == 0 {
            let look = today::look(&world, &garden, &year, at, false, false);
            assert_eq!(look.apples > 0, garden.fruit.apples > 0 && at >= 165, "{place}: {} apples", garden.fruit.apples);
            assert_eq!(look.apple_blossom > 0.0, year.blossom(at) > 0, "{place}");
            garden.year = Some(year);
            let (day, night) = (drawn(&world, &mut garden, false), drawn(&world, &mut garden, true));
            assert!(!named(&day, "Hedgehog") && !named(&day, "Glow-worm") && !named(&night, "Song thrush"), "{place}");
            let (light, dark) = (self::at(&world, &garden, false).0, self::at(&world, &garden, true).0);
            assert_eq!(named(&day, "Song thrush"), light.guests.thrush == Where::Hedge, "{place}");
            let out = matches!(dark.guests.place, Where::Ground(_));
            assert!(out || !named(&night, "Hedgehog"), "{place}: she is not out");
            hidden += usize::from(out && !named(&night, "Hedgehog"));
            assert!(!named(&day, "Ginkgo") && named(&day, "onion") && named(&night, "onion"), "{place}");
            seen[0] += usize::from(named(&night, "Hedgehog"));
            seen[1] += usize::from(named(&night, "Glow-worm"));
            seen[2] += usize::from(named(&day, "Song thrush"));
            seen[3] += usize::from(look.apples > 0);
            if at < 30 {
                assert!(!named(&night, "Hedgehog"), "{place}: it sleeps");
            }
        } else {
            garden.year = Some(year);
        }
        garden.live(&world).expect("a day");
    }
    assert!([seen[0], seen[1], seen[3]].iter().all(|times| (3..50).contains(times)) && seen[2] > 0 && hidden * 4 < seen[0], "{seen:?}, {hidden} times behind something");
    garden.ginkgos[0] = hortus::ginkgo::Ginkgo { place: garden.ginkgos[0].place.max(1), since: garden.day - 9000 };
    assert!(named(&drawn(&world, &mut garden, false), "Ginkgo"), "a ginkgo of twenty-four years is not seen");
}

/// VW6 -- ASKED TWICE IT IS THE SAME, and a turned plot is drawn whole: as many pixels, the onion at its other corner.
#[test]
fn vw6_the_same_garden_the_same_picture() {
    let mut corners = [0, 0];
    for n in 0..12 {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        let (one, two) = (drawn(&world, &mut garden, true), drawn(&world, &mut garden, true));
        assert_eq!((&one.pixels, &one.open, &one.things), (&two.pixels, &two.open, &two.things), "{n}");
        assert_eq!((one.pixels.len(), one.open.len()), ((NW * HIGH) as usize, (NW * HIGH) as usize));
        let onion = one.things.iter().find(|(name, _)| *name == "onion").expect("the onion").1;
        assert_eq!(onion[0] > NW / 2, !world.plot.plan.turned, "{n}: {onion:?}");
        corners[usize::from(world.plot.plan.turned)] += 1;
        assert!(one.things.iter().all(|(_, held)| held[0] >= 0 && held[1] >= 0 && held[2] <= NW && held[3] <= HIGH && held[0] < held[2]), "{n}");
    }
    assert!(corners[0] > 1 && corners[1] > 1, "{corners:?}");
}

/// VW7 -- THE FLOWERS ARE THOSE OF THE GARDEN: a kind is named where a patch of it is in flower and nowhere else, its pixels
/// are at that patch, and a garden whose patches are gone draws none.
#[test]
fn vw7_the_flowers_are_those_of_the_garden() {
    let (mut told, mut far) = (0, 0);
    for n in [1, 2, 3] {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for day in 0..365 {
            if day % 13 == 5 {
                let now = at(&world, &garden, false).0;
                let place = world.sky.place(now.day).expect("a place");
                let picture = drawn(&world, &mut garden, false);
                for flower in hortus::flora::FLOWERS {
                    let name = wild::NAMES[flower as usize];
                    // Read from the engine, not from the layer that draws them.
                    let year = now.year.as_ref().expect("a year");
                    let of = (0..PATCHES).filter(|slot| kind_of(*slot) == flower && now.flora.open(*slot, year, place, now.day) > 0);
                    let open: Vec<usize> = of.map(|slot| now.flora.patches[slot].cell()).collect();
                    let Some((_, held)) = picture.things.iter().find(|(held, _)| *held == name) else { continue };
                    told += 1;
                    assert!(!open.is_empty(), "{n}, {day}: {name} and none in flower");
                    let near = open.iter().any(|cell| {
                        let (east, north) = ((cell % WIDE) as f64 / 4.0 + 0.125, (cell / WIDE) as f64 / 4.0 + 0.125);
                        let turned = world.plot.plan.turned;
                        let (x, y) = hortus_view::pencil::pixel(if turned { 8.0 - east } else { east }, north);
                        let (x, y) = (if turned { NW - 1 - x } else { x }, y + TOP);
                        (held[0] - 12..held[2] + 12).contains(&x) && (held[1] - 6..held[3] + 14).contains(&y)
                    });
                    far += usize::from(!near);
                }
            }
            garden.live(&world).expect("a day");
        }
        garden.flora.patches.iter_mut().for_each(|one| one.place = 0);
        let bare = drawn(&world, &mut garden, false);
        assert!(wild::NAMES.iter().all(|name| !named(&bare, name)), "{n}: flowers of no patch");
    }
    assert!(told > 100 && far == 0, "{told} told, {far} of them elsewhere");
}

/// VW8 -- NOTHING IS CUT BY THE EDGE OF THE SHEET: open air all around the plot and its wood, in full leaf, in many gardens, a
/// tall ginkgo among them; and the still drawing a page starts with is whole too.
#[test]
fn vw8_nothing_is_cut() {
    let mut crowns = 0;
    for n in 0..60 {
        let world = world(n);
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        if n % 3 == 0 {
            // Of the squares where one may stand, the first, the last or one between.
            let may: Vec<usize> = (0..WIDE * 24).filter(|cell| may_stand(&world.plot, *cell)).collect();
            let foot = may[[0, may.len() - 1, may.len() * 7 / 8][n as usize / 3 % 3]];
            garden.ginkgos[0] = Ginkgo { place: foot as i64 + 1, since: FIRST - 60 * 365, ..garden.ginkgos[0] };
        }
        for picture in [today::still(&world, &garden, false), today::still(&world, &garden, true)] {
            let air = |x: i32, y: i32| picture.pixels[(y * NW + x) as usize] == AIR;
            assert!((0..NW).all(|x| air(x, 0) && air(x, HIGH - 1)) && (0..HIGH).all(|y| air(0, y) && air(NW - 1, y)), "{n}: cut at an edge");
            crowns += (0..TOP * NW).filter(|at| picture.pixels[*at as usize] != AIR).count();
        }
    }
    assert!(crowns > 60 * 200, "{crowns} pixels over the sketch's edge");
}
