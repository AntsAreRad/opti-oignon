//! The onion's drawing and the beetle's hour (VO1 to VO5).

use hortus::garden::{Garden, World};
use hortus::guests::night;
use hortus::onion::{Onion, Phase, LEAVES, WHOLE};
use hortus::sky::Sky;
use hortus_view::gnome::{beetle, dots, Beetle, Form, Gnome, BLOOM, STEM, STRAW};
use hortus_view::{below, today, wild, window};

const FIRST: i64 = 20454;

fn forms() -> [&'static Form; 2] {
    [&today::SMALL, &below::LARGE]
}

/// VO1 -- IN ITS PRIME IT IS THE APPROVED DRAWING, dot for dot, awake and asleep; and its year never moves its face.
#[test]
fn vo1_the_approved_onion() {
    for form in forms() {
        for (asleep, rows) in [(false, form.awake), (true, form.asleep)] {
            let want: Vec<(i32, i32, u8)> = rows.iter().zip(0..).flat_map(|(row, y)| row.bytes().zip(0..).filter(|(ink, _)| *ink != b'.').map(move |(ink, x)| (x, y, ink))).collect();
            let mut made = dots(form, &Gnome { asleep, ..Gnome::PRIME });
            made.sort_by_key(|(x, y, _)| (*y, *x));
            assert_eq!(made, want);
        }
        assert_ne!(form.awake, form.asleep, "it sleeps with its eyes open");
        // Whatever its year, what is under its brim between its sides is what it was.
        let face = |one: &Gnome| {
            let (left, right) = (form.sides.iter().map(|side| side.0).max().expect("a side"), form.sides.iter().map(|side| side.1).min().expect("a side"));
            dots(form, one).into_iter().filter(|(x, y, _)| *y > form.brim as i32 + 1 && *x > left as i32 && *x < right as i32).collect::<Vec<_>>()
        };
        for hat in [0.4, 0.7, 1.0] {
            for bulb in [0.63, 0.8, 1.0] {
                assert_eq!(face(&Gnome { hat, straw: 1.0, leans: 1.0, bulb, ..Gnome::PRIME }), face(&Gnome::PRIME), "a bulb of {bulb}");
            }
        }
    }
}

/// VO2 -- ITS DRAWING SAYS ITS STATE: a hat as high as its leaves are many, green in leaf and all straw at rest, a bulb as wide
/// as it is full, a stem only in a year of flowers, its line whole all round the hat.
#[test]
fn vo2_the_drawing_says_the_state() {
    let onion = |phase, leaves, bulb, flowers| Onion { phase, since: 0, warm: 3000, leaves, bulb, cold: 0, flowers };
    for form in forms() {
        let drawn = |one: Onion, day| dots(form, &Gnome::of(&one, day, false));
        let high = |all: &[(i32, i32, u8)]| form.brim as i32 - all.iter().map(|one| one.1).min().expect("a dot");
        let wide = |all: &[(i32, i32, u8)]| {
            let under: Vec<i32> = all.iter().filter(|one| one.1 > form.brim as i32 + 1).map(|one| one.0).collect();
            under.iter().max().expect("a dot") - under.iter().min().expect("a dot")
        };
        let count = |all: &[(i32, i32, u8)], inks: &[u8]| all.iter().filter(|one| inks.contains(&one.2)).count();
        let leaf: Vec<_> = [0, 3000, 6000, LEAVES].iter().map(|leaves| drawn(onion(Phase::Leaf, *leaves, WHOLE, 0), 9)).collect();
        assert!(leaf.windows(2).all(|two| high(&two[0]) < high(&two[1])), "a hat that does not grow");
        assert!(leaf.iter().all(|all| count(all, &STRAW) + count(all, &STEM) == 0 && count(all, form.hat) > 0));
        let lying: Vec<usize> = [1, 9, 18].iter().map(|day| count(&drawn(onion(Phase::Dries, LEAVES, WHOLE, 0), *day), form.hat)).collect();
        assert!(lying[0] > lying[1] && lying[1] > lying[2] && lying[2] == 0, "it dries at once: {lying:?}");
        let rests = drawn(onion(Phase::Rests, 0, WHOLE, 0), 90);
        assert!(count(&rests, form.hat) == 0 && count(&rests, &STRAW) > 0 && high(&rests) * 2 < high(&leaf[3]));
        let thin: Vec<i32> = [400, WHOLE].iter().map(|bulb| wide(&drawn(onion(Phase::Leaf, LEAVES, *bulb, 0), 9))).collect();
        assert!(thin[0] < thin[1], "a bulb of one width: {thin:?}");
        for (flowers, open) in [(1, false), (2, true)] {
            let all = drawn(onion(Phase::Fills, LEAVES, WHOLE, flowers), 9);
            assert!(count(&all, &STEM) > 3 && count(&all, &BLOOM) > 1 && high(&all) > high(&leaf[3]), "{open}");
        }
        assert!(Gnome::of(&onion(Phase::Winter, 3000, WHOLE, 0), 9, false).asleep, "awake in winter");
        // No green or straw meets the air: its line is between.
        for one in [onion(Phase::Leaf, 2000, 500, 0), onion(Phase::Dries, LEAVES, WHOLE, 0), onion(Phase::Rests, 0, 400, 0), onion(Phase::Winter, 5000, 800, 0)] {
            let all = drawn(one, 9);
            let at = |x: i32, y: i32| all.iter().any(|held| (held.0, held.1) == (x, y));
            for (x, y, ink) in all.iter().filter(|one| form.hat.contains(&one.2) || STRAW.contains(&one.2)) {
                assert!(*y >= form.brim as i32 || at(x + 1, *y) && at(x - 1, *y) && at(*x, y - 1), "{} at {x}, {y} of {one:?}", char::from(*ink));
            }
        }
    }
}

/// VO5 -- A STEM THAT IS UP STAYS UP: through a real year of flowers it only rises, from its bud to its seeds, in the three
/// views, and is gone with the leaves.
#[test]
fn vo5_the_stem_only_rises() {
    let world = World::new(&[41; 32], &[0; 16], false).expect("a world");
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut last, mut seen) = (0.0, [false; 3]);
    for day in 0..600 {
        garden.live(&world).expect("a day");
        let one = Gnome::of(&garden.onion, garden.day, false);
        assert!(one.stem >= last || garden.onion.flowers == 0, "day {day}: the stem goes from {last} to {}", one.stem);
        last = one.stem;
        let turn = if one.seeds { 2 } else { usize::from(one.open) };
        if one.stem == 0.0 || seen[turn] {
            continue;
        }
        seen[turn] = true;
        let (year, place) = (garden.in_year(&world).expect("a year"), world.sky.place(garden.day).expect("a place"));
        // What its flowers change in the window: a line one dot wide, then a ball on it.
        let mut without = Garden::from_numbers(&garden.numbers()).expect("its numbers");
        without.onion.flowers = 0;
        let [with, without] = [&garden, &without].map(|garden| window::drawn(&world, garden, &year, place, 48, false).expect("a glass").0);
        let changed: Vec<usize> = (0..with.len()).filter(|at| with[*at] != without[*at]).collect();
        let ball = changed.iter().any(|at| changed.contains(&(at + 1)) && changed.contains(&(at + 2)));
        assert!(!changed.is_empty() && ball == (turn > 0), "day {day}: a ball in the window, at turn {turn}");
    }
    assert_eq!(seen, [true; 3]);
}

/// Some days of two gardens, each asked at every quarter of an hour.
fn hours(mut look: impl FnMut(&World, &Garden, i64, Beetle, f64)) {
    for n in [3u8, 41] {
        let world = World::new(&[n; 32], &[0; 16], false).expect("a world");
        let mut garden = Garden::opened(&world, FIRST).expect("a garden");
        for _ in 0..365 {
            garden.live(&world).expect("a day");
            for quarter in 0..96 {
                let (does, along) = beetle(&world, &garden, quarter).expect("a beetle");
                look(&world, &garden, quarter, does, along);
            }
        }
    }
}

/// VO3 -- THE BEETLE DOES WHAT ITS HOUR ALLOWS: it rolls by day, in the dry and the warm; it climbs on its ball only by a clear
/// night; it never jumps, not over midnight either; and it is below as long as the earth is cold.
#[test]
fn vo3_the_beetles_hours() {
    let (mut moved, mut stood) = (0, 0);
    let (mut seen, mut last) = ([0; 4], None::<(i64, f64, bool)>);
    hours(|world, garden, quarter, does, along| {
        let now = world.sky.day(garden.day).expect("a day");
        let (minute, falls) = (quarter * 15, world.sky.showers(&now)[quarter as usize]);
        let (rise, set) = Sky::sun_up(&now);
        let cold = garden.ground.cells[world.plot.beds[world.plot.onion]].warm[1] < 80 * 256;
        let at = garden.day * 96 + quarter;
        seen[match does { Beetle::Rolls(_) => 0, Beetle::Waits(_) => 1, Beetle::Looks => 2, Beetle::Below => 3 }] += 1;
        assert_eq!(does == Beetle::Below, cold, "{}:{quarter}", garden.day);
        let (before, after) = (world.sky.day(garden.day - 1).expect("a day"), world.sky.day(garden.day + 1).expect("a day"));
        let could = !cold && (rise + 60..set).contains(&minute) && falls == 0 && world.sky.warmth(&now, minute, &before, &after) >= 100;
        assert_eq!(matches!(does, Beetle::Rolls(_)), could, "{}:{quarter}: it rolls when it can, and only then", garden.day);
        match does {
            Beetle::Looks => assert!(night(&now, minute) && now.cloud < 40 && falls == 0, "{}:{quarter}: no stars to see", garden.day),
            _ => {}
        }
        if let Some((_, was, _)) = last.filter(|(then, _, below)| then + 1 == at && !below && !cold) {
            moved += i64::from(could && along != was);
            stood += i64::from(could && along == was);
            assert!((along - was).abs() < 0.09, "{}:{quarter}: from {was} to {along}", garden.day);
        }
        assert!((5.0..7.3).contains(&along), "off its path at {along}");
        last = Some((at, along, cold));
    });
    assert!(seen.iter().all(|many| *many > 300), "{seen:?}");
    assert!(stood * 8 < moved, "it stands {stood} of the {moved} quarters it says it rolls");
}

/// VO4 -- THE THREE VIEWS AGREE: the onion is in all of them every day, and the beetle under the ground in the one is under
/// its heap in the other.
#[test]
fn vo4_the_three_views_agree() {
    let world = World::new(&[41; 32], &[0; 16], false).expect("a world");
    let mut garden = Garden::opened(&world, FIRST).expect("a garden");
    let (mut below_ground, mut starry) = ([0; 2], 0);
    for day in 0..365 {
        garden.live(&world).expect("a day");
        if day % 12 > 0 {
            continue;
        }
        let quarter = 48;
        let mut now = Garden::from_numbers(&garden.numbers()).expect("its numbers");
        now.until(&world, quarter as usize + 1).expect("a part of a day");
        let (year, place) = (now.in_year(&world).expect("a year"), world.sky.place(now.day).expect("a place"));
        now.year = Some(year.clone());
        let look = today::look(&world, &now, &year, place, false, false);
        let plot: Vec<_> = today::picture(&world, &now, &look, quarter).things.into_iter().map(|one| one.0).collect();
        let section: Vec<_> = below::drawn(&below::cut(&world, &now, &year, place, quarter, false)).1.into_iter().map(|one| one.0).collect();
        let glass: Vec<_> = window::drawn(&world, &now, &year, place, quarter as usize, false).expect("a glass").1.into_iter().map(|one| one.0).collect();
        assert!([&plot, &section, &glass].iter().all(|all| all.contains(&"onion")), "day {day}: no onion");
        let shut = matches!(wild::of(&world, &now, &year, place, quarter).beetle, Some((Beetle::Below, _)));
        assert_eq!([&plot, &section].map(|all| all.contains(&"Beetle below")), [shut; 2], "day {day}");
        assert!(plot.iter().filter(|name| name.starts_with("Beetle")).count() == 1, "day {day}: {plot:?}");
        below_ground[usize::from(shut)] += 1;
        // Drawn by day, there are no stars for it to look at, whatever the hour.
        for quarter in [4, 92] {
            let named = today::picture(&world, &now, &look, quarter).things;
            starry += i64::from(matches!(wild::of(&world, &now, &year, place, quarter).beetle, Some((Beetle::Looks, _))));
            assert!(named.iter().all(|one| one.0 != "Beetle on its ball"), "day {day}: stars by day");
        }
    }
    assert!(below_ground.iter().all(|many| *many > 5) && starry > 2, "{below_ground:?}, {starry}");
}
