//! The garden's plan, drawn once: what stands where, and the rules every draw keeps (GZ1 to GZ3).

use hortus::plot::{Leaf, Plot, Tree, Wood, SIDE, WIDE};

fn plots() -> impl Iterator<Item = (u32, Plot)> {
    (0..2000u32).map(|n| {
        let mut seed = [7u8; 32];
        seed[..4].copy_from_slice(&n.to_le_bytes());
        (n, Plot::drawn(&seed))
    })
}

fn tall(tree: &&Tree) -> bool {
    !tree.kind.stays() && !matches!(tree.kind, Leaf::Birch | Leaf::Aspen)
}

#[test]
fn gz1_every_draw_keeps_the_rules() {
    for (n, plot) in plots() {
        let plan = &plot.plan;
        // Seen from the onion's own end, whichever that is.
        let far = |x: i64| if plan.turned { x } else { 800 - x };
        assert!(plan.trees.iter().all(|tree| tree.y > 600 && (0..=800).contains(&tree.x)), "{n}: a tree inside the fence");
        assert!(!plan.corner || plan.trees.iter().all(|tree| far(tree.x) >= 460), "{n}: the grove comes to the onion");
        let needles = plan.trees.iter().filter(|tree| tree.kind.stays() && tree.kind != Leaf::Holly).count();
        assert!((1..=4).contains(&needles), "{n}: {needles} conifers");
        assert!(plan.trees.iter().filter(tall).count() >= 1, "{n}: a wood with no tall tree");
        assert!(plan.hedge.iter().any(|shrub| shrub.kind == Leaf::Hazel), "{n}: a hedge without a hazel");
        assert!(plan.hedge.windows(3).all(|three| three[0].kind != three[1].kind || three[1].kind != three[2].kind), "{n}: three alike");
        assert!((4..=7).contains(&plan.hedge.len()), "{n}: {} shrubs", plan.hedge.len());
        assert!((200..=400).contains(&(plan.apple.x - plan.elder.x).abs()), "{n}: the apple tree and the elder");
        assert!(far(plan.elder.x) < far(plan.apple.x), "{n}: the elder stands on the onion's side of the apple tree");
        let bed = plot.beds[plot.onion];
        let (x, y) = ((bed % WIDE) as i64 * SIDE + SIDE / 2, (bed / WIDE) as i64 * SIDE + SIDE / 2);
        for crown in &plot.crowns {
            assert!((x - crown.x).pow(2) + (y - crown.y).pow(2) > (crown.radius + 100).pow(2), "{n}: a crown over the onion");
            assert!(crown.y <= 600 || crown.y - crown.radius >= 490, "{n}: the wood leans {} cm over the plot", 600 - crown.y + crown.radius);
        }
        assert_eq!(plot, Plot::drawn(&{ let mut seed = [7u8; 32]; seed[..4].copy_from_slice(&n.to_le_bytes()); seed }));
    }
}

#[test]
fn gz2_no_two_gardens_alike_and_none_forgotten() {
    let (mut kinds, mut seen, mut woods) = (std::collections::BTreeMap::new(), std::collections::BTreeSet::new(), [0; 3]);
    let (mut corner, mut turned, mut meadow) = (0, 0, 0);
    for (_, plot) in plots() {
        let plan = plot.plan;
        plan.trees.iter().chain(&plan.hedge).for_each(|tree| *kinds.entry(format!("{:?}", tree.kind)).or_insert(0) += 1);
        woods[match plan.wood { Wood::Oak => 0, Wood::Mixed => 1, Wood::Ash => 2 }] += 1;
        corner += i32::from(plan.corner);
        turned += i32::from(plan.turned);
        meadow += i32::from(plan.meadow);
        seen.insert(format!("{plan:?}"));
    }
    eprintln!("{kinds:?}, woods {woods:?}, corner {corner}, turned {turned}, meadow {meadow}");
    assert_eq!((seen.len(), kinds.len()), (2000, 15), "{kinds:?}");
    assert!((640..760).contains(&woods[0]) && (740..860).contains(&woods[1]), "{woods:?}");
    assert!((730..870).contains(&corner) && (930..1070).contains(&turned) && (600..730).contains(&meadow));
}

/// GZ4 -- THE GINKGO IS RARE, TWO AT MOST, AND STANDS OUT OF THE ONION'S SUN; its gold falls after the first hard frost.
#[test]
fn gz4_the_ginkgo_comes_seldom_and_keeps_its_place() {
    use hortus::ginkgo::{arrives, Ginkgo, GINKGO};
    use hortus::life::{Chance, Deed};
    let (mut came, mut days) = (0, 0i64);
    for n in 0..40u8 {
        let plot = Plot::drawn(&[n; 32]);
        let mut held = [Ginkgo::default(); 2];
        for day in 20454..20454 + 36525 {
            days += i64::from(held.iter().any(|one| one.place == 0));
            let mut events = Vec::new();
            arrives(&mut held, &plot, day, &Chance::of(&[n; 32], day), &mut events);
            for event in events {
                assert!(event.who == GINKGO && event.deed == Deed::Arrived);
                came += 1;
                let (x, y) = ((event.cell % WIDE) as i64 * SIDE, (event.cell / WIDE) as i64 * SIDE);
                let bed = plot.beds[plot.onion];
                let grown = Ginkgo { place: event.cell as i64 + 1, since: 0 }.crown(365 * 60);
                assert!(y > 340 && (x - (bed % WIDE) as i64 * SIDE).pow(2) + (y - (bed / WIDE) as i64 * SIDE).pow(2) > 240 * 240);
                assert!(grown.y - grown.radius > (bed / WIDE) as i64 * SIDE + SIDE, "{n}: an old one leans over the beds");
            }
        }
        assert!(held[0].place != held[1].place || held[0].place == 0, "{n}: two on one square");
    }
    let rate = came as f64 * 36525.0 / days as f64;
    eprintln!("{came} ginkgos in forty centuries: {rate:.2} a century while there is room");
    assert!((1.0..2.0).contains(&rate), "{rate}");
    let tall: Vec<i64> = [0, 3, 10, 30].map(|years| Ginkgo { place: 1, since: 0 }.tall(years * 36525 / 100)).to_vec();
    assert!(tall[0] < 30 && tall[1] < 120 && (250..450).contains(&tall[2]) && (900..1300).contains(&tall[3]), "{tall:?}");
}

#[test]
fn gz3_the_wood_shades_its_own_edge_and_the_evergreens_do_it_all_year() {
    use hortus::garden::World;
    use hortus::ground::Air;
    use hortus::year::Year;
    let (mut summer, mut winter, mut open, mut bare) = (0, 0, 0, 0);
    for n in 0..12u8 {
        let world = World::new(&[n; 32], &[n; 16], false).expect("a world");
        for (day, sum) in [(20454 + 190, &mut summer), (20454 + 15, &mut winter)] {
            let year = Year::of(&world.sky, &world.laws, day).expect("a year");
            let now = world.sky.day(day).expect("a day");
            let air = Air::over(&world.plot.crowns, &world.sky, &year, &now, &hortus::sky::waves().expect("sine")).expect("the air");
            *sum += air.share[23 * WIDE..].iter().sum::<i64>() / WIDE as i64;
            if day == 20454 + 15 {
                // The same wood without its evergreens.
                let left: Vec<_> = world.plot.crowns.iter().filter(|crown| !crown.leaf.stays()).copied().collect();
                let air = Air::over(&left, &world.sky, &year, &now, &hortus::sky::waves().expect("sine")).expect("the air");
                bare += air.share[23 * WIDE..].iter().sum::<i64>() / WIDE as i64;
            }
            let bed = world.plot.beds[world.plot.onion];
            assert!(air.share[bed] > 65536 * 9 / 10, "{n}: the onion keeps {} of its light", air.share[bed]);
            open += air.share[bed];
        }
    }
    eprintln!("the hedge's foot has {} in summer, {} in winter, the onion {}", summer / 12, winter / 12, open / 24);
    assert!(summer * 10 < winter * 9 && winter * 100 < bare * 97, "{summer} {winter} {bare}");
}
