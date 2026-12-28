//! Contracts of the binding: the numbers are right, and what ggml would stop the process for is refused.
//!
//!  * GB1 -- each operation gives the numbers its formula gives.
//!  * GB2 -- what does not fit is refused before ggml sees it, whatever the operation.
//!  * GB3 -- a tensor is of use only to a graph that holds what it points to, and is written only where that was given.
//!  * GB4 -- what a graph writes in a store is there for what is run after it, and for the next graph.
//!  * GB5 -- the weights of a file are read where they lie; a tensor that is not all in the file is refused.
//!  * GB6 -- one process has one ggml, of the known series.
//!  * GB7 -- a runner has no more threads than this process has cores: more would wait for one another.
//!  * GB8 -- memory that runs out is a refusal, wherever it runs out: the process goes on.
//!  * GB9 -- a summary, a window, a slice and what is joined or bent give the numbers of their formulas.
//!  * GB10 -- what ggml would read past the end of for them is refused; what a store keeps is given back whole.
//!  * GB11 -- the few matrices that suit each text are found and used as their formula says; places nobody bounded are refused.
//!  * GB12 -- a graph run again with other things given to it is as a new one; what no longer holds its memory, or its stores, is
//!    refused, as is a row that is none.
//!
//! They run on the ggml that Ollama ships, and say so where there is none.
use std::io::Write;
use std::path::Path;

use oo_ggml::{Bend, Fault, Ggml, Graph, Kind, Node, Rope, Runner, Shape, Store};

fn ggml() -> Option<&'static Ggml> {
    let folder = ["/usr/local/lib/ollama", "/usr/lib/ollama"].into_iter().find(|folder| Path::new(folder).join("libggml-base.so").exists());
    if folder.is_none() {
        println!("NOT PLAYED: no ggml on this machine");
    }
    folder.map(|folder| Ggml::open(Path::new(folder)).unwrap())
}

fn shape(name: &str, kind: Kind, dims: [u64; 4]) -> Shape {
    Shape { name: name.into(), kind, dims, at: 0 }
}

/// What a graph of its own makes.
fn run(ggml: &'static Ggml, make: impl FnOnce(&mut Graph) -> Result<Node, Fault>) -> Vec<f32> {
    let mut graph = Graph::new(ggml, 64, vec![], vec![]).unwrap();
    let node = make(&mut graph).unwrap();
    Runner::new(ggml, &[], 2, 64, 1 << 30).unwrap().run(graph, &[node]).unwrap().remove(0)
}

fn near(seen: &[f32], due: &[f32], what: &str) {
    assert_eq!(seen.len(), due.len(), "{what}");
    assert!(seen.iter().zip(due).all(|(seen, due)| (seen - due).abs() < 2e-3 * due.abs().max(1.0)), "{what}: {seen:?} for {due:?}");
}

#[test]
fn gb1_each_operation_gives_the_numbers_of_its_formula() {
    let Some(ggml) = ggml() else { return };
    let six = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    near(&run(ggml, |g| { let a = g.numbers(&six, 3)?; let b = g.numbers(&[1.0, 0.0, -1.0], 3)?; g.through(a, b) }), &[-2.0, -2.0], "a product");
    near(&run(ggml, |g| { let a = g.numbers(&six, 3)?; let b = g.numbers(&[1.0, 0.0, -1.0], 3)?; g.add(a, b) }), &[2.0, 2.0, 2.0, 5.0, 5.0, 5.0], "a sum");
    near(&run(ggml, |g| { let a = g.numbers(&six, 3)?; let b = g.numbers(&[1.0, 0.0, -1.0], 3)?; g.times(a, b) }), &[1.0, 0.0, -3.0, 4.0, 0.0, -6.0], "number by number");
    near(&run(ggml, |g| { let a = g.numbers(&six, 2)?; g.rows(a, &[2, 0, 2]) }), &[5.0, 6.0, 1.0, 2.0, 5.0, 6.0], "rows");
    near(&run(ggml, |g| { let a = g.numbers(&[3.0, 4.0], 2)?; g.leveled(a, 0.0, false) }), &[3.0 / 12.5f32.sqrt(), 4.0 / 12.5f32.sqrt()], "a level");
    near(&run(ggml, |g| { let a = g.numbers(&[-1.0, 0.0, 2.0], 3)?; g.bent(a, Bend::Silu) }), &[-0.268_94, 0.0, 1.761_59], "an activation");
    // Around the mean of each row, with something added to what divides.
    near(&run(ggml, |g| { let a = g.numbers(&[1.0, 5.0, 2.0, 2.0], 2)?; g.leveled(a, 5.0, true) }), &[-2.0 / 3.0, 2.0 / 3.0, 0.0, 0.0], "a level around the mean");
    let bends = [-1.0, 0.0, 0.5, 2.0];
    near(&run(ggml, |g| { let a = g.numbers(&bends, 4)?; g.bent(a, Bend::Gelu) }), &[-0.158_808, 0.0, 0.345_714, 1.954_598], "by the tangent");
    near(&run(ggml, |g| { let a = g.numbers(&bends, 4)?; g.bent(a, Bend::GeluExact) }), &[-0.158_655, 0.0, 0.345_731, 1.954_5], "by the error function");
    // Each is closer to its own formula than to the other's.
    for (how, own, other) in [(Bend::Gelu, -0.158_808f32, -0.158_655f32), (Bend::GeluExact, -0.158_655, -0.158_808)] {
        let seen = run(ggml, |g| { let a = g.numbers(&[-1.0], 1)?; g.bent(a, how) })[0];
        assert!((seen - own).abs() < (seen - other).abs(), "{how:?}: {seen}");
    }
    near(&run(ggml, |g| { let a = g.numbers(&six, 2)?; g.part(a, 1, 2) }), &six[2..], "a part");
    near(&run(ggml, |g| {
        let a = g.numbers(&six, 3)?;
        let turned = g.turned(a, [1, 0, 2, 3])?;
        let mut whole = g.numbers(&[0.0; 6], 2)?;
        assert_eq!(turned.dims(), [2, 3, 1, 1]);
        // A product by the identity copies what lies out of order.
        whole = g.shaped(whole, [2, 3, 1, 1])?;
        let back = g.turned(turned, [1, 0, 2, 3])?;
        let _ = whole;
        g.shaped(back, [6, 1, 1, 1])
    }), &six, "two turns");
    // Vectors turned by their places, pairs side by side, then half a vector apart.
    let (one, two) = ([1.0f32, 2.0, 3.0, 4.0], [5.0f32, 6.0, 7.0, 8.0]);
    for halves in [false, true] {
        let turn = |vector: [f32; 4], place: f32| {
            let mut out = [0.0; 4];
            for pair in 0..2 {
                let angle = place * 100f32.powf(-(pair as f32) * 2.0 / 4.0);
                let (a, b) = if halves { (pair, pair + 2) } else { (2 * pair, 2 * pair + 1) };
                out[a] = vector[a] * angle.cos() - vector[b] * angle.sin();
                out[b] = vector[a] * angle.sin() + vector[b] * angle.cos();
            }
            out
        };
        let seen = run(ggml, |g| {
            let a = g.numbers(&[one, two].concat(), 4)?;
            let a = g.shaped(a, [4, 1, 2, 1])?;
            let places = g.places(&[3, 11])?;
            g.rope(a, places, Rope { dims: 4, halves, base: 100.0, scale: 1.0, factors: None })
        });
        near(&seen, &[turn(one, 3.0), turn(two, 11.0)].concat(), "a turn");
    }
    // Two lookers, one head, and the first may not see what comes after it.
    let (keys, values) = ([[1.0f32, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], [[1.0f32, 10.0, 0.0, 0.0], [3.0, 30.0, 0.0, 0.0]]);
    let seen = run(ggml, |g| {
        let q = g.numbers(&[1.0f32; 8], 4)?;
        let k = g.numbers(&keys.concat(), 4)?;
        let v = g.numbers(&values.concat(), 4)?;
        let sight = g.sight(2, 2, |looker, other| other <= looker)?;
        g.look(q, k, v, Some(sight), 0.5)
    });
    let (a, b) = (0.5f32.exp(), 1f32.exp());
    let second = [(a + 3.0 * b) / (a + b), (10.0 * a + 30.0 * b) / (a + b), 0.0, 0.0];
    near(&seen, &[[1.0, 10.0, 0.0, 0.0], second].concat(), "a look");
}

#[test]
fn gb2_what_does_not_fit_is_refused_before_ggml_sees_it() {
    let Some(ggml) = ggml() else { return };
    let mut g = Graph::new(ggml, 256, vec![], vec![]).unwrap();
    let g = &mut g;
    let two = g.numbers(&[0.0; 6], 2).unwrap();
    let three = g.numbers(&[0.0; 6], 3).unwrap();
    let four = g.numbers(&[0.0; 16], 4).unwrap();
    let places = g.places(&[0, 1]).unwrap();
    let sight = g.sight(4, 4, |_, _| true).unwrap();
    let wide = g.sight(4, 5, |_, _| true).unwrap();
    let across = g.turned(three, [1, 0, 2, 3]).unwrap();
    let short = g.part(four, 0, 3).unwrap();
    let cube = g.shaped(four, [4, 2, 2, 1]).unwrap();
    let spread = g.turned(cube, [0, 2, 1, 3]).unwrap();
    let pair = g.numbers(&[0.0; 2], 2).unwrap();
    let rope = Rope { dims: 4, halves: false, base: 1e4, scale: 1.0, factors: None };
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let refused = [
        ("rows not whole", g.numbers(&[0.0; 5], 2)), ("no numbers", g.numbers(&[], 2)), ("rows of none", g.numbers(&[0.0], 0)), ("no places", g.places(&[])),
        ("a look at nothing", g.sight(0, 3, |_, _| true)), ("too wide a look", g.sight(1 << 40, 1 << 40, |_, _| true)),
        ("a row past the end", g.rows(two, &[3])), ("no row", g.rows(two, &[])), ("a row below zero", g.rows(two, &[u32::MAX])), ("rows of a cube", g.rows(cube, &[0])),
        ("rows of places", g.rows(places, &[0])), ("rows out of order", g.rows(across, &[0])),
        ("widths apart", g.through(two, three)), ("a matrix on its side", g.through(across, two)), ("places in a product", g.through(places, places)), ("a matrix of places", g.through(places, two)),
        ("a product of half numbers", g.through(four, sight)), ("deeper on the left", g.through(cube, four)), ("the right on its side", g.through(two, across)),
        ("a sum that does not repeat", g.add(two, three)), ("a larger second", g.add(three, four)), ("a sum of places", g.add(places, places)), ("a sum on its side", g.add(across, across)),
        ("a product that does not repeat", g.times(four, three)), ("a level below zero", g.leveled(two, -1.0, false)), ("a level of none", g.leveled(two, nan, false)), ("a level of no end", g.leveled(two, inf, false)), ("a level of places", g.leveled(places, 0.0, false)),
        ("a level on its side", g.leveled(across, 0.0, false)), ("a mean on its side", g.leveled(across, 0.0, true)), ("a mean of places", g.leveled(places, 0.0, true)), ("a bend out of order", g.bent(spread, Bend::Gelu)), ("a bend of places", g.bent(places, Bend::GeluExact)), ("an activation out of order", g.bent(spread, Bend::Silu)), ("an activation of places", g.bent(places, Bend::Silu)),
        ("other numbers", g.shaped(two, [5, 1, 1, 1])), ("dimensions of zero", g.shaped(two, [0, 1, 1, 1])), ("dimensions past all", g.shaped(two, [1 << 40, 1 << 40, 1, 1])), ("a shape out of order", g.shaped(across, [6, 1, 1, 1])),
        ("a place twice", g.turned(two, [0, 0, 2, 3])), ("a fifth place", g.turned(two, [0, 1, 2, 4])),
        ("a part past the end", g.part(four, 3, 2)), ("a part of nothing", g.part(four, 0, 0)), ("a part past all", g.part(four, u64::MAX, 2)), ("a part of a cube", g.part(cube, 0, 1)), ("a part on its side", g.part(across, 0, 1)),
        ("too few places", g.rope(four, places, rope)), ("an odd turn", g.rope(cube, places, Rope { dims: 3, ..rope })), ("a turn too wide", g.rope(cube, places, Rope { dims: 6, ..rope })),
        ("a turn of none", g.rope(cube, places, Rope { dims: 0, ..rope })), ("a turn by none", g.rope(cube, places, Rope { base: nan, ..rope })), ("a turn by less than none", g.rope(cube, places, Rope { base: -1.0, ..rope })), ("numbers for places", g.rope(cube, pair, rope)), ("a turn of places", g.rope(places, places, rope)),
        ("fewer values than keys", g.look(four, four, short, None, 1.0)), ("another width of keys", g.look(four, two, two, None, 1.0)), ("a sight of another width", g.look(four, four, four, Some(wide), 1.0)),
        ("numbers for a sight", g.look(four, four, four, Some(four), 1.0)), ("a scale of none", g.look(four, four, four, None, inf)), ("rows of twelve bytes", g.look(three, three, three, None, 1.0)),
        ("keys of places", g.look(four, places, places, None, 1.0)), ("asks on their side", g.look(across, two, two, None, 1.0)), ("more heads of keys", g.look(four, cube, cube, None, 1.0)),
    ];
    for (what, made) in refused {
        assert!(made.is_err(), "{what} is let through");
    }
    assert!(g.write(two, two).is_err(), "a write in no store");
    // A graph has no more room than it was said to need, and a runner no more than it was made for.
    let mut small = Graph::new(ggml, 2, vec![], vec![]).unwrap();
    let a = small.numbers(&[1.0, 2.0], 2).unwrap();
    let b = small.bent(a, Bend::Silu).unwrap();
    assert!(small.bent(b, Bend::Silu).is_err());
    assert!(Runner::new(ggml, &[], 1, 1, 1 << 30).unwrap().run(small, &[b]).is_err());
    for (threads, size) in [(0, 8), (513, 8), (1, 0), (1, usize::MAX)] {
        assert!(Runner::new(ggml, &[], threads, size, 1 << 30).is_err());
    }
    assert!(Graph::new(ggml, 0, vec![], vec![]).is_err() && Graph::new(ggml, usize::MAX, vec![], vec![]).is_err());
    let mut runner = Runner::new(ggml, &[], 1, 8, 1 << 30).unwrap();
    assert!(runner.run(Graph::new(ggml, 2, vec![], vec![]).unwrap(), &[]).is_err(), "a graph that does nothing");
    // What nothing asks for is made and not run; what is asked for on its side is refused.
    let mut idle = Graph::new(ggml, 8, vec![], vec![]).unwrap();
    let (a, unused) = (idle.numbers(&[1.0, 2.0], 1).unwrap(), idle.numbers(&[9.0], 1).unwrap());
    let sum = idle.add(a, a).unwrap();
    idle.add(unused, unused).unwrap();
    assert_eq!(runner.run(idle, &[sum]).unwrap(), [[2.0, 4.0]]);
    // One that would hold more than it may is refused before it runs, and the next is run.
    let wide = |many: usize| {
        let mut graph = Graph::new(ggml, 8, vec![], vec![]).unwrap();
        let a = graph.numbers(&vec![1.0; many], 1).unwrap();
        let sum = graph.add(a, a).unwrap();
        (graph, sum)
    };
    let mut held = Runner::new(ggml, &[], 1, 64, 6 << 20).unwrap();
    for (many, fits) in [(1 << 10, true), (1 << 22, false), (1 << 10, true), (1 << 20, false), (1 << 10, true)] {
        let (graph, sum) = wide(many);
        let made = held.run(graph, &[sum]);
        assert_eq!(made.is_ok(), fits, "{many}");
        assert!(fits || made.err().unwrap().0.contains("bytes, where"), "{many}");
    }
    let mut turned = Graph::new(ggml, 8, vec![], vec![]).unwrap();
    let a = turned.numbers(&[0.0; 6], 2).unwrap();
    let a = turned.turned(a, [1, 0, 2, 3]).unwrap();
    assert!(runner.run(turned, &[a]).is_err());
}

#[test]
fn gb3_a_tensor_is_of_use_only_to_a_graph_that_holds_it() {
    let Some(ggml) = ggml() else { return };
    let dims = [2, 2, 1, 1];
    let store = Store::blank(ggml, None, &[shape("a", Kind::F32, dims)]).unwrap();
    let mut mine = Store::blank(ggml, None, &[shape("b", Kind::F32, dims)]).unwrap();
    let (theirs, own) = (store.node(0), mine.node(0));
    let mut other = Graph::new(ggml, 8, vec![], vec![]).unwrap();
    let foreign = other.numbers(&[0.0; 4], 2).unwrap();
    let mut graph = Graph::new(ggml, 16, vec![], vec![&mut mine]).unwrap();
    let a = graph.numbers(&[1.0; 4], 2).unwrap();
    assert!(graph.add(a, foreign).is_err() && graph.bent(foreign, Bend::Silu).is_err() && graph.add(a, theirs).is_err());
    assert!(graph.write(theirs, a).is_err() && graph.write(a, a).is_err() && graph.write(own, foreign).is_err());
    let narrow = graph.part(a, 0, 1).unwrap();
    assert!(graph.write(own, narrow).is_err(), "fewer numbers than the place they go to");
    graph.write(own, a).unwrap();
    let mut runner = Runner::new(ggml, &[], 1, 64, 1 << 30).unwrap();
    assert!(runner.run(Graph::new(ggml, 2, vec![], vec![]).unwrap(), &[foreign]).is_err());
    drop(other);
    assert!(graph.bent(foreign, Bend::Silu).is_err(), "a tensor whose graph is gone");
    // A store that is only read is not written to, though the graph holds it.
    drop(graph);
    let mut graph = Graph::new(ggml, 16, vec![&store], vec![]).unwrap();
    let a = graph.numbers(&[1.0; 4], 2).unwrap();
    assert!(graph.write(theirs, a).is_err());
    assert_eq!(runner.run({ let _ = graph.add(a, theirs).unwrap(); graph }, &[]).err().map(|why| why.0), Some("a graph that does nothing".into()));
}

#[test]
fn gb4_what_is_written_is_there_for_what_comes_after() {
    let Some(ggml) = ggml() else { return };
    for kind in [Kind::F32, Kind::F16] {
        let mut kept = Store::blank(ggml, None, &[shape("kept", kind, [2, 4, 1, 1])]).unwrap();
        let mut runner = Runner::new(ggml, &[], 2, 64, 1 << 30).unwrap();
        for turn in 0..2u64 {
            let place = kept.node(0);
            let mut graph = Graph::new(ggml, 16, vec![], vec![&mut kept]).unwrap();
            let new = graph.numbers(&[1.5 + turn as f32, 2.0, 3.0, 4.0], 2).unwrap();
            let part = graph.part(place, 2 * turn, 2).unwrap();
            graph.write(part, new).unwrap();
            let all = graph.part(place, 0, 4).unwrap();
            let half = graph.shaped(all, [2, 4, 1, 1]).unwrap();
            let identity = graph.numbers(&[1.0, 0.0, 0.0, 1.0], 2).unwrap();
            // Read back through a product, for only plain numbers are given.
            let back = graph.through(half, identity).unwrap();
            let seen = runner.run(graph, &[back]).unwrap().remove(0);
            let later = if turn == 0 { [0.0, 0.0, 0.0, 0.0] } else { [2.5, 3.0, 2.0, 4.0] };
            assert_eq!(seen, [1.5, 3.0, later[0], later[1], 2.0, 4.0, later[2], later[3]], "turn {turn}");
        }
    }
}

#[test]
fn gb5_weights_are_read_where_they_lie_in_the_file() {
    let Some(ggml) = ggml() else { return };
    let path = std::env::temp_dir().join(format!("oo_ggml_{}", std::process::id()));
    let mut file = std::fs::File::create(&path).unwrap();
    let numbers: Vec<u8> = (0..24).flat_map(|number| (number as f32).to_le_bytes()).collect();
    file.write_all(&numbers).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let shape = |dims, at| Shape { name: "w".into(), kind: Kind::F32, dims, at };
    let mut store = Store::mapped(ggml, &file, &[shape([4, 2, 1, 1], 0), shape([4, 4, 1, 1], 32)]).unwrap();
    let (first, second) = (store.node(0), store.node(1));
    let mut graph = Graph::new(ggml, 8, vec![&store], vec![]).unwrap();
    let taken = graph.rows(second, &[3]).unwrap();
    let sum = graph.add(first, taken).unwrap();
    assert_eq!(Runner::new(ggml, &[], 1, 64, 1 << 30).unwrap().run(graph, &[sum]).unwrap(), [[20.0, 22.0, 24.0, 26.0, 24.0, 26.0, 28.0, 30.0]]);
    for (dims, at) in [([4, 6, 1, 1], 32), ([4, 1, 1, 1], 96), ([4, 1, 1, 1], u64::MAX - 31), ([4, 1, 1, 1], 4), ([1 << 62, 8, 1, 1], 0), ([4, 0, 1, 1], 0)] {
        assert!(Store::mapped(ggml, &file, &[shape(dims, at)]).is_err(), "{dims:?} at {at}");
    }
    // Weights are never written to, even by one who holds them alone.
    let place = store.node(0);
    let mut graph = Graph::new(ggml, 8, vec![], vec![&mut store]).unwrap();
    let new = graph.numbers(&[0.0; 8], 4).unwrap();
    assert!(graph.write(place, new).is_err());
    // Numbers in blocks: a row is of whole blocks, and a kind no weight has is none.
    let q8 = Kind::of(8).unwrap();
    assert!((q8.bytes([64, 2, 1, 1]), q8.bytes([48, 2, 1, 1])) == (Some(136), None));
    assert!([4, 5, 9, 15, 24, 26, 31, 40, 43, 143, 144, u32::MAX].into_iter().all(|id| Kind::of(id).is_none()));
}

#[test]
fn gb6_one_process_has_one_known_ggml() {
    let Some(ggml) = ggml() else { return };
    assert!(ggml.version.starts_with("1."));
    for folder in ["", "relative", "/", "/nonexistent"] {
        assert!(Ggml::open(Path::new(folder)).is_err(), "{folder}");
    }
}

#[test]
fn gb7_no_more_threads_than_cores() {
    let Some(ggml) = ggml() else { return };
    let cores = std::thread::available_parallelism().unwrap().get();
    assert_eq!(Runner::new(ggml, &[], 512, 8, 1 << 30).unwrap().threads(), cores.min(512));
    assert_eq!(Runner::new(ggml, &[], 1, 8, 1 << 30).unwrap().threads(), 1);
}

/// Sixty-four rows of a million numbers made here, then brought through a matrix that has them written again.
#[test]
#[ignore = "run by gb8, in a process of its own"]
fn gb8_child() {
    let Some(ggml) = ggml() else { return };
    let (wide, rows) = (1 << 20, 64);
    let make = || -> Result<Vec<f32>, Fault> {
        let store = Store::blank(ggml, None, &[shape("one", Kind::F32, [1, wide, 1, 1]), shape("two", Kind::of(8).unwrap(), [wide, 1, 1, 1])])?;
        let mut graph = Graph::new(ggml, 8, vec![&store], vec![])?;
        let asked = graph.numbers(&[1.0; 64], 1)?;
        let all = graph.through(store.node(0), asked)?;
        let sums = graph.through(store.node(1), all)?;
        Ok(Runner::new(ggml, &[], 1, 16, u64::MAX)?.run(graph, &[sums])?.remove(0))
    };
    match make() {
        Ok(sums) => println!("MADE {}", sums.len() == rows),
        Err(why) => println!("REFUSED {}", why.0),
    }
}

#[test]
fn gb8_memory_that_runs_out_is_a_refusal() {
    if ggml().is_none() || std::process::Command::new("prlimit").arg("--version").output().is_err() {
        return println!("NOT PLAYED: no ggml, or no prlimit");
    }
    let (mut made, mut refused) = (0, 0);
    for megabytes in (280..=760).step_by(24) {
        let run = std::process::Command::new("prlimit").args([&format!("--as={}", megabytes << 20), "--core=0", "--"]).arg(std::env::current_exe().unwrap())
            .args(["--exact", "gb8_child", "--ignored", "--nocapture", "--test-threads=1"]).output().unwrap();
        let said = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success(), "{megabytes} MB: {:?} {said} {}", run.status, String::from_utf8_lossy(&run.stderr));
        made += usize::from(said.contains("MADE true"));
        refused += usize::from(said.contains("REFUSED"));
    }
    assert!(made > 2 && refused > 2 && made + refused == 21, "{made} made and {refused} refused");
}

#[test]
fn gb9_a_summary_answers_as_its_formula() {
    let Some(ggml) = ggml() else { return };
    // Four numbers a head, two heads for the values, one shared for the asks and the keys, three words.
    let (width, heads, words) = (4usize, 2usize, 3usize);
    let mut state = 3u64;
    let mut some = |count: usize| -> Vec<f32> {
        (0..count).map(|_| { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5 }).collect()
    };
    let (asks, keys, values) = (some(width * words), some(width * words), some(width * heads * words));
    let (fades, takes, before) = (some(heads * words), some(heads * words), some(width * width * heads));
    let mut left = before.clone();
    let mut answers = vec![0.0f32; width * heads * words];
    for word in 0..words {
        for head in 0..heads {
            let square = &mut left[head * width * width..(head + 1) * width * width];
            let (ask, key) = (&asks[word * width..][..width], &keys[word * width..][..width]);
            let value = &values[(word * heads + head) * width..][..width];
            let (fade, take) = (fades[word * heads + head].exp(), takes[word * heads + head]);
            square.iter_mut().for_each(|one| *one *= fade);
            for row in 0..width {
                let row_of = &mut square[row * width..(row + 1) * width];
                let known: f32 = row_of.iter().zip(key).map(|(one, key)| one * key).sum();
                row_of.iter_mut().zip(key).for_each(|(one, key)| *one += (value[row] - known) * take * key);
                answers[(word * heads + head) * width + row] = row_of.iter().zip(ask).map(|(one, ask)| one * ask).sum::<f32>() / (width as f32).sqrt();
            }
        }
    }
    let made = |heads_of: [u64; 4]| run(ggml, |g| {
        let shape = |g: &mut Graph, numbers: &[f32], dims: [u64; 4]| { let node = g.numbers(numbers, 1)?; g.shaped(node, dims) };
        let q = shape(g, &asks, [4, 1, 3, 1])?;
        let k = shape(g, &keys, [4, 1, 3, 1])?;
        let v = shape(g, &values, [4, 2, 3, 1])?;
        let (f, t) = (shape(g, &fades, [1, 2, 3, 1])?, shape(g, &takes, [1, 2, 3, 1])?);
        let s = shape(g, &before, heads_of)?;
        g.summed([q, k, v], f, t, s)
    });
    near(&made([4, 4, 2, 1]), &[answers, left].concat(), "a summary");
    // A window of three on two rows of five; the same numbers cut, laid down, joined; and three bends.
    let (over, by) = ([1.0f32, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0], [1.0f32, 0.0, 2.0, 0.5, 1.0, 0.0]);
    near(&run(ggml, |g| { let (a, b) = (g.numbers(&over, 5)?, g.numbers(&by, 3)?); g.swept(a, b) }), &[7.0, 25.0, 10.0, 40.0, 13.0, 55.0], "a window");
    near(&run(ggml, |g| { let a = g.numbers(&over, 5)?; let a = g.slice(a, false, 1, 3)?; g.laid(a) }), &[2.0, 3.0, 4.0, 20.0, 30.0, 40.0], "a slice");
    near(&run(ggml, |g| { let a = g.numbers(&over, 5)?; let a = g.slice(a, true, 1, 1)?; g.laid(a) }), &over[5..], "a slice of rows");
    near(&run(ggml, |g| { let a = g.numbers(&over, 5)?; let a = g.turned(a, [1, 0, 2, 3])?; g.laid(a) }), &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0, 5.0, 50.0], "laid down in order");
    near(&run(ggml, |g| { let (a, b) = (g.numbers(&over, 5)?, g.numbers(&over[..5], 5)?); g.joined(b, a) }), &[&over[..5], &over[..]].concat(), "joined");
    near(&run(ggml, |g| { let a = g.numbers(&over, 5)?; g.scaled(a, -0.5) }), &over.map(|one| -0.5 * one), "scaled");
    for (how, due) in [(Bend::Tanh, 0.5f32.tanh()), (Bend::Sigmoid, 1.0 / (1.0 + (-0.5f32).exp())), (Bend::Softplus, (1.0 + 0.5f32.exp()).ln())] {
        near(&run(ggml, |g| { let a = g.numbers(&[0.5], 1)?; g.bent(a, how) }), &[due], "a bend");
    }
}

#[test]
fn gb10_what_a_summary_cannot_be_made_of_is_refused() {
    let Some(ggml) = ggml() else { return };
    let mut g = Graph::new(ggml, 256, vec![], vec![]).unwrap();
    let g = &mut g;
    let of = |g: &mut Graph, dims: [u64; 4]| { let node = g.numbers(&vec![0.0; dims.iter().product::<u64>() as usize], 1).unwrap(); g.shaped(node, dims).unwrap() };
    let (q, v, one, s) = (of(g, [4, 1, 3, 1]), of(g, [4, 2, 3, 1]), of(g, [1, 2, 3, 1]), of(g, [4, 4, 2, 1]));
    assert!(g.summed([q, q, v], one, one, s).is_ok());
    // What ggml would read past the end of, for it does not look.
    let (narrow, short, three) = (of(g, [2, 1, 3, 1]), of(g, [4, 1, 2, 1]), of(g, [4, 3, 3, 1]));
    for bad in [narrow, short, three] {
        assert!(g.summed([bad, q, v], one, one, s).is_err() && g.summed([q, bad, v], one, one, s).is_err(), "{:?}", bad.dims());
    }
    let (less, wide, small) = (of(g, [1, 2, 2, 1]), of(g, [4, 2, 3, 1]), of(g, [4, 4, 1, 1]));
    assert!(g.summed([q, q, v], less, one, s).is_err() && g.summed([q, q, v], one, less, s).is_err());
    assert!(g.summed([q, q, v], wide, one, s).is_err() && g.summed([q, q, v], one, wide, s).is_err() && g.summed([q, q, v], one, one, small).is_err());
    // Where a card has a part in it, of a width it knows alone.
    let there = Store::blank(ggml, Some(&ggml.processor_as_card()), &[shape("there", Kind::F32, [2, 2, 1, 1])]).unwrap();
    for (width, known) in [(4, false), (16, true), (24, false), (128, true), (256, false)] {
        let mut h = Graph::new(ggml, 64, vec![&there], vec![]).unwrap();
        let (q, v, one, s) = (of(&mut h, [width, 1, 3, 1]), of(&mut h, [width, 2, 3, 1]), of(&mut h, [1, 2, 3, 1]), of(&mut h, [width, width, 2, 1]));
        assert_eq!(h.summed([q, q, v], one, one, s).is_ok(), known, "{width}");
    }
    let (six, two) = (g.numbers(&[0.0; 6], 3).unwrap(), g.numbers(&[0.0; 6], 2).unwrap());
    let (places, side) = (g.places(&[0, 1]).unwrap(), g.turned(six, [1, 0, 2, 3]).unwrap());
    let (four, three) = (g.numbers(&[0.0; 4], 2).unwrap(), g.places(&[0, 1, 2]).unwrap());
    let turn = |factors| Rope { dims: 4, halves: true, base: 1e4, scale: 1.0, factors: Some(factors) };
    let (few, enough) = (g.numbers(&[1.0], 1).unwrap(), g.numbers(&[1.0; 2], 2).unwrap());
    assert!(g.swept(six, four).is_ok() && g.rope(q, three, turn(enough)).is_ok());
    for (what, made) in [
        ("a window on other rows", g.swept(six, two)), ("a window wider than the text", g.swept(four, six)), ("a window on its side", g.swept(side, two)), ("a window of places", g.swept(places, places)),
        ("rows of two widths", g.joined(six, two)), ("places joined", g.joined(places, places)), ("rows on their side", g.joined(side, side)),
        ("past the end of a row", g.slice(six, false, 2, 2)), ("past the last row", g.slice(six, true, 2, 1)), ("nothing", g.slice(six, false, 0, 0)), ("past all", g.slice(six, true, u64::MAX, 2)), ("a slice on its side", g.slice(side, false, 0, 1)),
        ("places laid down", g.laid(places)), ("no times", g.scaled(six, f32::NAN)), ("places larger", g.scaled(places, 2.0)), ("larger on its side", g.scaled(side, 2.0)),
        ("factors too few", g.rope(q, three, turn(few))), ("places too few", g.rope(q, places, turn(enough))),
    ] {
        assert!(made.is_err(), "{what} is let through");
    }
    // What is kept is given back whole, and no more than there is.
    let mut kept = Store::blank(ggml, None, &[shape("kept", Kind::F32, [2, 3, 1, 1])]).unwrap();
    let raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|one| one.to_le_bytes()).collect();
    assert_eq!(kept.restore(0, 2, &[&raw[..], &[7]].concat()).unwrap(), [7]);
    let mut out = vec![9];
    kept.save(0, 2, &mut out).unwrap();
    assert_eq!(out[1..], raw);
    assert!(kept.save(0, 4, &mut out).is_err() && kept.save(1, 1, &mut out).is_err() && kept.restore(0, 3, &raw).is_err() && kept.restore(0, u64::MAX, &raw).is_err());
    kept.clear();
    let mut out = Vec::new();
    kept.save(0, 3, &mut out).unwrap();
    assert_eq!(out, [0; 24]);
}

#[test]
fn gb11_the_few_that_suit_each_text() {
    let Some(ggml) = ggml() else { return };
    // Three matrices of two rows of two; two texts; each goes through the two that suit it best.
    let tables = [1.0f32, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0];
    let (texts, suits) = ([1.0f32, 2.0, 3.0, 4.0], [0.1f32, 0.9, 0.5, 5.0, -1.0, 4.0]);
    let made = run(ggml, |g| {
        let (tables, texts, suits) = (g.numbers(&tables, 1)?, g.numbers(&texts, 1)?, g.numbers(&suits, 3)?);
        let (tables, texts) = (g.shaped(tables, [2, 2, 3, 1])?, g.shaped(texts, [2, 1, 2, 1])?);
        let few = g.best(suits, 2)?;
        let each = g.through_some(tables, texts, few)?;
        // Added up, for they come in no order; then how much each suited.
        let (one, two) = (g.slice(each, true, 0, 1)?, g.slice(each, true, 1, 1)?);
        let sum = g.add(one, two)?;
        let sum = g.laid(sum)?;
        let sum = g.shaped(sum, [2, 2, 1, 1])?;
        let suits = g.shaped(suits, [1, 3, 2, 1])?;
        let parts = g.picked(suits, few)?;
        let parts = g.shaped(parts, [2, 2, 1, 1])?;
        let parts = g.shares(parts)?;
        let square = g.times(parts, parts)?;
        let square = g.shaped(square, [1, 4, 1, 1])?;
        let one = g.numbers(&[1.0], 1)?;
        let square = g.through(one, square)?;
        let square = g.shaped(square, [2, 2, 1, 1])?;
        g.joined(sum, square)
    });
    // The first text: twice itself, and turned. The second: itself, and turned.
    near(&made[..4], &[2.0 + 2.0, 4.0 + 1.0, 3.0 + 4.0, 4.0 + 3.0], "through the few");
    let share = |gap: f32| 1.0 / (1.0 + (-gap).exp());
    for (at, gap) in [(4, 0.4f32), (6, 1.0)] {
        let mut seen = made[at..at + 2].to_vec();
        seen.sort_by(f32::total_cmp);
        near(&seen, &[share(-gap).powi(2), share(gap).powi(2)], "their shares");
    }
    let mut graph = Graph::new(ggml, 256, vec![], vec![]).unwrap();
    let g = &mut graph;
    let of = |g: &mut Graph, dims: [u64; 4]| { let node = g.numbers(&vec![0.0; dims.iter().product::<u64>() as usize], 1).unwrap(); g.shaped(node, dims).unwrap() };
    let (tables, texts, suits) = (of(g, [2, 2, 3, 1]), of(g, [2, 1, 2, 1]), of(g, [3, 2, 1, 1]));
    let (few, loose, one) = (g.best(suits, 2).unwrap(), g.places(&[0, 1, 2, 7]).unwrap(), g.places(&[0]).unwrap());
    let loose = g.shaped(loose, [2, 2, 1, 1]);
    assert!(g.through_some(tables, texts, few).is_ok());
    let (thin, small, three, wide) = (of(g, [3, 1, 2, 1]), of(g, [2, 2, 2, 1]), of(g, [2, 1, 3, 1]), of(g, [2, 3, 2, 1]));
    for (what, made) in [
        ("none of them", g.best(suits, 0)), ("more than there are", g.best(suits, 4)), ("the best places", g.best(few, 1)), ("the best of tables", g.best(tables, 1)),
        ("places nobody bounded", loose.and_then(|loose| g.through_some(tables, texts, loose))), ("rows of places nobody bounded", { let row = g.shaped(suits, [6, 1, 1, 1]).unwrap(); g.picked(row, one) }),
        ("a text of another width", g.through_some(tables, thin, few)), ("fewer matrices than places", g.through_some(small, texts, few)), ("more texts than places", g.through_some(tables, three, few)), ("rows for no place", g.through_some(tables, wide, few)),
        ("rows of too few", { let short = g.shaped(suits, [1, 2, 3, 1]).unwrap(); g.picked(short, few) }), ("shares of places", g.shares(few)),
    ] {
        assert!(made.is_err(), "{what} is let through");
    }
}

#[test]
fn gb12_a_graph_run_again_is_as_a_new_one() {
    let Some(ggml) = ggml() else { return };
    let mut kept = Store::blank(ggml, None, &[shape("kept", Kind::F16, [2, 4, 1, 1])]).unwrap();
    let other = Store::blank(ggml, None, &[shape("table", Kind::F32, [2, 3, 1, 1])]).unwrap();
    let place = kept.node(0);
    let mut runner = Runner::new(ggml, &[], 2, 64, 1 << 30).unwrap();
    // A row is put in a store, which is then read whole: only what is given changes from one time to the next.
    let mut graph = Graph::new(ggml, 16, vec![&other], vec![&mut kept]).unwrap();
    let at = graph.inputs();
    let turn = graph.places(&[1]).unwrap();
    let new = graph.numbers(&[1.0, 2.0], 2).unwrap();
    let looked = graph.rows(other.node(0), &[2]).unwrap();
    let new = graph.add(new, looked).unwrap();
    let row = graph.place(place, new, &[1]).unwrap();
    assert_eq!(graph.place(place, new, &[1]).unwrap(), row, "the same rows are given once");
    assert!(graph.place(place, new, &[4]).is_err() && graph.place(place, new, &[]).is_err() && graph.place(place, new, &[0, 1]).is_err());
    assert!(graph.place(other.node(0), new, &[0]).is_err() && graph.place(new, new, &[0]).is_err(), "a store that is only read");
    let identity = graph.numbers(&[1.0, 0.0, 0.0, 1.0], 2).unwrap();
    let back = graph.through(place, identity).unwrap();
    let _ = turn;
    let (seen, mut again) = runner.run_kept(graph, &[back]).unwrap();
    assert_eq!(seen[0], [0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
    again.place(row, &[3]).unwrap();
    assert_eq!(runner.again(&again, &[&other], &[&mut kept]).unwrap()[0], [0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 2.0]);
    // What ggml would read or write outside of its tensors for, or take for something else.
    assert!(again.place(row, &[4]).is_err() && again.place(row, &[u64::MAX]).is_err() && again.place(row, &[0, 1]).is_err());
    assert!(again.rows(at + 2, &[3]).is_err() && again.rows(at + 2, &[0]).is_ok() && again.rows(row, &[0]).is_err() && again.places(99, &[0]).is_err());
    assert!(again.sight(at, |_, _| true).is_err());
    assert!(runner.again(&again, &[], &[&mut kept]).is_err(), "another list of stores");
    let mut stranger = Store::blank(ggml, None, &[shape("kept", Kind::F16, [2, 4, 1, 1])]).unwrap();
    assert!(runner.again(&again, &[&other], &[&mut stranger]).is_err(), "another store of the same shape");
    assert!(runner.again(&again, &[&other], &[&mut kept]).is_ok());
    // Its memory is another graph's as soon as one is run, kept or not; and it is no other runner's.
    assert!(Runner::new(ggml, &[], 1, 64, 1 << 30).unwrap().again(&again, &[&other], &[&mut kept]).is_err());
    let mut graph = Graph::new(ggml, 4, vec![], vec![]).unwrap();
    let one = graph.numbers(&[1.0], 1).unwrap();
    let two = graph.add(one, one).unwrap();
    assert_eq!(runner.run(graph, &[two]).unwrap()[0], [2.0]);
    assert!(runner.again(&again, &[&other], &[&mut kept]).is_err(), "a graph whose memory was given to another");
}

/// Turned by four places of one value each, vectors are turned as by that value; and what does not fit is refused.
#[test]
fn a_turn_by_four_places() {
    let Some(ggml) = ggml() else { return };
    let how = Rope { dims: 6, halves: true, base: 100.0, scale: 1.0, factors: None };
    let numbers: Vec<f32> = (0..16).map(|at| (at as f32 * 0.9).sin()).collect();
    let by_four = |places: [i32; 8]| run(ggml, |g| {
        let node = g.numbers(&numbers, 8)?;
        let (node, places) = (g.shaped(node, [8, 1, 2, 1])?, g.places(&places)?);
        g.rope_by_four(node, places, how, [1, 1, 1, 0], true)
    });
    let once = run(ggml, |g| {
        let node = g.numbers(&numbers, 8)?;
        let (node, places) = (g.shaped(node, [8, 1, 2, 1])?, g.places(&[3, 11])?);
        g.rope(node, places, how)
    });
    near(&by_four([3, 11, 3, 11, 3, 11, 0, 0]), &once, "one place for all");
    // Each of the three moves something, the fourth nothing.
    for (at, moves) in [(0, true), (2, true), (4, true), (6, false)] {
        let mut places = [3, 11, 3, 11, 3, 11, 0, 0];
        places[at] = 5;
        let gap = by_four(places).iter().zip(&once).map(|(one, two)| (one - two).abs()).fold(0.0, f32::max);
        assert!((gap > 1e-3) == moves, "place {at}: {gap}");
    }
    let mut g = Graph::new(ggml, 64, vec![], vec![]).unwrap();
    let node = g.numbers(&numbers, 8).unwrap();
    let node = g.shaped(node, [8, 1, 2, 1]).unwrap();
    let (eight, two) = (g.places(&[0; 8]).unwrap(), g.places(&[0; 2]).unwrap());
    let whole = Rope { dims: 4, ..how };
    assert!(g.rope_by_four(node, eight, whole, [2, 2, 2, 2], false).is_ok());
    for (what, places, how, parts, mixed) in [
        ("two places", two, how, [1, 1, 1, 0], true), ("numbers for places", node, how, [1, 1, 1, 0], true), ("no part", eight, how, [0, 0, 0, 3], true),
        ("more parts than numbers", eight, how, [4, 4, 4, 0], true), ("parts without end", eight, how, [u32::MAX, u32::MAX, 1, 0], true), ("too wide", eight, Rope { dims: 10, ..how }, [1, 1, 1, 0], true),
        ("half of a block", eight, whole, [2, 2, 0, 0], false), ("blocks on a part of the numbers", eight, Rope { dims: 2, ..how }, [2, 2, 2, 2], false), ("no base", eight, Rope { base: f32::NAN, ..how }, [1, 1, 1, 0], true),
    ] {
        assert!(g.rope_by_four(node, places, how, parts, mixed).is_err(), "{what}");
    }
}
