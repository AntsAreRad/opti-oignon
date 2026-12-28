//! Contracts of a model whose layers are on a card, all or some of them, on small ones made by hand.
//!
//!  * CD1 -- its numbers are those of the same model on the processor, however many of its layers are there.
//!  * CD2 -- what was read is forgotten, saved and taken up again as it is there, by a session placed in any other way.
//!  * CD3 -- what a card does not know is refused, for ggml stops the process there; the processor reads it all the same.
//!  * CD4 -- a text whose steps are weighed before they are run, for want of room, has the same numbers. ggml puts copies in
//!    the place of what goes from one device to another each time it is shown a graph; between two parts of the processor
//!    it makes none, so that only a true card says anything here.
//!  * CD6 -- words read one after the other give what they give all at once, whatever was read, put back or dropped between.
//!  * CD5 -- weights that are off the card stay there, and what reads them goes to them: they are not carried to it at each
//!    step. This too shows on a true card alone.
//!
//! The processor stands for the card, so that they run on any machine; with OO_CARD=cuda_v13 (or another folder of ggml's
//! cards) it is the card itself.
use oo_ggml::{Card, Ggml, Graph, Kind, Runner, Shape, Store};
use oo_infer::parts::Means;
use oo_infer::writer::{Want, Writer};

mod made;
#[path = "made/small.rs"]
mod small;
use made::{far, ggml, on};
use small::file;

const FAMILIES: [&str; 9] = ["qwen3", "llama", "qwen2", "gemma3", "muse-glimmer", "qwen35", "qwen35 whole", "qwen3moe", "qwen35moe"];

/// The card, and how near its numbers are to the processor's.
fn card(ggml: &'static Ggml) -> (Card, f32) {
    match std::env::var("OO_CARD") {
        Ok(kind) => (ggml.cards(&kind).unwrap().remove(0), 5e-3),
        Err(_) => (ggml.processor_as_card(), 1e-5),
    }
}

fn words(count: usize) -> Vec<u32> {
    (0..count).map(|at| (at * at * 7 + at * 3 + 5) as u32 % 40).collect()
}

fn open(ggml: &'static Ggml, family: &str, card: Option<(Card, u64)>) -> Writer {
    let path = file(family);
    let made = Writer::open_on(ggml, &path, card);
    std::fs::remove_file(path).unwrap();
    made.unwrap()
}

#[test]
fn cd1_its_numbers_are_the_same_wherever_its_layers_are() {
    let Some(ggml) = ggml() else { return };
    let (card, near) = card(ggml);
    for family in FAMILIES {
        let here = open(ggml, family, None);
        let mut session = here.session(700, on(2)).unwrap();
        let (one, all) = (session.read(&words(9), Want::Each).unwrap(), session.read(&words(600), Want::Last).unwrap());
        let layers = here.sizes.layers;
        for some in [0, 1, layers - 1, layers, layers + 1, 999] {
            let there = open(ggml, family, Some((card.clone(), some)));
            let mut session = there.session(700, on(2)).unwrap();
            let (first, last) = (session.read(&words(9), Want::Each).unwrap(), session.read(&words(600), Want::Last).unwrap());
            assert!(far(&first, &one) < near && far(&last, &all) < near, "{family}, {some} layers: {} {}", far(&first, &one), far(&last, &all));
        }
    }
}

#[test]
fn cd2_what_was_read_is_taken_up_again_wherever_it_was() {
    let Some(ggml) = ggml() else { return };
    let (card, near) = card(ggml);
    let all = words(300);
    for family in FAMILIES {
        let models: Vec<Writer> = [0, 2, 99].into_iter().map(|some| open(ggml, family, Some((card.clone(), some)))).collect();
        let due = models[0].session(400, on(2)).unwrap().read(&all, Want::Last).unwrap();
        for from in &models {
            let mut one = from.session(400, on(2)).unwrap();
            one.read(&all[..200], Want::Last).unwrap();
            let saved = one.save().unwrap();
            for to in &models {
                let mut other = to.session(400, on(2)).unwrap();
                other.read(&all[50..90], Want::Last).unwrap();
                other.restore(&saved, 200).unwrap();
                assert!(far(&other.read(&all[200..], Want::Last).unwrap(), &due) < near, "{family}");
                assert!(other.restore(&saved[1..], 200).is_err() && other.is_empty(), "{family}");
                assert!(far(&other.read(&all, Want::Last).unwrap(), &due) < near, "{family}: something is left");
            }
            let held = one.keep(120);
            assert!(held == if one.goes_back() { 120 } else { 0 }, "{family}");
            assert!(far(&one.read(&all[held..], Want::Last).unwrap(), &due) < near, "{family}: forgotten");
        }
    }
}

#[test]
fn cd3_a_summary_of_a_width_no_card_knows_is_refused() {
    let Some(ggml) = ggml() else { return };
    let (card, near) = card(ggml);
    let path = file("qwen35 narrow");
    let due = open(ggml, "qwen35 narrow", None).session(100, on(2)).unwrap().read(&words(50), Want::Last).unwrap();
    for some in [1, 99] {
        let refused = Writer::open_on(ggml, &path, Some((card.clone(), some))).err().expect("it is let through");
        assert!(refused.0.contains("cards do not know"), "{}", refused.0);
    }
    // None of its layers there is no card at all.
    let there = Writer::open_on(ggml, &path, Some((card, 0))).unwrap();
    assert!(far(&there.session(100, on(2)).unwrap().read(&words(50), Want::Last).unwrap(), &due) < near);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cd4_steps_that_are_weighed_first_have_the_same_numbers() {
    let Some(ggml) = ggml() else { return };
    let (card, near) = card(ggml);
    for family in ["llama", "qwen35"] {
        let due = open(ggml, family, None).session(600, on(2)).unwrap().read(&words(512), Want::Last).unwrap();
        for some in [1, 99] {
            let there = open(ggml, family, Some((card.clone(), some)));
            // From too little for a step to more than all it makes: refused, then weighed, then not even that.
            let mut read = Vec::new();
            for bytes in (0..18).map(|at| 1u64 << (17 + at / 2) | (at % 2) << (16 + at / 2)) {
                if let Ok(numbers) = there.session(600, Means { bytes, ..on(2) }).and_then(|mut session| session.read(&words(512), Want::Last)) {
                    read.push(far(&numbers, &due));
                }
            }
            // Counted without being weighed, the steps that take the place of others are refused in five sizes more.
            assert!(read.len() > 7 && read.len() < 18 && read.iter().all(|far| *far < near), "{family}, {some}: {read:?}");
        }
    }
}

#[test]
fn cd5_weights_off_the_card_are_not_carried_to_it() {
    let Some(ggml) = ggml() else { return };
    let (card, _) = card(ggml);
    let (width, rows) = (1u64 << 16, 1u64 << 8);
    let path = std::env::temp_dir().join(format!("cd5-{}", std::process::id()));
    std::fs::write(&path, 1f32.to_le_bytes().repeat((width * rows) as usize)).unwrap();
    let shape = |name: &str, dims| Shape { name: name.into(), kind: Kind::F32, dims, at: 0 };
    let held = std::fs::File::open(&path).unwrap();
    let table = Store::mapped(ggml, &held, &[shape("table", [width, rows, 1, 1])]).unwrap();
    std::fs::remove_file(path).unwrap();
    let there = Store::carried(ggml, &card, &held, &[shape("there", [width, 1, 1, 1])]).unwrap();
    let mut graph = Graph::new(ggml, 64, vec![&table, &there], vec![]).unwrap();
    // Thirty steps on the card, each in the place of the one before: far less than the table's 64 megabytes.
    let mut node = graph.rows(table.node(0), &[3; 16]).unwrap();
    for _ in 0..30 {
        node = graph.add(node, there.node(0)).unwrap();
    }
    let made = Runner::new(ggml, &[card], 1, 80, 48 << 20).unwrap().run(graph, &[node]).unwrap().remove(0);
    assert!(made.len() == 16 * width as usize && made.iter().all(|one| *one == 31.0));
}

#[test]
fn cd6_word_after_word_is_as_all_at_once() {
    let Some(ggml) = ggml() else { return };
    let (card, near) = card(ggml);
    // One by one or many at once, a processor does not round the same way.
    let near = near.max(5e-4);
    let all = words(300);
    for family in FAMILIES {
        for some in [0, 2, 99] {
            let model = open(ggml, family, Some((card.clone(), some)));
            let mut session = model.session(400, on(2)).unwrap();
            let due = session.read(&all, Want::Each).unwrap();
            let wide = due.len() / all.len();
            let of = |at: usize| &due[at * wide..][..wide];
            let mut session = model.session(400, on(2)).unwrap();
            session.read(&all[..240], Want::Last).unwrap();
            // Past the place where more is looked at than before, with other readings in between, and back again.
            for at in 240..270 {
                let away = far(&session.read(&all[at..=at], Want::Last).unwrap(), of(at)); assert!(away < near, "{family}, {some} layers, word {at}: {away}");
            }
            let saved = session.save().unwrap();
            session.read(&all[270..280], Want::Last).unwrap();
            assert!(far(&session.read(&all[280..=280], Want::Last).unwrap(), of(280)) < near, "{family}, {some} layers, after ten at once");
            session.restore(&saved, 270).unwrap();
            assert!(far(&session.read(&all[270..=270], Want::Last).unwrap(), of(270)) < near, "{family}, {some} layers, taken up again");
            let held = session.keep(260);
            session.read(&all[held..265], Want::Last).unwrap();
            assert!(far(&session.read(&all[265..=265], Want::Last).unwrap(), of(265)) < near, "{family}, {some} layers, gone back");
        }
    }
}
