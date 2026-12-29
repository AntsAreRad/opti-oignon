//! Contracts of the models run by the installed llama.cpp, on small ones made by hand.
//!
//!  * AN1 -- the numbers it gives are those of our own graph, on the same file: the same words, asked in the same way.
//!  * AN2 -- a family this program does not name is read all the same, one nobody knows is refused, and it says why.
//!  * AN3 -- however a text is cut, and whatever was read then forgotten, its numbers are the same; a family that cannot
//!    forget a part says that it holds nothing, and is right again once it is read from the start.
//!  * AN4 -- words that are none, too many, or a session that cannot be, are refused, and what was read stays.
//!  * AN5 -- what was read is saved, and taken up again for the very same numbers; bytes that are not it are refused.
//!  * AN6 -- a file that was checked is the one that is read, whatever stands under its name by then.
//!  * AN8 -- a picture is read among the words: the same one gives the same numbers and the same mark, another gives others;
//!    what was read is cut before it, saved and taken up again; it takes the room it is said to.
//!  * AN9 -- what is no picture, is another kind, or says a size it must not have is refused before it is unfolded, and eyes
//!    made for another model are.
//!  * AN11 -- what our own eyes make of a picture, and our own graph of what they see, is what libmtmd and llama.cpp do:
//!    whatever its size and its shape, in colours that vary, before and after words, more than one of them.
//!  * AN10 -- a model in several files is the model; one of them alone, or in another order, is refused.
//!
//! They run on the libraries that Ollama ships, and say so where there are none.
use std::fs::File;

use oo_infer::eyes::Eyes;
use oo_infer::picture::Picture as Shown;
use oo_infer::writer::{Want as Own, Writer};
use oo_llama::{Any, Llama, Part, Picture, Place, Session, Want, NAMES};

#[path = "../../oo_infer/tests/made/mod.rs"]
mod made;
#[path = "../../oo_infer/tests/made/small.rs"]
mod small;
use made::{far, ggml, on};
use small::{cut, eyes, file, picture, WIDTH, WORDS};

fn llama() -> Option<&'static Llama> {
    ggml().map(|ggml| Llama::open(ggml).unwrap())
}

fn open(family: &str) -> Option<Result<Any, String>> {
    let llama = llama()?;
    let path = file(family);
    let model = Any::open(llama, &File::open(&path).unwrap(), Place::default());
    std::fs::remove_file(path).unwrap();
    Some(model.map_err(|why| why.0))
}

fn words(count: usize) -> Vec<u32> {
    (0..count).map(|at| (at * at * 7 + at * 3 + 5) as u32 % 40).collect()
}

fn fresh<'m>(model: &'m Any, words: &[u32]) -> (Session<'m>, Vec<f32>) {
    let mut session = model.session(1200, 2).unwrap();
    let numbers = session.read(words, Want::Last).unwrap();
    (session, numbers)
}

#[test]
fn an1_its_numbers_are_those_of_our_own_graph() {
    let Some(llama) = llama() else { return };
    for family in ["qwen3", "llama", "qwen2", "gemma3", "muse-glimmer", "qwen35", "qwen35 whole", "qwen3moe", "qwen35moe", "qwen35moe whole"] {
        same(llama, family);
    }
}

fn same(llama: &'static Llama, family: &str) {
    let path = file(family);
    let (own, any) = (Writer::open(ggml().unwrap(), &path).unwrap(), Any::open(llama, &File::open(&path).unwrap(), Place::default()).unwrap());
    std::fs::remove_file(path).unwrap();
    let layers = own.sizes.layers as u32;
    assert_eq!((any.words, any.longest, any.layers, any.width), (WORDS as u32, 4096, layers, WIDTH as u32), "{family}");
    assert_eq!(own.sizes.sums.iter().filter(|sums| **sums).count(), if family.starts_with("qwen35") { 5 } else { 0 });
    assert_eq!(own.sizes.near.iter().filter(|near| **near).count(), match family { "gemma3" | "muse-glimmer" => 4, _ => 0 });
    for count in [1, 2, 30, 700] {
        let words = words(count);
        let ours = own.session(count, on(2)).unwrap().read(&words, Own::Each).unwrap();
        let theirs = any.session(count as u32, 2).unwrap().read(&words, Want::Each).unwrap();
        assert!(far(&ours, &theirs) < 2e-4, "{family}, {count} words: {}", far(&ours, &theirs));
        assert!(far(&theirs, &vec![0.0; theirs.len()]) > 0.1);
    }
}

#[test]
fn an2_a_family_is_not_named_here() {
    for family in ["llama", "mamba", "qwen2"] {
        let Some(model) = open(family) else { return };
        let made = model.unwrap_or_else(|why| panic!("{family}: {why}"));
        assert_eq!(made.session(16, 1).unwrap().read(&words(9), Want::Last).unwrap().len(), WORDS, "{family}");
    }
    let why = open("oignon").unwrap().err().unwrap();
    assert!(why.contains("unknown model architecture") && why.contains("oignon"), "{why}");
    let model = open("llama").unwrap().unwrap();
    assert!(model.ends(3) && !model.ends(4) && !model.ends(99_999));
    assert_eq!((model.cut("50", false, false).unwrap(), model.letters(5, false), model.letters(99_999, true)), (vec![5, 0], b"5".to_vec(), vec![]));
    assert!(model.vector(&[1, 2], 1).unwrap_err().0.contains("does not give one vector"));
}

#[test]
fn an3_however_a_text_is_cut() {
    for family in ["llama", "mamba"] {
        let Some(model) = open(family) else { return };
        let (model, all) = (model.unwrap(), words(900));
        let (_, whole) = fresh(&model, &all);
        let mut session = model.session(1200, 2).unwrap();
        session.read(&all[..7], Want::Last).unwrap();
        session.read(&all[7..640], Want::Each).unwrap();
        let cut = session.read(&all[640..], Want::Last).unwrap();
        assert!(far(&whole, &cut) < 2e-4, "{family}: {}", far(&whole, &cut));
        // Other words are read, then forgotten.
        session.read(&words(40), Want::Last).unwrap();
        let held = session.keep(500);
        assert_eq!((held, model.sums_up), if family == "mamba" { (0, true) } else { (500, false) }, "{family}");
        assert_eq!(session.words(), &all[..held]);
        let again = session.read(&all[held..], Want::Last).unwrap();
        assert!(far(&whole, &again) < 2e-4, "{family}: {}", far(&whole, &again));
        assert_eq!((session.keep(5000), session.keep(0), session.words().len()), (900, 0, 0));
        assert!(far(&session.read(&all, Want::Last).unwrap(), &whole) < 2e-4);
    }
}

#[test]
fn an4_what_cannot_be_read_is_refused() {
    let Some(model) = open("llama") else { return };
    let model = model.unwrap();
    for (room, threads) in [(0, 1), (4097, 1), (8, 0), (8, 5000)] {
        assert!(model.session(room, threads).is_err(), "{room} {threads}");
    }
    let mut session = model.session(12, 1).unwrap();
    session.read(&words(5), Want::Last).unwrap();
    for wrong in [vec![], vec![WORDS as u32], vec![u32::MAX], words(8)] {
        assert!(session.read(&wrong, Want::Last).is_err(), "{wrong:?}");
        assert_eq!(session.words(), words(5));
    }
    let after = session.read(&words(7), Want::Last).unwrap();
    let whole = fresh(&model, &[words(5), words(7)].concat()).1;
    assert!(far(&after, &whole) < 2e-4);
}

#[test]
fn an5_what_was_read_is_taken_up_again() {
    for family in ["llama", "mamba"] {
        let Some(model) = open(family) else { return };
        let (model, all) = (model.unwrap(), words(300));
        let (mut first, _) = fresh(&model, &all);
        let said = first.weighs();
        let saved = first.save().unwrap();
        assert!((saved.len() as u64..=saved.len() as u64 + 4096).contains(&said), "{family}: {said} said, {} taken", saved.len());
        let next = first.read(&[7], Want::Last).unwrap();
        let mut second = model.session(1200, 2).unwrap();
        second.restore(&saved, &all).unwrap();
        assert_eq!(second.words(), all);
        assert_eq!(second.read(&[7], Want::Last).unwrap(), next, "{family}");
        for (bytes, words) in [(&saved[..saved.len() / 2], &all[..]), (&saved[..0], &all[..]), (&saved[..], &all[..299]), (&saved[..], &all[..0])] {
            assert!(second.restore(bytes, words).is_err(), "{family}: {} bytes for {} words", bytes.len(), words.len());
            assert!(second.words().is_empty());
        }
        second.read(&all, Want::Last).unwrap();
        assert!(far(&second.read(&[7], Want::Last).unwrap(), &next) < 2e-4, "{family}: read again after a refusal");
    }
}

#[test]
fn an6_the_file_that_was_checked_is_the_one_read() {
    let Some(llama) = llama() else { return };
    let path = file("llama");
    let checked = File::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, b"another").unwrap();
    let model = Any::open(llama, &checked, Place::default());
    let other = Any::open(llama, &File::open(&path).unwrap(), Place::default());
    std::fs::remove_file(&path).unwrap();
    assert!(model.is_ok_and(|model| model.words == WORDS as u32) && other.is_err());
}

#[test]
fn an7_a_family_that_sums_up_is_cut_and_taken_up_again_as_it_is_read_whole() {
    let Some(_) = llama() else { return };
    let path = file("qwen35");
    let own = Writer::open(ggml().unwrap(), &path).unwrap();
    std::fs::remove_file(path).unwrap();
    let all = words(600);
    let mut one = own.session(700, on(2)).unwrap();
    let whole = one.read(&all, Own::Last).unwrap();
    let mut two = own.session(700, on(2)).unwrap();
    for part in [&all[..1], &all[1..3], &all[3..4], &all[4..280]] {
        two.read(part, Own::Last).unwrap();
    }
    let saved = two.save().unwrap();
    assert!(far(&two.read(&all[280..], Own::Last).unwrap(), &whole) < 2e-4);
    // It cannot lose its last words alone, and says so.
    assert!(!two.goes_back() && two.keep(5000) == 600 && two.keep(599) == 0 && two.is_empty());
    assert!(far(&two.read(&all, Own::Last).unwrap(), &whole) < 2e-4, "what it had summed up is still there");
    let mut three = own.session(700, on(2)).unwrap();
    three.read(&words(9), Own::Last).unwrap();
    three.restore(&saved, 280).unwrap();
    assert_eq!(three.len(), 280);
    assert!(far(&three.read(&all[280..], Own::Last).unwrap(), &whole) < 2e-4);
    for (bytes, count) in [(&saved[..saved.len() - 1], 280), (&saved[..], 279), (&saved[..], 281), (&saved[..], 0), (&saved[..], 701), (&saved[..0], 280)] {
        assert!(three.restore(bytes, count).is_err() && three.is_empty(), "{} bytes for {count}", bytes.len());
        assert!(far(&three.read(&all, Own::Last).unwrap(), &whole) < 2e-4, "something is left of what was refused");
    }
    // A reading that is refused leaves what was read, or nothing: never a part of it.
    assert!(three.read(&[1, 999], Own::Last).is_err());
    let held = three.len();
    assert!(held == 600 || held == 0, "{held}");
}

fn sees(family: &str, kind: &str) -> Option<Any> {
    let mut model = open(family)?.unwrap();
    let path = eyes(kind, WIDTH);
    model.open_eyes(&File::open(&path).unwrap(), &[], 2).unwrap();
    std::fs::remove_file(path).unwrap();
    Some(model)
}

/// Read a picture, each of its pieces under a name of its own; the room it took.
fn show(session: &mut Session, picture: &Picture, name: u32) -> usize {
    let before = session.taken();
    for (part, at) in picture.parts.iter().zip(0..) {
        match part {
            Part::Words(some) if some.is_empty() => {}
            Part::Words(some) => drop(session.read(some, Want::Last).unwrap()),
            Part::Seen { .. } => session.see(picture, at, name + at as u32).unwrap(),
        }
    }
    session.taken() - before
}

#[test]
fn an8_a_picture_is_read_among_the_words() {
    for (family, kind) in [("llama", "gemma3"), ("qwen35", "qwen3vl_merger")] {
        let Some(model) = sees(family, kind) else { return };
        let (red, blue) = (picture(200, 120, [20, 20, 220]), picture(200, 120, [220, 40, 20]));
        let (one, same, other) = (model.look(&red).unwrap(), model.look(&red).unwrap(), model.look(&blue).unwrap());
        assert!(one.mark == same.mark && one.parts == same.parts && one.mark != other.mark, "{family}");
        let room = |seen: &Picture| seen.parts.iter().map(|part| if let Part::Seen { room, .. } = part { *room as usize } else { 0 }).sum::<usize>();
        let places: u32 = one.parts.iter().map(|part| if let Part::Seen { places, .. } = part { *places } else { 0 }).sum();
        // The second counts places by the larger side of the picture, the first by what is seen.
        assert!(room(&one) > 1 && places > 0 && (kind == "gemma3") == (places as usize == room(&one)), "{family}: {:?}", one.parts);
        let read = |seen: Option<&Picture>| {
            let mut session = model.session(1200, 2).unwrap();
            session.read(&words(30), Want::Last).unwrap();
            let took = seen.map_or(0, |seen| show(&mut session, seen, NAMES));
            let numbers = session.read(&words(7), Want::Last).unwrap();
            (session, took, numbers)
        };
        let (mut session, took, due) = read(Some(&one));
        let marks: usize = one.parts.iter().map(|part| if let Part::Words(some) = part { some.len() } else { 0 }).sum();
        assert!(took == marks + room(&one) && session.taken() == 37 + took, "{family}: {took}");
        assert!(far(&read(Some(&same)).2, &due) < 1e-5 && far(&read(Some(&other)).2, &due) > 1e-3 && far(&read(None).2, &due) > 1e-3, "{family}");
        // Saved, and taken up again elsewhere, then gone on with.
        let (saved, held) = (session.save().unwrap(), session.words().len());
        let next = session.read(&words(5), Want::Last).unwrap();
        let mut again = model.session(1200, 2).unwrap();
        again.restore(&saved, &session.words()[..held].to_vec()).unwrap();
        assert!(again.taken() == 37 + took && far(&again.read(&words(5), Want::Last).unwrap(), &next) < 1e-5, "{family}: taken up again");
        // Cut where the picture starts; all of it is forgotten where that cannot be.
        let left = session.keep(30);
        assert!(if family == "llama" { left == 30 } else { left == 0 } && session.taken() == left, "{family}: {left}");
        if left == 0 {
            session.read(&words(30), Want::Last).unwrap();
        }
        show(&mut session, &one, NAMES);
        assert!(far(&session.read(&words(7), Want::Last).unwrap(), &due) < 1e-4, "{family}: read once more");
        // Cut in the middle of what is seen: none of it is held.
        if family == "llama" {
            let starts = session.words().iter().position(|word| *word >= NAMES).unwrap();
            assert!(session.keep(starts + 2) == starts && session.taken() == starts, "a part of a picture is held");
        }
        // Where there is no room for it, nothing of it is read.
        let mut small = model.session(32, 2).unwrap();
        small.read(&words(31), Want::Last).unwrap();
        let at = one.parts.iter().position(|part| matches!(part, Part::Seen { .. })).unwrap();
        assert!(small.see(&one, at, NAMES).is_err() && small.see(&one, 99, NAMES).is_err() && small.words().len() == 31 && small.taken() == 31, "{family}");
    }
}

#[test]
fn an9_what_is_no_picture_is_refused() {
    let Some(model) = sees("llama", "gemma3") else { return };
    let good = picture(40, 30, [1, 2, 3]);
    let with = |at: usize, value: u32| [&good[..at], &value.to_le_bytes(), &good[at + 4..]].concat();
    for (bytes, why) in [
        (Vec::new(), "a PNG, a JPEG"), (b"RIFF\x10\0\0\0WEBPVP8 aaaaaaaaaaaaaaaa".to_vec(), "a PNG, a JPEG"), (b"\0\0\0\x20ftypisom".to_vec(), "a PNG, a JPEG"), (b"ID3\x04aaaaaaaaaaaaaaa".to_vec(), "a PNG, a JPEG"),
        (b"\x89PNG\r\n\x1a\n".to_vec(), "no picture"), (good[..40].to_vec(), ""), (with(18, 1 << 20), "points"), (with(18, 30000), ""), (with(18, 0), ""), (with(22, 1 << 16), "points"),
    ] {
        let said = model.look(&bytes).err().unwrap_or_else(|| panic!("taken: {why} {:?}", &bytes[..bytes.len().min(30)]));
        assert!(said.0.contains(why), "{why}: {}", said.0);
    }
    assert!(model.look(&good).is_ok());
    let mut blind = open("llama").unwrap().unwrap();
    assert!(!blind.sees() && model.sees() && blind.look(&good).is_err());
    let other = eyes("gemma3", WIDTH + 8);
    assert!(blind.open_eyes(&File::open(&other).unwrap(), &[], 2).is_err() && !blind.sees());
    std::fs::remove_file(other).unwrap();
}

#[test]
fn an10_a_model_in_several_files_is_the_model() {
    let Some(llama) = llama() else { return };
    let due = fresh(&open("llama").unwrap().unwrap(), &words(50)).1;
    let paths = cut("llama", 3);
    let files: Vec<File> = paths.iter().map(|path| File::open(path).unwrap()).collect();
    paths.iter().for_each(|path| std::fs::remove_file(path).unwrap());
    let all: Vec<&File> = files.iter().collect();
    let model = Any::of_parts(llama, &all, Place::default()).unwrap();
    assert_eq!(far(&fresh(&model, &words(50)).1, &due), 0.0);
    for some in [&all[..2], &[all[1], all[0], all[2]], &[]] {
        assert!(Any::of_parts(llama, some, Place::default()).is_err(), "{}", some.len());
    }
}

/// A picture whose colours vary from one point to the next, as a BMP.
fn varied(wide: u32, high: u32, seed: u32) -> Vec<u8> {
    let mut out = picture(wide, high, [0, 0, 0]);
    let row = (wide as usize * 3).next_multiple_of(4);
    for down in 0..high {
        for across in 0..wide {
            let at = 54 + down as usize * row + across as usize * 3;
            let (x, y) = (across.wrapping_mul(7 + seed), down.wrapping_mul(5));
            out[at..at + 3].copy_from_slice(&[(x + y) as u8, (x ^ y) as u8, (across * down / (seed + 1)) as u8]);
        }
    }
    out
}

#[test]
fn an11_our_own_eyes_see_the_same() {
    let Some(llama) = llama() else { return };
    let (path, sight) = (file("qwen35"), eyes("qwen3vl_merger", WIDTH));
    let own = Writer::open(ggml().unwrap(), &path).unwrap();
    let ours = Eyes::open(ggml().unwrap(), &sight, None).unwrap();
    let mut any = Any::open(llama, &File::open(&path).unwrap(), Place::default()).unwrap();
    any.open_eyes(&File::open(&sight).unwrap(), &[], 2).unwrap();
    [path, sight].iter().for_each(|path| std::fs::remove_file(path).unwrap());
    // As the table of places has it; larger, smaller, wide, high, one square high; and as large as it may be.
    for (wide, high) in [(64, 64), (200, 120), (30, 20), (500, 70), (33, 401), (900, 10), (1700, 1500)] {
        let (one, two) = (varied(wide, high, 3), varied(high, wide, 11));
        let (mut a, mut b) = (own.session(4096, on(2)).unwrap(), any.session(4096, 2).unwrap());
        a.read(&words(9), Own::Last).unwrap();
        b.read(&words(9), Want::Last).unwrap();
        // Two of the largest have no room.
        for (name, bytes) in [(0, &one), (100, &two)].into_iter().take(if wide > 1000 { 1 } else { 2 }) {
            let (mine, theirs) = (ours.sight(&Shown::read(bytes, 1 << 30).unwrap()).unwrap(), any.look(bytes).unwrap());
            let seen: Vec<_> = theirs.parts.iter().enumerate().filter_map(|(at, part)| if let Part::Seen { places, room } = part { Some((at, *places, *room)) } else { None }).collect();
            assert!(seen.len() == 1 && (seen[0].1, seen[0].2) == (mine.places(), mine.room()), "{wide} by {high}: {seen:?}, {} by {}", mine.wide, mine.high);
            let vectors = ours.look(&mine, on(2)).unwrap();
            assert_eq!(vectors.len(), mine.room() as usize * WIDTH);
            a.see(&vectors, mine.wide as usize).unwrap();
            b.see(&theirs, seen[0].0, NAMES + name).unwrap();
            let next = words(4 + name as usize / 20);
            let (mine, theirs) = (a.read(&next, Own::Last).unwrap(), b.read(&next, Want::Last).unwrap());
            println!("{wide} by {high}: {}", far(&mine, &theirs));
            assert!(far(&mine, &theirs) < 2e-4, "{wide} by {high}, picture {name}: {}", far(&mine, &theirs));
        }
        assert_eq!((a.len(), a.place()), (b.taken(), b.words().len()));
    }
}
