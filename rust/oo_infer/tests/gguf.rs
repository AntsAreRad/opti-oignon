//! Contracts of the GGUF reader.
//!
//!  * GR1 -- every value comes back with its type, whatever it is, and every tensor with its place, shape and size.
//!  * GR2 -- each reason of a refusal has a file that earns it, and no other reason is given for it.
//!  * GR3 -- a length a file declares is never believed: nothing is allocated from it.
//!  * GR4 -- a file damaged anywhere is refused by a reason or read whole and sound; nothing panics.
//!  * GR5 -- only a regular file is opened, not through a link, and a pipe is not waited for.
use oo_infer::gguf::{Gguf, Kind, Number, Reason, Value, LAYOUTS};
use std::collections::HashSet;
use std::path::PathBuf;

mod made;
use made::{array, tensor, text, Made};

fn read(raw: &[u8]) -> Result<Gguf, Reason> {
    Gguf::read(raw, raw.len() as u64).map_err(|why| why.reason)
}

/// A small model file with every kind of value.
fn whole() -> Made {
    let tokens = [text(b"a"), text(b""), text(b"\xe2\x96"), text("\u{e9}t\u{e9}".as_bytes())].concat();
    Made::new()
        .with("general.architecture", 8, &text(b"toy"))
        .with("toy.u8", 0, &[200])
        .with("toy.i8", 1, &[200])
        .with("toy.u16", 2, &60_000u16.to_le_bytes())
        .with("toy.i16", 3, &(-2i16).to_le_bytes())
        .with("toy.u32", 4, &u32::MAX.to_le_bytes())
        .with("toy.i32", 5, &(-3i32).to_le_bytes())
        .with("toy.f32", 6, &0.5f32.to_le_bytes())
        .with("toy.yes", 7, &[1])
        .with("toy.no", 7, &[0])
        .with("toy.u64", 10, &u64::MAX.to_le_bytes())
        .with("toy.i64", 11, &i64::MIN.to_le_bytes())
        .with("toy.f64", 12, &(-1e300f64).to_le_bytes())
        .with("toy.raw", 8, &text(b"\xff\xfe"))
        .with("tokenizer.ggml.tokens", 9, &array(8, 4, &tokens))
        .with("tokenizer.ggml.scores", 9, &array(6, 2, &[1.5f32.to_le_bytes(), (-2f32).to_le_bytes()].concat()))
        .with("toy.none", 9, &array(5, 0, &[]))
        .holding("token_embd.weight", &[256, 2], 12, 0, 0)
        .holding("blk.0.norm", &[3], 0, 288, 0)
        .holding("empty", &[0, 5], 0, 320, 0)
        .holding("one", &[], 1, 320, 322)
}

#[test]
fn gr1_every_value_and_every_tensor_comes_back_as_it_was_written() {
    let raw = whole().file();
    let file = read(&raw).unwrap();
    assert_eq!((file.version, file.alignment, file.pairs.len(), file.tensors.len()), (3, 32, 17, 4));
    assert_eq!(file.text("general.architecture"), Some("toy"));
    let numbers = [
        ("u8", Kind::U8, Number::Whole(200)),
        ("i8", Kind::I8, Number::Whole(-56)),
        ("u16", Kind::U16, Number::Whole(60_000)),
        ("i16", Kind::I16, Number::Whole(-2)),
        ("u32", Kind::U32, Number::Whole(i128::from(u32::MAX))),
        ("i32", Kind::I32, Number::Whole(-3)),
        ("f32", Kind::F32, Number::Real(0.5)),
        ("yes", Kind::Bool, Number::Truth(true)),
        ("no", Kind::Bool, Number::Truth(false)),
        ("u64", Kind::U64, Number::Whole(i128::from(u64::MAX))),
        ("i64", Kind::I64, Number::Whole(i128::from(i64::MIN))),
        ("f64", Kind::F64, Number::Real(-1e300)),
    ];
    for (name, kind, number) in numbers {
        assert_eq!(file.get(&format!("toy.{name}")), Some(&Value::One(kind, number)), "{name}");
    }
    assert_eq!((file.whole("toy.u64"), file.whole("toy.i32"), file.whole("toy.f32")), (Some(u64::MAX), None, None));
    assert_eq!((file.real("toy.f64"), file.truth("toy.yes"), file.text("toy.raw")), (Some(-1e300), Some(true), None));
    assert_eq!(file.get("toy.raw"), Some(&Value::Text(b"\xff\xfe".to_vec())), "bytes that are not text are kept");
    let tokens = file.texts("tokenizer.ggml.tokens").unwrap();
    assert_eq!(tokens.iter().collect::<Vec<_>>(), [&b"a"[..], b"", b"\xe2\x96", "\u{e9}t\u{e9}".as_bytes()]);
    assert_eq!((tokens.len(), tokens.get(4)), (4, None));
    let scores = file.numbers("tokenizer.ggml.scores").unwrap();
    assert_eq!((scores.kind(), scores.len()), (Kind::F32, 2));
    assert_eq!(scores.iter().collect::<Vec<_>>(), [Number::Real(1.5), Number::Real(-2.0)]);
    assert!(file.numbers("toy.none").unwrap().is_empty() && file.get("toy.nothing").is_none());

    let start = whole().header().len().next_multiple_of(32) as u64;
    assert_eq!(file.data, start);
    let seen: Vec<_> = file.tensors.iter().map(|t| (t.name.as_str(), t.dims, t.layout.name, t.at - start, t.bytes)).collect();
    assert_eq!(seen, [
        ("token_embd.weight", [256, 2, 1, 1], "Q4_K", 0, 288),
        ("blk.0.norm", [3, 1, 1, 1], "F32", 288, 12),
        ("empty", [0, 5, 1, 1], "F32", 320, 0),
        ("one", [1, 1, 1, 1], "F16", 320, 2),
    ]);
    assert_eq!(file.tensor("one").unwrap().at + 2, raw.len() as u64);
    // Another alignment places everything; version 2 reads the same.
    for more in [0, 32] {
        let mut wide = whole().with("general.alignment", 4, &64u32.to_le_bytes()).with("more", 8, &text(&vec![b' '; more]));
        wide.alignment = 64;
        wide.version = 2;
        wide.tensors = vec![tensor("a", &[1], 0, 0), tensor("b", &[1], 0, 64)];
        wide.data = 68;
        let file = read(&wide.file()).unwrap();
        assert_eq!((file.version, file.alignment, file.data % 64, file.tensors[1].at - file.data), (2, 64, 0, 64));
    }
}

#[test]
fn gr2_each_reason_has_a_file_that_earns_it() {
    let toy = || Made::new().holding("a", &[32], 0, 0, 128);
    let changed = |at: usize, with: &[u8]| {
        let mut raw = toy().file();
        raw[at..at + with.len()].copy_from_slice(with);
        raw
    };
    let long = "k".repeat(65_536);
    let cases: Vec<(Reason, Vec<u8>)> = vec![
        (Reason::BadMagic, changed(0, b"GGML")),
        (Reason::UnsupportedVersion, changed(4, &1u32.to_le_bytes())),
        (Reason::UnsupportedVersion, changed(4, &4u32.to_le_bytes())),
        // The other byte order.
        (Reason::UnsupportedVersion, changed(4, &3u32.to_be_bytes())),
        (Reason::TooManyTensors, changed(8, &((1u64 << 17) + 1).to_le_bytes())),
        (Reason::TooManyPairs, changed(16, &((1u64 << 16) + 1).to_le_bytes())),
        (Reason::NameTooLong, toy().with(&long, 0, &[1]).file()),
        (Reason::NameTooLong, Made::new().holding(&"n".repeat(64), &[1], 0, 0, 4).file()),
        (Reason::ArrayTooLong, toy().with("k", 9, &array(0, (1 << 24) + 1, &[])).file()),
        // Two arrays, each within the bound, together over it.
        (Reason::ArrayTooLong, toy().with("j", 9, &array(0, 1 << 23, &vec![0; 1 << 23]))
            .with("k", 9, &array(0, (1 << 23) + 1, &[])).file()),
        (Reason::NestedArray, toy().with("k", 9, &array(9, 1, &array(0, 1, &[1]))).file()),
        (Reason::UnknownValueType, toy().with("k", 13, &[0; 8]).file()),
        (Reason::UnknownValueType, toy().with("k", 9, &array(13, 1, &[0; 8])).file()),
        (Reason::EmptyKey, toy().with("", 0, &[1]).file()),
        (Reason::DuplicateKey, toy().with("k", 0, &[1]).with("k", 0, &[1]).file()),
        (Reason::BadAlignment, toy().with("general.alignment", 4, &0u32.to_le_bytes()).file()),
        (Reason::BadAlignment, toy().with("general.alignment", 4, &48u32.to_le_bytes()).file()),
        (Reason::BadAlignment, toy().with("general.alignment", 10, &32u64.to_le_bytes()).file()),
        (Reason::BadDimensions, Made::new().holding("a", &[1; 5], 0, 0, 4).file()),
        (Reason::BadDimensions, Made::new().holding("a", &[1 << 32, 1 << 32], 0, 0, 4).file()),
        (Reason::BadDimensions, Made::new().holding("a", &[1 << 63], 0, 0, 4).file()),
        // Its bytes could be counted, its elements not by ggml.
        (Reason::BadDimensions, Made::new().holding("a", &[1 << 63], 24, 0, 4).file()),
        // Empty by one dimension, and asking for more than can be counted by the others.
        (Reason::BadDimensions, Made::new().holding("a", &[0, 1 << 32, 1 << 32], 0, 0, 4).file()),
        // Counted, but not in bytes.
        (Reason::BadDimensions, Made::new().holding("a", &[1 << 62], 27, 0, 4).file()),
        (Reason::UnknownTensorType, Made::new().holding("a", &[1], 4, 0, 4).file()),
        (Reason::UnknownTensorType, Made::new().holding("a", &[1], 44, 0, 4).file()),
        (Reason::PartialBlock, Made::new().holding("a", &[33], 2, 0, 64).file()),
        (Reason::MisalignedOffset, Made::new().holding("a", &[1], 0, 4, 8).file()),
        (Reason::MisplacedTensor, Made::new().holding("a", &[1], 0, 32, 36).file()),
        // On top of the one before it.
        (Reason::MisplacedTensor, toy().holding("b", &[32], 0, 0, 128).file()),
        (Reason::DuplicateTensor, toy().holding("a", &[32], 0, 128, 256).file()),
        (Reason::PastEndOfFile, { let mut raw = toy().file(); raw.pop(); raw }),
        (Reason::PastEndOfFile, Made::new().holding("a", &[1 << 40], 0, 0, 4).file()),
        (Reason::Truncated, toy().header()[..40].to_vec()),
        (Reason::Truncated, Vec::new()),
        (Reason::Truncated, toy().with("k", 8, &u64::MAX.to_le_bytes()).file()),
        (Reason::BadText, { let mut raw = toy().file(); raw[32] = 0xff; raw }),
    ];
    for (at, (reason, raw)) in cases.iter().enumerate() {
        assert_eq!(read(raw).err(), Some(*reason), "case {at}");
    }
    let mut earned: HashSet<Reason> = cases.iter().map(|(reason, _)| *reason).collect();
    // GR3 and GR5 earn these.
    earned.extend([Reason::HeaderTooLong, Reason::NotAFile, Reason::Unreadable]);
    assert_eq!(earned, HashSet::from(Reason::ALL));
    assert_eq!(Reason::ALL.iter().map(|reason| reason.name()).collect::<HashSet<_>>().len(), Reason::ALL.len());
    // One tensor of each type, one block of it: its size is the layout's.
    for layout in LAYOUTS {
        let file = read(&Made::new().holding("a", &[layout.block], layout.id, 0, layout.bytes as usize).file()).unwrap();
        assert_eq!((file.tensors[0].layout, file.tensors[0].bytes), (layout, layout.bytes), "{}", layout.name);
    }
}

/// A source with no end, and how much was read past its first bytes.
struct Endless<'a>(&'a [u8], u64);

impl std::io::Read for Endless<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let given = std::io::Read::read(&mut self.0, out)?;
        if given == 0 {
            out.fill(0);
            self.1 += out.len() as u64;
            assert!(self.1 < 1 << 28, "read without end");
            return Ok(out.len());
        }
        Ok(given)
    }
}

#[test]
fn gr3_a_length_is_never_believed() {
    // A terabyte announced, in a file said to have it: refused before a byte of it is read.
    let raw = Made::new().with("k", 8, &(1u64 << 40).to_le_bytes()).header();
    let mut source = Endless(&raw, 0);
    assert_eq!(Gguf::read(&mut source, 1 << 41).unwrap_err().reason, Reason::HeaderTooLong);
    assert_eq!(source.1, 0);
    // A byte past the size that was said is never read.
    let raw = Made::new().with("k", 8, &text(b"words")).header();
    assert_eq!(Gguf::read(&raw[..], raw.len() as u64 - 1).unwrap_err().reason, Reason::Truncated);
    assert!(Gguf::read(&raw[..], raw.len() as u64).is_ok());
    // In the bounds, but the file ends: what is there is all that is taken.
    let raw = Made::new().with("k", 8, &(200u64 << 20).to_le_bytes()).header();
    assert_eq!(Gguf::read(&raw[..], 1 << 41).unwrap_err().reason, Reason::Truncated);
    let raw = Made::new().with("k", 9, &array(8, 1 << 24, &[])).header();
    assert_eq!(read(&raw).unwrap_err(), Reason::Truncated);
}

#[test]
fn gr4_a_damaged_file_is_refused_or_sound() {
    let whole = whole().file();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut draw = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % below as u64) as usize
    };
    let odd: [u64; 8] = [0, 1, 31, 1 << 31, 1 << 32, 1 << 62, 1 << 63, u64::MAX];
    let (mut refused, mut sound) = (HashSet::new(), 0);
    for turn in 0..300_000 {
        let mut raw = whole.clone();
        if turn < whole.len() {
            raw.truncate(turn);
        } else {
            for _ in 0..=draw(3) {
                let at = draw(raw.len() - 8);
                match draw(3) {
                    0 => raw[at] ^= 1 << draw(8),
                    1 => raw[at] = draw(256) as u8,
                    _ => raw[at..at + 8].copy_from_slice(&odd[draw(8)].to_le_bytes()),
                }
            }
        }
        match read(&raw) {
            Err(reason) => {
                refused.insert(reason);
            }
            Ok(file) => {
                sound += 1;
                let mut end = file.data;
                for tensor in &file.tensors {
                    assert!(tensor.at >= end && tensor.at % file.alignment == 0 && tensor.dims[0] % tensor.layout.block == 0);
                    end = tensor.at + tensor.bytes;
                    assert_eq!(tensor.bytes, tensor.dims.iter().product::<u64>() / tensor.layout.block * tensor.layout.bytes);
                }
                assert!(end <= raw.len() as u64);
            }
        }
    }
    assert!(sound > 1000 && refused.len() >= 15, "{sound} sound, {refused:?}");
}

#[test]
fn gr5_only_a_regular_file_is_opened() {
    let place = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("gr5-{}", std::process::id()));
    std::fs::create_dir_all(&place).unwrap();
    let (file, link, pipe) = (place.join("a.gguf"), place.join("link.gguf"), place.join("pipe.gguf"));
    std::fs::write(&file, whole().file()).unwrap();
    assert_eq!(Gguf::open(&file).unwrap(), read(&whole().file()).unwrap());
    std::os::unix::fs::symlink(&file, &link).unwrap();
    assert!(std::process::Command::new("mkfifo").arg(&pipe).status().unwrap().success());
    let (say, heard) = std::sync::mpsc::channel();
    let asked = [link, pipe, place.clone(), place.join("none")];
    std::thread::spawn(move || {
        let _ = say.send(asked.map(|path| Gguf::open(&path).map(|_| ()).map_err(|why| why.reason)));
    });
    let said = heard.recv_timeout(std::time::Duration::from_secs(5)).expect("a pipe is waited for");
    assert_eq!(said, [Err(Reason::NotAFile), Err(Reason::NotAFile), Err(Reason::NotAFile), Err(Reason::Unreadable)]);
    std::fs::remove_dir_all(&place).unwrap();
}
