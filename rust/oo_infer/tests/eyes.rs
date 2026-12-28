//! Contracts of what our own eyes are given, and of the files they come from.
//!
//!  * EY1 -- a picture of each kind is read as Pillow reads it: the way up it was taken, what lets light through on white.
//!  * EY2 -- brought to another size, it is what Pillow makes of it, to the last bit.
//!  * EY3 -- what is no picture, is cut short, damaged, or says a size it must not have is refused, and soon.
//!  * EY4 -- whatever its shape, what is seen of a picture stays within what the file allows, and each side is whole.
//!  * EY5 -- eyes of another kind, or a file that lacks a part, has one too many or says what is not known here, are refused.
//!  * EY6 -- a model without places for what is seen refuses it, as it does what has no room or no shape; nothing is read of it.
//!
//! What the eyes see is compared with libmtmd in `oo_llama` (AN11), and a conversation in `oo_engine` (TK8).
use std::time::Instant;

use oo_infer::eyes::Eyes;
use oo_infer::picture::Picture;
use oo_infer::writer::{Want, Writer};

mod made;
#[path = "made/small.rs"]
mod small;
use made::{far, ggml, on};

fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len()).step_by(2).map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap()).collect()
}

/// Its name, the file, and what is due of it.
fn told() -> Vec<(&'static str, Vec<u8>, Picture)> {
    include_str!("made/pictures.txt").lines().map(|line| {
        let parts: Vec<&'static str> = line.split(' ').collect();
        (parts[0], bytes(parts[1]), Picture { wide: parts[2].parse().unwrap(), high: parts[3].parse().unwrap(), points: bytes(parts[4]) })
    }).collect()
}

fn gap(one: &Picture, two: &Picture) -> u8 {
    assert_eq!((one.wide, one.high, one.points.len()), (two.wide, two.high, two.points.len()));
    one.points.iter().zip(&two.points).map(|(one, two)| one.abs_diff(*two)).max().unwrap()
}

#[test]
fn ey1_a_picture_is_read_as_it_was_taken() {
    let all: Vec<_> = told().into_iter().filter(|(name, ..)| !name.starts_with("sized")).collect();
    assert_eq!(all.len(), 10);
    for (name, file, due) in all {
        let seen = Picture::read(&file, 1 << 30).unwrap_or_else(|why| panic!("{name}: {why}"));
        // Two readers of a JPEG round in their own way.
        let most = if name.starts_with("jpeg") { 3 } else { 0 };
        // What Pillow puts on white it rounds twice.
        let most = if name.ends_with("clear") { 1 } else { most };
        assert!(gap(&seen, &due) <= most, "{name}: {}", gap(&seen, &due));
        assert!(seen.mark() == Picture::read(&file, 1 << 30).unwrap().mark() && seen.mark().len() == 32);
    }
    let (one, turned) = (told().remove(8), told().remove(9));
    assert!((one.2.wide, one.2.high) == (turned.2.high, turned.2.wide) && one.2.mark() != turned.2.mark());
}

#[test]
fn ey2_another_size_is_what_pillow_makes_of_it() {
    let all: Vec<_> = told().into_iter().filter(|(name, ..)| name.starts_with("sized")).collect();
    assert_eq!(all.len(), 5);
    for (name, file, due) in all {
        assert_eq!(gap(&Picture::read(&file, 1 << 30).unwrap().sized(due.wide, due.high), &due), 0, "{name}");
    }
}

#[test]
fn ey3_what_is_no_picture_is_refused() {
    let starts = Instant::now();
    for bytes in [&b""[..], b"GGUF", b"%PDF-1.7", b"<svg xmlns='http://www.w3.org/2000/svg'/>", b"II*\0\x08\0\0\0", b"\0\0\0\x20ftypavif", b"P6 1 1 255 abc", b"#?RADIANCE\n"] {
        assert!(Picture::read(bytes, 1 << 30).err().is_some_and(|why| why.0.contains("a PNG, a JPEG")), "{bytes:?}");
    }
    for (name, file, _) in told() {
        for cut in [9, file.len() / 3, file.len() / 2] {
            drop(Picture::read(&file[..cut.min(file.len())], 1 << 30));
        }
        // Damaged anywhere, it is refused or read: it never brings anything down.
        for at in 0..file.len().min(400) {
            for by in [0x01, 0x80, 0xff] {
                let mut file = file.clone();
                file[at] ^= by;
                if let Ok(seen) = Picture::read(&file, 1 << 30) {
                    assert_eq!(seen.points.len() as u64, 3 * u64::from(seen.wide) * u64::from(seen.high), "{name}");
                }
            }
        }
    }
    // A size is refused before a point is unfolded: too long, too large in all, or none.
    let good = small::picture(40, 30, [1, 2, 3]);
    for (wide, high) in [(1 << 20, 30), (40, (1 << 15) + 1), (30_000, 30_000), (0, 30), (40, 0)] {
        let file = [&good[..18], &u32::to_le_bytes(wide), &u32::to_le_bytes(high), &good[26..]].concat();
        assert!(Picture::read(&file, 1 << 30).err().is_some_and(|why| why.0.contains("points") || wide * high == 0 || wide == 1 << 20), "{wide} by {high}");
    }
    assert!(Picture::read(&good, 1 << 30).is_ok());
    // Nor does one unfold into more memory than may be taken.
    let takes = 40 * 30 * 10;
    assert!(Picture::read(&good, takes).is_ok() && Picture::read(&good, takes / 2).err().is_some_and(|why| why.0.contains("may be taken")));
    assert!(starts.elapsed().as_secs() < 20, "{:?}", starts.elapsed());
}

fn eyes(change: impl FnOnce(&mut made::Made, &mut made::Tensors)) -> Option<Result<Eyes, String>> {
    let ggml = ggml()?;
    let (mut made, mut tensors) = small::eyes_of("qwen3vl_merger", small::WIDTH);
    change(&mut made, &mut tensors);
    let path = made.model(&tensors, |_| 0);
    let eyes = Eyes::open(ggml, &path, None).map_err(|why| why.0);
    std::fs::remove_file(path).unwrap();
    Some(eyes)
}

#[test]
fn ey4_what_is_seen_stays_within_bounds() {
    let Some(eyes) = eyes(|_, _| ()) else { return };
    let eyes = eyes.unwrap();
    for (wide, high) in [(1, 1), (1, 3000), (3000, 1), (32, 32), (48, 80), (1500, 1400), (4000, 1100), (2, 32768), (32768, 40)] {
        let seen = eyes.sight(&Picture { wide, high, points: vec![9; 3 * (wide * high) as usize] }).unwrap();
        assert!((8..=46 * 46).contains(&seen.room()) && seen.wide > 0 && seen.high > 0, "{wide} by {high}: {} by {}", seen.wide, seen.high);
        assert_eq!(seen.places(), seen.wide.max(seen.high));
    }
    for (wide, high, count) in [(0, 0, 0), (4, 4, 47), (4, 4, 49), (0, 4, 0)] {
        assert!(eyes.sight(&Picture { wide, high, points: vec![0; count] }).is_err(), "{wide} by {high}");
    }
    // The file's own bounds are heeded, never past ours.
    let small = self::eyes(|made, _| *made = std::mem::replace(made, made::Made::new()).with("clip.vision.image_max_pixels", 4, &(12u32 * 1024).to_le_bytes())).unwrap().unwrap();
    let large = Picture { wide: 900, high: 700, points: vec![9; 3 * 900 * 700] };
    assert!(small.sight(&large).unwrap().room() <= 12 && eyes.sight(&large).unwrap().room() > 500);
    // One that would take more memory than may be taken is refused before it is begun.
    assert!(eyes.look(&eyes.sight(&large).unwrap(), oo_infer::parts::Means { threads: 1, bytes: 1 << 16 }).is_err());
}

#[test]
fn ey5_other_eyes_are_refused() {
    let Some(good) = eyes(|_, _| ()) else { return };
    good.unwrap();
    let with = |key: &'static str, kind: u32, value: Vec<u8>| eyes(move |made, _| {
        made.pairs.retain(|pair| !pair.windows(key.len()).any(|at| at == key.as_bytes()));
        *made = std::mem::replace(made, made::Made::new()).with(key, kind, &value);
    }).unwrap().err().unwrap_or_else(|| panic!("taken: {key}"));
    let (whole, text) = (|one: u32| one.to_le_bytes().to_vec(), |one: &str| made::text(one.as_bytes()));
    for (key, kind, value, why) in [
        ("clip.projector_type", 8, text("gemma3"), "gemma3"), ("clip.use_gelu", 7, vec![0], "not in the way"), ("clip.use_silu", 7, vec![1], "not in the way"),
        ("clip.has_audio_encoder", 7, vec![1], "not in the way"), ("clip.has_vision_encoder", 7, vec![0], "not in the way"), ("clip.vision.spatial_merge_size", 4, whole(3), "four by four"),
        ("clip.vision.is_deepstack_layers", 9, made::array(7, 1, &[1]), "more than one vector"), ("clip.vision.window_size", 4, whole(8), "window_size"),
        ("clip.vision.attention.head_count", 4, whole(3), "3 heads"), ("clip.vision.attention.head_count", 4, whole(0), "head_count"), ("clip.vision.attention.head_count", 4, whole(8), "8 heads"),
        ("clip.vision.image_size", 4, whole(48), "position_embd"), ("clip.vision.patch_size", 4, whole(8), "patch_embd"), ("clip.vision.patch_size", 4, whole(65), "patch_size"), ("clip.vision.projection_dim", 4, whole(9), "mm.2"),
        ("clip.vision.image_std", 9, made::array(6, 3, &[0; 12]), "does not vary"), ("clip.vision.image_std", 9, made::array(6, 2, &[1; 8]), "no colour"), ("clip.vision.block_count", 4, whole(2), "v.blk.1"),
        ("clip.vision.attention.layer_norm_epsilon", 6, f32::NAN.to_le_bytes().to_vec(), "layer_norm_epsilon"),
    ] {
        let said = with(key, kind, value);
        assert!(said.contains(why), "{key}: {said}");
    }
    let lost = eyes(|_, tensors| tensors.retain(|(name, ..)| name != "v.post_ln.bias")).unwrap().err().unwrap();
    let more = eyes(|_, tensors| tensors.push(("v.deepstack.0.norm.weight".into(), 4, vec![0.0; 4]))).unwrap().err().unwrap();
    assert!(lost.contains("no v.post_ln.bias") && more.contains("no use here"), "{lost} {more}");
}

#[test]
fn ey6_what_has_no_place_is_refused() {
    let Some(ggml) = ggml() else { return };
    let open = |family: &str| {
        let path = small::file(family);
        let model = Writer::open(ggml, &path).unwrap();
        std::fs::remove_file(path).unwrap();
        model
    };
    let seen: Vec<f32> = (0..small::WIDTH * 12).map(|at| (at as f32 * 0.7).sin()).collect();
    let blind = open("qwen3");
    assert!(blind.sizes.parts.is_none());
    assert!(blind.session(40, on(1)).unwrap().see(&seen, 4).err().is_some_and(|why| why.0.contains("no places")));
    let model = open("qwen35");
    let mut session = model.session(20, on(1)).unwrap();
    session.read(&[1, 2, 3], Want::Last).unwrap();
    for (vectors, wide) in [(&seen[..], 0), (&seen, 5), (&seen, 13), (&seen[1..], 4), (&[], 1), (&seen.repeat(2), 4)] {
        assert!(session.see(vectors, wide).is_err() && (session.len(), session.place()) == (3, 3), "{} by {wide}", vectors.len());
    }
    // How it lies among the words is what is told of it, not only what it holds.
    let after = |wide: usize| {
        let mut session = model.session(20, on(1)).unwrap();
        session.read(&[1, 2, 3], Want::Last).unwrap();
        session.see(&seen, wide).unwrap();
        assert_eq!((session.len(), session.place()), (15, 3 + wide.max(12 / wide)));
        let saved = session.save().unwrap();
        let next = session.read(&[4, 5], Want::Last).unwrap();
        let mut again = model.session(20, on(1)).unwrap();
        again.restore_at(&saved, 15, 3 + wide.max(12 / wide)).unwrap();
        assert_eq!(far(&again.read(&[4, 5], Want::Last).unwrap(), &next), 0.0);
        assert!(again.restore_at(&saved, 15, 16).is_err() && again.restore_at(&saved, 15, 0).is_err() && again.is_empty());
        next
    };
    let (four, three, six) = (after(4), after(3), after(6));
    assert!(far(&four, &three) > 1e-5 && far(&four, &six) > 1e-5, "{} {}", far(&four, &three), far(&four, &six));
    assert_eq!(session.keep(2), 0);
}
