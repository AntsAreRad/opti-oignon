//! Contracts of the choice of a word.
//!
//!  * PK1 -- with no warmth it is the most awaited, the first of two alike, whatever the seed.
//!  * PK2 -- each setting leaves the words the usual rule leaves, seen by drawing many times.
//!  * PK3 -- the draw follows the chances, and one seed gives one text.
//!  * PK4 -- what was said lately weighs less, and only that; what may not be said never is.
//!  * PK5 -- numbers and settings that are none stop nothing: there is no word, or a sane setting.
//!  * PK9 -- how sure the model was is what an exact count says, for a vocabulary of a real size.
//!  * PK10 -- where few words hold most of the chances, only they are drawn.
use std::collections::BTreeMap;

use oo_engine::pick::{Picker, Taste};

const AWAITED: [f32; 5] = [2.0, 1.0, 3.0, 0.0, -1.0];

fn drawn(taste: Taste, awaited: &[f32], times: usize) -> BTreeMap<u32, usize> {
    let mut picker = Picker::new(taste);
    let mut out = BTreeMap::new();
    (0..times).for_each(|_| *out.entry(picker.pick(awaited, &[], None).unwrap().word).or_default() += 1);
    out
}

#[test]
fn pk1_no_warmth_is_no_draw() {
    for seed in 0..50 {
        let mut picker = Picker::new(Taste { seed, best: 1, near: 0.5, ..Taste::default() });
        assert_eq!(picker.pick(&AWAITED, &[], None).unwrap().word, 2);
        assert_eq!(picker.pick(&[1.0, 5.0, 5.0, 5.0], &[], None).unwrap().word, 1);
    }
    let sure = Picker::new(Taste::default()).pick(&AWAITED, &[], None).unwrap().sure;
    let whole: f32 = AWAITED.iter().map(|one| one.exp()).sum();
    assert!((sure - 3f32.exp() / whole).abs() < 1e-6, "{sure}");
}

#[test]
fn pk2_each_setting_leaves_what_it_should() {
    let warm = Taste { warmth: 5.0, ..Taste::default() };
    // The chances are 0.234, 0.086, 0.636, 0.032, 0.012.
    for (taste, left) in [
        (warm.clone(), vec![0, 1, 2, 3, 4]), (Taste { best: 2, ..warm.clone() }, vec![0, 2]), (Taste { best: 9, ..warm.clone() }, vec![0, 1, 2, 3, 4]),
        (Taste { most: 0.6, ..warm.clone() }, vec![2]), (Taste { most: 0.65, ..warm.clone() }, vec![0, 2]), (Taste { most: 0.9, ..warm.clone() }, vec![0, 1, 2]),
        (Taste { most: 0.0, ..warm.clone() }, vec![2]), (Taste { near: 0.3, ..warm.clone() }, vec![0, 2]), (Taste { near: 0.04, ..warm.clone() }, vec![0, 1, 2, 3]),
        (Taste { near: 1.0, ..warm.clone() }, vec![2]), (Taste { best: 4, most: 0.95, near: 0.2, ..warm.clone() }, vec![0, 2]),
    ] {
        assert_eq!(drawn(taste.clone(), &AWAITED, 3000).into_keys().collect::<Vec<_>>(), left, "{taste:?}");
    }
}

#[test]
fn pk3_the_draw_follows_the_chances() {
    for warmth in [0.5f32, 1.0, 2.0] {
        let shares: Vec<f32> = AWAITED.iter().map(|one| (one / warmth).exp()).collect();
        let whole: f32 = shares.iter().sum();
        let seen = drawn(Taste { warmth, seed: 11, ..Taste::default() }, &AWAITED, 100_000);
        for (word, share) in shares.iter().enumerate() {
            let part = *seen.get(&(word as u32)).unwrap_or(&0) as f32 / 1e5;
            assert!((part - share / whole).abs() < 0.007, "{warmth} {word}: {part} for {}", share / whole);
        }
    }
    let text = |seed: u64| {
        let mut picker = Picker::new(Taste { warmth: 1.0, seed, ..Taste::default() });
        (0..60).map(|_| picker.pick(&AWAITED, &[], None).unwrap().word).collect::<Vec<_>>()
    };
    assert!(text(3) == text(3) && text(3) != text(4) && text(0) != text(1));
}

#[test]
fn pk4_what_was_said_weighs_less() {
    let word = |taste: Taste, before: &[u32], awaited: &[f32]| Picker::new(taste).pick(awaited, before, None).unwrap().word;
    let of = Taste::default;
    assert_eq!(word(Taste { repeat: 1.6, ..of() }, &[2], &AWAITED), 0);
    assert_eq!(word(Taste { repeat: 1.4, ..of() }, &[2], &AWAITED), 2);
    // Below zero, less is further down.
    assert_eq!(word(Taste { repeat: 1.5, ..of() }, &[0], &[-1.0, -1.2]), 1);
    assert_eq!(word(Taste { present: 1.5, ..of() }, &[2, 2, 2], &AWAITED), 0);
    assert_eq!(word(Taste { present: 0.9, ..of() }, &[2, 2, 2], &AWAITED), 2);
    assert_eq!(word(Taste { often: 0.4, ..of() }, &[2, 2, 2], &AWAITED), 0);
    assert_eq!(word(Taste { often: 0.4, ..of() }, &[2, 2], &AWAITED), 2);
    // Too long ago.
    assert_eq!(word(Taste { present: 9.0, looks: 3, ..of() }, &[2, 1, 1, 1], &AWAITED), 2);
    assert_eq!(word(Taste { present: 9.0, looks: 4, ..of() }, &[2, 1, 1, 1], &AWAITED), 0);
    let mut picker = Picker::new(Taste { warmth: 3.0, ..of() });
    assert!((0..500).all(|_| picker.pick(&AWAITED, &[], Some(&mut |word| word == 3 || word == 4)).is_some_and(|picked| picked.word > 2)));
    assert_eq!(picker.pick(&AWAITED, &[], Some(&mut |_| false)), None);
}

#[test]
fn pk5_what_is_no_number_stops_nothing() {
    let mut picker = Picker::new(Taste { warmth: f32::NAN, best: usize::MAX, most: f32::NAN, near: f32::INFINITY, repeat: 0.0, present: f32::NAN, often: f32::NEG_INFINITY, looks: usize::MAX, seed: 1 });
    assert_eq!(picker.pick(&[f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY], &[1, 2, 77], None).unwrap().word, 1);
    for none in [&[][..], &[f32::NAN], &[f32::NEG_INFINITY; 3]] {
        assert_eq!(picker.pick(none, &[], None), None);
    }
}

#[test]
fn pk9_how_sure_it_was_is_what_an_exact_count_says() {
    // A vocabulary of a real size, from flat to steep, and what is no number among the others.
    let mut state = 11u64;
    let mut draw = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    for wide in [0.0, 0.3, 4.0, 30.0, 400.0] {
        let mut awaited: Vec<f32> = (0..50_021).map(|_| (draw() + draw() + draw() - 1.5) * wide).collect();
        (awaited[7], awaited[33_000]) = (f32::NEG_INFINITY, wide * 2.0);
        let top = awaited.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let whole: f64 = awaited.iter().filter(|one| one.is_finite()).map(|one| f64::from(one - top).exp()).sum();
        for warmth in [0.0, 1.0] {
            let picked = Picker::new(Taste { warmth, seed: 5, ..Taste::default() }).pick(&awaited, &[], None).unwrap();
            let exact = f64::from(awaited[picked.word as usize] - top).exp() / whole;
            assert!((f64::from(picked.sure) - exact).abs() <= exact * 1e-5, "{wide} {warmth}: {} {exact}", picked.sure);
            assert!(warmth > 0.0 || picked.word == awaited.iter().position(|one| *one == top).unwrap() as u32);
        }
    }
}

#[test]
fn pk10_few_words_are_ordered_and_the_draw_is_the_same() {
    // Most of the chances are in a few words, among many: the draw must fall where the whole list in order says.
    let awaited: Vec<f32> = (0..20_000u32).map(|word| if word % 199 == 3 { 9.0 - (word / 199) as f32 * 0.07 } else { -6.0 }).collect();
    let mut order: Vec<u32> = (0..20_000).collect();
    order.sort_by(|one, two| awaited[*two as usize].total_cmp(&awaited[*one as usize]).then(one.cmp(two)));
    let whole: f64 = awaited.iter().map(|one| f64::from(*one).exp()).sum();
    let mut sum = 0.0;
    let count = 1 + order.iter().position(|word| { sum += f64::from(awaited[*word as usize]).exp() / whole; sum >= 0.9 }).unwrap();
    let mut picker = Picker::new(Taste { warmth: 1.0, most: 0.9, seed: 3, ..Taste::default() });
    let drawn: std::collections::HashSet<u32> = (0..20_000).map(|_| picker.pick(&awaited, &[], None).unwrap().word).collect();
    assert!(drawn.iter().all(|word| order[..count].contains(word)) && drawn.len() + 3 > count, "{} of {count}", drawn.len());
}
