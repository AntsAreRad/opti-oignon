//! Contracts of what goes out.
//!
//!  * FL1 -- however the bytes are cut, the text is the whole one, and no piece holds a half letter.
//!  * FL2 -- an ending is never seen, not even its start, however it is cut; what only looked like one is.
//!  * FL3 -- a control word is told from a text that spells it, and what was held comes before it.
use oo_engine::flow::{Flow, Piece};

fn all(bytes: &[u8], size: usize, stops: &[&str]) -> (String, bool, Vec<String>) {
    let mut flow = Flow::new(stops.iter().map(|stop| stop.to_string()).collect());
    let mut pieces: Vec<Piece> = bytes.chunks(size).filter_map(|some| flow.letters(some)).collect();
    pieces.extend(flow.close());
    let texts: Vec<String> = pieces.into_iter().map(|piece| match piece {
        Piece::Text(text) => text,
        Piece::Mark(name) => panic!("{name}"),
    }).collect();
    (texts.concat(), flow.ended, texts)
}

#[test]
fn fl1_whole_letters_however_they_are_cut() {
    let text = "h\u{e9} \u{1f600}\u{4f60}a\u{301}!";
    for size in 1..9 {
        let (whole, ended, pieces) = all(text.as_bytes(), size, &[]);
        assert!(whole == text && !ended && !pieces.iter().any(|piece| piece.is_empty() || piece.contains('\u{fffd}')), "{size}: {pieces:?}");
        // Bytes that are no letters are shown as such, and take nothing with them.
        assert_eq!(all(b"a\xffb\xe2\x82c\xf0\x9f", size, &[]).0, "a\u{fffd}b\u{fffd}c\u{fffd}", "{size}");
    }
}

#[test]
fn fl2_an_ending_is_never_seen() {
    let stops = ["</s>", "\n\nUser:", "\u{e9}\u{e9}"];
    for size in 1..12 {
        for (text, seen) in [("one</s>two", "one"), ("a\n\nUser: b</s>", "a"), ("caf\u{e9}\u{e9}", "caf"), ("</s>", "")] {
            assert_eq!(all(text.as_bytes(), size, &stops).0, seen, "{text:?} by {size}");
            assert!(all(text.as_bytes(), size, &stops).1);
        }
        for text in ["a </s", "\n\nUse it", "caf\u{e9}", "<<</</s", "\n\n\nUser"] {
            assert_eq!((all(text.as_bytes(), size, &stops).0.as_str(), all(text.as_bytes(), size, &stops).1), (text, false), "by {size}");
        }
    }
    let mut flow = Flow::new(vec!["STOP".into(), String::new()]);
    assert_eq!(flow.letters(b"a S"), Some(Piece::Text("a ".into())));
    assert_eq!(flow.letters(b"TO"), None);
    assert_eq!(flow.letters(b"Re"), Some(Piece::Text("STORe".into())));
    assert_eq!(flow.letters(b"xSTOPy"), Some(Piece::Text("x".into())));
    assert_eq!((flow.letters(b"more"), flow.mark("m"), flow.close()), (None, vec![], None));
}

#[test]
fn fl3_a_mark_is_no_text() {
    let mut flow = Flow::new(vec!["<call>!".into()]);
    assert_eq!(flow.letters(b"ok <call>"), Some(Piece::Text("ok ".into())));
    assert_eq!(flow.mark("<call>"), vec![Piece::Text("<call>".into()), Piece::Mark("<call>".into())]);
    // It is no part of an ending spelled in letters.
    assert_eq!(flow.letters(b"!"), Some(Piece::Text("!".into())));
    assert_eq!(flow.mark("m"), vec![Piece::Mark("m".into())]);
}
