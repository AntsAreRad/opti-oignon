//! What a run is doing at this moment, as rows drawn again and again under what it said: the model reading, thinking or
//! writing and how fast, the tool at work and on what, how full its thread is.

use serde_json::Value;

use crate::look::{bold, dim, ink, Colours, Ink};
use crate::show::fit;

/// How wide the gauges are, and the columns kept for what a row says on its right.
const GAUGE: usize = 10;
const MOST: usize = 110;

/// What a tool does, said of it at work; the tool's own name for one that is not known here.
pub fn doing(tool: &str) -> &str {
    match tool {
        "bash" => "runs",
        "view" => "reads",
        "create_file" => "writes the file",
        "str_replace" => "edits",
        "grep" => "searches the files for",
        "glob" => "looks for the files",
        "ls" => "lists",
        "web_search" => "searches the web for",
        "manage_memory" => "uses its memory:",
        "manage_notes" => "uses the notes:",
        "manage_skills" => "uses its skills:",
        "mycelium_search" => "searches the Mycelium for",
        "mycelium_map" => "walks the Mycelium's map:",
        "use_terminal" => "asks your window to run",
        "use_blender" => "works in Blender:",
        "todo" => "writes its list of steps",
        "task" => "hands on a subtask:",
        other => other,
    }
}

/// What a tool is for, in a few words; None for one that is not known here, which the server describes.
pub fn purpose(tool: &str) -> Option<&'static str> {
    Some(match tool {
        "bash" => "runs a command in the copy",
        "view" => "reads a file, or a part of it",
        "create_file" => "writes a whole file",
        "str_replace" => "changes one place in a file",
        "grep" => "searches the text of the files",
        "glob" => "finds files by their names",
        "ls" => "lists a folder",
        "web_search" => "searches the web",
        "manage_memory" => "reads your memory, and proposes what to add to it",
        "manage_notes" => "reads your notes, and proposes what to add to them",
        "manage_skills" => "reads the skills, and proposes new ones",
        "mycelium_search" => "searches the indexed project by meaning",
        "mycelium_map" => "walks the project's map: who uses what",
        "use_terminal" => "runs a command in the window you share, once you say yes",
        "use_blender" => "works in the Blender you share",
        "todo" => "keeps its list of steps",
        "task" => "gives a part of the work to a second agent",
        _ => return None,
    })
}

/// A count as it is read at a glance.
pub fn short(count: u64) -> String {
    match count {
        0..1000 => count.to_string(),
        1000..9950 => format!("{:.1}k", count as f64 / 1000.0),
        _ => format!("{}k", (count / 500).div_ceil(2)),
    }
}

pub fn took(seconds: u64) -> String {
    if seconds < 60 { format!("{seconds} s") } else { format!("{} min {:02} s", seconds / 60, seconds % 60) }
}

fn number(of: &Value, key: &str) -> Option<u64> {
    let value = of.get(key)?;
    value.as_u64().or_else(|| value.as_f64().filter(|one| one.is_finite() && *one >= 0.0).map(|one| one as u64))
}

fn text<'a>(of: &'a Value, key: &str) -> &'a str {
    of.get(key).and_then(Value::as_str).unwrap_or("")
}

/// One row that never takes more than its columns, whatever is put in it.
struct Row {
    left: usize,
    out: String,
    colours: Colours,
}

impl Row {
    fn new(wide: usize, colours: Colours) -> Row {
        Row { left: wide, out: String::new(), colours }
    }

    fn put(&mut self, text: &str, paint: fn(&str, Colours) -> String) -> &mut Row {
        let kept = fit(text, self.left);
        // As `fit` counts them, sign by sign: where a terminal joins several in fewer columns, the row is shorter.
        self.left -= kept.chars().map(|one| unicode_width::UnicodeWidthChar::width(one).unwrap_or(0)).sum::<usize>().min(self.left);
        if !kept.is_empty() {
            self.out.push_str(&paint(&kept, self.colours));
        }
        self
    }
}

fn as_is(text: &str, _: Colours) -> String {
    text.to_string()
}

fn sage(text: &str, colours: Colours) -> String {
    ink(text, Ink::Sage, colours)
}

fn gold(text: &str, colours: Colours) -> String {
    ink(text, Ink::Mark, colours)
}

/// A share as a line that fills, golden once it is past `warns`.
fn gauge(row: &mut Row, part: u64, whole: u64, warns: u64) {
    let filled = if whole == 0 { 0 } else { (part.min(whole) as u128 * GAUGE as u128).div_ceil(whole as u128) as usize };
    row.put(&"\u{2501}".repeat(filled), if part >= warns { gold } else { sage });
    row.put(&"\u{2500}".repeat(GAUGE - filled), dim);
}

/// The end of what is being written, on one row: its last words, a line's end as a space.
fn tail(said: &str, columns: usize) -> String {
    let row = said.split_whitespace().collect::<Vec<_>>().join(" ");
    let from = row.chars().count().saturating_sub(columns);
    let end: String = row.chars().skip(from).collect();
    // Cut at a word when it was cut.
    match end.split_once(' ') {
        Some((_, rest)) if from > 0 && !rest.is_empty() => rest.to_string(),
        _ => end,
    }
}

/// What the run does now: a row for it, one for the words being written, and one for how far everything is.
pub fn rows(status: &Value, beat: usize, seconds: u64, wide: usize, colours: Colours) -> Vec<String> {
    let wide = wide.min(MOST);
    let none = Value::Null;
    let live = status.get("live").unwrap_or(&none);
    let mark = ["\u{b7}", "\u{2022}", "\u{25cf}", "\u{2022}"][beat % 4];
    let mut first = Row::new(wide, colours);
    first.put("  ", as_is).put(mark, sage).put(" ", as_is);
    let mut second = None;
    match text(live, "doing") {
        "tool" => {
            first.put(doing(text(live, "tool")), bold).put(" ", as_is).put(text(live, "on"), as_is);
            if let Some(spent) = number(live, "seconds").filter(|spent| *spent > 0) {
                first.put(&format!("  {}", took(spent)), dim);
            }
        }
        "reading" => {
            first.put("reads", bold);
            let reading = live.get("reading").unwrap_or(&none);
            if let (Some(read), Some(of)) = (number(reading, "read"), number(reading, "of").filter(|of| *of > 0)) {
                first.put("  ", as_is);
                gauge(&mut first, read, of, u64::MAX);
                first.put(&format!("  {} of {} tokens", short(read), short(of)), dim);
            }
        }
        doing @ ("thinking" | "writing") => {
            first.put(if doing == "thinking" { "thinks" } else { "writes" }, bold);
            let written = number(live, "written").unwrap_or(0);
            match number(live, "limit").filter(|limit| *limit > 0) {
                Some(limit) => {
                    first.put("  ", as_is);
                    gauge(&mut first, written, limit, limit * 4 / 5);
                    first.put(&format!("  about {} of the {} tokens it may think", short(written), short(limit)), dim);
                }
                None => {
                    first.put(&format!("  about {} tokens", short(written)), dim);
                }
            }
            if let Some(speed) = number(live, "speed") {
                first.put(&format!(", {speed} a second"), dim);
            }
            if let Some(sure) = live.get("sure").and_then(Value::as_f64).filter(|sure| (0.0..=1.0).contains(sure)) {
                first.put(&format!(", {:.0} % sure of its words", sure * 100.0), if sure < 0.5 { gold } else { dim });
            }
            let words = tail(text(live, "said"), wide.saturating_sub(6));
            if !words.is_empty() {
                let mut row = Row::new(wide, colours);
                row.put("    ", as_is).put(&words, dim);
                second = Some(row.out);
            }
        }
        _ => {
            first.put("starts the model", bold);
        }
    }
    let mut last = Row::new(wide, colours);
    last.put("    ", as_is);
    let model = text(live, "model");
    if !model.is_empty() {
        last.put(model, dim).put("  ", as_is);
    }
    if let Some(round) = number(status, "rounds").filter(|round| *round > 0) {
        let most = number(live, "most_rounds").filter(|most| *most > 0).map(|most| format!(" of {most}")).unwrap_or_default();
        last.put(&format!("round {round}{most}  "), dim);
    }
    let context = live.get("context").unwrap_or(&none);
    if let (Some(used), Some(room)) = (number(context, "used"), number(context, "room").filter(|room| *room > 0)) {
        last.put("context ", dim);
        gauge(&mut last, used, room, number(context, "full").unwrap_or(room));
        last.put(&format!(" {} of {}", short(used), short(room)), dim);
        if let Some(times) = number(context, "compacted") {
            last.put(&format!(", compacted {times}x"), dim);
        }
        last.put("  ", as_is);
    }
    last.put(&format!("{}  Ctrl+C stops it", took(seconds)), dim);
    let mut out = vec![first.out];
    out.extend(second);
    out.push(last.out);
    out
}

/// What a run took, once it has ended, from the last that was said of it; None when nothing was.
pub fn sum(live: &Value, seconds: u64) -> Option<String> {
    let total = live.get("total")?;
    let (read, written) = (number(total, "read")?, number(total, "written")?);
    let speed = live.pointer("/last/written_speed").and_then(Value::as_f64).filter(|speed| speed.is_finite());
    let speed = speed.map(|speed| format!(" at {speed:.0} a second")).unwrap_or_default();
    Some(format!("  {}; {} tokens read, {} written{speed}", took(seconds), short(read), short(written)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn seen(status: Value, wide: usize) -> Vec<String> {
        rows(&status, 2, 62, wide, Colours::None)
    }

    #[test]
    fn lv1_what_it_does_is_said() {
        let context = json!({"used": 5000, "room": 14000, "window": 16000, "full": 11200, "compacted": 1});
        let live = json!({"doing": "tool", "tool": "web_search", "on": "rust ggml", "seconds": 3.2, "model": "m", "most_rounds": 25, "context": context});
        let told = seen(json!({"rounds": 3, "live": live}), 110);
        assert_eq!(told[0], "  \u{25cf} searches the web for rust ggml  3 s");
        assert_eq!(told[1], "    m  round 3 of 25  context \u{2501}\u{2501}\u{2501}\u{2501}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500} 5.0k of 14k, compacted 1x  1 min 02 s  Ctrl+C stops it");
        let told = seen(json!({"live": {"doing": "writing", "said": "one\ntwo", "written": 412, "speed": 38.4, "sure": 0.934}}), 110);
        assert_eq!(told[..2], ["  \u{25cf} writes  about 412 tokens, 38 a second, 93 % sure of its words", "    one two"]);
        let told = seen(json!({"live": {"doing": "thinking", "said": "", "written": 300, "limit": 600}}), 110);
        assert!(told.len() == 2 && told[0].contains("about 300 of the 600 tokens it may think"), "{told:?}");
        let told = seen(json!({"live": {"doing": "reading", "reading": {"read": 3200, "of": 9000}}}), 110);
        assert!(told[0].ends_with("3.2k of 9.0k tokens"), "{told:?}");
        assert!(seen(json!({"live": {"doing": "starting"}}), 110)[0].contains("starts the model"));
    }

    #[test]
    fn lv2_no_row_is_wider_than_the_window_nor_moves_it() {
        // The last two are signs a terminal may join in fewer columns, or not.
        let evils = ["\u{6a21}\x1b[2J\u{202e}\n", "\u{644}\u{627}", "\u{1f44d}\u{1f3fd}"].map(|one| one.repeat(60));
        for (evil, doing) in evils.iter().flat_map(|evil| ["tool", "writing", "thinking", "reading", "starting", ""].map(|doing| (evil, doing))) {
            let live = json!({"doing": doing, "tool": evil, "on": evil, "said": evil, "model": evil, "written": u64::MAX, "limit": 5, "speed": 1e300, "sure": 7,
                              "reading": {"read": u64::MAX, "of": 3}, "seconds": -1, "context": {"used": u64::MAX, "room": 1, "full": "x"}});
            for wide in [0, 1, 5, 40, 79, 300] {
                for row in seen(json!({"rounds": u64::MAX, "live": live}), wide) {
                    let signs: usize = row.chars().map(|one| unicode_width::UnicodeWidthChar::width(one).unwrap_or(0)).sum();
                    assert!(signs <= wide && unicode_width::UnicodeWidthStr::width(row.as_str()) <= wide, "{wide}: {row}");
                    assert!(!row.contains(['\x1b', '\n', '\u{202e}']), "{row}");
                }
            }
        }
    }

    #[test]
    fn lv3_the_end_of_a_run_is_counted() {
        assert_eq!(sum(&json!({}), 5), None);
        let live = json!({"total": {"read": 5610, "written": 412}, "last": {"written_speed": 103.4}});
        assert_eq!(sum(&live, 62).as_deref(), Some("  1 min 02 s; 5.6k tokens read, 412 written at 103 a second"));
        assert_eq!([short(999), short(1000), short(9949), short(9950), short(16384)], ["999", "1.0k", "9.9k", "10k", "16k"]);
    }
}
