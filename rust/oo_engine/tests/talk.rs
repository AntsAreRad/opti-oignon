//! Contracts of what the engine answers, played on the program itself with small models made by hand.
//!
//!  * TK1 -- what it writes is what the model gives, word after word, whichever way it is run; a control word is a mark.
//!  * TK2 -- a conversation that goes on is read from where it stopped, and says the same as one read from its start.
//!  * TK20 -- a question laid with what was looked up for it, which the next one does not repeat, costs its last message and the
//!    exchange before it, by a family that cannot go back; whatever the last message starts with, and says the same.
//!  * TK3 -- what is being written is stopped by its own name, by the end of who asked, and by nothing else.
//!  * TK4 -- what cannot be done is refused in words, and the next one is served; a model that cannot be opened ends it.
//!  * TK5 -- a conversation is written by the model's template, shut in, and a text brought to it holds no control word.
//!  * TK6 -- a family without a graph of ours is read by llama.cpp and says why; where our own is asked for, it is refused.
//!  * TK16 -- so is one whose graph is ours and whose way of cutting words is not: it says so, and what of it is missing.
//!  * TK17 -- a template that says what day it is teaches how its calls are written as any other does.
//!  * TK7 -- a call and an answer of a given form are written as asked by a model that knows nothing, and told as such.
//!  * TK8 -- a picture is read where it was said, once, and as itself; what is none is refused, as is one nobody can see.
//!  * TK9 -- a model in several files writes as the one it was cut from, and none of them can be another's.
//!  * TK11 -- our own graph runs on a card with as many of its layers as are asked for, or as have room, and says how many.
//!  * TK14 -- the chances of the answers asked after are those the model gives, whatever it would have said itself.
//!  * TK15 -- a thought longer than it may be ends where a paragraph does, or soon after, with what it is told to say; the
//!    answer comes after it in the same breath, and one that is short enough is left as it is.
//!  * TK21 -- a model whose messages say whom they are for writes none to itself where nothing is to be thought, and says that
//!    it knows the word for it.
//!  * TK22 -- it says whether a model's template writes the calls of a turn and their results again, which some refuse.
//!  * TK10 -- as many layers go on a card as it has room for, with what they keep of a text and what sees.
//!
//! They run on the libraries that Ollama ships, and say so where there are none.
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

use oo_engine::model::{Asked, Model, Way};
use oo_infer::writer::{Want, Writer};
use serde_json::{json, Value as Json};

#[path = "../../oo_infer/tests/made/mod.rs"]
mod made;
#[path = "../../oo_infer/tests/made/small.rs"]
mod small;
use made::{ggml, on, text};
use small::{cut, eyes, of_words, picture, small, WIDTH};

const TEMPLATE: &str = "{% for m in messages %}{{ m.role[0]|upper }}{{ m.content }}<0>{% endfor %}{{ more }}{% if add_generation_prompt %}A{% endif %}";

/// A small model that never chooses to end, and knows how a conversation is written.
fn endless(family: &str) -> PathBuf {
    let (made, mut tensors) = small(family);
    tensors[0].2[3 * WIDTH..4 * WIDTH].fill(0.0);
    made.with("tokenizer.chat_template", 8, &text(TEMPLATE.as_bytes())).model(&tensors, |_| 0)
}

struct Engine {
    child: Child,
    to: Option<ChildStdin>,
    from: Receiver<Json>,
    opened: Json,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Engine {
    /// The engine on this model, which is taken off the disk once it is open.
    fn open(model: PathBuf, more: Json) -> Option<Engine> {
        let folder = ["/usr/local/lib/ollama", "/usr/lib/ollama"].into_iter().find(|folder| std::path::Path::new(folder).join("libggml-base.so").exists())?;
        let mut child = Command::new(env!("CARGO_BIN_EXE_oo_engine")).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let (tell, from) = channel();
        let out = child.stdout.take().unwrap();
        std::thread::spawn(move || BufReader::new(out).lines().map_while(Result::ok).all(|line| tell.send(serde_json::from_str(&line).unwrap()).is_ok()));
        let mut engine = Engine { to: child.stdin.take(), child, from, opened: Json::Null };
        let mut asked = json!({"model": model, "libraries": folder, "threads": 1, "bytes": 1u64 << 30, "way": "own"});
        more.as_object().unwrap().iter().for_each(|(name, value)| asked[name] = value.clone());
        engine.ask(json!({"open": asked}));
        engine.opened = engine.next();
        let _ = std::fs::remove_file(model);
        Some(engine)
    }

    fn ask(&mut self, what: Json) {
        self.to.as_mut().unwrap().write_all(format!("{what}\n").as_bytes()).unwrap();
    }

    fn next(&mut self) -> Json {
        self.from.recv_timeout(Duration::from_secs(30)).expect("the engine says nothing")
    }

    /// What is written for this, a control word between brackets; how it was read, and how it ended.
    fn write(&mut self, asked: Json) -> (String, Json, Json) {
        self.ask(json!({"id": 1, "write": asked}));
        let (mut out, mut read) = (String::new(), Json::Null);
        loop {
            let one = self.next();
            assert_eq!(one["id"], 1);
            if one["reading"].is_object() {
                continue;
            } else if let Some(text) = one["text"].as_str() {
                out.push_str(text);
            } else if let Some(mark) = one["mark"].as_str() {
                out.push_str(&format!("[{mark}]"));
            } else if one["read"].is_object() {
                read = one["read"].clone();
            } else {
                return (out, read, one);
            }
        }
    }

    fn answer(&mut self, what: Json) -> Json {
        self.ask(what);
        self.next()
    }

    fn end(&mut self) -> ExitStatus {
        for _ in 0..1000 {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("the engine does not end");
    }
}

fn letters(words: &[u32]) -> String {
    words.iter().map(|word| if *word == 39 { "[<0>]".into() } else { char::from(b'0' + *word as u8).to_string() }).collect()
}

#[test]
fn tk1_what_is_written_is_what_the_model_gives() {
    let Some(ggml) = ggml() else { return };
    for family in ["llama", "qwen35"] {
        let path = endless(family);
        let writer = Writer::open(ggml, &path).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut session = writer.session(256, on(1)).unwrap();
        let mut awaited = session.read(&[1, 2, 5, 7, 12], Want::Last).unwrap();
        let mut due = Vec::new();
        for _ in 0..40 {
            let best = (0..awaited.len()).max_by(|one, two| awaited[*one].total_cmp(&awaited[*two])).unwrap() as u32;
            due.push(best);
            awaited = session.read(&[best], Want::Last).unwrap();
        }
        for way in ["own", "llama.cpp"] {
            let mut engine = Engine::open(endless(family), json!({"way": way, "room": 256})).unwrap();
            let seen = &engine.opened["opened"];
            assert!(seen["way"] == way && seen["family"] == family && seen["room"] == 256 && seen["longest"] == 4096 && seen["talks"] == true, "{seen}");
            let (said, read, end) = engine.write(json!({"text": "1257<", "temperature": 0, "most": 40}));
            assert_eq!(said, letters(&due), "{family}, {way}");
            assert!(read["words"] == 5 && read["held"] == 0 && end["written"]["words"] == 40 && end["written"]["why"] == "room", "{read} {end}");
            // It ends at a text that is asked to end it, which is not said; and where there is no more room.
            let stop = letters(&due[10..13]);
            let (said, _, end) = engine.write(json!({"text": "1257<", "temperature": 0, "most": 40, "stops": [stop]}));
            assert!(letters(&due).starts_with(&said) && !said.contains(&stop), "{said}");
            assert!(stop.contains('[') || end["written"]["why"] == "stop text", "{end}");
            let (_, _, end) = engine.write(json!({"text": "1257<", "temperature": 0}));
            assert!(end["written"]["words"] == 251 && end["written"]["why"] == "room", "{end}");
        }
    }
}

#[test]
fn tk14_the_chances_of_given_answers_are_the_models() {
    let Some(ggml) = ggml() else { return };
    let path = endless("llama");
    let writer = Writer::open(ggml, &path).unwrap();
    std::fs::remove_file(path).unwrap();
    let awaited = writer.session(256, on(1)).unwrap().read(&[1, 2, 5, 7, 12], Want::Last).unwrap();
    let all: f64 = awaited.iter().map(|one| f64::from(*one).exp()).sum();
    let mut engine = Engine::open(endless("llama"), json!({"room": 256})).unwrap();
    let among = [5u32, 9, 4, 9];
    // Whatever the taste and the end of what is written.
    for more in [json!({"most": 0}), json!({"most": 3, "temperature": 1.5, "top_k": 1, "repeat_penalty": 2.0})] {
        let mut asked = json!({"text": "1257<", "among": among.map(|word| letters(&[word]))});
        more.as_object().unwrap().iter().for_each(|(name, value)| asked[name] = value.clone());
        let (said, read, end) = engine.write(asked);
        let seen: Vec<f64> = read["among"].as_array().unwrap().iter().map(|one| one.as_f64().unwrap()).collect();
        for (word, chance) in among.iter().zip(&seen) {
            let due = f64::from(awaited[*word as usize]).exp() / all;
            assert!((chance - due).abs() < 1e-5 && *chance > 0.0, "{word}: {chance}, {due}");
        }
        assert!(seen.len() == 4 && end["written"]["words"] == more["most"] && said.is_empty() == (more["most"] == 0), "{end} {seen:?} {said:?}");
    }
    let (_, read, _) = engine.write(json!({"text": "1257<", "most": 1}));
    assert!(read.get("among").is_none(), "{read}");
    for (wrong, why) in [(json!(["1257"]), "no single word"), (json!([""]), "no single word"), (json!(vec!["1"; 300]), "answers to weigh"), (json!([4]), "no list of texts")] {
        let (_, _, end) = engine.write(json!({"text": "1257<", "most": 0, "among": wrong}));
        assert!(end["refused"].as_str().is_some_and(|said| said.contains(why)), "{end}");
    }
}

#[test]
fn tk2_a_conversation_that_goes_on_is_not_read_again() {
    for (family, way) in [("qwen3", "own"), ("qwen35", "own"), ("qwen35", "llama.cpp")] {
        let more = json!({"way": way, "room": 1024});
        let Some(mut engine) = Engine::open(endless(family), more.clone()) else { return };
        let mut messages = vec![json!({"role": "user", "content": "5".repeat(200)})];
        for turn in 0..3 {
            let asked = json!({"messages": messages, "temperature": 0, "most": 20});
            let (said, read, _) = engine.write(asked.clone());
            let (fresh, whole, _) = Engine::open(endless(family), more.clone()).unwrap().write(asked);
            assert_eq!(said, fresh, "{family}, {way}, turn {turn}");
            assert!(whole["held"] == 0 && whole["words"] == read["words"]);
            let left = read["words"].as_u64().unwrap() - read["held"].as_u64().unwrap();
            assert!(turn == 0 || left < 60, "{family}, {way}, turn {turn}: {read}");
            // What is kept of an answer is not all that was written: it is read again from the end of the question.
            messages.push(json!({"role": "assistant", "content": "ABBA"}));
            messages.push(json!({"role": "user", "content": "777"}));
        }
    }
}

#[test]
fn tk20_what_is_looked_up_for_a_question_is_read_alone() {
    for way in ["own", "llama.cpp"] {
        let more = json!({"way": way, "room": 2048});
        let Some(mut engine) = Engine::open(endless("qwen35"), more.clone()) else { return };
        let mut messages = vec![json!({"role": "user", "content": "5".repeat(900)}), json!({"role": "assistant", "content": "ABBA"})];
        for (turn, looked) in ["?4".repeat(75), "1".repeat(150), ".3".repeat(75), "12".repeat(70)].iter().enumerate() {
            let mut laid = messages.clone();
            laid.push(json!({"role": "user", "content": format!("{looked}777")}));
            let asked = json!({"messages": laid, "temperature": 0, "most": 20});
            let (said, read, end) = engine.write(asked.clone());
            let (fresh, whole, last) = Engine::open(endless("qwen35"), more.clone()).unwrap().write(asked);
            assert_eq!(said, fresh, "{way}, turn {turn}: {read} {end}, {whole} {last}");
            let left = read["words"].as_u64().unwrap() - read["held"].as_u64().unwrap();
            assert!(turn == 0 || left < 190, "{way}, turn {turn}: {left} words, {read}");
            messages.push(json!({"role": "user", "content": "777"}));
            messages.push(json!({"role": "assistant", "content": "ABBA"}));
        }
    }
}

#[test]
fn tk3_only_its_own_name_and_the_end_of_who_asked_stop_it() {
    let Some(mut engine) = Engine::open(endless("llama"), json!({"room": 4096})) else { return };
    engine.ask(json!({"id": "a", "write": {"text": "1257<", "temperature": 0}}));
    assert!(engine.next()["read"].is_object());
    engine.ask(json!({"id": "b", "stop": "c"}));
    engine.ask(json!({"id": "d", "count": {"text": "11"}}));
    let mut seen = 0;
    while engine.next()["id"] != "d" {
        seen += 1;
    }
    engine.ask(json!({"stop": "a"}));
    let end = loop {
        let one = engine.next();
        if one["written"].is_object() {
            break one;
        }
        assert!(one["id"] == "a" || one["refused"] == "the engine is writing", "{one}");
    };
    assert!(end["written"]["why"] == "stopped" && end["written"]["words"].as_u64().unwrap() < 4000 && seen < 4000, "{end}");
    // A stop that comes too late stops nothing, and is no question.
    engine.ask(json!({"stop": "a"}));
    assert_eq!(engine.answer(json!({"id": 2, "count": {"text": "11"}})), json!({"counted": 2, "id": 2}));
    // One without a name is not stopped by whatever has no stop in it.
    engine.ask(json!({"write": {"text": "1257<", "temperature": 0, "most": 400}}));
    engine.ask(json!({"id": 3, "count": {"text": "11"}}));
    let end = loop {
        let one = engine.next();
        if one["written"].is_object() {
            break one;
        }
    };
    assert!(end["written"]["why"] == "room", "{end}");
    // Who asked is gone: it ends, though it had much to write.
    let mut engine = Engine::open(endless("llama"), json!({"room": 4096})).unwrap();
    engine.ask(json!({"id": "a", "write": {"text": "1257<", "temperature": 0}}));
    engine.to = None;
    assert!(engine.end().success());
    let last = engine.from.iter().last().unwrap();
    assert!(last["written"]["why"] == "stopped", "{last}");
}

#[test]
fn tk4_what_cannot_be_done_is_refused_and_the_next_is_served() {
    let Some(mut engine) = Engine::open(endless("llama"), json!({"room": 64})) else { return };
    let long = "1".repeat(64);
    for (asked, why) in [
        (json!({"write": {"text": ""}}), "0 words"), (json!({"write": {"text": long}}), "64 words to read, where 64"), (json!({"write": {}}), "neither messages"), (json!({"dance": {}}), "not known here"), (json!([1]), "not known here"),
        (json!({"write": {"text": "1", "top_k": -1}}), "top_k is no whole"), (json!({"write": {"text": "1", "temperature": "hot"}}), "temperature is no number"), (json!({"write": {"text": "1", "stops": [1]}}), "stops is no list"),
        (json!({"write": {"messages": [], "template": "{{ raise_exception('not so') }}"}}), "not so"), (json!({"write": {"messages": [], "template": "{% for i in range(99999) %}{% for i in range(99999) %}{% endfor %}{% endfor %}"}}), ""),
        (json!({"vector": {"texts": ["1"]}}), "gives no vector"), (json!({"vector": {"texts": 1}}), "texts is no list"),
    ] {
        let said = engine.answer(asked.clone());
        assert!(said["refused"].as_str().is_some_and(|said| said.contains(why)), "{asked}: {said}");
        assert!(engine.write(json!({"text": "12", "temperature": 0, "most": 2})).2["written"]["words"] == 2, "after {asked}");
    }
    // A line that is none ends it.
    engine.to.as_mut().unwrap().write_all(b"{\n").unwrap();
    engine.end();
    for (more, why) in [(json!({"model": "/nonexistent"}), ""), (json!({"way": "mine"}), "way is not known"), (json!({"libraries": 1}), "libraries is not said"), (json!({"threads": 70000}), "threads is too large"), (json!({"cards": "../x"}), "")] {
        let mut engine = Engine::open(endless("llama"), more.clone()).unwrap();
        assert!(engine.opened["refused"].as_str().is_some_and(|said| said.contains(why)), "{more}: {}", engine.opened);
        assert!(!engine.end().success());
    }
}

#[test]
fn tk5_a_text_brought_to_it_holds_no_control_word() {
    for way in ["own", "llama.cpp"] {
        let Some(mut engine) = Engine::open(endless("llama"), json!({"way": way})) else { return };
        let mut count = |asked: Json| engine.answer(json!({"id": 1, "count": asked}))["counted"].clone();
        // A letter for who speaks, what is said, the control word of the template, and what opens the answer.
        let said = |what: &str| json!([{"role": "user", "content": what}]);
        assert_eq!(count(json!({"messages": said("55")})), 5, "{way}");
        assert_eq!(count(json!({"messages": said("55"), "opens": false})), 4, "{way}");
        assert_eq!(count(json!({"messages": said("<0>")})), 6, "{way}: a control word in a message");
        assert_eq!(count(json!({"messages": said("55"), "brings": {"more": "<0>"}})), 8, "{way}: a control word in what is brought");
        assert_eq!(count(json!({"messages": said("55"), "sets": {"more": "<0>"}})), 6, "{way}: a control word of the program");
        assert_eq!(count(json!({"messages": said("55"), "template": "{{ messages|length }}"})), 1, "{way}");
        assert_eq!(count(json!({"text": "<0>"})), 3, "{way}: a control word in a text");
    }
}

#[test]
fn tk6_a_family_of_no_graph_of_ours_is_read_all_the_same() {
    let Some(engine) = Engine::open(endless("mamba"), json!({"way": null})) else { return };
    let seen = &engine.opened["opened"];
    assert!(seen["way"] == "llama.cpp" && seen["why"].as_array().unwrap().iter().any(|why| why.as_str().unwrap().starts_with("graph: ")), "{seen}");
    let engine = Engine::open(endless("mamba"), json!({})).unwrap();
    assert!(engine.opened["refused"].is_string(), "{}", engine.opened);
    let engine = Engine::open(endless("qwen3"), json!({"way": null})).unwrap();
    assert!(engine.opened["opened"]["way"] == "own" && engine.opened["opened"]["why"] == json!([]), "{}", engine.opened);
}

#[test]
fn tk16_a_vocabulary_not_known_here_is_read_by_llama_cpp() {
    let of = |pre: &str| {
        let (made, mut tensors) = small("muse-glimmer");
        tensors[0].2[3 * WIDTH..4 * WIDTH].fill(0.0);
        made.with("tokenizer.chat_template", 8, &text(TEMPLATE.as_bytes())).instead("tokenizer.ggml.pre", 8, &text(pre.as_bytes())).model(&tensors, |_| 0)
    };
    let asked = || json!({"messages": [{"role": "user", "content": "125"}], "temperature": 0, "most": 20});
    let Some(mut engine) = Engine::open(of("gpt-2"), json!({"way": null})) else { return };
    let seen = engine.opened["opened"].clone();
    assert_eq!((&seen["way"], &seen["why"]), (&json!("llama.cpp"), &json!(["words: words cut as \"gpt-2\" are not known here"])), "{}", engine.opened);
    // With no pairs to merge, both cut it letter by letter: the same is written.
    let mut known = Engine::open(of("qwen2"), json!({"way": null})).unwrap();
    assert_eq!(known.opened["opened"]["way"], "own");
    let (said, due) = (engine.write(asked()).0, known.write(asked()).0);
    assert!(said == due && !said.is_empty(), "{said:?} {due:?}");
    // Asked for by name, ours says what it lacks.
    let refused = Engine::open(of("gpt-2"), json!({})).unwrap().opened["refused"].to_string();
    assert!(refused.contains("gpt-2"), "{refused}");
    // One that nobody knows is refused with both reasons.
    let refused = Engine::open(of("nobody's"), json!({"way": null})).unwrap().opened["refused"].to_string();
    assert!(refused.contains("words cut as") && refused.contains("llama.cpp"), "{refused}");
}

/// All the letters of ASCII as a vocabulary's file writes them, and the marks of a model that calls tools.
fn caller(family: &str) -> PathBuf {
    calling(family, "")
}

/// The same, whose template says this first.
fn calling(family: &str, first: &str) -> PathBuf {
    let plain: Vec<String> = (33u8..127).map(|letter| char::from(letter).to_string()).chain(["\u{120}".into(), "\u{10a}".into()]).collect();
    let (made, mut tensors) = of_words(family, &plain, &["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"]);
    tensors[0].2[3 * WIDTH..4 * WIDTH].fill(0.0);
    let template = first.to_string() + "{% if tools %}{{ tools|tojson }}{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}{{ m.content }}\
        {% for c in m.tool_calls %}<tool_call>\n{\"name\": \"{{ c.function.name }}\", \"arguments\": {{ c.function.arguments|tojson }}}\n</tool_call>{% endfor %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    made.with("tokenizer.chat_template", 8, &text(template.as_bytes())).model(&tensors, |_| 0)
}

#[test]
fn tk7_a_model_that_knows_nothing_still_writes_what_was_asked() {
    let tools = json!([{"type": "function", "function": {"name": "turn", "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}, "to": {"enum": ["left", "right"]}, "by": {"type": "integer"}}, "required": ["on", "to"]}}}]);
    let form = json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "array", "items": {"type": "boolean"}, "maxItems": 2, "minItems": 1}}, "required": ["a", "b"]});
    for way in ["own", "llama.cpp"] {
        let Some(mut engine) = Engine::open(caller("qwen3"), json!({"way": way, "room": 4096})) else { return };
        let messages = json!([{"role": "user", "content": "go"}]);
        let (mut calls, mut thoughts, mut told) = (0, 0, 0);
        for seed in 0..12 {
            engine.ask(json!({"id": 1, "write": {"messages": messages, "tools": tools, "temperature": 1.0, "seed": seed, "most": 300, "stops": ["{"]}}));
            loop {
                let one = engine.next();
                assert!(one["refused"].is_null(), "{one}");
                if let Some(call) = one["call"].as_object() {
                    calls += 1;
                    let given = &call["arguments"];
                    assert!(call["name"] == "turn" && given["on"].is_boolean() && (given["to"] == "left" || given["to"] == "right"), "{one}");
                    assert!(given["by"].is_null() || given["by"].is_i64() || given["by"].is_u64(), "{one}");
                }
                thoughts += u32::from(one["thought"].is_string());
                if one["written"].is_object() {
                    told += one["written"]["calls"].as_u64().unwrap();
                    break;
                }
            }
            let (said, _, end) = engine.write(json!({"messages": messages, "schema": form, "temperature": 1.0, "seed": seed, "most": 300}));
            let made: Json = serde_json::from_str(&said).unwrap_or_else(|why| panic!("{said:?}: {why}"));
            assert!(made["a"].is_number() && (1..3).contains(&made["b"].as_array().unwrap().len()) && end["written"]["why"] == "whole", "{said} {end}");
        }
        assert!(calls > 3 && told == calls, "{way}: {calls} calls, {told} told, {thoughts} thoughts");
        // A model whose template says of no call is not asked for one in silence.
        let mut other = Engine::open(endless("llama"), json!({"way": way})).unwrap();
        assert!(other.answer(json!({"write": {"messages": messages, "tools": tools}}))["refused"].as_str().unwrap().contains("no call"));
    }
}

/// Bytes in base 64, as a request carries them.
fn folded(bytes: &[u8]) -> String {
    let sign = |six: u32| char::from(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[six as usize & 63]);
    let mut out = String::new();
    for three in bytes.chunks(3) {
        let held = three.iter().fold(0u32, |held, byte| held << 8 | u32::from(*byte)) << (8 * (3 - three.len()));
        (0..4).for_each(|at| out.push(if at <= three.len() { sign(held >> (18 - 6 * at)) } else { '=' }));
    }
    out
}

#[test]
fn tk17_a_template_that_says_the_day_teaches_its_calls() {
    let Some(mut engine) = Engine::open(calling("qwen3", "{{ strftime_now('%Y-%m-%d') }}"), json!({})) else { return };
    let tools = json!([{"type": "function", "function": {"name": "look", "description": "d", "parameters": {"type": "object", "properties": {}}}}]);
    let (_, read, end) = engine.write(json!({"messages": [{"role": "user", "content": "go"}], "tools": tools, "now": [2026, 12, 30, 1, 2, 3], "most": 3, "temperature": 0}));
    assert!(read["words"].as_u64() > Some(0) && end["written"].is_object(), "{end}");
}

#[test]
fn tk15_a_long_thought_is_ended_and_answered() {
    // A model that never chooses to end its thought: its answer comes only if it is ended for it.
    let source = caller("qwen3");
    let Some(mut engine) = Engine::open(source, json!({"room": 4096})) else { return };
    assert!(engine.opened["opened"]["knows"].as_array().unwrap().contains(&json!("thought")));
    let messages = json!([{"role": "user", "content": "go"}]);
    let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";
    let mut said = |thought: Json, seed: u64| {
        engine.ask(json!({"id": 1, "write": {"messages": messages, "template": template, "temperature": 1.0, "seed": seed, "most": 260, "thought": thought}}));
        let (mut thoughts, mut answer, mut words) = (String::new(), String::new(), 0);
        loop {
            let one = engine.next();
            assert!(one["refused"].is_null(), "{one}");
            thoughts.push_str(one["thought"].as_str().unwrap_or(""));
            words += u32::from(one["thought"].is_string());
            answer.push_str(one["text"].as_str().unwrap_or(""));
            if one["written"].is_object() {
                return (thoughts, answer, words, one["written"].clone());
            }
        }
    };
    let mut ended = 0;
    for seed in 0..6 {
        let free = said(Json::Null, seed);
        let (thoughts, answer, words, end) = said(json!({"most": 40, "say": "Enough."}), seed);
        if end["cut"] == true {
            ended += 1;
            assert!(thoughts.trim_end().ends_with("\nEnough.") && !answer.is_empty(), "{thoughts:?} {answer:?} {end}");
            // Forty words, half as many more, and what it says last.
            assert!((40..=75).contains(&words), "{words}: {thoughts:?}");
            assert!(free.0.starts_with(thoughts.split("\nEnough.").next().unwrap().trim_end()), "the thought is its own up to there");
        } else {
            assert_eq!((thoughts, answer), (free.0, free.1), "one that is short enough is left as it is");
        }
        assert_eq!(free.3["cut"], false);
    }
    assert!(ended > 2, "{ended} ended");
}

#[test]
fn tk18_an_answer_goes_on_from_its_last_word() {
    for way in ["own", "llama.cpp"] {
        let Some(mut engine) = Engine::open(endless("llama"), json!({"way": way})) else { return };
        assert!(engine.opened["opened"]["knows"].as_array().unwrap().contains(&json!("on")), "{way}");
        let said = json!([{"role": "user", "content": "55"}]);
        // Each word of this model is a letter; one that begins with some letters is gone on with.
        let (whole, first) = (0..40).find_map(|seed| {
            let (whole, _, _) = engine.write(json!({"messages": said, "temperature": 0.0, "most": 12, "sets": {"more": seed.to_string()}}));
            let first = whole.find('[').unwrap_or(whole.len()).min(5);
            (first > 2).then_some(((whole, seed), first))
        }).expect("no answer begins with letters");
        let (rest, _, end) = engine.write(json!({"messages": said, "on": whole.0[..first], "temperature": 0.0, "most": 12 - first, "sets": {"more": whole.1.to_string()}}));
        let whole = whole.0;
        assert_eq!(format!("{}{rest}", &whole[..first]), whole, "{way}: what is written next is what would have been");
        assert_eq!(end["written"]["words"], 12 - first, "{way}: the words it went on from are not counted again");
        let mut count = |asked: Json| engine.answer(json!({"id": 1, "count": asked}))["counted"].clone();
        assert_eq!(count(json!({"messages": said, "on": "55"})), 7, "{way}");
        assert_eq!(count(json!({"messages": said, "on": "<0>"})), 8, "{way}: a control word in an answer is letters");
        assert_eq!(engine.answer(json!({"id": 1, "count": {"messages": said, "on": 5}}))["refused"], "on is no text", "{way}");
    }
}

#[test]
fn tk19_an_answer_that_goes_on_thinks_no_more() {
    let Some(mut engine) = Engine::open(caller("qwen3"), json!({"room": 4096})) else { return };
    let messages = json!([{"role": "user", "content": "go"}]);
    let turn = |opens: &str| format!("{{% for m in messages %}}<|im_start|>{{{{ m.role }}}}\n{{% if m.reasoning_content %}}<think>\n{{{{ m.reasoning_content }}}}\n</think>\n\n{{% endif %}}{{{{ m.content }}}}<|im_end|>\n{{% endfor %}}{{% if add_generation_prompt %}}<|im_start|>assistant\n{opens}{{% endif %}}");
    let mut kinds = |asked: Json| {
        engine.ask(json!({"id": 1, "write": asked}));
        let (mut thoughts, mut answers, mut said) = (0, 0, String::new());
        loop {
            let one = engine.next();
            assert!(one["refused"].is_null(), "{one}");
            thoughts += i32::from(one["thought"].is_string());
            answers += i32::from(one["text"].is_string());
            said.push_str(one["text"].as_str().unwrap_or(""));
            if one["written"].is_object() {
                return (thoughts, answers, said);
            }
        }
    };
    let mut asked = json!({"messages": messages, "template": turn("<think>\n"), "temperature": 1.0, "seed": 1, "most": 12});
    assert_eq!(kinds(asked.clone()).1, 0, "the question opens a thought, and twelve words do not end it");
    asked["on"] = json!("So far");
    assert_eq!(kinds(asked.clone()).0, 0, "the thought is over: what comes is the answer");
    // What comes next may begin with a blank, which is the answer's: a word begins there.
    asked["most"] = json!(1);
    let blank = (0..3000).any(|seed| {
        asked["seed"] = json!(seed);
        kinds(asked.clone()).2.starts_with([' ', '\n'])
    });
    assert!(blank, "the blank a rest begins with is lost");
    // Opened with no thought, it is given none to close.
    let mut count = |opens: &str, on: Json| engine.answer(json!({"id": 1, "count": {"messages": messages, "template": turn(opens), "on": on}}))["counted"].as_u64().unwrap();
    let plain = count("", json!("So far")) - count("", Json::Null);
    let closed = count("<think>\n", json!("So far")) - count("<think>\n", Json::Null);
    assert!(closed > plain, "{closed} and {plain}: the mark that ends the thought is written first");
}

#[test]
fn tk8_a_picture_is_read_where_it_was_said_and_only_once() {
    // By our own eyes, which come first, and by those of llama.cpp: they answer alike.
    if let (Some(ours), Some(theirs)) = (seen_by(Json::Null, "own"), seen_by(json!("llama.cpp"), "llama.cpp")) {
        assert_eq!(ours, theirs);
    }
}

fn seen_by(way: Json, named: &str) -> Option<Vec<String>> {
    let mut answers = Vec::new();
    let sight = eyes("qwen3vl_merger", WIDTH);
    let more = json!({"way": way, "room": 2048, "eyes": sight});
    let mut engine = Engine::open(endless("qwen35"), more.clone())?;
    assert!(engine.opened["opened"]["sees"] == true && engine.opened["opened"]["way"] == named, "{}", engine.opened);
    let (red, blue) = (folded(&picture(640, 96, [20, 20, 220])), folded(&picture(640, 96, [220, 40, 20])));
    let said = |text: String, images: Json| json!({"role": "user", "content": text, "images": images});
    let asked = |messages: &[Json]| json!({"messages": messages, "temperature": 0, "most": 12});
    // Where it stands among the words changes nothing: no reading stops in the middle of it.
    for before in (440..530).step_by(9) {
        let first = json!({"role": "user", "content": "5".repeat(before)});
        let one = [first.clone(), said("77".into(), json!([red, blue]))];
        let (due, whole, _) = Engine::open(endless("qwen35"), more.clone()).unwrap().write(asked(&one));
        let (seen, read, _) = engine.write(asked(&one));
        assert!(seen == due && read["words"] == whole["words"], "{before}: {read} {whole}");
        answers.push(seen);
        let two = [one[0].clone(), one[1].clone(), json!({"role": "assistant", "content": "ABBA"}), said("7".into(), Json::Null)];
        let (due, _, _) = Engine::open(endless("qwen35"), more.clone()).unwrap().write(asked(&two));
        let (seen, read, end) = engine.write(asked(&two));
        assert!(end["refused"].is_null(), "{before}: {end}");
        let left = read["words"].as_u64().unwrap() - read["held"].as_u64().unwrap();
        assert!(seen == due && left < 60, "{before}, gone on with: {read}");
        // Another picture in the place of the first is not taken for it: what is held ends where it opens.
        let other = [first.clone(), said("77".into(), json!([blue, red]))];
        let (due, _, _) = Engine::open(endless("qwen35"), more.clone()).unwrap().write(asked(&other));
        let (seen, read, _) = engine.write(asked(&other));
        let held = read["held"].as_u64().unwrap();
        assert!(seen == due && held <= (before + 3 + "<|vision_start|>".len()) as u64, "{before}: {held} held of another picture");
    }
    // What is no picture is refused, and the next is served; one that sees nothing says so.
    let good = [said("7".into(), json!([red]))];
    for (images, why) in [(json!(["~~~"]), "base 64"), (json!([5]), "base 64"), (json!([red.replacen('A', "A~", 1)]), "base 64"), (json!([folded(b"RIFF0000WEBPVP8 ")]), if named == "own" { "cannot be read" } else { "a PNG" }), (json!([folded(b"%PDF-1.7 %")]), "a PNG"), (json!([folded(&picture(640, 96, [0; 3])[..90])]), "")] {
        let refused = engine.answer(json!({"write": asked(&[said("7".into(), images)])}));
        assert!(refused["refused"].as_str().is_some_and(|said| said.contains(why)), "{why}: {refused}");
        assert!(engine.write(asked(&good)).2["written"]["words"] == 12, "after {why}");
    }
    for way in ["own", "llama.cpp"] {
        let mut blind = Engine::open(endless("qwen35"), json!({"way": way})).unwrap();
        assert!(blind.answer(json!({"write": asked(&good)}))["refused"].as_str().is_some_and(|said| said.contains("sees no picture")), "{way}");
    }
    // A picture twice as high has the same places, counted by its larger side, and takes twice the room.
    let mut count = |high: u32| engine.answer(json!({"count": asked(&[said("7".into(), json!([folded(&picture(640, high, [9; 3]))]))])}))["counted"].as_u64().unwrap();
    let (none, one, two) = (count(64), count(128), count(256));
    assert!(two - one == 2 * (one - none) && one > none, "{none} {one} {two}");
    // A file that sees for another model takes nothing from this one: it writes, sees nothing, and says why.
    let other = eyes("qwen3vl_merger", 2 * WIDTH);
    let mut blind = Engine::open(endless("qwen35"), json!({"way": way, "eyes": other})).unwrap();
    assert!(blind.opened["opened"]["sees"] == false && blind.opened["opened"]["why"].to_string().contains("eyes: "), "{}", blind.opened);
    assert!(blind.answer(json!({"write": asked(&good)}))["refused"].as_str().is_some_and(|said| said.contains("sees no picture")));
    assert!(blind.write(asked(&[said("7".into(), Json::Null)])).2["written"]["words"] == 12);
    std::fs::remove_file(other).unwrap();
    // A picture that does not fit is refused before anything is written.
    let mut narrow = Engine::open(endless("qwen35"), json!({"way": way, "room": 40, "eyes": more["eyes"]})).unwrap();
    assert!(narrow.answer(json!({"write": asked(&good)}))["refused"].as_str().is_some_and(|said| said.contains("where 40")), "no room for it");
    std::fs::remove_file(sight).unwrap();
    Some(answers)
}

#[test]
fn tk9_a_model_in_several_files_writes_as_in_one() {
    let Some(mut whole) = Engine::open(endless("llama"), json!({"way": "llama.cpp"})) else { return };
    drop(whole.write(json!({"text": "1257<", "temperature": 0, "most": 4})));
    let paths = cut("llama", 3);
    let mut engine = Engine::open(paths[0].clone(), json!({"way": null, "parts": &paths[1..]})).unwrap();
    let why = engine.opened["opened"]["why"].to_string();
    assert!(engine.opened["opened"]["way"] == "llama.cpp" && why.contains("several files"), "{}", engine.opened);
    let path = small::file("llama");
    let (said, _, _) = Engine::open(path, json!({"way": "own"})).unwrap().write(json!({"text": "1257<", "temperature": 0, "most": 30}));
    assert_eq!(engine.write(json!({"text": "1257<", "temperature": 0, "most": 30})).0, said);
    paths[1..].iter().for_each(|path| std::fs::remove_file(path).unwrap());
    // One of them that is not there, or that is another's, stops it at the door.
    let mut lost = cut("llama", 3);
    let other = cut("qwen3", 3);
    for parts in [json!([lost[1]]), json!([lost[1], "/nonexistent"]), json!([lost[2], lost[1]]), json!([lost[1], other[2]])] {
        let first = lost[0].with_extension("first");
        std::fs::copy(&lost[0], &first).unwrap();
        let engine = Engine::open(first, json!({"way": null, "parts": parts})).unwrap();
        assert!(engine.opened["refused"].is_string(), "{parts}: {}", engine.opened);
    }
    lost.extend(other);
    lost.iter().for_each(|path| std::fs::remove_file(path).unwrap());
}

#[test]
fn tk10_as_many_layers_as_have_room() {
    let (made, _) = small("llama");
    // Two layers, four heads of which two are kept, 8 numbers of a key and as many of a value: 64 bytes a word and a layer.
    let bytes = made.file();
    let head = oo_infer::gguf::Gguf::read(&bytes[..], bytes.len() as u64).unwrap();
    let giga = 1u64 << 30;
    let fits = |weights: u64, sees: u64, room: u32, free: u64| oo_engine::model::fitting(&head, weights, sees, room, free);
    assert_eq!([fits(2 * giga, 0, 0, 5 * giga), fits(2 * giga, 0, 0, 4 * giga), fits(2 * giga, 0, 0, 3 * giga), fits(2 * giga, 0, 0, 2 * giga), fits(2 * giga, 0, 0, giga), fits(2 * giga, 0, 0, 0)], [3, 3, 2, 1, 0, 0]);
    // What is kept of a long text takes its room, and so does what sees.
    assert_eq!([fits(2 * giga, 0, 1 << 24, 3 * giga), fits(2 * giga, 0, 1 << 24, 5 * giga), fits(2 * giga, 2 * giga, 0, 5 * giga), fits(2 * giga, 4 * giga, 0, 5 * giga)], [1, 2, 1, 0]);
    assert_eq!(fits(u64::MAX, u64::MAX, u32::MAX, u64::MAX), 0);
    // What the text takes of the machine's own memory is that of the layers that are not on the card.
    assert_eq!([0, 1, 2, 3].map(|away| oo_engine::model::holds(&head, 1 << 20, away)), [128 << 20, 64 << 20, 0, 0]);
    // Where one layer in so many keeps the text, the others take no room for it: a long one goes on the card too.
    let bytes = small("llama").0.with("llama.full_attention_interval", 4, &4u32.to_le_bytes()).file();
    let head = oo_infer::gguf::Gguf::read(&bytes[..], bytes.len() as u64).unwrap();
    assert_eq!([(1 << 24, 3 * giga), (1 << 24, 4 * giga), (1 << 25, 3 * giga), (1 << 25, 4 * giga), (1 << 25, 5 * giga)].map(|(room, free)| oo_engine::model::fitting(&head, 2 * giga, 0, room, free)), [1, 2, 0, 1, 2]);
}

#[test]
fn tk11_our_own_graph_on_a_card() {
    let folder = ["/usr/local/lib/ollama", "/usr/lib/ollama"].into_iter().map(PathBuf::from).find(|folder| folder.join("libggml-base.so").exists());
    let Some(folder) = folder else { return println!("NOT PLAYED: no ggml") };
    let ggml = oo_ggml::Ggml::open(&folder).unwrap();
    let path = endless("qwen35");
    let words: Vec<u32> = (0..60).map(|at| at * 7 % 40).collect();
    // With OO_CARD=cuda_v13 (or another folder of ggml's) it is the card itself, which says what was taken of it.
    let real = std::env::var("OO_CARD").ok().map(|kind| ggml.cards(&kind).unwrap());
    let open = |cards: bool, layers: Option<u16>, bytes: u64| {
        let asked = Asked { folder: folder.clone(), cards: None, layers, threads: 1, room: 300, bytes, way: Some(Way::Own), parts: Vec::new(), eyes: None };
        Model::open_on(ggml, &path, asked, if cards { real.clone().unwrap_or_else(|| vec![ggml.processor_as_card()]) } else { Vec::new() })
    };
    let due = open(false, None, 1 << 30).unwrap();
    assert!((due.layers, due.cards.len(), due.held) == (0, 0, 0));
    let due = due.session().unwrap().read(&words).unwrap();
    for (layers, told) in [(Some(0), 0), (Some(1), 1), (Some(999), 7), (None, 7)] {
        let made = open(true, layers, 1 << 30).unwrap();
        assert_eq!((made.layers, made.cards.len()), (told, usize::from(told > 0)), "{layers:?}");
        assert!(real.is_none() || (made.held > 0) == (told > 0), "{layers:?}: {} bytes", made.held);
        let said = made.session().unwrap().read(&words).unwrap();
        assert!(said.iter().zip(&due).all(|(one, other)| (one - other).abs() < 1e-3), "{layers:?}");
    }
    // Without the room for a text: what was asked for is refused, what was left to us goes with fewer.
    assert!(open(true, Some(2), 1000).is_err());
    assert!(open(true, None, 1000).is_ok_and(|made| made.layers == 0 && made.why.iter().any(|why| why.contains("layers on the card"))));
}

#[test]
fn tk12_words_ahead_change_nothing_that_is_written() {
    for family in ["llama", "qwen35"] {
        let (model, other) = (endless(family), endless(family));
        let Some(mut engine) = Engine::open(model, json!({"room": 2048})) else { return };
        let mut plain = Engine::open(other, json!({"room": 2048})).unwrap();
        let mut ahead = 0;
        for (at, more) in [json!({}), json!({"temperature": 0.7, "seed": 5}), json!({"temperature": 1.5, "seed": 9, "repeat_penalty": 1.1}), json!({"stops": ["55"]}), json!({"most": 5})].into_iter().enumerate() {
            // A small model soon says the same again.
            let mut asked = json!({"text": "12571257125712", "temperature": 0, "most": 300, "ahead": true});
            more.as_object().unwrap().iter().for_each(|(name, value)| asked[name] = value.clone());
            let (said, _, end) = engine.write(asked.clone());
            asked["ahead"] = json!(false);
            let (due, _, without) = plain.write(asked);
            assert_eq!(said, due, "{family} {at}");
            assert!(without["written"]["ahead"] == 0 && end["written"]["words"] == without["written"]["words"], "{end} {without}");
            ahead += end["written"]["ahead"].as_u64().unwrap();
        }
        assert!(ahead > 30, "{family}: {ahead}");
        // Ended in the middle of a guess that went on rightly: what was not written was not read, and the next question,
        // which says it, is answered as by one that never guessed.
        let asked = |text: &str, stops: Json| json!({"text": text, "temperature": 0, "most": 200, "stops": stops, "ahead": true});
        let start = "12571257125712";
        let whole = engine.write(asked(start, json!([]))).0;
        for cut in (60..90).step_by(3) {
            let stop = &whole[cut..cut + 9];
            let mut asks = asked(start, json!([stop]));
            let first = engine.write(asks.clone()).0;
            asks["ahead"] = json!(false);
            assert!(whole.starts_with(&first) && first == plain.write(asks).0);
            let next = format!("{start}{}", &whole[..cut + 40]);
            let mut asks = asked(&next, json!([]));
            let (said, read, _) = engine.write(asks.clone());
            asks["ahead"] = json!(false);
            let (due, without, _) = plain.write(asks);
            assert_eq!((said, &read["held"]), (due, &without["held"]), "{family}, cut at {cut}");
        }
    }
}

#[test]
fn tk13_an_answer_ends_as_without_guesses_where_they_have_no_room() {
    let long = "0123456789".repeat(8);
    let form = json!({"type": "string", "const": long.repeat(3)});
    for family in ["llama", "qwen35"] {
        let mut same = 0;
        for bytes in (100..340).step_by(12).map(|many| many << 10) {
            let Some(mut engine) = Engine::open(endless(family), json!({"room": 600, "bytes": bytes})) else { return };
            if engine.opened["opened"].is_null() {
                continue;
            }
            let mut asked = json!({"text": "0120", "schema": form, "temperature": 0, "most": 260, "ahead": false});
            let (due, _, without) = engine.write(asked.clone());
            if without["written"].is_null() {
                continue;
            }
            asked["ahead"] = json!(true);
            let (said, _, end) = engine.write(asked);
            assert_eq!((said, &end["written"]["words"]), (due, &without["written"]["words"]), "{family}, {bytes}: {end}");
            same += 1;
        }
        assert!(same > 3, "{family}: {same}");
    }
}

#[test]
fn tk21_nothing_is_thought_where_nothing_is_to_be() {
    let words: Vec<String> = ["self", "user", "ok", "stop", "\u{120}to=", "\u{120}to=self", "\u{120}to=user"].map(String::from).to_vec();
    let (made, mut tensors) = of_words("qwen3", &words, &["<|start|>", "<|who|>", "<|text|>", "<|end|>", "<|done|>"]);
    tensors[0].2[3 * WIDTH..4 * WIDTH].fill(0.0);
    // Its bytes say nothing, and its words the same: each is as likely as the others after one of them.
    tensors[1].2.fill(1.0);
    let (one, rows) = (tensors[0].2[..WIDTH].to_vec(), &mut tensors[0].2);
    rows[12 * WIDTH..].fill(0.0);
    (0..12).filter(|word| *word != 3).for_each(|word| rows[word * WIDTH..(word + 1) * WIDTH].iter_mut().zip(&one).for_each(|(to, of)| *to = of * 4.0));
    let template = "{% for m in messages %}{% if m.role == 'assistant' and m.thinking %}<|start|><|who|> to=self<|text|>{{ m.thinking }}<|end|>{% endif %}<|start|><|who|>{% if m.role == 'assistant' %} to=user{% endif %}<|text|>{{ m.content }}<|done|>{% endfor %}\
{% if add_generation_prompt %}<|start|><|who|>{% endif %}";
    let file = made.with("tokenizer.chat_template", 8, &text(template.as_bytes())).model(&tensors, |_| 0);
    let Some(mut engine) = Engine::open(file, json!({"room": 4096})) else { return };
    assert!(engine.opened["opened"]["knows"].as_array().unwrap().contains(&json!("still")), "{}", engine.opened);
    let mut thinks = |still: bool| {
        (0..600u32).filter(|seed| {
            engine.ask(json!({"id": 1, "write": {"messages": [{"role": "user", "content": "ok"}], "temperature": 1.0, "seed": seed, "most": 12, "still": still}}));
            let mut thought = false;
            loop {
                let one = engine.next();
                assert!(one["refused"].is_null(), "{one}");
                thought |= one["thought"].is_string();
                if one["written"].is_object() {
                    return thought;
                }
            }
        }).count()
    };
    let (free, still) = (thinks(false), thinks(true));
    assert!(free > 3 && still == 0, "{free} thoughts where it may, {still} where it may not");
}

#[test]
fn tk22_whether_its_calls_can_be_read_again() {
    let each = |tool: &str, call: &str, first: &str| format!("{{% for m in messages %}}{first}<|im_start|>{{{{ m.role }}}}\n{{{{ m.content }}}}{{% if m.role == 'tool' %}}{tool}{{% endif %}}\
{{% for c in m.tool_calls %}}{call}<tool_call>\n{{\"name\": \"{{{{ c.function.name }}}}\", \"arguments\": {{{{ c.function.arguments|tojson }}}}}}\n</tool_call>{{% endfor %}}<|im_end|>\n{{% endfor %}}{{% if add_generation_prompt %}}<|im_start|>assistant\n{{% endif %}}");
    let long = "{% if c.id|length != 9 %}{{ raise_exception('an id of nine letters') }}{% endif %}";
    let turns = "{% if m.role == 'user' and not loop.first and messages[loop.index0 - 1].role == 'tool' %}{{ raise_exception('in turn') }}{% endif %}";
    let silent = "{% for m in messages %}{% if m.role != 'tool' %}<|im_start|>{{ m.role }}\n{{ m.content }}{% for c in m.tool_calls %}{{ c.function.name }}{{ c.function.arguments|tojson }}{% endfor %}<|im_end|>{% endif %}{% endfor %}";
    let none = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    for (what, template, due) in [
        ("as they are", each("", "", ""), true), ("an id of its own", each("", long, ""), false), ("a person after a result", each("", "", turns), false),
        ("a result twice", each("{{ m.content }}", "", ""), false), ("no result", silent.into(), false), ("no call", none.into(), false), ("a mistake", "{{ raise_exception('no') }}".into(), false),
    ] {
        let (made, tensors) = of_words("qwen3", &[], &["<|im_start|>", "<|im_end|>"]);
        let file = made.with("tokenizer.chat_template", 8, &text(template.as_bytes())).model(&tensors, |_| 0);
        let Some(engine) = Engine::open(file, json!({})) else { return };
        assert_eq!(engine.opened["opened"]["replays"], due, "{what}: {}", engine.opened);
    }
}
