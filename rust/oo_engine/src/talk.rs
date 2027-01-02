//! What is asked of the engine and what it answers: one line of JSON each, on its two pipes.
//!
//! It has no address and listens to nothing: only the program that started it can speak to it. The first line opens the
//! model; then each asks for a text (`write`), for vectors (`vector`), for the length of a conversation (`count`), or
//! that what is being written stops (`stop`). An answer carries the `id` of what was asked.
use std::collections::{BTreeSet, VecDeque};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use oo_infer::template::apart::{Apart, Whose};
use oo_infer::template::{Now, Rendered};
use serde_json::{json, Value as Json};

use crate::flow::Flow;
use crate::model::{Alphabet, Asked, Model, Way};
use crate::pick::{Picked, Picker, Taste};
use crate::reading::{Reading, Reads};
use crate::rule::{of, Part, Rules, Walk};
use crate::said::{Listener, Said, State};
use crate::schema::Schemas;
use crate::shape::{flat, learn, Bit, Heads, Kit, Shape};

/// What can be asked of it that one built before did not know, and would have left aside without a word.
const KNOWS: [&str; 3] = ["thought", "on", "still"];
/// The longest line that is read.
const LONGEST: u64 = 1 << 26;
/// An answer of so few words is a verdict: no talk goes on from it, and where it starts is not saved.
const NO_TALK: u64 = 4;
/// The most answers whose chances are asked at once.
const AMONG: usize = 256;

/// The lines asked, one by one; one that is no JSON or is too long ends them.
pub fn lines(mut from: impl BufRead, mut each: impl FnMut(Json) -> bool) {
    loop {
        let mut line = Vec::new();
        match from.by_ref().take(LONGEST).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => match serde_json::from_slice(&line) {
                Ok(asked) if line.ends_with(b"\n") => {
                    if !each(asked) {
                        return;
                    }
                }
                _ => return,
            },
        }
    }
}

fn whole(asked: &Json, name: &str, usual: u64) -> Result<u64, String> {
    match &asked[name] {
        Json::Null => Ok(usual),
        said => said.as_u64().ok_or_else(|| format!("{name} is no whole number")),
    }
}

fn real(asked: &Json, name: &str, usual: f32) -> Result<f32, String> {
    match &asked[name] {
        Json::Null => Ok(usual),
        said => said.as_f64().map(|said| said as f32).ok_or_else(|| format!("{name} is no number")),
    }
}

fn texts(asked: &Json, name: &str) -> Result<Vec<String>, String> {
    let no = || format!("{name} is no list of texts");
    match &asked[name] {
        Json::Null => Ok(Vec::new()),
        said => said.as_array().ok_or_else(no)?.iter().map(|text| text.as_str().map(str::to_string).ok_or_else(no)).collect(),
    }
}

/// The model a first line asks for.
pub fn open(asked: &Json) -> Result<Model, String> {
    let text = |name: &str| asked[name].as_str().ok_or_else(|| format!("{name} is not said"));
    let small = |name: &str, usual: u64| u16::try_from(whole(asked, name, usual)?).map_err(|_| format!("{name} is too large"));
    let way = match asked["way"].as_str() {
        None => None,
        Some("own") => Some(Way::Own),
        Some("llama.cpp") => Some(Way::Stands),
        Some(_) => return Err("way is not known".into()),
    };
    let room = u32::try_from(whole(asked, "room", 4096)?).map_err(|_| "room is too large")?;
    let made = Asked {
        folder: PathBuf::from(text("libraries")?), cards: asked["cards"].as_str().map(str::to_string),
        layers: if asked["layers"].is_null() { None } else { Some(small("layers", 0)?) },
        threads: small("threads", 4)?, room, bytes: whole(asked, "bytes", 4 << 30)?, way,
        parts: texts(asked, "parts")?.into_iter().map(PathBuf::from).collect(), eyes: asked["eyes"].as_str().map(PathBuf::from),
    };
    Model::open(Path::new(text("model")?), made)
}

/// What is said of a model once it is open.
pub fn opened(model: &Model) -> Json {
    let cards: Vec<Json> = model.cards.iter().map(|card| json!({"name": card.name, "model": card.model})).collect();
    let settings: serde_json::Map<String, Json> = model.settings.iter().map(|(name, number)| {
        // A count is a whole number, and is written as one.
        (name.to_string(), if number.fract() == 0.0 && number.abs() < 1e9 { json!(*number as i64) } else { json!(number) })
    }).collect();
    json!({"opened": {
        "family": model.family, "way": model.way().name(), "longest": model.longest(), "room": model.room(), "cards": cards,
        "layers": model.layers, "held": model.held, "sees": model.sees(), "talks": model.template.is_some(), "why": model.why, "settings": settings,
        "knows": KNOWS,
    }})
}

pub struct Talk<'m> {
    model: &'m Model,
    templates: Apart,
    reading: Option<Reading<Box<dyn Reads + 'm>>>,
    /// The most bytes of readings that are kept aside.
    aside: usize,
    shape: Option<(String, Rc<Shape>)>,
    alphabet: Option<Alphabet>,
}

impl Reads for Box<dyn Reads + '_> {
    fn words(&self) -> &[u32] {
        (**self).words()
    }
    fn goes_back(&self) -> bool {
        (**self).goes_back()
    }
    fn whole(&self, words: &[u32], at: usize) -> (usize, usize) {
        (**self).whole(words, at)
    }
    fn keep(&mut self, words: usize) -> usize {
        (**self).keep(words)
    }
    fn read(&mut self, words: &[u32]) -> Result<Vec<f32>, String> {
        (**self).read(words)
    }
    fn ahead(&mut self, words: &[u32]) -> Result<Option<Vec<f32>>, String> {
        (**self).ahead(words)
    }
    fn stay(&mut self, words: usize) -> Result<(), String> {
        (**self).stay(words)
    }
    fn weighs(&self) -> u64 {
        (**self).weighs()
    }
    fn save(&mut self) -> Result<Vec<u8>, String> {
        (**self).save()
    }
    fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), String> {
        (**self).restore(bytes, words)
    }
}

impl<'m> Talk<'m> {
    pub fn new(model: &'m Model, templates: Apart, aside: usize) -> Talk<'m> {
        Talk { model, templates, reading: None, aside, shape: None, alphabet: None }
    }

    /// Whether the model's own template writes again the calls of a turn and what they gave back, each once and in order:
    /// two in a message, one after its result, then a line of the caller's. Some refuse a call's name they did not
    /// give, or a person who speaks after a result.
    pub fn replays(&mut self) -> bool {
        let Some(source) = self.model.template.clone() else { return false };
        let as_text = self.shape(&source).calls.as_ref().is_some_and(|calls| calls.as_text);
        let call = |id: &str, name: &str, place: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": json!({"place": place}).to_string()}});
        let gave = |id: &str, said: &str| json!({"role": "tool", "tool_call_id": id, "content": said});
        let messages = [
            json!({"role": "system", "content": "oosys"}), json!({"role": "user", "content": "ooask"}),
            json!({"role": "assistant", "content": "", "tool_calls": [call("call_1", "oolook", "ooone"), call("call_2", "oolook", "ootwo")]}),
            gave("call_1", "oogot"), gave("call_2", "oohad"),
            json!({"role": "assistant", "content": "", "tool_calls": [call("call_3", "ooread", "oothree")]}), gave("call_3", "ooend"),
            json!({"role": "user", "content": "oonow"}),
        ];
        let of = |name: &str| json!({"type": "function", "function": {"name": name, "description": "oo", "parameters": {"type": "object", "properties": {"place": {"type": "string"}}, "required": []}}});
        let asked = json!({"tools": [of("oolook"), of("ooread")], "now": [2026, 1, 1, 0, 0, 0]});
        let written = ["ooask", "oolook", "ooone", "oolook", "ootwo", "oogot", "oohad", "ooread", "oothree", "ooend", "oonow"];
        // After a result, after two, and after the caller's line: wherever an answer is asked for.
        [(5, 7), (7, 10), (8, 11)].into_iter().all(|(upto, due)| {
            let Ok(made) = self.rendered(&source, &fitted(&json!(messages[..upto]), as_text), &asked, true) else { return false };
            let mut rest = made.text.as_str();
            written[..due].iter().all(|word| rest.find(word).map(|at| rest = &rest[at + word.len()..]).is_some())
                && written[1..due].iter().filter(|word| !word.starts_with("oolook") && !word.starts_with("ooread")).all(|word| made.text.matches(word).count() == 1)
        })
    }

    /// Answer what is asked until no one asks any more.
    pub fn serve(&mut self, asked: &Receiver<Json>, out: &mut impl Write) -> std::io::Result<()> {
        while let Ok(one) = asked.recv() {
            let id = one["id"].clone();
            let answer = if one["write"].is_object() {
                self.write(&one["write"], &id, asked, out)?
            } else if one["count"].is_object() {
                self.asked(&one["count"]).map(|question| json!({"counted": self.model.takes(&question.words)}))
            } else if one["vector"].is_object() {
                self.vectors(&one["vector"])
            } else if !one["stop"].is_null() {
                // What it was to stop has ended by itself.
                continue;
            } else {
                Err("this is not known here".into())
            };
            let mut answer = answer.unwrap_or_else(|why| json!({"refused": why}));
            answer["id"] = id;
            say(out, &answer)?;
        }
        Ok(())
    }

    /// The words asked for, and where the question ends: what comes after it opens the answer.
    fn asked(&mut self, asked: &Json) -> Result<Question, String> {
        if let Some(text) = asked["text"].as_str() {
            let words = self.model.cut(text)?;
            return Ok(Question { begins: 0, turn: words.len(), words, opened: String::new(), shape: None, on: false });
        }
        if !asked["messages"].is_array() {
            return Err("neither messages nor a text".into());
        }
        let source = asked["template"].as_str().or(self.model.template.as_deref()).ok_or("this model says of no conversation how it is written")?.to_string();
        let shape = self.shape(&source);
        let mut messages = fitted(&asked["messages"], shape.calls.as_ref().is_some_and(|calls| calls.as_text));
        let (places, pictures) = pictures(&mut messages)?;
        let seen: Vec<(String, Vec<u32>)> = places.into_iter().zip(self.model.look(&pictures)?).collect();
        let opens = asked["opens"].as_bool().unwrap_or(true);
        let mut made = self.rendered(&source, &messages, asked, opens)?;
        let mut opened = made.text[made.given.last().map_or(0, |last| last.end)..].to_string();
        // An answer that goes on: what opens it is the program's, what is written of it are words like the caller's.
        let on = match &asked["on"] {
            Json::Null => None,
            said => Some(said.as_str().ok_or("on is no text")?),
        };
        if let Some(on) = on.filter(|_| opens) {
            let lead = shape.answers(&opened);
            made.text.push_str(&lead);
            opened.push_str(&lead);
            made.given.push(made.text.len()..made.text.len() + on.len());
            made.text.push_str(on);
        }
        let words = self.model.conversation(&made, &seen)?;
        // A template that cannot say the question alone leaves the whole as the place to come back to.
        let turn = if opens { self.rendered(&source, &messages, asked, false).and_then(|made| self.model.conversation(&made, &seen)).ok() } else { None };
        let turn = turn.map_or(words.len(), |alone| alone.iter().zip(&words).take_while(|(one, two)| one == two).count());
        // Written once more for that, by the families it serves, where an answer is to come.
        let looked = opens && asked["most"].as_u64().unwrap_or(u64::MAX) > NO_TALK && self.reading.as_ref().is_none_or(|reading| !reading.goes_back());
        let begins = if looked { self.begins(&source, &messages, asked, &seen, &words) } else { 0 };
        Ok(Question { words, begins, turn, opened, shape: Some(shape), on: on.is_some() })
    }

    /// How this template's model writes its thoughts and its calls: learned once.
    fn shape(&mut self, source: &str) -> Rc<Shape> {
        if let Some((_, shape)) = self.shape.as_ref().filter(|(known, _)| known == source) {
            return shape.clone();
        }
        // Any day will do, where a template says which it is.
        let shape = Rc::new(learn(source, |messages, tools, opens| {
            self.rendered(source, messages, &json!({"tools": tools, "now": [2026, 1, 1, 0, 0, 0]}), opens).map(|made| made.text)
        }));
        self.shape = Some((source.into(), shape.clone()));
        shape
    }

    /// Where the last message begins, if a person says it: up to there, the conversation is written as it is with another
    /// message in its place. 0 where that is not known.
    fn begins(&self, source: &str, messages: &Json, asked: &Json, seen: &[(String, Vec<u32>)], words: &[u32]) -> usize {
        let Some(last) = messages.as_array().and_then(|all| all.last()).filter(|last| last["role"] == "user") else { return 0 };
        // One that starts otherwise, whatever this one starts with.
        let other = if last["content"].as_str().is_some_and(|said| said.trim_start().starts_with('.')) { "?" } else { "." };
        let mut messages = messages.clone();
        if let Some(last) = messages.as_array_mut().and_then(|all| all.last_mut()) {
            last["content"] = other.into();
        }
        let made = self.rendered(source, &messages, asked, false).and_then(|made| self.model.conversation(&made, seen));
        made.map_or(0, |other| other.iter().zip(words).take_while(|(one, two)| one == two).count())
    }

    fn rendered(&self, source: &str, messages: &Json, asked: &Json, opens: bool) -> Result<Rendered, String> {
        let opens = Json::Bool(opens);
        let mut names: Vec<(&str, Whose, &Json)> = vec![("messages", Whose::Messages, messages), ("add_generation_prompt", Whose::Own, &opens)];
        if some(&asked["tools"]) {
            names.push(("tools", Whose::Given, &asked["tools"]));
        }
        // What the caller sets for this template, then what it brings to it: a tool's words are not the program's.
        for (key, whose) in [("sets", Whose::Own), ("brings", Whose::Given)] {
            names.extend(asked[key].as_object().into_iter().flatten().map(|(name, value)| (name.as_str(), whose, value)));
        }
        let vocab: Vec<(&str, Json)> = self.model.vocab().into_iter().flat_map(|vocab| vocab.said()).map(|(name, said)| (name, Json::String(said))).collect();
        names.extend(vocab.iter().filter(|(name, _)| asked["sets"][*name].is_null()).map(|(name, value)| (*name, Whose::Own, value)));
        let at = |place: usize| asked["now"][place].as_i64().unwrap_or(0);
        let now = Now { year: at(0) as i32, month: at(1) as u32, day: at(2) as u32, hour: at(3) as u32, minute: at(4) as u32, second: at(5) as u32 };
        self.templates.render(source, &names, now).map_err(|why| why.0)
    }

    /// The words that open each of the answers asked after: alone, or after a space. Each must be one word of the model.
    fn among(&self, asked: &Json) -> Result<Vec<Vec<u32>>, String> {
        let all = texts(asked, "among")?;
        if all.len() > AMONG {
            return Err(format!("{} answers to weigh, where {AMONG} may be", all.len()));
        }
        all.into_iter().map(|one| {
            let mut words = Vec::new();
            // Nothing, or a space, is no answer.
            for said in [one.clone(), format!(" {one}")].into_iter().filter(|_| !one.trim().is_empty()) {
                if let [word] = self.model.cut(&said)?[..] {
                    words.push(word);
                }
            }
            words.dedup();
            if words.is_empty() { Err(format!("{one:?} is no single word of this model")) } else { Ok(words) }
        }).collect()
    }

    fn vectors(&self, asked: &Json) -> Result<Json, String> {
        let made: Result<Vec<Vec<f32>>, String> = texts(asked, "texts")?.iter().map(|text| self.model.vector(&self.model.framed(text)?)).collect();
        Ok(json!({"vectors": made?}))
    }

    /// What an answer is held to and how it is told apart.
    fn form(&self, asked: &Json, question: &Question) -> Result<Form, String> {
        let Some(shape) = question.shape.as_ref().filter(|_| asked["raw"] != true) else {
            return Ok(Form { listener: Listener::new(None, None, false), enough: None, kit: None, answer: Form::answer(asked)? });
        };
        let spell = |text: &str| self.model.spell(text);
        let answer = Form::answer(asked)?;
        // An answer that has a form of its own holds no call.
        let kit = if some(&asked["tools"]) && answer.is_none() { Some(Kit::new(shape, &asked["tools"], &question.opened, &spell)?) } else { None };
        let opened = shape.thought.as_ref().is_some_and(|[open, _]| question.opened.trim_end().ends_with(open.as_str()));
        let thought = match &shape.thought {
            Some([open, close]) => Some([flat(&spell(open)?), flat(&spell(close)?)]),
            None => None,
        };
        let enough = match (whole(&asked["thought"], "most", 0)?, &shape.thought) {
            (most, Some([_, close])) if most > 0 => {
                let say = asked["thought"]["say"].as_str().unwrap_or("");
                let mut ends = self.model.cut(&format!("\n{say}\n"))?;
                for bit in spell(close)? {
                    match bit {
                        Bit::Word(word, _) => ends.push(word),
                        Bit::Letters(text) => ends.extend(self.model.cut(&text)?),
                    }
                }
                ends.extend(self.model.cut("\n\n")?);
                Some(Enough { most, ends, spent: 0, last: String::new() })
            }
            _ => None,
        };
        let heads = match &shape.heads {
            Some(Heads { between, thought, answer, body }) => {
                Some(Heads { between: flat(&spell(between)?), thought: flat(&spell(thought)?), answer: flat(&spell(answer)?), body: flat(&spell(body)?) })
            }
            None => None,
        };
        let listener = Listener::new(thought, kit.as_ref(), opened).headed(heads);
        let listener = if asked["still"] == true {
            let names = asked["tools"].as_array().into_iter().flatten().filter_map(|tool| tool["function"]["name"].as_str());
            listener.still(names.map(str::to_string).collect())
        } else {
            listener
        };
        Ok(Form { listener: if question.on { listener.answering() } else { listener }, enough, kit, answer })
    }

    fn write(&mut self, asked: &Json, id: &Json, others: &Receiver<Json>, out: &mut impl Write) -> std::io::Result<Result<Json, String>> {
        let ready = self.asked(asked).and_then(|question| {
            let usual = Taste::default();
            let taste = Taste {
                warmth: real(asked, "temperature", usual.warmth)?, best: whole(asked, "top_k", 0)? as usize, most: real(asked, "top_p", usual.most)?,
                near: real(asked, "min_p", usual.near)?, repeat: real(asked, "repeat_penalty", usual.repeat)?, present: real(asked, "presence_penalty", 0.0)?,
                often: real(asked, "frequency_penalty", 0.0)?, looks: whole(asked, "repeat_last_n", usual.looks as u64)? as usize, seed: whole(asked, "seed", 0)?,
            };
            let room = self.model.room() as usize;
            let count = self.model.takes(&question.words);
            if count == 0 || count >= room {
                return Err(format!("{count} words to read, where {room} have room"));
            }
            let most = (whole(asked, "most", u64::MAX)?).min((room - count) as u64);
            let (form, among) = (self.form(asked, &question)?, self.among(asked)?);
            if self.reading.is_none() {
                self.reading = Some(Reading::new(self.model.session()?, self.aside));
            }
            Ok((question, form, Picker::new(taste), most, Flow::new(texts(asked, "stops")?), among))
        });
        let (Question { words, begins, turn, .. }, Form { mut listener, mut enough, kit, mut answer }, mut picker, most, mut flow, among) = match ready {
            Ok(ready) => ready,
            Err(why) => return Ok(Err(why)),
        };
        let Some(reading) = &mut self.reading else { return Ok(Err("no reading".into())) };
        // Between two pieces of a long text, whether to go on; and how far it is.
        let mut gone = false;
        let all = words.len();
        let mut go = |read: usize| {
            let told = say(out, &json!({"id": id, "reading": {"read": read, "of": all}}));
            gone |= told.is_err();
            loop {
                match others.try_recv() {
                    Ok(one) if !one["stop"].is_null() && one["stop"] == *id => return false,
                    Ok(other) => gone |= say(out, &json!({"id": other["id"], "refused": "the engine is writing"})).is_err(),
                    Err(TryRecvError::Empty) => return !gone,
                    Err(TryRecvError::Disconnected) => return false,
                }
            }
        };
        reading.begins = begins;
        let (mut awaited, cost) = match reading.reach(&words, if most > NO_TALK { turn } else { 0 }, &mut go) {
            Ok(Some(read)) => read,
            Ok(None) => return Ok(Ok(json!({"written": {"words": 0, "calls": 0, "why": "stopped", "cut": false, "seconds": 0.0}}))),
            Err(why) => {
                self.reading = None;
                return Ok(Err(why));
            }
        };
        // What was asked of the form and is not held to: who asked has it to check.
        let loose: BTreeSet<&String> = kit.iter().flat_map(|kit| &kit.loose).chain(answer.iter().flat_map(|(_, loose)| loose)).collect();
        let mut read = json!({"words": cost.words, "held": cost.held, "seconds": cost.seconds, "loose": loose});
        if !among.is_empty() {
            read["among"] = json!(chances(&awaited, &among));
        }
        say(out, &json!({"id": id, "read": read}))?;
        if kit.is_some() || answer.is_some() {
            self.alphabet.get_or_insert_with(|| self.model.alphabet());
        }
        let mut answer = answer.take().map(|(walk, _)| walk);
        // Told so, words are guessed ahead whatever it takes, or never; else for as long as it is faster.
        let ahead = asked["ahead"] != false;
        reading.ahead.always = asked["ahead"] == true;
        let model = self.model;
        let began = Instant::now();
        let mut said = words;
        let (mut written, mut calls) = (0u64, 0u64);
        let mut walk: Option<Walk> = None;
        let mut sure = 0.0;
        // What the thought is ended with, once it is long enough: said for the model, word by word, and nothing to doubt.
        let mut due = VecDeque::new();
        let mut cut = false;
        let why = loop {
            if written >= most {
                break "room";
            }
            match others.try_recv() {
                Ok(one) if !one["stop"].is_null() && one["stop"] == *id => break "stopped",
                Ok(other) => say(out, &json!({"id": other["id"], "refused": "the engine is writing"}))?,
                Err(TryRecvError::Empty) => {}
                // No one is there to read it.
                Err(TryRecvError::Disconnected) => break "stopped",
            }
            // The answer has its form from its first letter, once nothing is thought any more.
            if !matches!(listener.state, State::Thought | State::Head) && answer.is_some() {
                walk = answer.take();
            }
            let picked = match (&mut walk, &self.alphabet) {
                _ if !due.is_empty() => due.pop_front().map(|word| Picked { word, sure: 1.0 }),
                (Some(walk), Some(alphabet)) => {
                    let ends = walk.whole();
                    picker.pick(&awaited, &said, Some(&mut |word| alphabet.may(walk, word) || ends && model.ends(word)))
                }
                _ if listener.still_heads() => picker.pick(&awaited, &said, Some(&mut |word| !listener.strays(&model.flat(word)))),
                _ => picker.pick(&awaited, &said, None),
            };
            let Some(picked) = picked else {
                if walk.as_ref().is_some_and(Walk::lost) {
                    return Ok(Err("a form with more ways through than can be followed".into()));
                }
                break "no word";
            };
            // What ends an answer may also be the last word of a call: the rule says so.
            let held = match (&mut walk, &self.alphabet) {
                (Some(walk), Some(alphabet)) => alphabet.may(walk, picked.word),
                _ => false,
            };
            if model.ends(picked.word) && !held {
                break "end";
            }
            (written, sure) = (written + 1, picked.sure);
            said.push(picked.word);
            if let (Some(walk), Some(alphabet)) = (&mut walk, &self.alphabet) {
                alphabet.step(walk, picked.word);
            }
            let thinks = matches!(listener.state, State::Thought);
            let mut heard = Vec::new();
            for piece in model.say(picked.word, &mut flow) {
                heard.extend(listener.hear(&piece));
            }
            if let (true, State::Thought, Some(all), false) = (thinks, listener.state, &mut enough, cut) {
                if all.heard(&heard) {
                    cut = true;
                    due.extend(all.ends.drain(..));
                }
            }
            calls += tell(out, id, heard, sure)?;
            if let (Some(kit), State::Call) = (&kit, listener.state) {
                let form = walk.get_or_insert_with(|| {
                    let mut form = kit.walk();
                    form.step(listener.held().as_bytes());
                    form
                });
                // Whole, or begun with what begins no call of these tools.
                let over = form.over();
                if over {
                    calls += tell(out, id, listener.call(kit), sure)?;
                    walk = None;
                }
                flow.held_to = !over;
            } else if walk.as_ref().is_some_and(Walk::over) {
                break "whole";
            }
            if model.ends(picked.word) {
                break "end";
            }
            if flow.ended {
                break "stop text";
            }
            // The last word that has room is not read: nothing comes after it.
            if written < most {
                match reading.next(&said, if ahead { (most - written - 1).min(1 << 10) as usize } else { 0 }, oo_llama::NAMES) {
                    Ok(next) => awaited = next,
                    Err(why) => {
                        self.reading = None;
                        return Ok(Err(why));
                    }
                }
            }
        };
        let spared = reading.spared;
        if let Err(why) = reading.settle() {
            self.reading = None;
            return Ok(Err(why));
        }
        if let Some(piece) = flow.close() {
            calls += tell(out, id, listener.hear(&piece), sure)?;
        }
        if let (Some(kit), State::Call, true) = (&kit, listener.state, walk.as_ref().is_some_and(Walk::whole)) {
            calls += tell(out, id, listener.call(kit), sure)?;
        }
        calls += tell(out, id, listener.end(), sure)?;
        Ok(Ok(json!({"written": {"words": written, "ahead": spared, "calls": calls, "why": why, "cut": cut, "seconds": began.elapsed().as_secs_f64()}})))
    }
}

/// How likely each of these answers is to be the next word, of all the model could say.
fn chances(awaited: &[f32], among: &[Vec<u32>]) -> Vec<f64> {
    let top = awaited.iter().copied().filter(|one| one.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let part = |one: f32| if one.is_finite() { f64::from(one - top).exp() } else { 0.0 };
    let all: f64 = awaited.iter().copied().map(part).sum();
    among.iter().map(|words| {
        let mine: f64 = words.iter().filter_map(|word| awaited.get(*word as usize)).copied().map(part).sum();
        if all > 0.0 { mine / all } else { 0.0 }
    }).collect()
}

/// What was heard of a word, as it goes out; how many calls there were.
fn tell(out: &mut impl Write, id: &Json, all: Vec<Said>, sure: f32) -> std::io::Result<u64> {
    let mut calls = 0;
    for one in all {
        say(out, &match one {
            Said::Thought(text) => json!({"id": id, "thought": text, "sure": sure}),
            Said::Answer(text) => json!({"id": id, "text": text, "sure": sure}),
            Said::Mark(mark) => json!({"id": id, "mark": mark, "sure": sure}),
            Said::Call(name, given) => {
                calls += 1;
                json!({"id": id, "call": {"name": name, "arguments": given}})
            }
        })?;
    }
    Ok(calls)
}

/// What is asked, in words.
struct Question {
    words: Vec<u32>,
    /// Where the last message begins (0: not known).
    begins: usize,
    /// Where it ends and the answer is opened; and what opens it.
    turn: usize,
    opened: String,
    shape: Option<Rc<Shape>>,
    /// Part of the answer is written already, and is in the words.
    on: bool,
}

/// How long a thought may be, and the words that end one that is longer: what it says last, then its mark.
struct Enough {
    most: u64,
    ends: Vec<u32>,
    /// How many were written; and the last letters of it.
    spent: u64,
    last: String,
}

impl Enough {
    /// One more word of a thought. Past what it may be, it ends where a paragraph does; past a quarter more, where a line
    /// does; past a half more, there.
    fn heard(&mut self, all: &[Said]) -> bool {
        self.spent += 1;
        for one in all {
            if let Said::Thought(text) = one {
                self.last.push_str(text);
            }
        }
        let from = self.last.char_indices().rev().nth(3).map_or(0, |(at, _)| at);
        self.last.drain(..from);
        let (spent, most) = (self.spent as f64, self.most as f64);
        spent >= most && self.last.ends_with("\n\n") || spent >= most * 1.25 && self.last.ends_with('\n') || spent >= most * 1.5
    }
}

struct Form {
    listener: Listener,
    enough: Option<Enough>,
    kit: Option<Kit>,
    /// The rule the whole answer is held to, and what it does not hold to.
    answer: Option<(Walk, BTreeSet<String>)>,
}

impl Form {
    fn answer(asked: &Json) -> Result<Option<(Walk, BTreeSet<String>)>, String> {
        if asked["schema"].is_null() {
            return Ok(None);
        }
        let mut rules = Rules::default();
        let blank = rules.add(of(&[(b' ', b' '), (b'\n', b'\n')]))?;
        let blanks = rules.add(Part::Many(blank, 0, 4))?;
        let mut schemas = Schemas::new(&mut rules, &asked["schema"]);
        let (made, loose) = (schemas.rule(&asked["schema"])?, schemas.loose);
        let start = rules.row(&[blanks, made])?;
        Ok(Some((Walk::new(rules, start), loose)))
    }
}

/// Take the pictures out of a conversation (`images`, in base 64, as each message brings them): what stands for each
/// where it was, before the words that come with it, and its bytes.
fn pictures(messages: &mut Json) -> Result<(Vec<String>, Vec<Vec<u8>>), String> {
    let (mut places, mut out) = (Vec::new(), Vec::new());
    // Nobody can write what stands for a picture without knowing this.
    let secret = RandomState::new().build_hasher().finish();
    for message in messages.as_array_mut().into_iter().flatten() {
        let Some(images) = message.as_object_mut().and_then(|message| message.remove("images")) else { continue };
        let mut stands = String::new();
        for image in images.as_array().into_iter().flatten() {
            let bytes = image.as_str().and_then(unfolded).ok_or("a picture that is not in base 64")?;
            let place = format!("ooseen{secret:016x}n{}x", out.len());
            stands.push_str(&place);
            places.push(place);
            out.push(bytes);
        }
        match &mut message["content"] {
            _ if stands.is_empty() => {}
            Json::Array(parts) => parts.insert(0, json!({"type": "text", "text": stands})),
            content => *content = Json::String(stands + content.as_str().unwrap_or("")),
        }
    }
    Ok((places, out))
}

/// The bytes of a text in base 64, with or without what says of what they are.
fn unfolded(text: &str) -> Option<Vec<u8>> {
    let text = if text.starts_with("data:") { text.split_once("base64,")?.1 } else { text };
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut held, mut bits, mut closed) = (0u32, 0, false);
    for byte in text.bytes().filter(|byte| !byte.is_ascii_whitespace()) {
        let six = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                closed = true;
                continue;
            }
            _ => return None,
        };
        if closed {
            return None;
        }
        (held, bits) = (held << 6 | u32::from(six), bits + 6);
        if bits >= 8 {
            bits -= 8;
            out.push((held >> bits) as u8);
            held &= (1 << bits) - 1;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn some(asked: &Json) -> bool {
    asked.as_array().is_some_and(|all| !all.is_empty())
}

/// The calls of a conversation as its template wants what they hold: an object, or its JSON as a text.
fn fitted(messages: &Json, as_text: bool) -> Json {
    let mut out = messages.clone();
    for message in out.as_array_mut().into_iter().flatten() {
        for call in message.get_mut("tool_calls").and_then(Json::as_array_mut).into_iter().flatten() {
            let call = if call["function"].is_object() { &mut call["function"] } else { call };
            let Some(given) = call.get_mut("arguments") else { continue };
            if as_text && !given.is_string() {
                *given = Json::String(given.to_string());
            } else if let (false, Some(read)) = (as_text, given.as_str().and_then(|text| serde_json::from_str::<Json>(text).ok()).filter(Json::is_object)) {
                *given = read;
            }
        }
    }
    out
}

pub fn say(out: &mut impl Write, what: &Json) -> std::io::Result<()> {
    let mut line = what.to_string();
    line.push('\n');
    out.write_all(line.as_bytes())?;
    out.flush()
}
