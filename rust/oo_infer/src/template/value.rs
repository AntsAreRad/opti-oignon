//! The values a template works on, and its texts, which know who gave each of their words.
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::fmt::Write;
use std::ops::Range;
use std::rc::Rc;

use super::syntax::Macro;
use super::{fault, meter, Fault};
use crate::unicode::{kind, Kind};

/// The longest text a template may make, the most values one may hold, and how deep they may be in one another.
const LONGEST: usize = 1 << 24;
const MOST: usize = 1 << 20;
const DEEPEST: usize = 100;
const TOO_MANY: &str = "the template makes too large a value";

/// A stretch of a text that the caller gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Mark {
    pub(super) start: usize,
    pub(super) end: usize,
    /// Whether the model itself had written it.
    pub(super) model: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Said {
    text: String,
    marks: Vec<Mark>,
    /// What the meter was told.
    held: usize,
}

impl Drop for Said {
    fn drop(&mut self) {
        meter::release(self.held);
    }
}

/// What a text or a list holds beside its letters or its values.
const AROUND: usize = 96;

/// A text, and the stretches of it the caller gave.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Words(Rc<Said>);

impl Words {
    fn made(text: impl FnOnce() -> String, len: usize, marks: Vec<Mark>) -> Words {
        let held = AROUND + len + marks.len() * size_of::<Mark>();
        if !meter::hold(held) {
            return Words::default();
        }
        Words(Rc::new(Said { text: text(), marks, held }))
    }

    /// The template's own words.
    pub fn own(text: impl Into<String>) -> Words {
        let text = text.into();
        let len = text.len();
        Words::made(|| text, len, Vec::new())
    }

    /// The caller's.
    pub fn given(text: impl Into<String>) -> Words {
        Words::by(text.into(), false)
    }

    /// What the model had written, given back by the caller.
    fn by(text: String, model: bool) -> Words {
        let len = text.len();
        let marks = if len == 0 { Vec::new() } else { vec![Mark { start: 0, end: len, model }] };
        Words::made(|| text, len, marks)
    }

    pub fn as_str(&self) -> &str {
        &self.0.text
    }

    pub(super) fn into_parts(self) -> (String, Vec<Mark>) {
        match Rc::try_unwrap(self.0) {
            Ok(mut said) => (std::mem::take(&mut said.text), std::mem::take(&mut said.marks)),
            Err(said) => (said.text.clone(), said.marks.clone()),
        }
    }

    pub(super) fn any_given(&self) -> bool {
        !self.0.marks.is_empty()
    }

    /// The marks of a part, counted from its start.
    fn marks(&self, part: &Range<usize>) -> impl Iterator<Item = Mark> + '_ {
        let (start, end) = (part.start, part.end);
        let from = self.0.marks.partition_point(|mark| mark.end <= start);
        let within = self.0.marks[from..].iter().take_while(move |mark| mark.start < end);
        within.map(move |mark| Mark { start: mark.start.max(start) - start, end: mark.end.min(end) - start, ..*mark })
    }

    pub(super) fn slice(&self, part: Range<usize>) -> Words {
        if part == (0..self.as_str().len()) {
            return self.clone();
        }
        let marks = self.marks(&part).collect();
        let len = part.len();
        Words::made(|| self.as_str()[part].to_string(), len, marks)
    }

    pub(super) fn strip(&self, chars: Option<&str>, left: bool, right: bool) -> Words {
        let gone = |one: char| chars.map_or_else(|| is_space(one), |chars| chars.contains(one));
        let text = self.as_str();
        let start = if left { text.len() - text.trim_start_matches(gone).len() } else { 0 };
        let end = if right { text.trim_end_matches(gone).len() } else { text.len() };
        self.slice(start..end.max(start))
    }

    /// The same change made to each stretch of one giver.
    pub(super) fn change(&self, change: impl Fn(&str) -> String) -> Words {
        // Letter by letter, and some are written longer.
        if !meter::work(self.as_str().len().saturating_mul(4)) {
            return Words::default();
        }
        let (mut out, mut marks, mut at) = (String::with_capacity(self.as_str().len()), Vec::with_capacity(self.0.marks.len()), 0);
        for mark in &self.0.marks {
            out.push_str(&change(&self.as_str()[at..mark.start]));
            let start = out.len();
            out.push_str(&change(&self.as_str()[mark.start..mark.end]));
            if out.len() > start {
                marks.push(Mark { start, end: out.len(), ..*mark });
            }
            at = mark.end;
        }
        out.push_str(&change(&self.as_str()[at..]));
        let len = out.len();
        Words::made(|| out, len, marks)
    }

    pub(super) fn split(&self, by: Option<&str>, most: usize, from_right: bool) -> Vec<Words> {
        let text = self.as_str();
        let mut parts = Vec::new();
        meter::work(text.len());
        let full = |parts: &Vec<Words>| {
            if parts.len() > MOST {
                meter::spend(TOO_MANY);
            }
            meter::spent().is_some()
        };
        let Some(by) = by else {
            let mut rest = 0..text.len();
            loop {
                let trimmed = text[rest.clone()].trim_start_matches(is_space);
                rest.start = rest.end - trimmed.len();
                if trimmed.is_empty() || full(&parts) {
                    return parts;
                }
                if parts.len() == most {
                    parts.push(self.slice(rest));
                    return parts;
                }
                let end = rest.start + trimmed.find(is_space).unwrap_or(trimmed.len());
                parts.push(self.slice(rest.start..end));
                rest.start = end;
            }
        };
        if from_right {
            let mut end = text.len();
            while parts.len() < most && !full(&parts) {
                let Some(at) = text[..end].rfind(by) else { break };
                parts.push(self.slice(at + by.len()..end));
                end = at;
            }
            parts.push(self.slice(0..end));
            parts.reverse();
            return parts;
        }
        let mut start = 0;
        while parts.len() < most && !full(&parts) {
            let Some(at) = text[start..].find(by) else { break };
            parts.push(self.slice(start..start + at));
            start += at + by.len();
        }
        parts.push(self.slice(start..text.len()));
        parts
    }

    /// Its lines without their ends, as Python's `splitlines()` tells them.
    pub(super) fn lines(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let text = self.as_str();
        meter::work(text.len());
        let mut at = 0;
        std::iter::from_fn(move || {
            if at == text.len() {
                return None;
            }
            let start = at;
            let end = text[at..].find(ends_line).map_or(text.len(), |found| at + found);
            let after = &text[end..];
            at = end + if after.starts_with("\r\n") { 2 } else { after.chars().next().map_or(0, char::len_utf8) };
            Some(start..end)
        })
    }
}

fn ends_line(one: char) -> bool {
    matches!(one, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// Python's idea of a space.
pub(super) fn is_space(one: char) -> bool {
    one.is_whitespace() || ('\x1c'..='\x1f').contains(&one)
}

/// A text under way.
#[derive(Default)]
pub(super) struct Build {
    text: String,
    marks: Vec<Mark>,
    held: usize,
}

impl Drop for Build {
    fn drop(&mut self) {
        meter::release(self.held);
    }
}

impl Build {
    fn room(&mut self, len: usize, marks: usize) -> bool {
        if self.text.len() + len > LONGEST {
            meter::spend("the template makes too long a text");
            return false;
        }
        let held = len + marks * size_of::<Mark>();
        // A text of no letter is a step all the same.
        let room = meter::hold(held) && meter::work(8);
        self.held += if room { held } else { 0 };
        room
    }

    /// The template's own words.
    pub(super) fn own(&mut self, text: &str) {
        if self.room(text.len(), 0) {
            self.text.push_str(text);
        }
    }

    pub(super) fn push(&mut self, words: &Words) -> Result<(), Fault> {
        self.part(words, 0..words.as_str().len())
    }

    /// A part of a text, with what is known of its givers.
    pub(super) fn part(&mut self, words: &Words, part: Range<usize>) -> Result<(), Fault> {
        let start = self.text.len();
        for mark in words.marks(&part) {
            let mark = Mark { start: start + mark.start, end: start + mark.end, ..mark };
            if let Some(last) = self.marks.last_mut().filter(|last| last.end == mark.start && last.model == mark.model) {
                last.end = mark.end;
            } else if self.room(0, 1) {
                self.marks.push(mark);
            }
        }
        self.own(&words.as_str()[part]);
        self.bounded()
    }

    fn bounded(&self) -> Result<(), Fault> {
        meter::spent().map_or(Ok(()), fault)
    }

    pub(super) fn done(mut self) -> Words {
        meter::release(std::mem::take(&mut self.held));
        let (mut text, marks) = (std::mem::take(&mut self.text), std::mem::take(&mut self.marks));
        if text.capacity() > text.len() + text.len() / 2 {
            text.shrink_to_fit();
        }
        let len = text.len();
        Words::made(|| text, len, marks)
    }
}

const ROLES: [&str; 8] = ["system", "developer", "user", "assistant", "model", "tool", "function", "ipython"];

/// What a model writes in a message of its own, thoughts and answer: it wrote its marks there itself.
const WRITTEN: [&str; 5] = ["content", "reasoning_content", "reasoning", "thinking", "thought"];

/// What Python made a list as: it writes each in its own way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    List,
    Tuple,
    /// What `keys()`, `values()` and `items()` give, which has no text of its own.
    View,
    /// What `range()` gives, whose text is not that of its numbers.
    Range,
}

/// Values held by another, and how deep they go.
#[derive(Debug)]
pub struct Held<T> {
    pub(super) items: T,
    pub(super) shape: Shape,
    depth: usize,
    /// How many values there are in all, one in another.
    size: usize,
    /// What the meter was told.
    held: usize,
}

impl<T> Drop for Held<T> {
    fn drop(&mut self) {
        meter::release(self.held);
    }
}

/// What a filter gives one by one: it is gone through once, and is no empty list when there is nothing in it.
#[derive(Debug)]
pub struct Once {
    held: Rc<Held<Vec<Value>>>,
    at: Cell<usize>,
    /// A loop left it half gone through: what is left is not known here.
    cut: Cell<bool>,
}

impl Once {
    /// All that was not yet taken.
    pub(super) fn rest(&self) -> Result<Rc<Held<Vec<Value>>>, Fault> {
        if self.cut.get() {
            return fault("what a loop left of a filter's values is not known here");
        }
        let at = self.at.replace(self.held.items.len());
        if at == 0 {
            return Ok(Rc::clone(&self.held));
        }
        match Value::list(self.held.items[at..].to_vec())? {
            Value::List(held) => Ok(held),
            _ => fault("a list that is none"),
        }
    }

    /// The next one, taken.
    pub(super) fn next(&self) -> Result<Option<Value>, Fault> {
        if self.cut.get() {
            return fault("what a loop left of a filter's values is not known here");
        }
        let next = self.held.items.get(self.at.get()).cloned();
        self.at.set(self.at.get() + usize::from(next.is_some()));
        Ok(next)
    }

    pub(super) fn cut(&self) {
        self.cut.set(true);
    }
}

pub type Pairs = Vec<(Value, Value)>;

#[derive(Clone, Debug)]
pub enum Value {
    /// A name with no value: the name.
    Missing(Rc<str>),
    None,
    Truth(bool),
    Whole(i64),
    /// A whole number too large for the one above: its digits.
    Long(Rc<str>),
    Real(f64),
    Text(Words),
    List(Rc<Held<Vec<Value>>>),
    Once(Rc<Once>),
    /// Its keys are texts or whole numbers.
    Map(Rc<Held<Pairs>>),
    /// What `namespace()` makes: the one value a template can change.
    Space(Rc<RefCell<Pairs>>),
    Loop(Rc<Turn>),
    Macro(Rc<Macro>),
    /// One of the functions every template has.
    Function(&'static str),
    /// A method that is named and not called.
    Method,
}

/// Where a loop is.
#[derive(Debug)]
pub struct Turn {
    pub(super) at: usize,
    pub(super) held: Rc<Held<Vec<Value>>>,
}

impl From<&str> for Value {
    /// The caller's words.
    fn from(text: &str) -> Value {
        Value::Text(Words::given(text))
    }
}

impl Value {
    pub fn own(text: impl Into<String>) -> Value {
        Value::Text(Words::own(text))
    }

    pub(super) fn missing(name: &str) -> Value {
        Value::Missing(name.into())
    }

    /// A value of the caller's, every text of it marked as such.
    pub fn given(json: &serde_json::Value) -> Result<Value, Fault> {
        Value::read(json, &|text| Value::from(text))
    }

    /// The messages of a conversation: the caller's, but for who speaks, which templates make their control words of
    /// and which is one of a few names.
    pub fn messages(json: &serde_json::Value) -> Result<Value, Fault> {
        let mut messages = Vec::new();
        for message in json.as_array().ok_or_else(|| Fault("the messages are no list".into()))? {
            let Value::Map(held) = Value::given(message)? else { return fault("a message that is no object") };
            let speaks = message["role"].as_str().is_some_and(|role| role == "assistant" || role == "model");
            let mut pairs = held.items.clone();
            for (key, value) in &mut pairs {
                let Value::Text(key) = &*key else { continue };
                match &*value {
                    Value::Text(role) if key.as_str() == "role" && ROLES.contains(&role.as_str()) => *value = Value::own(role.as_str()),
                    // The arguments of a call are not of these: they may hold anything a user or a tool wrote.
                    _ if speaks && WRITTEN.contains(&key.as_str()) => {
                        *value = Value::read(&message[key.as_str()], &|text| Value::Text(Words::by(text.into(), true)))?;
                    }
                    _ => {}
                }
            }
            messages.push(Value::map(pairs)?);
        }
        Value::list(messages)
    }

    /// A value of the template's.
    pub fn own_json(json: &serde_json::Value) -> Result<Value, Fault> {
        Value::read(json, &|text| Value::own(text))
    }

    fn read(json: &serde_json::Value, text: &dyn Fn(&str) -> Value) -> Result<Value, Fault> {
        use serde_json::Value as Json;
        Ok(match json {
            Json::Null => Value::None,
            Json::Bool(truth) => Value::Truth(*truth),
            Json::Number(number) => {
                let said = number.to_string();
                match (number.as_i64(), said.parse::<f64>()) {
                    (Some(whole), _) => Value::Whole(whole),
                    (None, _) if said.trim_start_matches('-').bytes().all(|one| one.is_ascii_digit()) => Value::Long(said.into()),
                    (None, Ok(real)) if real.is_finite() => Value::Real(real),
                    _ => return fault("a number that is none"),
                }
            }
            Json::String(said) => text(said),
            Json::Array(items) => Value::list(items.iter().map(|item| Value::read(item, text)).collect::<Result<_, _>>()?)?,
            Json::Object(pairs) => {
                let pairs = pairs.iter().map(|(key, value)| Ok((text(key), Value::read(value, text)?)));
                Value::map(pairs.collect::<Result<_, Fault>>()?)?
            }
        })
    }

    pub fn list(items: Vec<Value>) -> Result<Value, Fault> {
        Value::shaped(items, Shape::List)
    }

    pub(super) fn shaped(items: Vec<Value>, shape: Shape) -> Result<Value, Fault> {
        let (depth, size) = bounded(items.iter())?;
        let held = AROUND + items.capacity() * size_of::<Value>();
        if !meter::hold(held) {
            return fault(meter::spent().unwrap_or(TOO_MANY));
        }
        Ok(Value::List(Rc::new(Held { items, shape, depth, size, held })))
    }

    /// Values to be gone through once.
    pub(super) fn once(items: Vec<Value>) -> Result<Value, Fault> {
        let Value::List(held) = Value::list(items)? else { return fault("a list that is none") };
        Ok(Value::Once(Rc::new(Once { held, at: Cell::new(0), cut: Cell::new(false) })))
    }

    pub fn map(items: Pairs) -> Result<Value, Fault> {
        if let Some((key, _)) = items.iter().find(|pair| !matches!(pair.0, Value::Text(_) | Value::Whole(_))) {
            return fault(format!("a key that is a {}", key.kind()));
        }
        let (depth, size) = bounded(items.iter().map(|pair| &pair.1))?;
        let held = AROUND + items.capacity() * size_of::<(Value, Value)>();
        if !meter::hold(held) {
            return fault(meter::spent().unwrap_or(TOO_MANY));
        }
        Ok(Value::Map(Rc::new(Held { items, shape: Shape::List, depth, size, held })))
    }

    /// How many values there are in this one, itself with them.
    pub(super) fn size(&self) -> usize {
        match self {
            Value::List(held) => held.size,
            Value::Map(held) => held.size,
            _ => 1,
        }
    }

    /// How deep the values in this one go. What could hold itself is too deep for another to hold.
    pub(super) fn depth(&self) -> usize {
        match self {
            Value::List(held) => held.depth,
            Value::Map(held) => held.depth,
            Value::Space(_) | Value::Loop(_) | Value::Once(_) => DEEPEST,
            _ => 0,
        }
    }

    pub(super) fn kind(&self) -> &'static str {
        match self {
            Value::Missing(_) => "undefined",
            Value::None => "none",
            Value::Truth(_) => "boolean",
            Value::Whole(_) | Value::Long(_) => "integer",
            Value::Real(_) => "float",
            Value::Text(_) => "string",
            Value::List(_) => "list",
            Value::Once(_) => "generator",
            Value::Map(_) => "dict",
            Value::Space(_) => "namespace",
            Value::Loop(_) => "loop",
            Value::Macro(_) => "macro",
            Value::Function(_) => "function",
            Value::Method => "method",
        }
    }

    pub(super) fn truth(&self) -> bool {
        match self {
            Value::Missing(_) | Value::None => false,
            Value::Truth(truth) => *truth,
            Value::Whole(whole) => *whole != 0,
            Value::Real(real) => *real != 0.0,
            Value::Text(words) => !words.as_str().is_empty(),
            Value::List(held) => !held.items.is_empty(),
            Value::Map(held) => !held.items.is_empty(),
            Value::Long(_) | Value::Once(_) | Value::Space(_) | Value::Loop(_) | Value::Macro(_) | Value::Function(_) | Value::Method => true,
        }
    }

    pub(super) fn number(&self) -> Option<f64> {
        match self {
            Value::Truth(truth) => Some(f64::from(u8::from(*truth))),
            Value::Whole(whole) => Some(*whole as f64),
            Value::Real(real) => Some(*real),
            _ => None,
        }
    }

    pub(super) fn whole(&self) -> Option<i64> {
        match self {
            Value::Truth(truth) => Some(i64::from(*truth)),
            Value::Whole(whole) => Some(*whole),
            _ => None,
        }
    }

    /// Two numbers in order, a whole one and a real one by what they are worth: brought to a real one, a large whole
    /// number would be equal to two that are not, and a sort would have no order.
    fn beside(&self, other: &Value) -> Option<Ordering> {
        let real = |of: &Value| if let Value::Real(real) = of { Some(*real) } else { None };
        match (self.whole(), other.whole()) {
            (Some(one), Some(two)) => Some(one.cmp(&two)),
            (Some(one), None) => whole_beside(one, real(other)?),
            (None, Some(two)) => whole_beside(two, real(self)?).map(Ordering::reverse),
            (None, None) => real(self)?.partial_cmp(&real(other)?),
        }
    }

    pub(super) fn same(&self, other: &Value) -> bool {
        // Of two texts of one length every letter may be looked at.
        let letters = match (self, other) {
            (Value::Text(one), Value::Text(two)) if one.as_str().len() == two.as_str().len() => one.as_str().len(),
            _ => 0,
        };
        if !meter::work(16 + letters) {
            return false;
        }
        match (self, other) {
            (Value::Missing(_), Value::Missing(_)) | (Value::None, Value::None) => true,
            (Value::Text(one), Value::Text(two)) => one.as_str() == two.as_str(),
            (Value::Long(one), Value::Long(two)) => one == two,
            (Value::Once(one), Value::Once(two)) => Rc::ptr_eq(one, two),
            (Value::List(one), Value::List(two)) => {
                one.shape == two.shape && one.items.len() == two.items.len() && one.items.iter().zip(&two.items).all(|(one, two)| one.same(two))
            }
            (Value::Map(one), Value::Map(two)) => {
                let in_two = |(key, value): &(Value, Value)| find(&two.items, key).is_some_and(|other| value.same(other));
                one.items.len() == two.items.len() && one.items.iter().all(in_two)
            }
            _ => self.beside(other) == Some(Ordering::Equal),
        }
    }

    pub(super) fn order(&self, other: &Value) -> Result<Ordering, Fault> {
        let letters = |of: &Value| if let Value::Text(words) = of { words.as_str().len() } else { 0 };
        if !meter::work(16 + letters(self).min(letters(other))) {
            return fault(meter::spent().unwrap_or(TOO_MANY));
        }
        self.ranked(other)
    }

    /// The same, for one who paid for it.
    pub(super) fn ranked(&self, other: &Value) -> Result<Ordering, Fault> {
        let order = match (self, other) {
            (Value::Text(one), Value::Text(two)) => Some(one.as_str().cmp(two.as_str())),
            _ => self.beside(other),
        };
        order.ok_or_else(|| Fault(format!("no order between {} and {}", self.kind(), other.kind())))
    }

    /// The value as `str()` writes it.
    pub(super) fn words(&self) -> Result<Words, Fault> {
        if let Value::Text(words) = self {
            return Ok(words.clone());
        }
        let mut out = Build::default();
        self.write(&mut out)?;
        Ok(out.done())
    }

    fn write(&self, out: &mut Build) -> Result<(), Fault> {
        match self {
            Value::Missing(_) => {}
            Value::None => out.own("None"),
            Value::Truth(truth) => out.own(if *truth { "True" } else { "False" }),
            Value::Whole(whole) => out.own(&whole.to_string()),
            Value::Long(digits) => out.own(digits),
            Value::Real(real) => out.own(&real_text(*real, "nan", "inf")),
            Value::Text(words) => quote(words, out)?,
            Value::List(held) if held.shape == Shape::View => return fault("the keys, the values or the items of a dict have no text"),
            Value::List(held) if held.shape == Shape::Range => return fault("a range has no text"),
            Value::List(held) => {
                let tuple = held.shape == Shape::Tuple;
                out.own(if tuple { "(" } else { "[" });
                for (at, item) in held.items.iter().enumerate() {
                    out.own(if at > 0 { ", " } else { "" });
                    item.write_in(out)?;
                }
                out.own(if !tuple { "]" } else if held.items.len() == 1 { ",)" } else { ")" });
            }
            Value::Map(held) => {
                out.own("{");
                for (at, (key, item)) in held.items.iter().enumerate() {
                    out.own(if at > 0 { ", " } else { "" });
                    key.write(out)?;
                    out.own(": ");
                    item.write_in(out)?;
                }
                out.own("}");
            }
            other => return fault(format!("a {} has no text", other.kind())),
        }
        out.bounded()
    }

    /// The value as one that holds it writes it.
    fn write_in(&self, out: &mut Build) -> Result<(), Fault> {
        if let Value::Missing(_) = self {
            out.own("Undefined");
            return out.bounded();
        }
        self.write(out)
    }

    /// The value as JSON, as Python's `json.dumps` writes it.
    pub(super) fn json(&self, style: &Style, level: usize, out: &mut Build) -> Result<(), Fault> {
        match self {
            Value::None => out.own("null"),
            Value::Truth(truth) => out.own(if *truth { "true" } else { "false" }),
            Value::Whole(whole) => out.own(&whole.to_string()),
            Value::Long(digits) => out.own(digits),
            Value::Real(real) => out.own(&real_text(*real, "NaN", "Infinity")),
            Value::Text(words) => json_text(words, style.ascii, out)?,
            Value::List(held) if !matches!(held.shape, Shape::List | Shape::Tuple) => return fault("a range, or a view of a dict, has no JSON"),
            Value::List(held) => {
                let write = |item: &Value, out: &mut Build| item.json(style, level + 1, out);
                json_items(["[", "]"], &held.items, style, level, out, write)?;
            }
            Value::Map(held) => {
                let mut pairs: Vec<&(Value, Value)> = held.items.iter().collect();
                if style.sorted {
                    for pair in pairs.windows(2) {
                        pair[0].0.order(&pair[1].0)?;
                    }
                    // Paid for just above: one that stopped being paid half way would have no order.
                    pairs.sort_by(|one, two| one.0.ranked(&two.0).unwrap_or(Ordering::Equal));
                }
                json_items(["{", "}"], &pairs, style, level, out, |(key, item), out| {
                    json_text(&key.words()?, style.ascii, out)?;
                    out.push(&style.colon)?;
                    item.json(style, level + 1, out)
                })?;
            }
            other => return fault(format!("a value that is {} has no JSON", other.kind())),
        }
        out.bounded()
    }
}

/// How JSON is written.
pub(super) struct Style {
    pub(super) indent: Option<Words>,
    pub(super) comma: Words,
    pub(super) colon: Words,
    pub(super) ascii: bool,
    pub(super) sorted: bool,
}

fn json_items<T>(
    ends: [&str; 2], items: &[T], style: &Style, level: usize, out: &mut Build,
    mut write: impl FnMut(&T, &mut Build) -> Result<(), Fault>,
) -> Result<(), Fault> {
    out.own(ends[0]);
    let line = |level: usize, out: &mut Build| match (&style.indent, items.is_empty()) {
        (Some(indent), false) => {
            out.own("\n");
            (0..level).try_for_each(|_| out.push(indent))
        }
        _ => Ok(()),
    };
    for (at, item) in items.iter().enumerate() {
        if at > 0 {
            out.push(&style.comma)?;
        }
        line(level + 1, out)?;
        write(item, out)?;
    }
    line(level, out)?;
    out.own(ends[1]);
    Ok(())
}

fn json_text(words: &Words, ascii: bool, out: &mut Build) -> Result<(), Fault> {
    out.own("\"");
    out.push(&words.change(|text| {
        let mut said = String::with_capacity(text.len());
        for one in text.chars() {
            match one {
                '"' => said.push_str("\\\""),
                '\\' => said.push_str("\\\\"),
                '\n' => said.push_str("\\n"),
                '\r' => said.push_str("\\r"),
                '\t' => said.push_str("\\t"),
                '\x08' => said.push_str("\\b"),
                '\x0c' => said.push_str("\\f"),
                _ if one < ' ' || ascii && one > '~' => {
                    for unit in one.encode_utf16(&mut [0; 2]) {
                        let _ = write!(said, "\\u{unit:04x}");
                    }
                }
                _ => said.push(one),
            }
        }
        said
    }))?;
    out.own("\"");
    Ok(())
}

/// A text as Python writes it in a list.
fn quote(words: &Words, out: &mut Build) -> Result<(), Fault> {
    let text = words.as_str();
    let mark = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    out.own(mark.encode_utf8(&mut [0; 4]));
    out.push(&words.change(|text| {
        let mut said = String::with_capacity(text.len());
        for one in text.chars() {
            let hidden = matches!(kind(one), Kind::Control | Kind::Unassigned) || one != ' ' && one.is_whitespace();
            let _ = match one {
                '\\' => write!(said, "\\\\"),
                '\n' => write!(said, "\\n"),
                '\r' => write!(said, "\\r"),
                '\t' => write!(said, "\\t"),
                _ if one == mark => write!(said, "\\{one}"),
                _ if !hidden => write!(said, "{one}"),
                _ if u32::from(one) < 0x100 => write!(said, "\\x{:02x}", u32::from(one)),
                _ if u32::from(one) < 0x1_0000 => write!(said, "\\u{:04x}", u32::from(one)),
                _ => write!(said, "\\U{:08x}", u32::from(one)),
            };
        }
        said
    }))?;
    out.own(mark.encode_utf8(&mut [0; 4]));
    Ok(())
}

/// A number with the fewest digits that give it back, as Python writes it.
pub(super) fn real_text(real: f64, nan: &str, infinite: &str) -> String {
    if real.is_nan() {
        return nan.into();
    }
    let sign = if real.is_sign_negative() { "-" } else { "" };
    if real.is_infinite() {
        return format!("{sign}{infinite}");
    }
    let shown = format!("{:e}", real.abs());
    let (digits, power) = shown.split_once('e').unwrap_or((&shown, "0"));
    let power: i32 = power.parse().unwrap_or(0);
    if (-4..16).contains(&power) {
        return format!("{sign}{:?}", real.abs());
    }
    format!("{sign}{digits}e{}{:02}", if power < 0 { '-' } else { '+' }, power.abs())
}

pub(super) fn find<'a>(pairs: &'a [(Value, Value)], key: &Value) -> Option<&'a Value> {
    pairs.iter().find(|pair| pair.0.same(key)).map(|pair| &pair.1)
}

/// The value of this name.
pub(super) fn named(pairs: &[(Value, Value)], name: &str) -> Value {
    let key = |pair: &&(Value, Value)| meter::work(16) && matches!(&pair.0, Value::Text(words) if words.as_str() == name);
    let found = pairs.iter().find(key);
    found.map_or_else(|| Value::missing(name), |pair| pair.1.clone())
}

/// The depth and the size of what holds these.
fn bounded<'a>(items: impl Iterator<Item = &'a Value>) -> Result<(usize, usize), Fault> {
    let (depth, size) = items.fold((1, 1), |(depth, size), item| (depth.max(1 + item.depth()), size + item.size()));
    if depth > DEEPEST || size > MOST {
        return fault(TOO_MANY);
    }
    Ok((depth, size))
}

fn whole_beside(whole: i64, real: f64) -> Option<Ordering> {
    // Two to the sixty-third, past which there is no whole number here.
    const END: f64 = 9_223_372_036_854_775_808.0;
    if real.is_nan() {
        None
    } else if real >= END {
        Some(Ordering::Less)
    } else if real < -END {
        Some(Ordering::Greater)
    } else {
        // The whole part has room in a whole number, exactly; what is after the point parts two that are equal.
        let floor = real.floor();
        Some(whole.cmp(&(floor as i64)).then(if real > floor { Ordering::Less } else { Ordering::Equal }))
    }
}
