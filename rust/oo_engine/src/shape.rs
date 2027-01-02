//! How a model writes a thought and a call, learned from its own template, whatever its family.
//!
//! The template is given a few conversations with words found nowhere else, and what it puts around them is the form its
//! model was trained to write. From that and the tools at hand comes a rule: a call that is begun can only be finished as
//! one of these tools, with what its schema asks.
use serde_json::{json, Value as Json};

use crate::rule::{of, At, Part, Rules, Walk};
use crate::schema::{texts, Schemas};

/// A piece of what the program itself has to say or to recognize: letters, or a control word and its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Bit {
    Letters(String),
    Word(u32, String),
}

/// The same as one text, where the name of a control word cannot be taken for letters that spell it.
pub fn flat(bits: &[Bit]) -> String {
    bits.iter().map(|bit| match bit {
        Bit::Letters(text) => text.replace('\0', ""),
        Bit::Word(_, name) => marked(name),
    }).collect()
}

pub fn marked(name: &str) -> String {
    format!("\0{name}\0")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// What opens a thought, and what closes it.
    pub thought: Option<[String; 2]>,
    /// Where a thought, an answer and a call are messages of their own, each opened by what it is.
    pub heads: Option<Heads>,
    pub calls: Option<Calls>,
}

/// How such messages follow one another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Heads {
    /// From the end of one to the head of the next.
    pub between: String,
    /// The whole head of a thought, and of an answer.
    pub thought: String,
    pub answer: String,
    /// The mark every head ends with.
    pub body: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Calls {
    /// Up to the tool's name.
    pub open: String,
    pub args: Args,
    /// The template wants what a call holds as a text of JSON.
    pub as_text: bool,
    /// Its message says the tool too, before the call begins: the call is all in what the message holds.
    pub inside: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Args {
    /// One object of JSON, after one of `between` and before `close`.
    Whole { between: Vec<String>, close: String },
    /// One by one. From a name to what it holds, then to the next name; for a text, and for anything else, in JSON.
    Each { first: String, text: [String; 2], other: [String; 2], last_text: String, last_other: String, none: String },
}

const ASKED: &str = "ooqq";
const SAID: &str = "ooan";
const THOUGHT: &str = "ooth";
const TOOL: &str = "oofn";
const NAMES: [&str; 2] = ["ooka", "ookb"];
const TEXT: &str = "oova";
const NUMBER: u32 = 70817;
/// Letters and digits only: some templates ask for nine.
const ID: &str = "oo0000id0";

impl Shape {
    /// What is written between the words that open a turn and its answer, when nothing is to be thought.
    pub fn answers(&self, opened: &str) -> String {
        match (&self.heads, &self.thought) {
            (Some(heads), _) if !opened.trim_end().ends_with(heads.body.as_str()) => heads.answer.clone(),
            (None, Some([open, close])) if opened.trim_end().ends_with(open.as_str()) => format!("\n{close}\n\n"),
            _ => String::new(),
        }
    }
}

/// `render` writes a conversation: its messages, the tools, and whether an answer is opened.
pub fn learn(source: &str, mut render: impl FnMut(&Json, &Json, bool) -> Result<String, String>) -> Shape {
    let none = json!([]);
    let asked = json!({"role": "user", "content": ASKED});
    // What is written after the question.
    let mut after = |said: Json, tools: &Json, opens: bool| -> Option<String> {
        let messages = if said.is_null() { json!([asked]) } else { json!([asked, said]) };
        let made = render(&messages, tools, opens).ok()?;
        made.rfind(ASKED).map(|at| made[at + ASKED.len()..].to_string())
    };
    let opened = after(Json::Null, &none, true).unwrap_or_default();
    let plain = after(json!({"role": "assistant", "content": SAID}), &none, false);
    let (before, end) = plain.as_deref().and_then(|plain| plain.split_once(SAID)).unwrap_or_default();
    let thinks = after(json!({"role": "assistant", "content": SAID, "reasoning_content": THOUGHT, "reasoning": THOUGHT, "thinking": THOUGHT}), &none, false);
    let thought = thinks.as_deref().and_then(|made| {
        let (open, rest) = made.split_once(THOUGHT)?;
        let close = rest.split_once(SAID)?.0.trim();
        // Where the answer is opened before the thought is, the rest opens it; otherwise its last mark does.
        let open = open.strip_prefix(opened.as_str()).map(str::trim).filter(|open| !open.is_empty()).or_else(|| last_mark(open))?;
        (!close.is_empty() && !close.contains(THOUGHT)).then(|| [open.to_string(), close.to_string()])
    });
    // Some templates only take thoughts away: the marks they look for are those of their model.
    let known = [["<think>", "</think>"], ["[THINK]", "[/THINK]"], ["<seed:think>", "</seed:think>"], ["<thought>", "</thought>"]];
    let thought = thought.or_else(|| known.into_iter().find(|[_, close]| source.contains(close)).map(|marks| marks.map(str::to_string)));
    // A thought the question itself opened is of the same message as its answer.
    let heads = thought.as_ref().filter(|[open, _]| !opened.trim_end().ends_with(open.as_str())).and_then(|[open, close]| {
        // A question may end by another mark than what goes on: what opens a message is the same after both.
        let marks = opened.trim().match_indices(['<', '[']).map(|(at, _)| &opened.trim()[at..]);
        let upto = marks.filter(|opens| !opens.is_empty()).find_map(|opens| close.find(opens).map(|at| at + opens.len()))?;
        let (between, answer) = close.split_at(upto);
        let body = last_mark(answer)?;
        open.ends_with(body).then(|| Heads { between: between.into(), thought: open.clone(), answer: answer.into(), body: body.into() })
    });
    let of_name = |name: &str| if name == NAMES[0] { json!({"type": "string"}) } else { json!({"type": "integer"}) };
    let tools = json!([{"type": "function", "function": {"name": TOOL, "description": "oo", "parameters": {
        "type": "object", "properties": {NAMES[0]: of_name(NAMES[0]), NAMES[1]: of_name(NAMES[1])}, "required": []}}}]);
    let calls = [false, true].into_iter().find_map(|as_text| {
        let mut call = |args: Json| {
            let args = if as_text { Json::String(args.to_string()) } else { args };
            let made = after(json!({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": ID, "function": {"name": TOOL, "arguments": args}}]}), &tools, false)?;
            let (open, rest) = made.split_once(TOOL)?;
            // Named once more in what the message holds, that is where the call begins.
            let within = heads.as_ref().and_then(|heads| rest.split_once(TOOL).and_then(|(upto, rest)| Some((upto.split_once(heads.body.as_str())?.1, rest))));
            let (open, rest) = within.unwrap_or((open, rest));
            Some((open.to_string(), rest.strip_suffix(end).unwrap_or(rest).to_string(), within.is_some()))
        };
        let both = json!({NAMES[0]: TEXT, NAMES[1]: NUMBER});
        let (open, rest, inside) = call(both.clone())?;
        // What opens the turn, and a thought that was none, are not of the call.
        let open = match &thought {
            _ if inside => &open,
            Some([_, close]) if open.contains(close.as_str()) => open.rsplit_once(close.as_str())?.1,
            _ => &open[shared(before, &open)..],
        };
        let open = open.trim_start().to_string();
        let args = whole(&rest, &both).or_else(|| {
            let (_, turned, _) = call(json!({NAMES[1]: NUMBER, NAMES[0]: TEXT}))?;
            let (_, none, _) = call(json!({}))?;
            each(&rest, &turned, none)
        })?;
        let (open, args) = match (&heads, args) {
            (Some(heads), Args::Whole { between, close }) if !inside => heads.either_way(&open, between, close),
            (_, args) => (open, args),
        };
        (!open.is_empty()).then_some(Calls { open, args, as_text, inside })
    });
    Shape { thought, heads, calls }
}

impl Heads {
    /// A head says what the message is and whom it is for, and models write the two in either order, whichever their
    /// template shows: what comes before the name is brought down to whom, and what comes after may be as in both.
    fn either_way(&self, open: &str, mut between: Vec<String>, close: String) -> (String, Args) {
        let cut = open.trim_end().rfind([' ', '\n']).map_or(0, |at| at + 1);
        let mark = self.answer.find(['>', ']']).map_or("", |at| &self.answer[..=at]);
        let other = match between[0].split_once(mark) {
            _ if mark.is_empty() => None,
            Some((_, what)) => what.find([' ', '\n']).map(|at| what[at..].to_string()),
            None => Some(format!("{mark}{}{}", open[..cut].trim_end(), between[0])),
        };
        between.extend(other);
        (open[cut..].into(), Args::Whole { between, close })
    }
}

/// The last mark of a text that ends with one: from the sign that opens it.
fn last_mark(text: &str) -> Option<&str> {
    let line = text.trim_end().lines().last()?;
    line.rfind(['<', '[']).map(|at| &line[at..])
}

pub(crate) fn shared(one: &str, two: &str) -> usize {
    one.char_indices().zip(two.chars()).find(|((_, one), two)| one != two).map_or(one.len().min(two.len()), |((at, _), _)| at)
}

/// The first JSON of a text, and what comes after it.
fn json_of(text: &str) -> Option<(Json, &str)> {
    let mut read = serde_json::Deserializer::from_str(text).into_iter::<Json>();
    let one = read.next()?.ok()?;
    let at = read.byte_offset();
    Some((one, &text[at..]))
}

fn whole(rest: &str, args: &Json) -> Option<Args> {
    let name = rest.find(&format!("\"{}\"", NAMES[0]))?;
    let at = rest[..name].rfind('{')?;
    let (read, close) = json_of(&rest[at..])?;
    (read == *args).then(|| Args::Whole { between: vec![rest[..at].into()], close: close.into() })
}

fn each(rest: &str, turned: &str, none: String) -> Option<Args> {
    let number = NUMBER.to_string();
    let cut = |text: &str, marks: [&str; 4]| -> Option<Vec<String>> {
        let mut left = text;
        let mut out = Vec::new();
        for mark in marks {
            let (before, after) = left.split_once(mark)?;
            out.push(before.to_string());
            left = after;
        }
        out.push(left.into());
        Some(out)
    };
    let one = cut(rest, [NAMES[0], TEXT, NAMES[1], &number])?;
    let two = cut(turned, [NAMES[1], &number, NAMES[0], TEXT])?;
    let [first, text, next_text, other, last_other] = <[String; 5]>::try_from(one).ok()?;
    let [first_too, other_too, next_other, text_too, last_text] = <[String; 5]>::try_from(two).ok()?;
    (first == first_too && text == text_too && other == other_too)
        .then_some(Args::Each { first, text: [text, next_text], other: [other, next_other], last_text, last_other, none })
}

/// A name that can be put anywhere without ending what holds it.
fn plain(name: &str) -> bool {
    !name.is_empty() && name.len() <= 200 && name.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"_-.:/".contains(&byte))
}

/// What a call can be, for the tools of one request: the rule it is written by, and how it is read again.
pub struct Kit {
    /// What begins a call: from there on it is held to the rule.
    pub head: String,
    /// Whether it begins in what a message holds, not in what the message says it is.
    pub inside: bool,
    lead: String,
    args: Args,
    ends: [String; 2],
    tools: Vec<(String, Json)>,
    rules: Rules,
    start: At,
    /// What the schemas ask that the rule does not hold to.
    pub loose: Vec<String>,
}

type Spell<'s> = &'s dyn Fn(&str) -> Result<Vec<Bit>, String>;

impl Kit {
    /// `opened`: what stands before an answer, whose control words begin no call.
    pub fn new(shape: &Shape, tools: &Json, opened: &str, spell: Spell) -> Result<Kit, String> {
        let calls = shape.calls.as_ref().ok_or("this model's template says of no call how it is written")?;
        let mut named = Vec::new();
        for tool in tools.as_array().ok_or("tools is no list")? {
            let tool = if tool["function"].is_object() { &tool["function"] } else { tool };
            let name = tool["name"].as_str().filter(|name| plain(name)).ok_or("a tool without a plain name")?;
            named.push((name.to_string(), if tool["parameters"].is_object() { tool["parameters"].clone() } else { json!({"type": "object", "properties": {}}) }));
        }
        let open = spell(&calls.open)?;
        let own = |name: &str| opened.contains(name) || shape.thought.iter().flatten().any(|mark| mark.contains(name));
        let upto = open.iter().position(|bit| matches!(bit, Bit::Word(_, name) if !own(name))).map_or(open.len(), |at| at + 1);
        let mut make = Making { rules: Rules::default(), spell, loose: Vec::new() };
        let lead = make.bits(&open[upto..])?;
        let (args, ends, each) = make.args(&calls.args)?;
        let mut all = Vec::new();
        for (name, asks) in &named {
            let parts = [make.rules.text(name)?, make.call(asks, &args, &each)?];
            all.push(make.rules.row(&parts)?);
        }
        let any = make.rules.one(&all)?;
        let start = make.rules.row(&[lead, any])?;
        let head = flat(&open[..upto]);
        let args = args.map(&|bits| flat(bits));
        Ok(Kit { head, inside: calls.inside, lead: flat(&open[upto..]), args, ends, tools: named, rules: make.rules, start, loose: make.loose })
    }

    pub fn walk(&self) -> Walk {
        Walk::new(self.rules.clone(), self.start)
    }

    /// A whole call, from after its head: the tool's name and what it is given.
    pub fn read(&self, raw: &str) -> Option<(String, Json)> {
        let raw = raw.strip_prefix(self.lead.as_str())?;
        let (name, asks, rest) = self.tools.iter().filter_map(|(name, asks)| {
            let rest = raw.strip_prefix(name.as_str())?;
            let fits = match &self.args {
                Args::Whole { between, .. } => between.iter().any(|between| rest.starts_with(between.as_str())),
                Args::Each { first, none, .. } => rest.starts_with(first.as_str()) || rest == none,
            };
            fits.then_some((name, asks, rest))
        }).next()?;
        let args = match &self.args {
            Args::Whole { between, close } => {
                let (args, rest) = json_of(between.iter().find_map(|between| rest.strip_prefix(between.as_str()))?)?;
                // A call's own number is its writer's.
                (rest == close || close.contains(ID)).then_some(args)?
            }
            Args::Each { first, text, other, last_text, last_other, none } => {
                let mut out = serde_json::Map::new();
                let mut rest = if rest == none { return Some((name.clone(), Json::Object(out))) } else { rest.strip_prefix(first.as_str())? };
                loop {
                    let (key, schema, is_text, held) = asks["properties"].as_object()?.iter().filter_map(|(key, schema)| {
                        let is_text = texts(schema).0;
                        let held = rest.strip_prefix(key.as_str())?.strip_prefix(if is_text { text[0].as_str() } else { other[0].as_str() })?;
                        Some((key, schema, is_text, held))
                    }).next()?;
                    let (value, left) = if is_text {
                        let (said, left) = held.split_once(self.ends[0].as_str())?;
                        let other = texts(schema).1.then(|| serde_json::from_str::<Json>(said.trim()).ok()).flatten().filter(|one| !one.is_string());
                        (other.unwrap_or_else(|| said.into()), left)
                    } else {
                        json_of(held)?
                    };
                    out.insert(key.clone(), value);
                    let (next, last) = if is_text { (&text[1][self.ends[0].len()..], &last_text[self.ends[0].len()..]) } else { (other[1].as_str(), last_other.as_str()) };
                    if left == last {
                        break;
                    }
                    rest = left.strip_prefix(next)?;
                }
                Json::Object(out)
            }
        };
        Some((name.clone(), args))
    }
}

/// `Args`, each text of it in bits.
type Bits = Vec<Bit>;
enum Spelt {
    Whole { between: Vec<Bits>, close: Bits },
    Each { first: Bits, text: [Bits; 2], other: [Bits; 2], last_text: Bits, last_other: Bits, none: Bits },
}

impl Spelt {
    fn map(&self, flat: &dyn Fn(&[Bit]) -> String) -> Args {
        match self {
            Spelt::Whole { between, close } => Args::Whole { between: between.iter().map(|between| flat(between)).collect(), close: flat(close) },
            Spelt::Each { first, text, other, last_text, last_other, none } => Args::Each {
                first: flat(first), text: [flat(&text[0]), flat(&text[1])], other: [flat(&other[0]), flat(&other[1])],
                last_text: flat(last_text), last_other: flat(last_other), none: flat(none),
            },
        }
    }
}

/// The parts a call of `Args::Each` shares, whatever the tool.
struct Shared {
    first: At,
    /// From a name to a text, to anything else.
    to: [At; 2],
    /// A text in whole and what shows its end; then that end alone, for a text known beforehand.
    free: At,
    stop: At,
    /// After a text, after anything else: the next name.
    next: [At; 2],
    /// After nothing, a text, anything else: the end.
    last: [At; 3],
}

struct Making<'s> {
    rules: Rules,
    spell: Spell<'s>,
    loose: Vec<String>,
}

impl Making<'_> {
    fn bits(&mut self, bits: &[Bit]) -> Result<At, String> {
        let mut row = Vec::new();
        for bit in bits {
            match bit {
                Bit::Word(word, _) => row.push(self.rules.add(Part::Word(*word))?),
                Bit::Letters(text) => {
                    for (at, piece) in text.split(ID).enumerate() {
                        if at > 0 {
                            let sign = self.rules.add(of(&[(b'0', b'9'), (b'a', b'z'), (b'A', b'Z')]))?;
                            row.push(self.rules.add(Part::Many(sign, ID.len() as u32, ID.len() as u32))?);
                        }
                        row.push(self.rules.text(piece)?);
                    }
                }
            }
        }
        self.rules.row(&row)
    }

    #[allow(clippy::type_complexity)]
    fn args(&mut self, args: &Args) -> Result<(Spelt, [String; 2], Option<Shared>), String> {
        let spell = self.spell;
        let (first, text, other, last_text, last_other, none) = match args {
            Args::Whole { between, close } => {
                let between = between.iter().map(|between| spell(between)).collect::<Result<_, _>>()?;
                return Ok((Spelt::Whole { between, close: spell(close)? }, Default::default(), None));
            }
            Args::Each { first, text, other, last_text, last_other, none } => {
                (spell(first)?, [spell(&text[0])?, spell(&text[1])?], [spell(&other[0])?, spell(&other[1])?], spell(last_text)?, spell(last_other)?, spell(none)?)
            }
        };
        // What shows that a text is over: what is said after it, whether another name comes or none.
        let same = text[1].iter().zip(&last_text).take_while(|(one, two)| one == two).count();
        let word = text[1][..same].iter().position(|bit| matches!(bit, Bit::Word(..)));
        let (stop, free) = if let Some(at) = word {
            let stop = text[1][..=at].to_vec();
            let letter = self.rules.add(of(&[(1, 255)]))?;
            let letters = self.rules.add(Part::Many(letter, 0, u32::MAX))?;
            let end = self.bits(&stop)?;
            (stop, self.rules.row(&[letters, end])?)
        } else {
            let (Some(Bit::Letters(one)), Some(Bit::Letters(two))) = (text[1].first(), last_text.first()) else { return Err("this model's calls end a text in two ways".into()) };
            let stop = one[..shared(one, two)].to_string();
            if stop.trim().is_empty() {
                return Err("nothing shows where a text ends in this model's calls".into());
            }
            let free = self.rules.add(Part::Until(stop.clone().into()))?;
            (vec![Bit::Letters(stop)], free)
        };
        let parts = Shared {
            first: self.bits(&first)?,
            to: [self.bits(&text[0])?, self.bits(&other[0])?],
            free,
            stop: self.bits(&stop)?,
            next: [self.bits(&without(&text[1], &stop))?, self.bits(&other[1])?],
            last: [self.bits(&none)?, self.bits(&without(&last_text, &stop))?, self.bits(&last_other)?],
        };
        let ends = [flat(&stop), String::new()];
        Ok((Spelt::Each { first, text, other, last_text, last_other, none }, ends, Some(parts)))
    }

    /// A call of the tool that asks for this, from after its name.
    fn call(&mut self, asks: &Json, args: &Spelt, each: &Option<Shared>) -> Result<At, String> {
        let (between, close) = match (args, each) {
            (_, Some(each)) => return self.each(asks, each),
            (Spelt::Whole { between, close }, _) => (between.clone(), close.clone()),
            _ => return Err("a call of no form".into()),
        };
        let between = between.iter().map(|between| self.bits(between)).collect::<Result<Vec<At>, _>>()?;
        let row = [self.rules.one(&between)?, self.json(asks, asks)?, self.bits(&close)?];
        self.rules.row(&row)
    }

    fn json(&mut self, root: &Json, schema: &Json) -> Result<At, String> {
        let mut schemas = Schemas::new(&mut self.rules, root);
        let made = schemas.rule(schema)?;
        let loose = std::mem::take(&mut schemas.loose);
        self.loose.extend(loose);
        Ok(made)
    }

    fn each(&mut self, asks: &Json, parts: &Shared) -> Result<At, String> {
        let must: Vec<&str> = asks["required"].as_array().into_iter().flatten().filter_map(Json::as_str).collect();
        let none = serde_json::Map::new();
        let held = asks["properties"].as_object().unwrap_or(&none);
        if must.iter().any(|name| !held.contains_key(*name)) {
            return Err("a tool that asks for what it does not describe".into());
        }
        let mut rest = parts.last;
        for (name, schema) in held.iter().rev() {
            if !plain(name) {
                return Err(format!("a tool asks for a name that is not plain: {name}"));
            }
            let is_text = texts(schema).0;
            let value = match schema["enum"].as_array().filter(|_| is_text) {
                Some(all) => {
                    let all: Result<Vec<At>, String> = all.iter().map(|one| self.rules.text(one.as_str().unwrap_or(&one.to_string()))).collect();
                    let all = self.rules.one(&all?)?;
                    self.rules.row(&[all, parts.stop])?
                }
                None if is_text => {
                    self.loose.extend(["pattern", "format", "minLength", "maxLength"].into_iter().filter(|asked| !schema[*asked].is_null()).map(str::to_string));
                    parts.free
                }
                None => self.json(asks, schema)?,
            };
            let key = self.rules.text(name)?;
            let one = self.rules.row(&[key, parts.to[usize::from(!is_text)], value, rest[if is_text { 1 } else { 2 }]])?;
            for (before, glue) in [parts.first, parts.next[0], parts.next[1]].into_iter().enumerate() {
                let here = self.rules.row(&[glue, one])?;
                rest[before] = if must.contains(&name.as_str()) { here } else { self.rules.one(&[here, rest[before]])? };
            }
        }
        Ok(rest[0])
    }
}

/// What is left of these bits after those they begin with.
fn without(bits: &[Bit], first: &[Bit]) -> Vec<Bit> {
    let mut out = bits.to_vec();
    for (at, bit) in first.iter().enumerate().rev() {
        match (&mut out[at], bit) {
            (Bit::Letters(all), Bit::Letters(some)) if all.len() > some.len() => *all = all[some.len()..].into(),
            _ => {
                out.remove(at);
            }
        }
    }
    out
}
