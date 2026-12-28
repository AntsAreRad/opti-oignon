//! A template run on a conversation, in bounded steps.
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use super::syntax::{Compare, Expr, Given, Line, Macro, MacroBody, Sign, Target};
use super::value::{find, is_space, named, Build, Held, Pairs, Shape, Style, Turn, Value, Words};
use super::{fault, meter, Fault, Now};
use crate::unicode::{kind, Kind};

/// The steps of one run, and how deep its expressions, blocks and macros go in one another.
const STEPS: usize = 10_000_000;
const DEEPEST: usize = 400;
const FUNCTIONS: [&str; 5] = ["raise_exception", "namespace", "dict", "range", "strftime_now"];
/// Names that mean something to Jinja and nothing here: they are no names without a value.
const OTHERS: [&str; 6] = ["varargs", "kwargs", "caller", "lipsum", "cycler", "joiner"];
/// The longest `range()`, which is Jinja's own.
const RANGE: i64 = 100_000;

pub(super) fn render(body: &[Line], names: Vec<(String, Value)>, now: Now) -> Result<Words, Fault> {
    let _meter = meter::Run::start();
    let first = names.into_iter().collect();
    let mut run = Run { scopes: vec![first], now, steps: 0, deep: 0 };
    let mut out = Build::default();
    run.lines(body, &mut out)?;
    let made = out.done();
    // What was spent at the last step left an empty text.
    meter::spent().map_or(Ok(made), fault)
}

enum Flow {
    On,
    Break,
    Continue,
}

struct Run {
    /// The names seen from here, the nearest last.
    scopes: Vec<HashMap<String, Value>>,
    now: Now,
    steps: usize,
    deep: usize,
}

/// The values given to a filter, a method or a function.
struct Args {
    plain: std::vec::IntoIter<Value>,
    named: Vec<(String, Value)>,
}

impl Args {
    /// The next one, or the one of this name.
    fn next(&mut self, name: &str) -> Option<Value> {
        self.plain.next().or_else(|| {
            let at = self.named.iter().position(|pair| pair.0 == name)?;
            Some(self.named.remove(at).1)
        })
    }

    fn text(&mut self, name: &str) -> Result<Option<Words>, Fault> {
        match self.next(name) {
            None | Some(Value::None) => Ok(None),
            Some(Value::Text(words)) => Ok(Some(words)),
            Some(other) => fault(format!("{name} is a {}, not a string", other.kind())),
        }
    }

    fn whole(&mut self, name: &str) -> Result<Option<i64>, Fault> {
        match self.next(name) {
            None | Some(Value::None) => Ok(None),
            Some(value) => value.whole().map(Some).ok_or_else(|| Fault(format!("{name} is a {}, not an integer", value.kind()))),
        }
    }

    fn truth(&mut self, name: &str) -> bool {
        self.next(name).is_some_and(|value| value.truth())
    }

    /// What there is, if it is nothing: for what is asked with no value.
    fn none(&mut self) -> Args {
        Args { plain: std::mem::take(&mut self.plain), named: std::mem::take(&mut self.named) }
    }

    fn end(mut self, of: &str) -> Result<(), Fault> {
        if self.plain.next().is_some() || !self.named.is_empty() {
            return fault(format!("{of} is given more than it is known here to take"));
        }
        Ok(())
    }
}

impl Run {
    fn step(&mut self) -> Result<(), Fault> {
        self.steps += 1;
        if self.steps > STEPS {
            return fault("the template does not end");
        }
        meter::spent().map_or(Ok(()), fault)
    }

    fn down<T>(&mut self, run: impl FnOnce(&mut Run) -> Result<T, Fault>) -> Result<T, Fault> {
        self.step()?;
        self.deep += 1;
        if self.deep > DEEPEST || meter::deep() {
            return fault("the template goes too deep");
        }
        let made = run(self);
        self.deep -= 1;
        made
    }

    fn lines(&mut self, lines: &[Line], out: &mut Build) -> Result<Flow, Fault> {
        for line in lines {
            match self.down(|run| run.line(line, out))? {
                Flow::On => {}
                flow => return Ok(flow),
            }
        }
        Ok(Flow::On)
    }

    fn set(&mut self, name: &str, value: Value) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.into(), value);
        }
    }

    fn line(&mut self, line: &Line, out: &mut Build) -> Result<Flow, Fault> {
        match line {
            Line::Text(text) => out.own(text),
            Line::Show(shown) => {
                let words = self.value(shown)?.words()?;
                out.push(&words)?;
            }
            Line::Set(targets, value) => {
                let value = self.value(value)?;
                if let [target] = &targets[..] {
                    self.put(target, value)?;
                } else {
                    let items = self.items(&value)?;
                    if items.items.len() != targets.len() {
                        return fault("as many names as values are due");
                    }
                    for (target, item) in targets.iter().zip(&items.items) {
                        self.put(target, item.clone())?;
                    }
                }
            }
            Line::SetBlock(name, body) => {
                let mut inside = Build::default();
                self.scopes.push(HashMap::new());
                self.lines(body, &mut inside)?;
                self.scopes.pop();
                self.set(name, Value::Text(inside.done()));
            }
            Line::Generation(body) => {
                self.scopes.push(HashMap::new());
                let flow = self.lines(body, out)?;
                self.scopes.pop();
                return Ok(flow);
            }
            Line::If(cases, other) => {
                for (when, body) in cases {
                    if self.value(when)?.truth() {
                        return self.lines(body, out);
                    }
                }
                return self.lines(other, out);
            }
            Line::For { names, over, only, body, none } => {
                let over = self.value(over)?;
                let mut items = self.items(&over)?;
                let all = items.items.len();
                if let Some(only) = only {
                    let mut kept = Vec::new();
                    for item in &items.items {
                        self.scopes.push(HashMap::new());
                        self.bind(names, item)?;
                        if self.value(only)?.truth() {
                            kept.push(item.clone());
                        }
                        self.scopes.pop();
                    }
                    items = match Value::list(kept)? {
                        Value::List(held) => held,
                        _ => return fault("a list that is none"),
                    };
                }
                if items.items.is_empty() {
                    self.scopes.push(HashMap::new());
                    let flow = self.lines(none, out)?;
                    self.scopes.pop();
                    return Ok(flow);
                }
                for (at, item) in items.items.iter().enumerate() {
                    self.step()?;
                    self.scopes.push(HashMap::new());
                    self.set("loop", Value::Loop(Rc::new(Turn { at, held: Rc::clone(&items) })));
                    self.bind(names, item)?;
                    let flow = self.lines(body, out)?;
                    self.scopes.pop();
                    if matches!(flow, Flow::Break) {
                        if let (Value::Once(once), true) = (&over, all > 1) {
                            once.cut();
                        }
                        break;
                    }
                }
            }
            // To Jinja it would see the names around it.
            Line::Macro(_) if self.scopes.len() > 1 => return fault("a macro made in a loop, a block or a macro is not known here"),
            Line::Macro(body) => {
                let made = Value::Macro(Rc::new(Macro(Arc::clone(body))));
                self.set(&body.name, made);
            }
            Line::Break => return Ok(Flow::Break),
            Line::Continue => return Ok(Flow::Continue),
        }
        Ok(Flow::On)
    }

    fn put(&mut self, target: &Target, value: Value) -> Result<(), Fault> {
        match target {
            Target::Name(name) => self.set(name, value),
            Target::Member(name, member) => {
                let Value::Space(space) = self.name(name) else { return fault(format!("{name} is no namespace")) };
                hold(&mut space.borrow_mut(), Value::own(member.as_str()), value)?;
            }
        }
        Ok(())
    }

    fn bind(&mut self, names: &[String], item: &Value) -> Result<(), Fault> {
        if let [name] = names {
            self.set(name, item.clone());
            return Ok(());
        }
        let items = self.items(item)?;
        if items.items.len() != names.len() {
            return fault("as many names as values are due");
        }
        names.iter().zip(&items.items).for_each(|(name, item)| self.set(name, item.clone()));
        Ok(())
    }

    fn name(&self, name: &str) -> Value {
        let set = self.scopes.iter().rev().find_map(|scope| scope.get(name)).cloned();
        set.or_else(|| FUNCTIONS.iter().find(|known| **known == name).map(|known| Value::Function(known)))
            .unwrap_or_else(|| Value::missing(name))
    }

    /// What a loop goes over.
    fn items(&mut self, value: &Value) -> Result<Rc<Held<Vec<Value>>>, Fault> {
        self.step()?;
        let items: Vec<Value> = match value {
            Value::Missing(_) => Vec::new(),
            Value::List(held) => return Ok(Rc::clone(held)),
            Value::Once(once) => return once.rest(),
            Value::Map(held) => held.items.iter().map(|pair| pair.0.clone()).collect(),
            Value::Text(words) => {
                let text = words.as_str();
                let letters = text.char_indices().take_while(|_| meter::spent().is_none());
                letters.map(|(at, one)| Value::Text(words.slice(at..at + one.len_utf8()))).collect()
            }
            other => return fault(format!("a loop over a {}", other.kind())),
        };
        self.step()?;
        match Value::list(items)? {
            Value::List(held) => Ok(held),
            _ => fault("a list that is none"),
        }
    }

    fn value(&mut self, expr: &Expr) -> Result<Value, Fault> {
        self.down(|run| run.made(expr))
    }

    fn made(&mut self, expr: &Expr) -> Result<Value, Fault> {
        Ok(match expr {
            Expr::None => Value::None,
            Expr::Truth(truth) => Value::Truth(*truth),
            Expr::Whole(whole) => Value::Whole(*whole),
            Expr::Real(real) => Value::Real(*real),
            Expr::Text(text) => Value::own(text.as_str()),
            Expr::Name(name) => match self.name(name) {
                Value::Missing(_) if OTHERS.contains(&name.as_str()) => return fault(format!("the name \"{name}\" is not known here")),
                value => value,
            },
            Expr::List(items) => Value::list(items.iter().map(|item| self.value(item)).collect::<Result<_, _>>()?)?,
            Expr::Tuple(items) => {
                Value::shaped(items.iter().map(|item| self.value(item)).collect::<Result<_, _>>()?, Shape::Tuple)?
            }
            Expr::Map(pairs) => {
                let mut made = Vec::new();
                for (key, value) in pairs {
                    let (key, value) = (self.value(key)?, self.value(value)?);
                    hold(&mut made, key, value)?;
                }
                Value::map(made)?
            }
            Expr::Member(of, name) => {
                let of = self.value(of)?;
                member(&of, name)?
            }
            Expr::At(of, key) => {
                let (of, key) = (self.value(of)?, self.value(key)?);
                place(&of, &key)?
            }
            Expr::Slice(of, parts) => {
                let of = self.value(of)?;
                let mut bounds = [None; 3];
                for (bound, part) in bounds.iter_mut().zip(parts) {
                    let Some(part) = part else { continue };
                    *bound = match self.value(part)? {
                        Value::None => None,
                        value => Some(value.whole().ok_or_else(|| Fault(format!("a slice at a {}", value.kind())))?),
                    };
                }
                slice(&of, bounds)?
            }
            Expr::Not(of) => Value::Truth(!self.value(of)?.truth()),
            Expr::Minus(of) => match self.value(of)? {
                Value::Real(real) => Value::Real(-real),
                value => match value.whole().and_then(i64::checked_neg) {
                    Some(whole) => Value::Whole(whole),
                    None => return fault(format!("a minus before a {}", value.kind())),
                },
            },
            Expr::Plus(of) => match self.value(of)? {
                Value::Real(real) => Value::Real(real),
                value => Value::Whole(value.whole().ok_or_else(|| Fault(format!("a plus before a {}", value.kind())))?),
            },
            Expr::Sum(sign, one, two) => {
                let (one, two) = (self.value(one)?, self.value(two)?);
                sum(*sign, &one, &two)?
            }
            Expr::Compare(first, others) => {
                let mut left = self.value(first)?;
                for (how, right) in others {
                    let right = self.value(right)?;
                    if !self.compare(*how, &left, &right)? {
                        return Ok(Value::Truth(false));
                    }
                    left = right;
                }
                Value::Truth(true)
            }
            Expr::And(one, two) => {
                let one = self.value(one)?;
                if one.truth() { self.value(two)? } else { one }
            }
            Expr::Or(one, two) => {
                let one = self.value(one)?;
                if one.truth() { one } else { self.value(two)? }
            }
            Expr::Choice(when, one, two) => {
                if self.value(when)?.truth() {
                    self.value(one)?
                } else if let Some(two) = two {
                    self.value(two)?
                } else {
                    Value::missing("the other case of an \"if\" with no \"else\"")
                }
            }
            Expr::Test(of, name, given, other) => {
                let of = self.value(of)?;
                let mut args = self.args(&Given::default())?;
                args.plain = given.iter().map(|one| self.value(one)).collect::<Result<Vec<_>, _>>()?.into_iter();
                Value::Truth(self.test(&of, name, args)? != *other)
            }
            Expr::Filter(of, name, given) => {
                let of = self.value(of)?;
                let args = self.args(given)?;
                self.filter(of, name, args)?
            }
            Expr::Call(of, given) => self.call(of, given)?,
        })
    }

    fn args(&mut self, given: &Given) -> Result<Args, Fault> {
        let plain: Vec<Value> = given.plain.iter().map(|one| self.value(one)).collect::<Result<_, _>>()?;
        let named = given.named.iter().map(|(name, one)| Ok((name.clone(), self.value(one)?))).collect::<Result<_, Fault>>()?;
        Ok(Args { plain: plain.into_iter(), named })
    }

    fn compare(&mut self, how: Compare, one: &Value, two: &Value) -> Result<bool, Fault> {
        Ok(match how {
            Compare::Same => one.same(two),
            Compare::Other => !one.same(two),
            Compare::Less => one.order(two)? == Ordering::Less,
            Compare::Most => one.order(two)? != Ordering::Greater,
            Compare::More => one.order(two)? == Ordering::Greater,
            Compare::Least => one.order(two)? != Ordering::Less,
            Compare::In => within(one, two)?,
            Compare::NotIn => !within(one, two)?,
        })
    }

    fn test(&mut self, of: &Value, name: &str, mut args: Args) -> Result<bool, Fault> {
        let mut other = || args.next("other").ok_or_else(|| Fault(format!("the test \"{name}\" is given nothing to test with")));
        let is = match name {
            "defined" => !matches!(of, Value::Missing(_)),
            "undefined" => matches!(of, Value::Missing(_)),
            "none" => matches!(of, Value::None),
            "true" => matches!(of, Value::Truth(true)),
            "false" => matches!(of, Value::Truth(false)),
            "boolean" => matches!(of, Value::Truth(_)),
            "string" => matches!(of, Value::Text(_)),
            "mapping" => matches!(of, Value::Map(_)),
            "integer" => matches!(of, Value::Whole(_) | Value::Long(_)),
            "float" => matches!(of, Value::Real(_)),
            // In Python a boolean is a number.
            "number" => of.number().is_some() || matches!(of, Value::Long(_)),
            "iterable" if matches!(of, Value::Once(_)) => true,
            // A name with no value is an empty sequence.
            "iterable" | "sequence" => matches!(of, Value::Text(_) | Value::List(_) | Value::Map(_) | Value::Missing(_)),
            "callable" => matches!(of, Value::Macro(_) | Value::Function(_) | Value::Method),
            "even" | "odd" | "divisibleby" => {
                let by = if name == "divisibleby" { other()?.whole() } else { Some(2) };
                let rest = of.whole().zip(by).and_then(|(whole, by)| whole.checked_rem_euclid(by));
                let rest = rest.ok_or_else(|| Fault(format!("the test \"{name}\" on a {}", of.kind())))?;
                (rest == 0) != (name == "odd")
            }
            "lower" | "upper" => {
                let text = of.words()?;
                meter::work(text.as_str().len());
                let cased = text.as_str().chars().any(|one| one.is_lowercase() || one.is_uppercase());
                cased && !text.as_str().chars().any(|one| if name == "lower" { one.is_uppercase() } else { one.is_lowercase() })
            }
            "eq" | "equalto" | "==" => of.same(&other()?),
            "sameas" => {
                let other = other()?;
                of.kind() == other.kind() && of.same(&other)
            }
            "ne" | "!=" => !of.same(&other()?),
            "lt" | "<" => of.order(&other()?)? == Ordering::Less,
            "le" | "<=" => of.order(&other()?)? != Ordering::Greater,
            "gt" | ">" => of.order(&other()?)? == Ordering::Greater,
            "ge" | ">=" => of.order(&other()?)? != Ordering::Less,
            "in" => within(of, &other()?)?,
            _ => return fault(format!("the test \"{name}\" is not known here")),
        };
        args.end(name)?;
        Ok(is)
    }

    /// An item of a list, or what it holds under a name; `other` where it holds nothing.
    fn each(&mut self, item: &Value, attribute: Option<&str>, other: Option<&Value>) -> Result<Value, Fault> {
        self.step()?;
        let mut value = item.clone();
        for name in attribute.into_iter().flat_map(|path| path.split('.')) {
            value = match name.parse() {
                Ok(at) => place(&value, &Value::Whole(at))?,
                Err(_) => place(&value, &Value::own(name))?,
            };
            if let (Value::Missing(_), Some(other)) = (&value, other) {
                value = other.clone();
            }
        }
        Ok(value)
    }

    fn filter(&mut self, mut of: Value, name: &'static str, mut args: Args) -> Result<Value, Fault> {
        self.step()?;
        if matches!(name, "map" | "select" | "reject" | "selectattr" | "rejectattr") && !of.truth() {
            of = Value::list(Vec::new())?;
        }
        let made = match name {
            "safe" | "string" => Value::Text(of.words()?),
            "trim" => {
                let chars = args.text("chars")?;
                Value::Text(of.words()?.strip(chars.as_ref().map(Words::as_str), true, true))
            }
            "upper" => Value::Text(of.words()?.change(str::to_uppercase)),
            "lower" => Value::Text(of.words()?.change(str::to_lowercase)),
            "capitalize" | "title" => {
                let words = of.words()?;
                Value::Text(if name == "title" { titled(&words)? } else { capital(&words)? })
            }
            "length" | "count" => match &of {
                Value::Text(words) => Value::Whole(letters(words.as_str()) as i64),
                Value::Once(_) => return fault("a generator has no length"),
                Value::Map(held) => Value::Whole(held.items.len() as i64),
                other => Value::Whole(self.items(other)?.items.len() as i64),
            },
            "wordcount" => {
                let words = of.words()?;
                meter::work(words.as_str().len());
                let mut inside = false;
                Value::Whole(words.as_str().chars().filter(|&one| {
                    let was = std::mem::replace(&mut inside, one == '_' || matches!(kind(one), Kind::Letter | Kind::Number));
                    inside && !was
                }).count() as i64)
            }
            "default" | "d" => {
                let other = args.next("default_value").unwrap_or_else(|| Value::own(""));
                let empty = args.truth("boolean");
                if matches!(of, Value::Missing(_)) || empty && !of.truth() { other } else { of }
            }
            "tojson" => {
                let ascii = args.truth("ensure_ascii");
                let indent = match args.next("indent") {
                    None | Some(Value::None) => None,
                    Some(Value::Text(words)) => Some(words),
                    Some(value) => match value.whole() {
                        Some(count) if count <= 100 => Some(Words::own(" ".repeat(count.max(0) as usize))),
                        _ => return fault("an indent that is none"),
                    },
                };
                let comma = Words::own(if indent.is_some() { "," } else { ", " });
                let mut style = Style { comma, colon: Words::own(": "), indent, ascii, sorted: false };
                match args.next("separators") {
                    None | Some(Value::None) => {}
                    Some(given) => {
                        let held = self.items(&given)?;
                        let [Value::Text(comma), Value::Text(colon)] = &held.items[..] else { return fault("two separators are due") };
                        (style.comma, style.colon) = (comma.clone(), colon.clone());
                    }
                }
                style.sorted = args.truth("sort_keys");
                let mut out = Build::default();
                of.json(&style, 0, &mut out)?;
                Value::Text(out.done())
            }
            "replace" => {
                let (Some(old), Some(new)) = (args.text("old")?, args.text("new")?) else { return fault("replace takes two strings") };
                let count = args.whole("count")?;
                Value::Text(replace(&of.words()?, old.as_str(), &new, count)?)
            }
            "indent" => {
                let width = match args.next("width") {
                    None => Words::own("    "),
                    Some(Value::Text(words)) => words,
                    Some(value) => match value.whole() {
                        Some(count) if count <= 1000 => Words::own(" ".repeat(count.max(0) as usize)),
                        _ => return fault("an indent that is none"),
                    },
                };
                let (first, blank) = (args.truth("first"), args.truth("blank"));
                let mut out = Build::default();
                let words = of.words()?;
                // To Jinja the text has one more line's end: of nothing it makes a line.
                let ends = words.as_str().ends_with(LINE_ENDS) && !words.as_str().ends_with('\r') || words.as_str().is_empty();
                let last = words.as_str().len();
                for (at, line) in words.lines().chain(ends.then_some(last..last)).enumerate() {
                    out.own(if at > 0 { "\n" } else { "" });
                    if at == 0 && first || at > 0 && (blank || !line.is_empty()) {
                        out.push(&width)?;
                    }
                    out.part(&words, line)?;
                }
                Value::Text(out.done())
            }
            "int" => {
                let other = args.next("default").unwrap_or(Value::Whole(0));
                match &of {
                    Value::Missing(_) => return fault("an integer of what is undefined"),
                    Value::Real(real) if real.is_nan() => other,
                    Value::Real(real) => trunc(*real)?,
                    Value::Text(words) => match integer(words.as_str())? {
                        Some(whole) => whole,
                        None => match real(words.as_str()) {
                            Some(real) if real.is_finite() => trunc(real)?,
                            _ => other,
                        },
                    },
                    Value::Long(_) => of,
                    value => value.whole().map_or(other, Value::Whole),
                }
            }
            "float" => {
                let other = args.next("default").unwrap_or(Value::Real(0.0));
                match &of {
                    Value::Missing(_) => return fault("a float of what is undefined"),
                    Value::Text(words) => real(words.as_str()).map_or(other, Value::Real),
                    value => value.number().map_or(other, Value::Real),
                }
            }
            "abs" => match of {
                Value::Real(real) => Value::Real(real.abs()),
                value => Value::Whole(value.whole().and_then(i64::checked_abs).ok_or_else(|| Fault("abs of no number".into()))?),
            },
            "round" => {
                let places = args.whole("precision")?.unwrap_or(0);
                let how = args.text("method")?;
                let real = of.number().ok_or_else(|| Fault("round of no number".into()))?;
                let Ok(places) = u8::try_from(places) else { return fault("a round to so many places is not known here") };
                match how.as_ref().map(Words::as_str) {
                    // By the digits the number has in full, as Python does; a whole number is its own.
                    None | Some("common") => match of.whole() {
                        Some(whole) => Value::Whole(whole),
                        None => Value::Real(format!("{real:.*}", usize::from(places)).parse().unwrap_or(real)),
                    },
                    Some(how @ ("ceil" | "floor")) => {
                        let ten = 10f64.powi(i32::from(places));
                        Value::Real(if how == "ceil" { (real * ten).ceil() } else { (real * ten).floor() } / ten)
                    }
                    _ => return fault("round takes common, ceil or floor"),
                }
            }
            "from_json" => {
                let Value::Text(words) = &of else { return fault(format!("from_json of a {}", of.kind())) };
                // No more values than a list may hold, counted before any is made.
                meter::work(words.as_str().len().saturating_mul(4));
                let marks = words.as_str().bytes().filter(|one| b",:[{".contains(one)).count();
                if marks > 1 << 20 {
                    return fault("from_json of too large a value");
                }
                // The name by which serde_json passes itself a number it has no room for: a dict that has it is read as one.
                if names_the_reader(words.as_str()) {
                    return fault("from_json of a key that is kept for its reader");
                }
                let read = serde_json::from_str(words.as_str()).map_err(|_| Fault("from_json of what is no JSON".into()))?;
                // One word of the caller's in it, and it is all the caller's.
                if words.any_given() { Value::given(&read)? } else { Value::own_json(&read)? }
            }
            "items" => match &of {
                Value::Missing(_) => Value::once(Vec::new())?,
                Value::Map(_) => Value::once(self.items(&method(&of, "items", args.none())?)?.items.clone())?,
                other => return fault(format!("items of a {}", other.kind())),
            },
            "dictsort" => {
                let Value::Map(held) = &of else { return fault("dictsort of no dict") };
                for pair in held.items.windows(2) {
                    pair[0].0.order(&pair[1].0)?;
                }
                let small = |key: &Value| match key {
                    Value::Text(words) => Value::Text(words.change(str::to_lowercase)),
                    other => other.clone(),
                };
                let pairs = held.items.iter().map(|(key, value)| Ok((small(key), Value::shaped(vec![key.clone(), value.clone()], Shape::Tuple)?)));
                Value::list(self.sorted(pairs.collect::<Result<_, Fault>>()?, false)?)?
            }
            "first" if matches!(of, Value::Once(_)) => {
                let Value::Once(once) = &of else { return fault("a generator that is none") };
                once.next()?.unwrap_or_else(|| Value::missing("the first of nothing"))
            }
            "last" if matches!(of, Value::Once(_)) => return fault("a generator has no last value"),
            "first" => self.items(&of)?.items.first().cloned().unwrap_or_else(|| Value::missing("the first of nothing")),
            "last" => self.items(&of)?.items.last().cloned().unwrap_or_else(|| Value::missing("the last of nothing")),
            "list" => Value::list(self.items(&of)?.items.clone())?,
            "reverse" => match &of {
                Value::Text(_) => slice(&of, [None, None, Some(-1)])?,
                // What cannot be gone through from its end is a list first.
                Value::Once(_) => Value::list(self.items(&of)?.items.iter().rev().cloned().collect())?,
                _ => Value::once(self.items(&of)?.items.iter().rev().cloned().collect())?,
            },
            "join" => {
                let by = args.next("d").map_or_else(|| Ok(Words::default()), |by| by.words())?;
                let attribute = args.text("attribute")?;
                let mut out = Build::default();
                for (at, item) in self.items(&of)?.items.iter().enumerate() {
                    if at > 0 {
                        out.push(&by)?;
                    }
                    out.push(&self.each(item, attribute.as_ref().map(Words::as_str), None)?.words()?)?;
                }
                Value::Text(out.done())
            }
            "map" => {
                let attribute = args.named.iter().position(|pair| pair.0 == "attribute").map(|at| args.named.remove(at).1);
                let mut made = Vec::new();
                if let Some(attribute) = attribute {
                    let attribute = attribute.words()?;
                    let other = args.next("default");
                    for item in self.items(&of)?.items.iter() {
                        made.push(self.each(item, Some(attribute.as_str()), other.as_ref())?);
                    }
                } else {
                    let name = args.text("name")?.ok_or_else(|| Fault("map takes a filter's name".into()))?;
                    let name = super::syntax::known_filter(name.as_str())?;
                    let given: Vec<Value> = args.plain.by_ref().collect();
                    let named = std::mem::take(&mut args.named);
                    for item in self.items(&of)?.items.iter() {
                        meter::work(32 * (given.len() + named.len()));
                        let args = Args { plain: given.clone().into_iter(), named: named.clone() };
                        made.push(self.down(|run| run.filter(item.clone(), name, args))?);
                    }
                }
                Value::once(made)?
            }
            "select" | "reject" | "selectattr" | "rejectattr" => {
                let attribute = if name.ends_with("attr") { args.text("attribute")? } else { None };
                let test = args.text("test")?.map(|test| super::syntax::known_test(test.as_str())).transpose()?;
                let given: Vec<Value> = args.plain.by_ref().collect();
                let mut kept = Vec::new();
                for item in self.items(&of)?.items.iter() {
                    let value = self.each(item, attribute.as_ref().map(Words::as_str), None)?;
                    let is = match test {
                        None => value.truth(),
                        Some(test) => self.test(&value, test, Args { plain: given.clone().into_iter(), named: Vec::new() })?,
                    };
                    if is == name.starts_with("select") {
                        kept.push(item.clone());
                    }
                }
                Value::once(kept)?
            }
            "sort" | "unique" | "min" | "max" | "sum" => self.gathered(&of, name, &mut args)?,
            _ => return fault(format!("the filter \"{name}\" is not known here")),
        };
        args.end(name)?;
        Ok(made)
    }

    /// The values of these pairs, by the order of their keys.
    fn sorted(&self, mut pairs: Vec<(Value, Value)>, back: bool) -> Result<Vec<Value>, Fault> {
        // Their order is asked for first, so that no order is a fault and not a guess. All their letters are paid for
        // there: sorting goes through them again as many times as the count has digits in base two, and no more.
        for pair in pairs.windows(2) {
            pair[0].0.order(&pair[1].0)?;
        }
        let order = |one: &(Value, Value), two: &(Value, Value)| one.0.ranked(&two.0).unwrap_or(Ordering::Equal);
        pairs.sort_by(|one, two| if back { order(two, one) } else { order(one, two) });
        Ok(pairs.into_iter().map(|pair| pair.1).collect())
    }

    fn gathered(&mut self, of: &Value, name: &str, args: &mut Args) -> Result<Value, Fault> {
        let back = name == "sort" && args.truth("reverse");
        let cased = name != "sum" && args.truth("case_sensitive");
        let attribute = args.text("attribute")?;
        let mut pairs = Vec::new();
        for item in self.items(of)?.items.iter() {
            let mut key = self.each(item, attribute.as_ref().map(Words::as_str), None)?;
            if let (Value::Text(words), false) = (&key, cased) {
                key = Value::Text(words.change(str::to_lowercase));
            }
            pairs.push((key, item.clone()));
        }
        match name {
            "sum" => return total(&pairs),
            "sort" => return Value::list(self.sorted(pairs, back)?),
            "unique" => {
                let mut kept: Vec<(Value, Value)> = Vec::new();
                for pair in pairs {
                    self.step()?;
                    if !kept.iter().any(|other| other.0.same(&pair.0)) {
                        kept.push(pair);
                    }
                }
                return Value::once(kept.into_iter().map(|pair| pair.1).collect());
            }
            _ => {}
        }
        // The first of equals.
        let due = if name == "min" { Ordering::Less } else { Ordering::Greater };
        let mut best: Option<(Value, Value)> = None;
        for pair in pairs {
            let better = match &best {
                Some(best) => pair.0.order(&best.0)? == due,
                None => true,
            };
            if better {
                best = Some(pair);
            }
        }
        Ok(best.map_or_else(|| Value::missing("the best of nothing"), |pair| pair.1))
    }

    fn call(&mut self, of: &Expr, given: &Given) -> Result<Value, Fault> {
        if let Expr::Member(of, name) = of {
            let of = self.value(of)?;
            let args = self.args(given)?;
            if let Value::Macro(called) = member(&of, name)? {
                return self.play(&called.0, args);
            }
            return method(&of, name, args);
        }
        let Expr::Name(name) = of else { return fault("a call of what is no name") };
        let args = self.args(given)?;
        match self.name(name) {
            Value::Macro(called) => self.play(&called.0, args),
            Value::Function(name) => self.function(name, args),
            Value::Missing(_) => fault(format!("the function \"{}\" is not known here", name.escape_debug())),
            other => fault(format!("a call of a {}", other.kind())),
        }
    }

    fn play(&mut self, called: &MacroBody, mut args: Args) -> Result<Value, Fault> {
        // A macro sees the names of the template's first level and its own.
        let others = self.scopes.split_off(1);
        self.scopes.push(HashMap::new());
        let made = self.down(|run| {
            for (name, other) in &called.names {
                let value = match (args.next(name), other) {
                    (Some(value), _) => value,
                    (None, Some(other)) => run.value(other)?,
                    (None, None) => Value::missing(name),
                };
                run.set(name, value);
            }
            args.end(&called.name)?;
            let mut out = Build::default();
            run.lines(&called.body, &mut out)?;
            Ok(Value::Text(out.done()))
        });
        self.scopes.truncate(1);
        self.scopes.extend(others);
        made
    }

    fn function(&mut self, name: &str, mut args: Args) -> Result<Value, Fault> {
        let made = match name {
            "raise_exception" => {
                let why = args.next("message").map_or_else(|| Ok(Words::default()), |why| why.words())?;
                return fault(format!("the template refuses: {}", why.as_str()));
            }
            "namespace" | "dict" => {
                let mut pairs = match args.plain.next() {
                    Some(Value::Map(held)) => held.items.clone(),
                    None => Vec::new(),
                    Some(other) => return fault(format!("a {name} made of a {}", other.kind())),
                };
                for (key, value) in std::mem::take(&mut args.named) {
                    hold(&mut pairs, Value::own(key), value)?;
                }
                if name == "dict" { Value::map(pairs)? } else { Value::Space(Rc::new(RefCell::new(pairs))) }
            }
            "range" => {
                let bounds: Option<Vec<i64>> = args.plain.by_ref().map(|value| value.whole()).collect();
                let (from, to, step) = match bounds.as_deref() {
                    Some([to]) => (0, *to, 1),
                    Some([from, to]) => (*from, *to, 1),
                    Some([from, to, step]) if *step != 0 => (*from, *to, *step),
                    _ => return fault("a range of what is no range"),
                };
                let mut items = Vec::new();
                let mut at = from;
                while if step > 0 { at < to } else { at > to } {
                    if items.len() as i64 >= RANGE {
                        return fault("a range too long");
                    }
                    items.push(Value::Whole(at));
                    let Some(next) = at.checked_add(step) else { break };
                    at = next;
                }
                Value::shaped(items, Shape::Range)?
            }
            "strftime_now" => {
                let how = args.text("format")?.ok_or_else(|| Fault("strftime_now takes a format".into()))?;
                Value::Text(date(&how, self.now)?)
            }
            _ => return fault("a function that is none"),
        };
        args.end(name)?;
        Ok(made)
    }
}

fn hold(pairs: &mut Pairs, key: Value, value: Value) -> Result<(), Fault> {
    // A list or a dict that holds this one is bounded; a namespace in a namespace could hold itself.
    if matches!(value, Value::Space(_) | Value::Loop(_)) {
        return fault(format!("a {} held by another value", value.kind()));
    }
    match pairs.iter_mut().find(|pair| pair.0.same(&key)) {
        Some(pair) => pair.1 = value,
        None => pairs.push((key, value)),
    }
    Ok(())
}

/// What Python's own values answer to, by name, whether it is known here or not; and what the way templates are run
/// keeps from them, for it would change the value: that is a name with no value.
const DICT_METHODS: [&str; 6] = ["copy", "fromkeys", "get", "items", "keys", "values"];
const DICT_CHANGES: [&str; 5] = ["clear", "pop", "popitem", "setdefault", "update"];
const LIST_METHODS: [&str; 3] = ["copy", "count", "index"];
const TEXT_METHODS: [&str; 47] = [
    "capitalize", "casefold", "center", "count", "encode", "endswith", "expandtabs", "find", "format", "format_map", "index", "isalnum",
    "isalpha", "isascii", "isdecimal", "isdigit", "isidentifier", "islower", "isnumeric", "isprintable", "isspace", "istitle", "isupper",
    "join", "ljust", "lower", "lstrip", "maketrans", "partition", "removeprefix", "removesuffix", "replace", "rfind", "rindex", "rjust",
    "rpartition", "rsplit", "rstrip", "split", "splitlines", "startswith", "strip", "swapcase", "title", "translate", "upper", "zfill",
];
/// The ends of a line, to Python.
const LINE_ENDS: [char; 10] = ['\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}'];

fn letters(text: &str) -> usize {
    meter::work(text.len());
    text.chars().count()
}

/// A text without the bars between its digits, if they are only there.
fn bare(text: &str) -> Option<String> {
    let text = text.trim_matches(is_space);
    let digit = |at: Option<usize>| at.and_then(|at| text.as_bytes().get(at)).is_some_and(u8::is_ascii_digit);
    let well = text.match_indices('_').all(|(at, _)| digit(at.checked_sub(1)) && digit(Some(at + 1)));
    well.then(|| text.replace('_', ""))
}

/// The whole number a text is, as `int()` reads it.
fn integer(text: &str) -> Result<Option<Value>, Fault> {
    meter::work(text.len().saturating_mul(2));
    let Some(text) = bare(text) else { return Ok(None) };
    let digits = text.strip_prefix(['+', '-']).unwrap_or(&text);
    if digits.chars().any(|one| !one.is_ascii() && kind(one) == Kind::Number) {
        return fault("a number in digits that are not known here");
    }
    if digits.is_empty() || !digits.bytes().all(|one| one.is_ascii_digit()) {
        return Ok(None);
    }
    if let Ok(whole) = text.parse() {
        return Ok(Some(Value::Whole(whole)));
    }
    let sign = if text.starts_with('-') { "-" } else { "" };
    Ok(Some(Value::Long(format!("{sign}{}", digits.trim_start_matches('0')).into())))
}

/// The number a text is, as `float()` reads it.
fn real(text: &str) -> Option<f64> {
    meter::work(text.len().saturating_mul(2));
    bare(text)?.parse().ok()
}

fn trunc(real: f64) -> Result<Value, Fault> {
    if real.is_finite() && real.abs() < 9.2e18 {
        return Ok(Value::Whole(real as i64));
    }
    fault("too large a number to be an integer here")
}

/// The sum of the keys, as Python makes it: what the last digits lose is kept aside.
fn total(pairs: &[(Value, Value)]) -> Result<Value, Fault> {
    let mut whole = Value::Whole(0);
    let mut parts = pairs.iter().map(|pair| &pair.0).peekable();
    while let Some(key) = parts.next_if(|key| !matches!(key, Value::Real(_))) {
        whole = sum(Sign::Add, &whole, key)?;
    }
    if parts.peek().is_none() {
        return Ok(whole);
    }
    let none = |of: &Value| Fault(format!("no such sum of a {}", of.kind()));
    let (mut high, mut low) = (whole.number().ok_or_else(|| none(&whole))?, 0.0);
    for key in parts {
        let one = key.number().ok_or_else(|| none(key))?;
        let made: f64 = high + one;
        if matches!(key, Value::Real(_)) {
            low += if high.abs() >= one.abs() { (high - made) + one } else { (one - made) + high };
        }
        high = made;
    }
    Ok(Value::Real(if low.is_finite() { high + low } else { high }))
}

fn member(of: &Value, name: &str) -> Result<Value, Fault> {
    match of {
        Value::Map(_) if DICT_METHODS.contains(&name) => Ok(Value::Method),
        Value::Map(_) if DICT_CHANGES.contains(&name) => Ok(Value::missing(name)),
        Value::Text(_) if TEXT_METHODS.contains(&name) => Ok(Value::Method),
        Value::List(held) if held.shape != Shape::View && LIST_METHODS.contains(&name) => Ok(Value::Method),
        Value::Loop(_) if name == "cycle" || name == "changed" => Ok(Value::Method),
        Value::Macro(_) => fault(format!("\"{}\" of a macro is not known here", name.escape_debug())),
        Value::Map(held) => Ok(named(&held.items, name)),
        Value::Space(held) => Ok(named(&held.borrow(), name)),
        Value::Loop(turn) => {
            let (at, count) = (turn.at, turn.held.items.len());
            let near = |at: Option<usize>| at.and_then(|at| turn.held.items.get(at)).cloned().unwrap_or_else(|| Value::missing(name));
            Ok(match name {
                "index" => Value::Whole(at as i64 + 1),
                "index0" => Value::Whole(at as i64),
                "revindex" => Value::Whole((count - at) as i64),
                "revindex0" => Value::Whole((count - at) as i64 - 1),
                "first" => Value::Truth(at == 0),
                "last" => Value::Truth(at + 1 == count),
                "length" => Value::Whole(count as i64),
                // Jinja counts only the loops that call themselves, which are not known here.
                "depth" => Value::Whole(1),
                "depth0" => Value::Whole(0),
                "previtem" => near(at.checked_sub(1)),
                "nextitem" => near(Some(at + 1)),
                _ => Value::missing(name),
            })
        }
        Value::Missing(what) => fault(format!("\"{}\" of \"{}\", which is undefined", name.escape_debug(), what.escape_debug())),
        _ => Ok(Value::missing(name)),
    }
}

fn place(of: &Value, key: &Value) -> Result<Value, Fault> {
    let from = |at: i64, count: usize| usize::try_from(if at < 0 { at + count as i64 } else { at }).ok().filter(|at| *at < count);
    match (of, key) {
        (Value::Map(held), key) => match (find(&held.items, key), key) {
            (Some(value), _) => Ok(value.clone()),
            (None, Value::Text(name)) if DICT_METHODS.contains(&name.as_str()) => Ok(Value::Method),
            _ => Ok(Value::missing("a key that is not there")),
        },
        (Value::List(held), Value::Whole(_) | Value::Truth(_)) => {
            let at = from(key.whole().unwrap_or(0), held.items.len());
            Ok(at.map_or_else(|| Value::missing("an item past the end"), |at| held.items[at].clone()))
        }
        (Value::Text(words), Value::Whole(_) | Value::Truth(_)) => {
            let at = key.whole().unwrap_or(0);
            let text = words.as_str();
            let near = usize::try_from(at).unwrap_or(usize::MAX).min(at.unsigned_abs() as usize);
            meter::work(near.min(text.len()).saturating_mul(4));
            let found = if at < 0 { text.char_indices().nth_back(near - 1) } else { text.char_indices().nth(near) };
            Ok(found.map_or_else(|| Value::missing("a letter past the end"), |(at, one)| Value::Text(words.slice(at..at + one.len_utf8()))))
        }
        (of, Value::Text(name)) => member(of, name.as_str()),
        (Value::Missing(what), _) => fault(format!("a place in \"{}\", which is undefined", what.escape_debug())),
        _ => Ok(Value::missing("a place that is none")),
    }
}

/// The first place of a slice, its step and how many there are, as Python counts them.
fn places(count: usize, [from, to, step]: [Option<i64>; 3]) -> Result<(i64, i64, usize), Fault> {
    let (count, step) = (count as i64, step.unwrap_or(1));
    let (least, most) = if step > 0 { (0, count) } else { (-1, count - 1) };
    let held = |at: Option<i64>, other: i64| at.map_or(other, |at| (if at < 0 { at.saturating_add(count) } else { at }).clamp(least, most));
    if step == 0 {
        return fault("a slice by nothing");
    }
    let (at, to) = if step > 0 { (held(from, 0), held(to, count)) } else { (held(from, count - 1), held(to, -1)) };
    let far = if step > 0 { to - at } else { at - to };
    Ok((at, step, if far > 0 { (far as u64).div_ceil(step.unsigned_abs()) as usize } else { 0 }))
}

fn slice(of: &Value, bounds: [Option<i64>; 3]) -> Result<Value, Fault> {
    let place = |(first, step, _): (i64, i64, usize), at: usize| (first + step * at as i64) as usize;
    match of {
        Value::List(held) if held.shape != Shape::View => {
            let places = places(held.items.len(), bounds)?;
            Value::shaped((0..places.2).map(|at| held.items[place(places, at)].clone()).collect(), held.shape)
        }
        Value::Text(words) => {
            let text = words.as_str();
            let places = places(letters(text), bounds)?;
            if places.1 == 1 {
                let starts = |at: usize| text.char_indices().nth(at).map_or(text.len(), |pair| pair.0);
                let start = starts(places.0 as usize);
                let end = text[start..].char_indices().nth(places.2).map_or(text.len(), |pair| start + pair.0);
                return Ok(Value::Text(words.slice(start..end)));
            }
            // Every letter may be a word of its own to look for: they are placed once.
            if !meter::work(text.len().saturating_mul(4)) {
                return fault(meter::spent().unwrap_or("the template does not end"));
            }
            let starts: Vec<u32> = text.char_indices().map(|pair| pair.0 as u32).chain([text.len() as u32]).collect();
            let mut out = Build::default();
            for at in (0..places.2).map(|at| place(places, at)) {
                out.part(words, starts[at] as usize..starts[at + 1] as usize)?;
            }
            Ok(Value::Text(out.done()))
        }
        other => fault(format!("a slice of a {}", other.kind())),
    }
}

fn within(one: &Value, two: &Value) -> Result<bool, Fault> {
    match (one, two) {
        (Value::Text(one), Value::Text(two)) => Ok(meter::work(one.as_str().len() + two.as_str().len()) && two.as_str().contains(one.as_str())),
        (_, Value::Once(once)) => {
            while let Some(item) = once.next()? {
                if item.same(one) {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        (_, Value::List(held)) => Ok(held.items.iter().any(|item| item.same(one))),
        (key, Value::Map(held)) => Ok(find(&held.items, key).is_some()),
        (_, Value::Missing(_)) => Ok(false),
        _ => fault(format!("a {} in a {}", one.kind(), two.kind())),
    }
}

fn sum(sign: Sign, one: &Value, two: &Value) -> Result<Value, Fault> {
    let none = || Fault(format!("no such sum of {} and {}", one.kind(), two.kind()));
    if sign == Sign::Join {
        let mut out = Build::default();
        out.push(&one.words()?)?;
        out.push(&two.words()?)?;
        return Ok(Value::Text(out.done()));
    }
    match (sign, one, two) {
        (Sign::Add, Value::Text(_), Value::Text(_)) => return sum(Sign::Join, one, two),
        (Sign::Add, Value::List(left), Value::List(right)) => {
            if left.shape != right.shape || !matches!(left.shape, Shape::List | Shape::Tuple) {
                return Err(none());
            }
            return Value::shaped(left.items.iter().chain(&right.items).cloned().collect(), left.shape);
        }
        (Sign::Mul, Value::Text(words), times) | (Sign::Mul, times, Value::Text(words)) => {
            let times = times.whole().ok_or_else(none)?.max(0);
            let mut out = Build::default();
            if !words.as_str().is_empty() {
                for _ in 0..times {
                    out.push(words)?;
                }
            }
            return Ok(Value::Text(out.done()));
        }
        _ => {}
    }
    if let (Some(left), Some(right), false) = (one.whole(), two.whole(), sign == Sign::Div) {
        let whole = match sign {
            Sign::Add => left.checked_add(right),
            Sign::Sub => left.checked_sub(right),
            Sign::Mul => left.checked_mul(right),
            // Python's go down, not to zero.
            Sign::Floor => left.checked_div_euclid(right).map(|made| made - i64::from(right < 0 && left.rem_euclid(right) != 0)),
            Sign::Rest => left.checked_rem_euclid(right).map(|rest| if right < 0 && rest != 0 { rest + right } else { rest }),
            Sign::Power if right < 0 => return Ok(Value::Real((left as f64).powf(right as f64))),
            _ => u32::try_from(right).ok().and_then(|right| left.checked_pow(right)),
        };
        return whole.map(Value::Whole).ok_or_else(|| Fault("a sum with no result".into()));
    }
    let (left, right) = one.number().zip(two.number()).ok_or_else(none)?;
    // What is left has the sign of what divides, and what divides goes in it a whole number of times.
    let rest = |left: f64, right: f64| {
        let rest = left % right;
        if rest == 0.0 { 0f64.copysign(right) } else if (rest < 0.0) != (right < 0.0) { rest + right } else { rest }
    };
    if right == 0.0 && matches!(sign, Sign::Div | Sign::Floor | Sign::Rest) {
        return fault("a sum with no result");
    }
    Ok(Value::Real(match sign {
        Sign::Add => left + right,
        Sign::Sub => left - right,
        Sign::Mul => left * right,
        Sign::Div => left / right,
        Sign::Floor => {
            let times = (left - rest(left, right)) / right;
            let floor = times.floor();
            if times == 0.0 { 0f64.copysign(left / right) } else if times - floor > 0.5 { floor + 1.0 } else { floor }
        }
        Sign::Rest => rest(left, right),
        _ => left.powf(right),
    }))
}

fn replace(words: &Words, old: &str, new: &Words, count: Option<i64>) -> Result<Words, Fault> {
    let most = count.and_then(|count| usize::try_from(count).ok()).unwrap_or(usize::MAX);
    let text = words.as_str();
    let mut out = Build::default();
    let mut before = 0;
    meter::work(text.len());
    // Python puts the new words between all letters if the old ones are none.
    let ends = text.char_indices().map(|pair| pair.0).chain([text.len()]).filter(|_| old.is_empty());
    let found = text.match_indices(old).map(|pair| pair.0).filter(|_| !old.is_empty());
    for at in ends.chain(found).take(most) {
        out.part(words, before..at)?;
        out.push(new)?;
        before = at + old.len();
    }
    out.part(words, before..text.len())?;
    Ok(out.done())
}

/// The first letter as a capital, and the others small.
fn capital(words: &Words) -> Result<Words, Fault> {
    let Some(first) = words.as_str().chars().next() else { return Ok(words.clone()) };
    let mut out = Build::default();
    // One letter may have two capitals, of which one is.
    out.push(&words.slice(0..first.len_utf8()).change(|text| {
        let mut capitals = text.chars().flat_map(char::to_uppercase);
        capitals.next().into_iter().chain(capitals.flat_map(char::to_lowercase)).collect()
    }))?;
    // How a letter is written small may depend on those before it.
    let small = words.change(str::to_lowercase);
    out.part(&small, first.to_lowercase().map(char::len_utf8).sum::<usize>().min(small.as_str().len())..small.as_str().len())?;
    Ok(out.done())
}

/// The first letter of each word as a capital, and the others small.
fn titled(words: &Words) -> Result<Words, Fault> {
    let text = words.as_str();
    let parts = |one: char| is_space(one) || "-({[<".contains(one);
    let mut out = Build::default();
    let mut at = 0;
    meter::work(text.len());
    while at < text.len() {
        let start = at + text[at..].find(|one| !parts(one)).unwrap_or(text.len() - at);
        let end = start + text[start..].find(parts).unwrap_or(text.len() - start);
        out.part(words, at..start)?;
        let first = start + text[start..].chars().next().map_or(0, char::len_utf8);
        out.push(&words.slice(start..first).change(str::to_uppercase))?;
        out.push(&words.slice(first..end).change(str::to_lowercase))?;
        at = end;
    }
    Ok(out.done())
}

/// `"{} {name}".format(...)`, with no more than places and names.
fn format_text(words: &Words, args: &mut Args) -> Result<Words, Fault> {
    let text = words.as_str();
    let mut out = Build::default();
    let mut at = 0;
    while let Some(found) = text[at..].find(['{', '}']) {
        let open = at + found;
        out.part(words, at..open)?;
        if text[open + 1..].starts_with(&text[open..=open]) {
            out.part(words, open..open + 1)?;
            at = open + 2;
            continue;
        }
        let end = text[open..].find('}').filter(|end| *end > 0).ok_or_else(|| Fault("a format with a lone bracket".into()))? + open;
        let name = &text[open + 1..end];
        let value = if name.is_empty() {
            args.plain.next()
        } else {
            args.named.iter().position(|pair| pair.0 == name).map(|at| args.named.remove(at).1)
        };
        out.push(&value.ok_or_else(|| Fault("a format in a way that is not known here".into()))?.words()?)?;
        at = end + 1;
    }
    out.part(words, at..text.len())?;
    // What is given and not used is no fault to Python.
    args.plain = Vec::new().into_iter();
    args.named.clear();
    Ok(out.done())
}

fn method(of: &Value, name: &str, mut args: Args) -> Result<Value, Fault> {
    let made = match of {
        Value::Text(words) => {
            let text = words.as_str();
            meter::work(16);
            match name {
                "strip" | "lstrip" | "rstrip" => {
                    let chars = args.text("chars")?;
                    Value::Text(words.strip(chars.as_ref().map(Words::as_str), name != "rstrip", name != "lstrip"))
                }
                "split" | "rsplit" => {
                    let by = args.text("sep")?;
                    if by.as_ref().is_some_and(|by| by.as_str().is_empty()) {
                        return fault("a split by nothing");
                    }
                    let most = args.whole("maxsplit")?.and_then(|most| usize::try_from(most).ok()).unwrap_or(usize::MAX);
                    if name == "rsplit" && by.is_none() && most != usize::MAX {
                        return fault("a split from the right by spaces is not known here");
                    }
                    let parts = words.split(by.as_ref().map(Words::as_str), most, name == "rsplit");
                    Value::list(parts.into_iter().map(Value::Text).collect())?
                }
                "splitlines" => {
                    let lines = words.lines().take_while(|_| meter::spent().is_none());
                    Value::list(lines.map(|line| Value::Text(words.slice(line))).collect())?
                }
                "startswith" | "endswith" => {
                    let is = |with: &Value| match with {
                        Value::Text(with) if name == "startswith" => Ok(text.starts_with(with.as_str())),
                        Value::Text(with) => Ok(text.ends_with(with.as_str())),
                        other => fault(format!("{name} of a {}", other.kind())),
                    };
                    match args.next("prefix") {
                        Some(Value::List(held)) => {
                            let found: Vec<bool> = held.items.iter().map(is).collect::<Result<_, _>>()?;
                            Value::Truth(found.contains(&true))
                        }
                        Some(with) => Value::Truth(is(&with)?),
                        None => return fault(format!("{name} of nothing")),
                    }
                }
                "upper" => Value::Text(words.change(str::to_uppercase)),
                "lower" => Value::Text(words.change(str::to_lowercase)),
                "capitalize" => Value::Text(capital(words)?),
                "replace" => {
                    let (Some(old), Some(new)) = (args.text("old")?, args.text("new")?) else {
                        return fault("replace takes two strings");
                    };
                    let count = args.whole("count")?;
                    Value::Text(replace(words, old.as_str(), &new, count)?)
                }
                "find" | "rfind" | "count" | "index" => {
                    let what = args.text("sub")?.ok_or_else(|| Fault(format!("{name} of nothing")))?;
                    meter::work(text.len().saturating_mul(2) + what.as_str().len());
                    let letters = |at: usize| text[..at].chars().count() as i64;
                    match (name, if name == "rfind" { text.rfind(what.as_str()) } else { text.find(what.as_str()) }) {
                        ("count", _) if what.as_str().is_empty() => Value::Whole(text.chars().count() as i64 + 1),
                        ("count", _) => Value::Whole(text.matches(what.as_str()).count() as i64),
                        (_, Some(at)) => Value::Whole(letters(at)),
                        ("index", None) => return fault("a string that is not there"),
                        (_, None) => Value::Whole(-1),
                    }
                }
                "join" => {
                    let Some(Value::List(held)) = args.next("iterable") else { return fault("join of no list") };
                    let mut out = Build::default();
                    for (at, item) in held.items.iter().enumerate() {
                        let Value::Text(item) = item else { return fault(format!("a {} joined to strings", item.kind())) };
                        if at > 0 {
                            out.push(words)?;
                        }
                        out.push(item)?;
                    }
                    Value::Text(out.done())
                }
                "format" => Value::Text(format_text(words, &mut args)?),
                "isdigit" => {
                    meter::work(text.len());
                    if text.chars().any(|one| !one.is_ascii() && kind(one) == Kind::Number) {
                        return fault("a number in digits that are not known here");
                    }
                    Value::Truth(!text.is_empty() && text.bytes().all(|one| one.is_ascii_digit()))
                }
                _ => return unknown(of, name),
            }
        }
        Value::Map(held) => match name {
            "keys" => Value::shaped(held.items.iter().map(|pair| pair.0.clone()).collect(), Shape::View)?,
            "values" => Value::shaped(held.items.iter().map(|pair| pair.1.clone()).collect(), Shape::View)?,
            "items" => {
                let pairs = held.items.iter().map(|(key, value)| Value::shaped(vec![key.clone(), value.clone()], Shape::Tuple));
                Value::shaped(pairs.collect::<Result<_, _>>()?, Shape::View)?
            }
            "get" => {
                let key = args.next("key").ok_or_else(|| Fault("get of nothing".into()))?;
                let other = args.next("default").unwrap_or(Value::None);
                find(&held.items, &key).cloned().unwrap_or(other)
            }
            "copy" => of.clone(),
            _ => return unknown(of, name),
        },
        Value::List(held) => match name {
            "index" | "count" => {
                let what = args.next("value").ok_or_else(|| Fault(format!("{name} of nothing")))?;
                let mut places = held.items.iter().enumerate().filter(|pair| pair.1.same(&what)).map(|pair| pair.0);
                if name == "count" {
                    Value::Whole(places.count() as i64)
                } else {
                    Value::Whole(places.next().ok_or_else(|| Fault("a value that is not there".into()))? as i64)
                }
            }
            _ => return unknown(of, name),
        },
        Value::Loop(turn) if name == "cycle" => {
            let given: Vec<Value> = args.plain.by_ref().collect();
            given.get(turn.at % given.len().max(1)).cloned().ok_or_else(|| Fault("a cycle of nothing".into()))?
        }
        _ => return unknown(of, name),
    };
    args.end(name)?;
    Ok(made)
}

fn unknown(of: &Value, name: &str) -> Result<Value, Fault> {
    fault(format!("\"{}\" of a {} is not known here", name.escape_debug(), of.kind()))
}

const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

fn date(how: &Words, now: Now) -> Result<Words, Fault> {
    let month = MONTHS.get((now.month as usize).wrapping_sub(1)).ok_or_else(|| Fault("no date was given".into()))?;
    // Zeller, by the months from March.
    let (year, moved) = if now.month < 3 { (now.year - 1, now.month + 12) } else { (now.year, now.month) };
    let day = now.day as i32 + 13 * (moved as i32 + 1) / 5 + year + year.div_euclid(4) - year.div_euclid(100) + year.div_euclid(400);
    let day = DAYS[(day - 1).rem_euclid(7) as usize];
    let mut out = Build::default();
    let mut letters = how.as_str().char_indices();
    while let Some((at, one)) = letters.next() {
        if one != '%' {
            out.part(how, at..at + one.len_utf8())?;
            continue;
        }
        let bare = |given: u32| given.to_string();
        out.own(&match letters.next().map(|pair| pair.1) {
            Some('Y') => now.year.to_string(),
            Some('y') => format!("{:02}", now.year.rem_euclid(100)),
            Some('m') => format!("{:02}", now.month),
            Some('d') => format!("{:02}", now.day),
            Some('e') => format!("{:2}", now.day),
            Some('H') => format!("{:02}", now.hour),
            Some('I') => format!("{:02}", (now.hour + 11) % 12 + 1),
            Some('M') => format!("{:02}", now.minute),
            Some('S') => format!("{:02}", now.second),
            Some('p') => if now.hour < 12 { "AM" } else { "PM" }.into(),
            Some('B') => (*month).into(),
            Some('b') => month[..3].into(),
            Some('A') => day.into(),
            Some('a') => day[..3].into(),
            Some('F') => format!("{}-{:02}-{:02}", now.year, now.month, now.day),
            Some('%') => "%".into(),
            Some('-') => match letters.next().map(|pair| pair.1) {
                Some('d') => bare(now.day),
                Some('m') => bare(now.month),
                Some('H') => bare(now.hour),
                Some('I') => bare((now.hour + 11) % 12 + 1),
                _ => return fault("a date in a way that is not known here"),
            },
            _ => return fault("a date in a way that is not known here"),
        });
    }
    Ok(out.done())
}

/// Whether this JSON has a key serde_json keeps for itself, however its letters are written.
fn names_the_reader(json: &str) -> bool {
    const KEPT: &str = "$serde_json::private::";
    if json.contains(KEPT) {
        return true;
    }
    let mut read = String::new();
    let mut parts = json.split("\\u");
    read.push_str(parts.next().unwrap_or(""));
    for part in parts {
        match part.get(..4).and_then(|code| u32::from_str_radix(code, 16).ok()).and_then(char::from_u32) {
            Some(one) => {
                read.push(one);
                read.push_str(&part[4..]);
            }
            None => read.push_str(part),
        }
    }
    read.contains(KEPT)
}
