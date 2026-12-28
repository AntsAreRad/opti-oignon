//! A JSON schema as a rule: what follows it is JSON that fits it, whoever writes it.
//!
//! The names of an object come in the order the schema has them. What a schema asks that no rule here holds a writer to
//! (a pattern, a bound on a number) is told by name: who asked can check it, and knows that it must.
use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Value as Json};

use crate::rule::{of, At, Part, Rules};

/// The deepest a schema may go.
const DEEP: usize = 64;

pub struct Schemas<'s> {
    pub rules: &'s mut Rules,
    /// The document that `$ref` points into.
    root: &'s Json,
    refs: HashMap<String, At>,
    any: Option<At>,
    texts: Option<At>,
    /// What is asked and not held to.
    pub loose: BTreeSet<String>,
}

type Made = Result<At, String>;

/// Whether what fits this schema may be a text, and whether it may be anything else.
pub fn texts(schema: &Json) -> (bool, bool) {
    let mut kinds = (false, false);
    let mut add = |more: (bool, bool)| kinds = (kinds.0 || more.0, kinds.1 || more.1);
    if let Some(all) = schema["enum"].as_array() {
        all.iter().for_each(|one| add((one.is_string(), !one.is_string())));
    } else if let Some(one) = schema.get("const") {
        add((one.is_string(), !one.is_string()));
    } else if let Some(all) = schema["anyOf"].as_array().or(schema["oneOf"].as_array()) {
        all.iter().for_each(|one| add(texts(one)));
    } else if let Some(all) = schema["type"].as_array() {
        all.iter().for_each(|one| add((one == "string", one != "string")));
    } else if let Some(kind) = schema["type"].as_str() {
        add((kind == "string", kind != "string"));
    } else if schema["properties"].is_object() || !schema["items"].is_null() {
        add((false, true));
    } else {
        add((true, true));
    }
    kinds
}

impl<'s> Schemas<'s> {
    pub fn new(rules: &'s mut Rules, root: &'s Json) -> Schemas<'s> {
        Schemas { rules, root, refs: HashMap::new(), any: None, texts: None, loose: BTreeSet::new() }
    }

    /// Room between two signs: none, a space, or a line and what it begins with.
    fn space(&mut self) -> Made {
        let (none, one, line, blank) = (self.rules.row(&[])?, self.rules.text(" ")?, self.rules.text("\n")?, self.rules.add(of(&[(b' ', b' '), (b'\t', b'\t')]))?);
        let blanks = self.rules.add(Part::Many(blank, 0, 64))?;
        let line = self.rules.row(&[line, blanks])?;
        self.rules.one(&[none, one, line])
    }

    /// A sign of a text, as JSON writes it: a letter in whole, or a way to spell one.
    fn sign(&mut self) -> Made {
        let r = &mut *self.rules;
        let plain = r.add(of(&[(0x20, 0x21), (0x23, 0x5b), (0x5d, 0x7e)]))?;
        let tail = r.add(of(&[(0x80, 0xbf)]))?;
        let mut all = vec![plain];
        // UTF-8, and nothing that only looks like it.
        for (first, second, more) in [
            ((0xc2, 0xdf), (0x80, 0xbf), 0), ((0xe0, 0xe0), (0xa0, 0xbf), 1), ((0xe1, 0xec), (0x80, 0xbf), 1), ((0xed, 0xed), (0x80, 0x9f), 1),
            ((0xee, 0xef), (0x80, 0xbf), 1), ((0xf0, 0xf0), (0x90, 0xbf), 2), ((0xf1, 0xf3), (0x80, 0xbf), 2), ((0xf4, 0xf4), (0x80, 0x8f), 2),
        ] {
            let mut row = vec![r.add(of(&[first]))?, r.add(of(&[second]))?];
            row.extend(std::iter::repeat_n(tail, more));
            all.push(r.row(&row)?);
        }
        let slash = r.text("\\")?;
        let short = r.add(of(&[(b'"', b'"'), (b'\\', b'\\'), (b'/', b'/'), (b'b', b'b'), (b'f', b'f'), (b'n', b'n'), (b'r', b'r'), (b't', b't')]))?;
        let hex = r.add(of(&[(b'0', b'9'), (b'a', b'f'), (b'A', b'F')]))?;
        // The two halves of a sign come together or not at all.
        let (u, d) = (r.text("u")?, r.add(of(&[(b'd', b'd'), (b'D', b'D')]))?);
        let (other, low) = (r.add(of(&[(b'0', b'9'), (b'a', b'c'), (b'A', b'C'), (b'e', b'f'), (b'E', b'F')]))?, r.add(of(&[(b'0', b'7')]))?);
        let (first, second) = (r.add(of(&[(b'8', b'9'), (b'a', b'b'), (b'A', b'B')]))?, r.add(of(&[(b'c', b'f'), (b'C', b'F')]))?);
        let one = r.row(&[u, other, hex, hex, hex])?;
        let two = r.row(&[u, d, low, hex, hex])?;
        let pair = r.row(&[u, d, first, hex, hex, slash, u, d, second, hex, hex])?;
        let spelt = r.one(&[short, one, two, pair])?;
        all.push(r.row(&[slash, spelt])?);
        r.one(&all)
    }

    fn string(&mut self, least: u32, most: u32) -> Made {
        let sign = match self.texts {
            Some(sign) => sign,
            None => {
                let sign = self.sign()?;
                *self.texts.insert(sign)
            }
        };
        let quote = self.rules.text("\"")?;
        let signs = self.rules.add(Part::Many(sign, least, most))?;
        self.rules.row(&[quote, signs, quote])
    }

    fn number(&mut self, whole: bool, below: bool) -> Made {
        let r = &mut *self.rules;
        let (digit, first, zero) = (r.add(of(&[(b'0', b'9')]))?, r.add(of(&[(b'1', b'9')]))?, r.text("0")?);
        let more = r.add(Part::Many(digit, 0, 15))?;
        let long = r.row(&[first, more])?;
        let mut row = Vec::new();
        if below {
            let minus = r.text("-")?;
            row.push(r.maybe(minus)?);
        }
        row.push(r.one(&[zero, long])?);
        if !whole {
            let (dot, digits) = (r.text(".")?, r.add(Part::Many(digit, 1, 16))?);
            let part = r.row(&[dot, digits])?;
            let (e, sign) = (r.add(of(&[(b'e', b'e'), (b'E', b'E')]))?, r.add(of(&[(b'+', b'+'), (b'-', b'-')]))?);
            let (sign, digits) = (r.maybe(sign)?, r.add(Part::Many(digit, 1, 2))?);
            let power = r.row(&[e, sign, digits])?;
            row.extend([r.maybe(part)?, r.maybe(power)?]);
        }
        r.row(&row)
    }

    /// Any JSON.
    fn any(&mut self) -> Made {
        if let Some(any) = self.any {
            return Ok(any);
        }
        let any = self.rules.row(&[])?;
        self.any = Some(any);
        let words = ["true", "false", "null"].map(|word| self.rules.text(word));
        let mut all = vec![self.string(0, u32::MAX)?, self.number(false, true)?];
        for word in words {
            all.push(word?);
        }
        all.push(self.list(any, 0, u32::MAX)?);
        all.push(self.names(&[], Some(any))?);
        self.rules.set(any, Part::One(all));
        Ok(any)
    }

    fn list(&mut self, item: At, least: u32, most: u32) -> Made {
        let (open, close, space, comma) = (self.rules.text("[")?, self.rules.text("]")?, self.space()?, self.rules.text(",")?);
        let next = self.rules.row(&[comma, space, item, space])?;
        let more = self.rules.add(Part::Many(next, least.saturating_sub(1), if most == u32::MAX { most } else { most.saturating_sub(1) }))?;
        let some = self.rules.row(&[item, space, more])?;
        let inside = match (least, most) {
            (_, 0) => self.rules.row(&[])?,
            (0, _) => self.rules.maybe(some)?,
            _ => some,
        };
        self.rules.row(&[open, space, inside, close])
    }

    /// An object of these names, each with what it holds and whether it must be there; then of `others`.
    fn names(&mut self, names: &[(String, At, bool)], others: Option<At>) -> Made {
        let (open, close, space, comma, colon) = (self.rules.text("{")?, self.rules.text("}")?, self.space()?, self.rules.text(",")?, self.rules.text(":")?);
        let next = self.rules.row(&[comma, space])?;
        let nothing = self.rules.row(&[])?;
        // What may follow, when nothing came before and when something did.
        let mut rest = [nothing, nothing];
        if let Some(value) = others {
            let name = self.string(0, u32::MAX)?;
            let one = self.rules.row(&[name, space, colon, space, value, space])?;
            let more = self.rules.row(&[next, one])?;
            let more = self.rules.add(Part::Many(more, 0, u32::MAX))?;
            let first = self.rules.row(&[one, more])?;
            rest = [self.rules.maybe(first)?, more];
        }
        for (name, value, must) in names.iter().rev() {
            let name = self.rules.text(&Json::String(name.clone()).to_string())?;
            let one = self.rules.row(&[name, space, colon, space, *value, space, rest[1]])?;
            let more = self.rules.row(&[next, one])?;
            rest = if *must { [one, more] } else { [self.rules.one(&[one, rest[0]])?, self.rules.one(&[more, rest[1]])?] };
        }
        self.rules.row(&[open, space, rest[0], close])
    }

    pub fn rule(&mut self, schema: &Json) -> Made {
        self.at(schema, 0)
    }

    fn at(&mut self, schema: &Json, deep: usize) -> Made {
        if deep > DEEP {
            return Err("a schema that goes too deep".into());
        }
        let keys = match schema {
            Json::Object(keys) => keys,
            Json::Bool(true) => return self.any(),
            _ => return Err("a schema that nothing fits, or that is none".into()),
        };
        if let Some(to) = keys.get("$ref") {
            let to = to.as_str().filter(|to| to.starts_with('#')).ok_or("a schema that points outside itself")?;
            if let Some(known) = self.refs.get(to) {
                return Ok(*known);
            }
            let there = self.root.pointer(&to[1..]).ok_or("a schema that points to nothing")?;
            let at = self.rules.row(&[])?;
            self.refs.insert(to.into(), at);
            let made = self.at(there, deep + 1)?;
            // One that is itself and nothing else has no way through, which is what it says.
            self.rules.set(at, Part::Row(vec![made]));
            return Ok(at);
        }
        for asked in ["pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "uniqueItems", "contains", "not", "if", "patternProperties", "propertyNames", "minProperties", "maxProperties", "dependentRequired"] {
            if keys.contains_key(asked) && !(asked == "minimum" && keys[asked] == 0) {
                self.loose.insert(asked.into());
            }
        }
        if let Some(one) = keys.get("const") {
            return self.rules.text(&one.to_string());
        }
        if let Some(all) = keys.get("enum") {
            let all: Result<Vec<At>, String> = all.as_array().filter(|all| !all.is_empty()).ok_or("an enum of nothing")?.iter().map(|one| self.rules.text(&one.to_string())).collect();
            return self.rules.one(&all?);
        }
        if let Some(all) = keys.get("allOf").and_then(Json::as_array) {
            let merged = self.merged(keys, all)?;
            return self.at(&merged, deep + 1);
        }
        for either in ["anyOf", "oneOf"] {
            if let Some(all) = keys.get(either).and_then(Json::as_array) {
                let all: Result<Vec<At>, String> = all.iter().map(|one| self.at(one, deep + 1)).collect();
                return self.rules.one(&all?);
            }
        }
        match keys.get("type") {
            Some(Json::Array(kinds)) => {
                let all: Result<Vec<At>, String> = kinds.iter().map(|kind| self.kind(kind.as_str().unwrap_or_default(), keys, deep)).collect();
                self.rules.one(&all?)
            }
            Some(kind) => self.kind(kind.as_str().unwrap_or_default(), keys, deep),
            None if keys.contains_key("properties") => self.kind("object", keys, deep),
            None if keys.contains_key("items") => self.kind("array", keys, deep),
            None => self.any(),
        }
    }

    /// All of them at once: the names and what must be there of each.
    fn merged(&self, keys: &Map<String, Json>, all: &[Json]) -> Result<Json, String> {
        let mut out = keys.clone();
        out.remove("allOf");
        for one in all {
            let one = match one["$ref"].as_str() {
                Some(to) => to.strip_prefix('#').and_then(|to| self.root.pointer(to)).ok_or("a schema that points to nothing")?,
                None => one,
            };
            for (key, value) in one.as_object().ok_or("a schema that is none")? {
                match (out.get_mut(key), value) {
                    (Some(Json::Object(held)), Json::Object(more)) if key == "properties" => held.extend(more.clone()),
                    (Some(Json::Array(held)), Json::Array(more)) if key == "required" => held.extend(more.iter().cloned()),
                    (Some(held), more) if held != more => return Err(format!("a schema whose parts disagree on {key}")),
                    _ => {
                        out.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        Ok(Json::Object(out))
    }

    fn kind(&mut self, kind: &str, keys: &Map<String, Json>, deep: usize) -> Made {
        let bound = |name: &str, usual: u32| keys.get(name).and_then(Json::as_u64).map_or(usual, |bound| u32::try_from(bound).unwrap_or(u32::MAX));
        match kind {
            "string" => self.string(bound("minLength", 0), bound("maxLength", u32::MAX)),
            "integer" | "number" => self.number(kind == "integer", keys.get("minimum").and_then(Json::as_f64).is_none_or(|least| least < 0.0)),
            "boolean" => {
                let both = [self.rules.text("true")?, self.rules.text("false")?];
                self.rules.one(&both)
            }
            "null" => self.rules.text("null"),
            "array" => {
                let item = match keys.get("items") {
                    Some(item) if !item.is_array() => self.at(item, deep + 1)?,
                    _ => self.any()?,
                };
                if keys.contains_key("prefixItems") {
                    self.loose.insert("prefixItems".into());
                }
                self.list(item, bound("minItems", 0), bound("maxItems", u32::MAX))
            }
            "object" => {
                let must: Vec<&str> = keys.get("required").and_then(Json::as_array).into_iter().flatten().filter_map(Json::as_str).collect();
                let held = keys.get("properties").and_then(Json::as_object);
                let mut names = Vec::new();
                for (name, value) in held.into_iter().flatten() {
                    names.push((name.clone(), self.at(value, deep + 1)?, must.contains(&name.as_str())));
                }
                for name in &must {
                    if held.is_none_or(|held| !held.contains_key(*name)) {
                        names.push(((*name).into(), self.any()?, true));
                    }
                }
                let others = match keys.get("additionalProperties") {
                    Some(Json::Bool(false)) => None,
                    Some(Json::Object(other)) => Some(self.at(&Json::Object(other.clone()), deep + 1)?),
                    // Names that nobody described are let by only where none was.
                    _ if held.is_none() && names.is_empty() => Some(self.any()?),
                    _ => None,
                };
                self.names(&names, others)
            }
            _ => Err(format!("a schema of a kind that is not known: {kind}")),
        }
    }
}
