//! A template read into its lines and expressions. What is not known is refused here, before anything runs.
use super::value::is_space;
use super::{fault, meter, Fault};

/// How deep an expression or a block may go, and how many operators one expression may chain.
const DEEPEST: usize = 100;
const CHAIN: usize = 300;
/// The longest template: the longest seen is of 30 thousand bytes.
const LONGEST: usize = 1 << 20;

#[derive(Debug)]
pub(super) enum Line {
    Text(String),
    Show(Expr),
    Set(Vec<Target>, Expr),
    SetBlock(String, Vec<Line>),
    For { names: Vec<String>, over: Expr, only: Option<Expr>, body: Vec<Line>, none: Vec<Line> },
    If(Vec<(Expr, Vec<Line>)>, Vec<Line>),
    Macro(std::sync::Arc<MacroBody>),
    Break,
    Continue,
    /// What a model is trained to write: a body with names of its own.
    Generation(Vec<Line>),
}

#[derive(Debug)]
pub(super) enum Target {
    Name(String),
    Member(String, String),
}

/// A macro of a template.
#[derive(Debug)]
pub struct Macro(pub(super) std::sync::Arc<MacroBody>);

#[derive(Debug)]
pub(super) struct MacroBody {
    pub(super) name: String,
    pub(super) names: Vec<(String, Option<Expr>)>,
    pub(super) body: Vec<Line>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sign {
    Add,
    Sub,
    Mul,
    Div,
    Floor,
    Rest,
    Power,
    Join,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Compare {
    Same,
    Other,
    Less,
    Most,
    More,
    Least,
    In,
    NotIn,
}

#[derive(Debug, Default)]
pub(super) struct Given {
    pub(super) plain: Vec<Expr>,
    pub(super) named: Vec<(String, Expr)>,
}

#[derive(Debug)]
pub(super) enum Expr {
    None,
    Truth(bool),
    Whole(i64),
    Real(f64),
    Text(String),
    Name(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Map(Vec<(Expr, Expr)>),
    Member(Box<Expr>, String),
    At(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, [Option<Box<Expr>>; 3]),
    Call(Box<Expr>, Given),
    Filter(Box<Expr>, &'static str, Given),
    /// A test, and whether it is asked the other way round.
    Test(Box<Expr>, &'static str, Vec<Expr>, bool),
    Not(Box<Expr>),
    Minus(Box<Expr>),
    Plus(Box<Expr>),
    Sum(Sign, Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(Compare, Expr)>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Choice(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
}

const FILTERS: [&str; 37] = [
    "abs", "capitalize", "count", "d", "default", "dictsort", "first", "float", "from_json", "indent", "int", "items", "join", "last", "length",
    "list", "lower", "map", "max", "min", "reject", "rejectattr", "replace", "reverse", "round", "safe", "select", "selectattr",
    "sort", "string", "sum", "title", "tojson", "trim", "unique", "upper", "wordcount",
];
const TESTS: [&str; 34] = [
    "!=", "<", "<=", "==", ">", ">=", "boolean", "callable", "defined", "divisibleby", "eq", "equalto", "even", "false", "float", "ge",
    "gt", "in", "integer", "iterable", "le", "lower", "lt", "mapping", "ne", "none", "number", "odd", "sameas", "sequence", "string",
    "true", "undefined", "upper",
];

fn known(names: &[&'static str], name: &str, what: &str) -> Result<&'static str, Fault> {
    let found = names.iter().find(|known| **known == name);
    found.copied().ok_or_else(|| Fault(format!("the {what} \"{}\" is not known here", name.escape_debug())))
}

pub(super) fn known_filter(name: &str) -> Result<&'static str, Fault> {
    known(&FILTERS, name, "filter")
}

pub(super) fn known_test(name: &str) -> Result<&'static str, Fault> {
    known(&TESTS, name, "test")
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Name(String),
    Text(String),
    Whole(i64),
    Real(f64),
    Sign(&'static str),
}

#[derive(Debug)]
enum Piece {
    Text(String),
    Show(Vec<Token>),
    Tag(Vec<Token>),
}

const SIGNS: [&str; 26] = [
    "**", "//", "==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "~", "<", ">", "=", "(", ")", "[", "]", "{", "}", ".", ",", ":", "|",
    ";",
];

pub(super) fn read(source: &str) -> Result<Vec<Line>, Fault> {
    if source.len() > LONGEST {
        return fault("too long a template");
    }
    meter::start();
    let source = source.replace("\r\n", "\n").replace('\r', "\n");
    let mut pieces = cut(source.strip_suffix('\n').unwrap_or(&source))?.into_iter().peekable();
    let (body, end) = block(&mut pieces, &[], 0, false)?;
    debug_assert!(end.is_none());
    Ok(body)
}

/// The template as its texts, its `{{ }}` and its `{% %}`, spaces taken off as asked.
fn cut(source: &str) -> Result<Vec<Piece>, Fault> {
    let mut pieces = Vec::new();
    let mut rest = source;
    // Whether what comes next starts a line.
    let mut fresh = true;
    while !rest.is_empty() {
        let at = rest.match_indices('{').map(|found| found.0).find(|at| rest[at + 1..].starts_with(['{', '%', '#']));
        let Some(at) = at else {
            pieces.push(Piece::Text(rest.into()));
            break;
        };
        let (mut text, open, inside) = (&rest[..at], &rest[at..at + 2], &rest[at + 2..]);
        let inside = if let Some(inside) = inside.strip_prefix('-') {
            text = text.trim_end_matches(is_space);
            inside
        } else if let (true, Some(inside)) = (open != "{{", inside.strip_prefix('+')) {
            inside
        } else {
            let line = text.rfind('\n').map_or(0, |at| at + 1);
            if open != "{{" && (line > 0 || fresh) && text[line..].chars().all(is_space) {
                text = &text[..line];
            }
            inside
        };
        if !text.is_empty() {
            pieces.push(Piece::Text(text.into()));
        }
        let (close, end) = match open {
            "{#" => ("#}", inside.find("#}").ok_or_else(|| Fault("a comment with no end".into()))?),
            "{{" => ("}}", 0),
            _ => ("%}", 0),
        };
        let (tokens, after) = if open == "{#" {
            let (said, after) = inside.split_at(end);
            (Vec::new(), if said.ends_with(['-', '+']) { &inside[end - 1..] } else { after })
        } else {
            tokens(inside, close)?
        };
        let (after, stripped) = match after.strip_prefix('-') {
            Some(after) => (after, true),
            None => (after, false),
        };
        let (after, kept) = match after.strip_prefix('+') {
            Some(after) if open != "{{" => (after, true),
            _ => (after, false),
        };
        let after = &after[2..];
        let before = after.len();
        rest = if stripped {
            after.trim_start_matches(is_space)
        } else if open != "{{" && !kept {
            after.strip_prefix('\n').unwrap_or(after)
        } else {
            after
        };
        fresh = after[..before - rest.len()].ends_with('\n');
        match open {
            "{{" => pieces.push(Piece::Show(tokens)),
            "{%" if tokens == [Token::Name("raw".into())] => {
                if kept {
                    return fault("a raw block that starts in a way that is not known here");
                }
                // The line's end after this tag is the text's own, as it is to Jinja.
                let (raw, after, line) = raw(if stripped { rest } else { after })?;
                pieces.push(Piece::Text(raw.into()));
                (rest, fresh) = (after, line);
            }
            "{%" => pieces.push(Piece::Tag(tokens)),
            _ => {}
        }
    }
    Ok(pieces)
}

/// What stands before the end of a raw block, what comes after it, and whether that starts a line.
fn raw(rest: &str) -> Result<(&str, &str, bool), Fault> {
    for (at, _) in rest.match_indices("{%") {
        let sign = rest[at + 2..].chars().next().filter(|one| ['-', '+'].contains(one));
        let inside = rest[at + 2 + usize::from(sign.is_some())..].trim_start_matches(is_space);
        let Some(after) = inside.strip_prefix("endraw").map(|after| after.trim_start_matches(is_space)) else { continue };
        let (after, end) = if let Some(after) = after.strip_prefix("-%}") {
            (after.trim_start_matches(is_space), after)
        } else if let Some(after) = after.strip_prefix("%}") {
            (after.strip_prefix('\n').unwrap_or(after), after)
        } else if let Some(after) = after.strip_prefix("+%}") {
            (after, after)
        } else {
            continue;
        };
        let text = &rest[..at];
        let line = text.rfind('\n').map_or(0, |at| at + 1);
        let text = match sign {
            Some('-') => text.trim_end_matches(is_space),
            // The spaces before the tag go if they are all there is on its line.
            None if line > 0 && text[line..].chars().all(is_space) => &text[..line],
            _ => text,
        };
        return Ok((text, after, end[..end.len() - after.len()].ends_with('\n')));
    }
    fault("a raw block with no end")
}

/// The tokens up to `close`, and the source from it (from the `-` or the `+` just before it, if there is one).
fn tokens<'a>(source: &'a str, close: &str) -> Result<(Vec<Token>, &'a str), Fault> {
    let mut out = Vec::new();
    let mut rest = source;
    let mut open = Vec::new();
    loop {
        rest = rest.trim_start_matches(is_space);
        if open.is_empty() {
            let bare = rest.strip_prefix('-').or_else(|| rest.strip_prefix('+').filter(|_| close == "%}")).unwrap_or(rest);
            if bare.starts_with(close) {
                return Ok((out, rest));
            }
        }
        let Some(first) = rest.chars().next() else { return fault(format!("a tag with no \"{close}\"")) };
        if first.is_alphabetic() || first == '_' {
            let end = rest.find(|one: char| !one.is_alphanumeric() && one != '_').unwrap_or(rest.len());
            out.push(Token::Name(rest[..end].into()));
            rest = &rest[end..];
        } else if first.is_ascii_digit() {
            let (token, after) = number(rest)?;
            out.push(token);
            rest = after;
        } else if first == '"' || first == '\'' {
            let (text, after) = quoted(&rest[1..], first)?;
            out.push(Token::Text(text));
            rest = after;
        } else {
            let Some(sign) = SIGNS.iter().find(|sign| rest.starts_with(**sign)) else {
                return fault(format!("\"{}\" in a tag", first.escape_debug()));
            };
            match *sign {
                "(" => open.push(")"),
                "[" => open.push("]"),
                "{" => open.push("}"),
                ")" | "]" | "}" if open.pop() != Some(*sign) => return fault(format!("\"{sign}\" with nothing it closes")),
                _ => {}
            }
            out.push(Token::Sign(sign));
            rest = &rest[sign.len()..];
        }
    }
}

fn number(rest: &str) -> Result<(Token, &str), Fault> {
    let digits = |text: &str| text.find(|one: char| !one.is_ascii_digit() && one != '_').unwrap_or(text.len());
    let mut end = digits(rest);
    let mut real = false;
    if rest[end..].starts_with('.') && rest[end + 1..].starts_with(|one: char| one.is_ascii_digit()) {
        end += 1 + digits(&rest[end + 1..]);
        real = true;
    }
    if rest[end..].starts_with(['e', 'E']) {
        let sign = usize::from(rest[end + 1..].starts_with(['+', '-']));
        let power = digits(&rest[end + 1 + sign..]);
        if power > 0 {
            end += 1 + sign + power;
            real = true;
        }
    }
    let near = |at: usize| rest.as_bytes().get(at).is_some_and(u8::is_ascii_digit);
    let bars = rest[..end].match_indices('_').all(|(at, _)| near(at - 1) && at + 1 < end && near(at + 1));
    let zeros = !real && rest.starts_with('0') && rest[..end].contains(|one: char| !['0', '_'].contains(&one));
    if !bars || zeros {
        return fault(format!("the number {}", &rest[..end]));
    }
    let said = rest[..end].replace('_', "");
    let token = if real { said.parse().ok().map(Token::Real) } else { said.parse().ok().map(Token::Whole) };
    Ok((token.ok_or_else(|| Fault(format!("the number {said}")))?, &rest[end..]))
}

fn quoted(rest: &str, mark: char) -> Result<(String, &str), Fault> {
    let mut out = String::new();
    let mut letters = rest.char_indices();
    while let Some((at, one)) = letters.next() {
        if one == mark {
            return Ok((out, &rest[at + 1..]));
        }
        if one != '\\' {
            out.push(one);
            continue;
        }
        let Some((_, next)) = letters.next() else { break };
        let mut code = |count: usize| {
            let digits: String = letters.by_ref().take(count).map(|pair| pair.1).collect();
            u32::from_str_radix(&digits, 16).ok().and_then(char::from_u32).ok_or_else(|| Fault("an escape that is none".into()))
        };
        match next {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'v' => out.push('\x0b'),
            'a' => out.push('\x07'),
            '\n' => {}
            '\\' | '\'' | '"' => out.push(next),
            'x' => out.push(code(2)?),
            'u' => out.push(code(4)?),
            'U' => out.push(code(8)?),
            '0'..='7' | 'N' => return fault("an escape that is not known here"),
            _ => out.extend(['\\', next]),
        }
    }
    fault("a text with no end")
}

type Pieces = std::iter::Peekable<std::vec::IntoIter<Piece>>;

/// The lines up to a tag of `ends`, whose tokens come back with its name.
fn block(pieces: &mut Pieces, ends: &[&str], deep: usize, looped: bool) -> Result<(Vec<Line>, Option<Parser>), Fault> {
    if deep > DEEPEST || meter::deep() {
        return fault("blocks too deep in one another");
    }
    let mut lines = Vec::new();
    while let Some(piece) = pieces.next() {
        let mut tag = match piece {
            Piece::Text(text) => {
                lines.push(Line::Text(text));
                continue;
            }
            Piece::Show(tokens) => {
                let mut parser = Parser::new(tokens);
                let shown = parser.tuple(true)?;
                parser.end()?;
                lines.push(Line::Show(shown));
                continue;
            }
            Piece::Tag(tokens) => Parser::new(tokens),
        };
        let name = tag.name()?;
        if ends.contains(&name.as_str()) {
            tag.word = name;
            return Ok((lines, Some(tag)));
        }
        let looped = if name == "for" { true } else { looped && name != "macro" };
        let mut within = |ends: &[&str]| -> Result<(Vec<Line>, Parser), Fault> {
            let (body, end) = block(pieces, ends, deep + 1, looped)?;
            Ok((body, end.ok_or_else(|| Fault("a block with no end".into()))?))
        };
        match name.as_str() {
            "set" => {
                let mut targets = Vec::new();
                loop {
                    let name = tag.name()?;
                    targets.push(if tag.take(".") { Target::Member(name, tag.name()?) } else { Target::Name(name) });
                    if !tag.take(",") {
                        break;
                    }
                }
                if tag.take("=") {
                    let value = tag.tuple(true)?;
                    tag.end()?;
                    lines.push(Line::Set(targets, value));
                } else {
                    tag.end()?;
                    let (body, mut end) = within(&["endset"])?;
                    end.end()?;
                    match (targets.pop(), targets.is_empty()) {
                        (Some(Target::Name(name)), true) => lines.push(Line::SetBlock(name, body)),
                        _ => return fault("a block set to more than a name"),
                    }
                }
            }
            "for" => {
                let mut names = vec![tag.name()?];
                while tag.take(",") {
                    names.push(tag.name()?);
                }
                if !tag.word("in") {
                    return fault("a loop over nothing");
                }
                let over = tag.tuple(false)?;
                let only = if tag.word("if") { Some(tag.expr()?) } else { None };
                tag.end()?;
                let (body, mut end) = within(&["endfor", "else"])?;
                let mut none = Vec::new();
                if end.word == "else" {
                    end.end()?;
                    (none, end) = within(&["endfor"])?;
                }
                end.end()?;
                lines.push(Line::For { names, over, only, body, none });
            }
            "if" => {
                let mut cases = Vec::new();
                let mut other = Vec::new();
                let mut when = tag.tuple(true)?;
                tag.end()?;
                loop {
                    let (body, mut end) = within(&["elif", "else", "endif"])?;
                    cases.push((when, body));
                    if end.word == "elif" {
                        when = end.tuple(true)?;
                        end.end()?;
                        continue;
                    }
                    if end.word == "else" {
                        end.end()?;
                        (other, end) = within(&["endif"])?;
                    }
                    end.end()?;
                    break;
                }
                lines.push(Line::If(cases, other));
            }
            "macro" => {
                let name = tag.name()?;
                let mut names = Vec::new();
                tag.want("(")?;
                while !tag.take(")") {
                    let name = tag.name()?;
                    names.push((name, if tag.take("=") { Some(tag.expr()?) } else { None }));
                    if !tag.take(",") {
                        tag.want(")")?;
                        break;
                    }
                }
                tag.end()?;
                let (body, _) = within(&["endmacro"])?;
                lines.push(Line::Macro(std::sync::Arc::new(MacroBody { name, names, body })));
            }
            "generation" => {
                tag.end()?;
                lines.push(Line::Generation(within(&["endgeneration"])?.0));
            }
            "break" | "continue" if !looped => return fault(format!("\"{name}\" out of a loop")),
            "break" | "continue" => {
                tag.end()?;
                lines.push(if name == "break" { Line::Break } else { Line::Continue });
            }
            _ => return fault(format!("the tag \"{}\" is not known here", name.escape_debug())),
        }
    }
    if !ends.is_empty() {
        return fault(format!("a block with no \"{}\"", ends[ends.len() - 1]));
    }
    Ok((lines, None))
}

struct Parser {
    tokens: std::iter::Peekable<std::vec::IntoIter<Token>>,
    /// The name of the tag, once it closed a block.
    word: String,
    deep: usize,
    chain: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Parser {
        Parser { tokens: tokens.into_iter().peekable(), word: String::new(), deep: 0, chain: 0 }
    }

    fn take(&mut self, sign: &str) -> bool {
        self.tokens.next_if(|token| matches!(token, Token::Sign(given) if *given == sign)).is_some()
    }

    fn want(&mut self, sign: &str) -> Result<(), Fault> {
        if self.take(sign) {
            return Ok(());
        }
        fault(format!("no \"{sign}\" where one is due"))
    }

    fn word(&mut self, word: &str) -> bool {
        self.tokens.next_if(|token| matches!(token, Token::Name(given) if given == word)).is_some()
    }

    fn is_word(&mut self, words: &[&str]) -> bool {
        matches!(self.tokens.peek(), Some(Token::Name(given)) if words.contains(&given.as_str()))
    }

    fn name(&mut self) -> Result<String, Fault> {
        match self.tokens.next() {
            Some(Token::Name(name)) => Ok(name),
            _ => fault("no name where one is due"),
        }
    }

    fn end(&mut self) -> Result<(), Fault> {
        match self.tokens.next() {
            None => Ok(()),
            Some(token) => fault(format!("{token:?} after the end of an expression")),
        }
    }

    /// One more operator in this tag's chains: they nest as brackets do.
    fn chained(&mut self) -> Result<(), Fault> {
        self.chain += 1;
        if self.chain > CHAIN || meter::deep() {
            return fault("an expression too long");
        }
        Ok(())
    }

    /// One expression, or a list of them with no brackets.
    fn tuple(&mut self, choices: bool) -> Result<Expr, Fault> {
        let one = |parser: &mut Parser| if choices { parser.expr() } else { parser.or() };
        let first = one(self)?;
        if !self.take(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.tokens.peek().is_some() && !self.is_word(&["if"]) {
            items.push(one(self)?);
            if !self.take(",") {
                break;
            }
        }
        Ok(Expr::Tuple(items))
    }

    fn expr(&mut self) -> Result<Expr, Fault> {
        self.deep += 1;
        if self.deep > DEEPEST || meter::deep() {
            return fault("an expression too deep");
        }
        let mut made = self.or()?;
        while self.word("if") {
            self.chained()?;
            let when = self.or()?;
            let other = if self.word("else") { Some(Box::new(self.expr()?)) } else { None };
            made = Expr::Choice(Box::new(when), Box::new(made), other);
        }
        self.deep -= 1;
        Ok(made)
    }

    fn or(&mut self) -> Result<Expr, Fault> {
        let mut made = self.and()?;
        while self.word("or") {
            self.chained()?;
            made = Expr::Or(Box::new(made), Box::new(self.and()?));
        }
        Ok(made)
    }

    fn and(&mut self) -> Result<Expr, Fault> {
        let mut made = self.not()?;
        while self.word("and") {
            self.chained()?;
            made = Expr::And(Box::new(made), Box::new(self.not()?));
        }
        Ok(made)
    }

    fn not(&mut self) -> Result<Expr, Fault> {
        if self.word("not") {
            self.chained()?;
            return Ok(Expr::Not(Box::new(self.not()?)));
        }
        let first = self.sum()?;
        let mut others = Vec::new();
        loop {
            let how = match self.tokens.peek() {
                Some(Token::Sign("==")) => Compare::Same,
                Some(Token::Sign("!=")) => Compare::Other,
                Some(Token::Sign("<")) => Compare::Less,
                Some(Token::Sign("<=")) => Compare::Most,
                Some(Token::Sign(">")) => Compare::More,
                Some(Token::Sign(">=")) => Compare::Least,
                Some(Token::Name(name)) if name == "in" => Compare::In,
                Some(Token::Name(name)) if name == "not" => Compare::NotIn,
                _ => break,
            };
            self.tokens.next();
            if how == Compare::NotIn && !self.word("in") {
                return fault("\"not\" after a value");
            }
            others.push((how, self.sum()?));
        }
        Ok(if others.is_empty() { first } else { Expr::Compare(Box::new(first), others) })
    }

    fn signs(&mut self, signs: &[(&str, Sign)], next: fn(&mut Parser) -> Result<Expr, Fault>) -> Result<Expr, Fault> {
        let mut made = next(self)?;
        while let Some((_, sign)) = signs.iter().find(|(sign, _)| self.take(sign)) {
            self.chained()?;
            made = Expr::Sum(*sign, Box::new(made), Box::new(next(self)?));
        }
        Ok(made)
    }

    fn sum(&mut self) -> Result<Expr, Fault> {
        self.signs(&[("+", Sign::Add), ("-", Sign::Sub)], Parser::joined)
    }

    fn joined(&mut self) -> Result<Expr, Fault> {
        self.signs(&[("~", Sign::Join)], Parser::product)
    }

    fn product(&mut self) -> Result<Expr, Fault> {
        self.signs(&[("*", Sign::Mul), ("/", Sign::Div), ("//", Sign::Floor), ("%", Sign::Rest)], Parser::power)
    }

    fn power(&mut self) -> Result<Expr, Fault> {
        self.signs(&[("**", Sign::Power)], |parser| parser.signed(true))
    }

    /// A value with its sign, what follows it, and its filters if `filtered`: a sign goes before a filter.
    fn signed(&mut self, filtered: bool) -> Result<Expr, Fault> {
        let minus = self.take("-");
        let made = if minus || self.take("+") {
            self.chained()?;
            let inside = Box::new(self.signed(false)?);
            if minus { Expr::Minus(inside) } else { Expr::Plus(inside) }
        } else {
            let first = self.primary()?;
            self.followed(first)?
        };
        if filtered { self.filtered(made) } else { Ok(made) }
    }

    fn primary(&mut self) -> Result<Expr, Fault> {
        Ok(match self.tokens.next() {
            Some(Token::Name(name)) => match name.as_str() {
                "true" | "True" => Expr::Truth(true),
                "false" | "False" => Expr::Truth(false),
                "none" | "None" => Expr::None,
                // `self` is the template itself, to Jinja.
                "if" | "else" | "elif" | "in" | "is" | "and" | "or" | "not" | "self" => return fault(format!("\"{name}\" where a value is due")),
                _ => Expr::Name(name),
            },
            Some(Token::Text(mut text)) => {
                while let Some(Token::Text(more)) = self.tokens.next_if(|token| matches!(token, Token::Text(_))) {
                    text.push_str(&more);
                }
                Expr::Text(text)
            }
            Some(Token::Whole(whole)) => Expr::Whole(whole),
            Some(Token::Real(real)) => Expr::Real(real),
            Some(Token::Sign("(")) => {
                if self.take(")") {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.expr()?;
                if self.take(")") {
                    return Ok(first);
                }
                self.want(",")?;
                let mut items = vec![first];
                items.extend(self.items(")")?);
                Expr::Tuple(items)
            }
            Some(Token::Sign("[")) => Expr::List(self.items("]")?),
            Some(Token::Sign("{")) => {
                let mut pairs = Vec::new();
                while !self.take("}") {
                    let key = self.expr()?;
                    self.want(":")?;
                    pairs.push((key, self.expr()?));
                    if !self.take(",") {
                        self.want("}")?;
                        break;
                    }
                }
                Expr::Map(pairs)
            }
            Some(token) => return fault(format!("{token:?} where a value is due")),
            None => return fault("an expression with no value"),
        })
    }

    fn items(&mut self, close: &str) -> Result<Vec<Expr>, Fault> {
        let mut items = Vec::new();
        while !self.take(close) {
            items.push(self.expr()?);
            if !self.take(",") {
                self.want(close)?;
                break;
            }
        }
        Ok(items)
    }

    /// Members, places and calls after a value.
    fn followed(&mut self, mut made: Expr) -> Result<Expr, Fault> {
        loop {
            if self.take(".") {
                made = match self.tokens.next() {
                    Some(Token::Name(name)) => Expr::Member(Box::new(made), name),
                    Some(Token::Whole(at)) => Expr::At(Box::new(made), Box::new(Expr::Whole(at))),
                    _ => return fault("no name after a point"),
                };
            } else if self.take("[") {
                made = self.place(made)?;
            } else if self.take("(") {
                made = Expr::Call(Box::new(made), self.given()?);
            } else {
                return Ok(made);
            }
            self.chained()?;
        }
    }

    fn place(&mut self, made: Expr) -> Result<Expr, Fault> {
        let mut parts = [None, None, None];
        let mut at = 0;
        loop {
            if self.take(":") {
                at += 1;
                if at > 2 {
                    return fault("a slice of four parts");
                }
            } else if self.take("]") {
                break;
            } else if parts[at].is_none() {
                parts[at] = Some(Box::new(self.expr()?));
            } else {
                return fault("no \"]\" where one is due");
            }
        }
        match (at, parts) {
            (0, [Some(key), ..]) => Ok(Expr::At(Box::new(made), key)),
            (0, _) => fault("a place with no key"),
            (_, parts) => Ok(Expr::Slice(Box::new(made), parts)),
        }
    }

    fn given(&mut self) -> Result<Given, Fault> {
        let mut given = Given::default();
        while !self.take(")") {
            let value = self.expr()?;
            if self.take("=") {
                let Expr::Name(name) = value else { return fault("a value given to no name") };
                given.named.push((name, self.expr()?));
            } else if given.named.is_empty() {
                given.plain.push(value);
            } else {
                return fault("a value with no name after one with");
            }
            if !self.take(",") {
                self.want(")")?;
                break;
            }
        }
        Ok(given)
    }

    fn filtered(&mut self, mut made: Expr) -> Result<Expr, Fault> {
        loop {
            if self.take("|") {
                let name = known_filter(&self.name()?)?;
                let given = if self.take("(") { self.given()? } else { Given::default() };
                made = Expr::Filter(Box::new(made), name, given);
            } else if self.word("is") {
                let other = self.word("not");
                let name = known_test(&self.name()?)?;
                let starts = match self.tokens.peek() {
                    Some(Token::Name(name)) => !["else", "or", "and", "is", "if", "in", "not"].contains(&name.as_str()),
                    Some(Token::Text(_) | Token::Whole(_) | Token::Real(_) | Token::Sign("[" | "{")) => true,
                    _ => false,
                };
                let given = if self.take("(") {
                    self.items(")")?
                } else if starts {
                    let first = self.primary()?;
                    vec![self.followed(first)?]
                } else {
                    Vec::new()
                };
                made = Expr::Test(Box::new(made), name, given, other);
                if self.is_word(&["is"]) {
                    return fault("a test of a test");
                }
            } else {
                return Ok(made);
            }
            self.chained()?;
        }
    }
}
