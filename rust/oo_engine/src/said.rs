//! What a model says, told apart as it comes: what it thinks, what it answers, and what it asks of a tool.
use serde_json::Value as Json;

use crate::flow::Piece;
use crate::shape::{marked, shared, Heads, Kit};

#[derive(Clone, Debug, PartialEq)]
pub enum Said {
    Thought(String),
    Answer(String),
    Mark(String),
    Call(String, Json),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Thought,
    /// What comes next is a message whose head is not whole: see `Heads`.
    Head,
    /// Nothing is answered yet: a thought may still be opened.
    Start,
    Answer,
    /// A call is being written, held to its rule: see `Kit`.
    Call,
}

pub struct Listener {
    thought: Option<[String; 2]>,
    head: Option<String>,
    /// Where messages say what they are, whether a call begins in what one holds: see `Kit`.
    inside: bool,
    heads: Option<Heads>,
    /// A thought, an answer, was told in a message before; and whether the next one is in another.
    spoke: [bool; 2],
    apart: [bool; 2],
    /// This message is the answer itself: a call shown in it is none.
    shows: bool,
    /// Nothing of this thought was told yet: the room it opens with is not of it.
    fresh: bool,
    /// Where nothing is to be thought: whom else a message may be for.
    still: Option<Vec<String>>,
    pub state: State,
    held: String,
}

/// The longest head: what goes on longer is a text that was given none.
const HEAD: usize = 512;

impl Listener {
    /// `thought`: the marks of a thought as `flat` writes them; `opened`: whether the question already opened one.
    pub fn new(thought: Option<[String; 2]>, kit: Option<&Kit>, opened: bool) -> Listener {
        let state = if opened && thought.is_some() { State::Thought } else { State::Start };
        Listener { thought, head: kit.map(|kit| kit.head.clone()), inside: kit.is_some_and(|kit| kit.inside), heads: None, spoke: [false; 2], apart: [false; 2], shows: false, fresh: true, still: None, state, held: String::new() }
    }

    /// The same, for a model whose messages each say what they are; the first head is for it to write.
    pub fn headed(mut self, heads: Option<Heads>) -> Listener {
        if heads.is_some() {
            (self.state, self.heads) = (State::Head, heads);
        }
        self
    }

    /// The same, where the answer is under way: nothing is thought, and no head is to come.
    pub fn answering(mut self) -> Listener {
        (self.state, self.shows, self.spoke[1]) = (State::Answer, self.heads.is_some(), true);
        self
    }

    /// The same, where nothing is to be thought; `names`: those of the tools, which a head may begin as it does a thought.
    pub fn still(mut self, names: Vec<String>) -> Listener {
        self.still = Some(names);
        self
    }

    /// Whether a head is being written where nothing is to be thought, by a model whose heads name whom a message is for:
    /// what another kind writes in place of its thought would be shown as its answer.
    pub fn still_heads(&self) -> bool {
        self.still.is_some() && self.state == State::Head && self.heads.as_ref().is_some_and(|heads| heads.thought.trim_start().starts_with("to="))
    }

    /// Whether this, next, has the message be a thought where none is to be: from the first letter of its head that no
    /// answer's has, unless a tool's name still goes on that way.
    pub fn strays(&self, next: &str) -> bool {
        let (true, Some(heads), Some(names)) = (self.still_heads(), &self.heads, &self.still) else { return false };
        let head = format!("{}{next}", self.held.strip_prefix(heads.between.as_str()).unwrap_or(&self.held));
        let (head, thought) = (head.trim_start(), heads.thought.trim_start());
        let alike = shared(thought, heads.answer.trim_start());
        let may = || names.iter().any(|name| format!("{}{name}", &thought[..alike]).starts_with(head));
        head.starts_with(thought) || head.len() > alike && thought.starts_with(head) && !may()
    }

    /// One more piece. In a call it is kept until `call`.
    pub fn hear(&mut self, piece: &Piece) -> Vec<Said> {
        match piece {
            Piece::Text(text) => self.held.push_str(&text.replace('\0', "")),
            Piece::Mark(name) => self.held.push_str(&marked(name)),
        }
        self.told(false)
    }

    /// The call is whole: what it is, or what was written if it is none.
    pub fn call(&mut self, kit: &Kit) -> Vec<Said> {
        let raw = std::mem::take(&mut self.held);
        // Where the call is in what a message holds, the message goes on until it ends.
        self.state = if self.heads.is_some() && !self.inside { State::Head } else { State::Answer };
        match kit.read(&raw) {
            Some((name, args)) => vec![Said::Call(name, args)],
            None => split(&format!("{}{raw}", kit.head), Said::Answer),
        }
    }

    /// Nothing more comes: a call that was not finished is told as what was written of it.
    pub fn end(&mut self) -> Vec<Said> {
        let mut out = self.told(true);
        if self.state == State::Call {
            let raw = std::mem::take(&mut self.held);
            out.extend(split(&format!("{}{raw}", self.head.clone().unwrap_or_default()), Said::Answer));
        }
        out
    }

    /// What the call holds that is not told: to be tried against its rule when it begins.
    pub fn held(&self) -> &str {
        &self.held
    }

    fn told(&mut self, all: bool) -> Vec<Said> {
        let mut out = Vec::new();
        loop {
            match (self.state, self.heads.clone()) {
                (State::Head, Some(heads)) => {
                    if !self.head(&heads, all) {
                        return out;
                    }
                    continue;
                }
                (state @ (State::Thought | State::Answer), Some(Heads { between, .. })) => {
                    let call = self.head.clone().filter(|_| self.inside && !self.shows && state == State::Answer);
                    let ends = |mark: &str, next: State| self.held.find(mark).map(|at| (at, at + mark.len(), next));
                    let first = [ends(&between, State::Head), call.as_ref().and_then(|call| ends(call, State::Call))].into_iter().flatten().min_by_key(|one| one.0);
                    if let Some((at, end, next)) = first {
                        let after = self.held.split_off(end);
                        self.held.truncate(at);
                        let before = std::mem::replace(&mut self.held, after);
                        self.tell(before.trim_end(), state, &mut out);
                        self.state = next;
                        continue;
                    }
                    let marks: Vec<&str> = [between.as_str()].into_iter().chain(call.as_deref()).collect();
                    let told = self.free(&marks, false);
                    self.tell(&told, state, &mut out);
                    if all {
                        // What is left is the room at its end, or the beginning of a next message that never came; or only
                        // looked like the beginning of something.
                        let left = std::mem::take(&mut self.held);
                        if !between.starts_with(left.trim_start()) {
                            self.tell(left.trim_end(), state, &mut out);
                        }
                    }
                    return out;
                }
                _ => {}
            }
            match self.state {
                State::Call | State::Head => return out,
                State::Thought => {
                    if self.fresh {
                        let from = self.held.trim_start().len();
                        self.held.drain(..self.held.len() - from);
                        self.fresh = self.held.is_empty();
                    }
                    let close = self.thought.as_ref().map(|marks| marks[1].clone()).unwrap_or_default();
                    if let Some((before, after)) = self.held.split_once(close.as_str()) {
                        out.extend(split(before.trim_end(), Said::Thought));
                        (self.held, self.state) = (after.into(), State::Start);
                        // One thought an answer: what opens another is something it says.
                        self.thought = None;
                        continue;
                    }
                    out.extend(split(&self.free(&[&close], all), Said::Thought));
                    return out;
                }
                State::Start => {
                    let from = self.held.trim_start().len();
                    self.held.drain(..self.held.len() - from);
                    let open = self.thought.as_ref().map(|marks| marks[0].clone());
                    if let Some(open) = open {
                        if let Some(rest) = self.held.strip_prefix(open.as_str()) {
                            (self.held, self.state) = (rest.into(), State::Thought);
                            continue;
                        }
                        if !all && open.starts_with(self.held.as_str()) {
                            return out;
                        }
                    }
                    if self.held.is_empty() {
                        return out;
                    }
                    self.state = State::Answer;
                }
                State::Answer => {
                    let head = self.head.clone();
                    if let Some((before, after)) = head.as_ref().and_then(|head| self.held.split_once(head.as_str())) {
                        out.extend(split(before.trim_end(), Said::Answer));
                        (self.held, self.state) = (after.into(), State::Call);
                        continue;
                    }
                    let marks: Vec<&str> = head.iter().map(String::as_str).collect();
                    out.extend(split(&self.free(&marks, all), Said::Answer));
                    return out;
                }
            }
        }
    }

    /// What a message holds. What goes on in another message is not run into the one before.
    fn tell(&mut self, text: &str, state: State, out: &mut Vec<Said>) {
        if text.is_empty() {
            return;
        }
        let (at, as_what): (usize, fn(String) -> Said) = if state == State::Thought { (0, Said::Thought) } else { (1, Said::Answer) };
        if std::mem::take(&mut self.apart[at]) {
            out.push(as_what("\n\n".into()));
        }
        self.spoke[at] = true;
        out.extend(split(text, as_what));
    }

    /// The head of a message, once it is whole: whether there is more to tell.
    fn head(&mut self, heads: &Heads, all: bool) -> bool {
        if let Some(rest) = self.held.strip_prefix(heads.between.as_str()) {
            self.held = rest.into();
        }
        let body = self.held.find(heads.body.as_str());
        let call = self.head.as_ref().filter(|_| !self.inside).and_then(|call| self.held.find(call.as_str()).map(|at| (at, at + call.len())));
        if let Some((_, end)) = call.filter(|(at, _)| body.is_none_or(|body| *at < body)) {
            (self.held, self.state) = (self.held[end..].into(), State::Call);
            return false;
        }
        let end = match body {
            Some(at) => at + heads.body.len(),
            // No head at all: it is told as what it is.
            None if self.held.len() > HEAD || all && !self.held.contains('\0') => 0,
            None => return false,
        };
        self.state = if self.held[..end].trim_start() == heads.thought.trim_start() { State::Thought } else { State::Answer };
        self.shows = end > 0 && self.held[..end].trim_start() == heads.answer.trim_start();
        self.held.drain(..end);
        self.apart = self.spoke;
        !self.held.is_empty()
    }

    /// What may go out: all but what may begin one of these marks, and the room before it.
    fn free(&mut self, marks: &[&str], all: bool) -> String {
        if all {
            return std::mem::take(&mut self.held);
        }
        let begins = |at: usize| marks.iter().any(|mark| mark.as_bytes().starts_with(&self.held.as_bytes()[at..]));
        let mut upto = (0..self.held.len()).filter(|at| self.held.is_char_boundary(*at)).find(|at| begins(*at)).unwrap_or(self.held.len());
        // A control word goes out in whole.
        if self.held[..upto].matches('\0').count() % 2 == 1 {
            upto = self.held[..upto].rfind('\0').unwrap_or(0);
        }
        if !marks.is_empty() {
            upto = self.held[..upto].trim_end().len();
        }
        let rest = self.held.split_off(upto);
        std::mem::replace(&mut self.held, rest)
    }
}

/// Letters and control words, each as what it is.
fn split(text: &str, letters: fn(String) -> Said) -> Vec<Said> {
    text.split('\0').enumerate().filter(|(_, part)| !part.is_empty())
        .map(|(at, part)| if at % 2 == 1 { Said::Mark(part.into()) } else { letters(part.into()) }).collect()
}
