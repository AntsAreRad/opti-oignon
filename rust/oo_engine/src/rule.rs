//! What may be written next: a grammar of letters and control words, walked as it is written.
//!
//! A control word is no letters here: a rule that has the text `</call>` lets by the letters that spell it, one that has
//! the word lets by that word alone. Each way through the grammar is a stack of parts; all the ways that are open at one
//! place are one state, made once and found again: a whole vocabulary is tried against it at each word.
use std::collections::{BTreeSet, HashMap, HashSet};

pub type At = usize;

/// The most a rule may be made of, the most ways open at once, and the most that is remembered of a walk.
const PARTS: usize = 1 << 17;
const WAYS: usize = 1 << 12;
const FRAMES: usize = 1 << 18;
const STATES: usize = 1 << 13;

#[derive(Clone, Debug)]
pub enum Part {
    Text(Vec<u8>),
    /// A control word.
    Word(u32),
    /// One letter of these.
    Of([u64; 4]),
    /// Letters up to this text, and it.
    Until(Vec<u8>),
    Row(Vec<At>),
    /// Any one of them.
    One(Vec<At>),
    /// So many times at least, and at most; `u32::MAX` for no end.
    Many(At, u32, u32),
}

#[derive(Clone, Default)]
pub struct Rules {
    parts: Vec<Part>,
}

/// These letters, for `Part::Of`.
pub fn of(ranges: &[(u8, u8)]) -> Part {
    let mut set = [0u64; 4];
    for (from, to) in ranges {
        (*from..=*to).for_each(|byte| set[usize::from(byte >> 6)] |= 1 << (byte & 63));
    }
    Part::Of(set)
}

impl Rules {
    pub fn add(&mut self, part: Part) -> Result<At, String> {
        if self.parts.len() >= PARTS {
            return Err("a rule of too many parts".into());
        }
        self.parts.push(part);
        Ok(self.parts.len() - 1)
    }

    pub fn text(&mut self, text: &str) -> Result<At, String> {
        self.add(Part::Text(text.into()))
    }

    pub fn row(&mut self, parts: &[At]) -> Result<At, String> {
        self.add(Part::Row(parts.into()))
    }

    pub fn one(&mut self, parts: &[At]) -> Result<At, String> {
        self.add(Part::One(parts.into()))
    }

    /// This, or nothing.
    pub fn maybe(&mut self, part: At) -> Result<At, String> {
        self.add(Part::Many(part, 0, 1))
    }

    /// Make a part what it was not yet when others were told of it.
    pub fn set(&mut self, at: At, part: Part) {
        self.parts[at] = part;
    }
}

/// A part, how far it is, and what comes after it: a frame, or the end.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Frame {
    part: u32,
    step: u32,
    next: u32,
}

const END: u32 = u32::MAX;
/// No way through.
const SHUT: u32 = u32::MAX;
const UNKNOWN: u32 = u32::MAX - 1;

struct State {
    ways: Box<[u32]>,
    /// It may end here.
    whole: bool,
    letters: Box<[u32; 256]>,
    words: HashMap<u32, u32>,
}

/// Where one is in a rule.
pub struct Walk {
    rules: Rules,
    frames: Vec<Frame>,
    known: HashMap<Frame, u32>,
    states: Vec<State>,
    named: HashMap<(Box<[u32]>, bool), u32>,
    now: u32,
    /// The rule has more ways through than are followed: whatever it says from here on is not to be believed.
    lost: bool,
}

impl Walk {
    pub fn new(rules: Rules, start: At) -> Walk {
        let mut walk = Walk { rules, frames: Vec::new(), known: HashMap::new(), states: Vec::new(), named: HashMap::new(), now: SHUT, lost: false };
        let first = walk.frame(start as u32, 0, END);
        walk.now = walk.state(vec![first]);
        walk
    }

    /// What was written may be all.
    pub fn whole(&self) -> bool {
        self.now != SHUT && self.states[self.now as usize].whole
    }

    /// Nothing may come next.
    pub fn over(&self) -> bool {
        self.now == SHUT || self.states[self.now as usize].ways.is_empty()
    }

    pub fn lost(&self) -> bool {
        self.lost
    }

    /// Whether these letters may come next.
    pub fn may(&mut self, letters: &[u8]) -> bool {
        self.after(letters) != SHUT
    }

    pub fn may_word(&mut self, word: u32) -> bool {
        self.word(self.now, word) != SHUT
    }

    /// They came. False if they may not: nothing may from then on.
    pub fn step(&mut self, letters: &[u8]) -> bool {
        self.now = self.after(letters);
        self.tidy()
    }

    pub fn step_word(&mut self, word: u32) -> bool {
        self.now = self.word(self.now, word);
        self.tidy()
    }

    fn after(&mut self, letters: &[u8]) -> u32 {
        let mut at = self.now;
        for letter in letters {
            if at == SHUT {
                break;
            }
            let known = self.states[at as usize].letters[usize::from(*letter)];
            at = if known == UNKNOWN { self.letter(at, *letter) } else { known };
        }
        at
    }

    fn frame(&mut self, part: u32, step: u32, next: u32) -> u32 {
        let frame = Frame { part, step, next };
        *self.known.entry(frame).or_insert_with(|| {
            self.frames.push(frame);
            self.frames.len() as u32 - 1
        })
    }

    fn letter(&mut self, from: u32, letter: u8) -> u32 {
        let ways = self.states[from as usize].ways.clone();
        let mut next = Vec::new();
        for way in ways {
            let Frame { part, step, next: after } = self.frames[way as usize];
            let to = match &self.rules.parts[part as usize] {
                Part::Text(text) if text[step as usize] == letter => Some((step + 1, step as usize + 1 == text.len())),
                Part::Of(set) if set[usize::from(letter >> 6)] >> (letter & 63) & 1 == 1 => Some((0, true)),
                // The longest end of what came that begins the text it runs to.
                Part::Until(text) if letter != 0 => {
                    let mut came = text[..step as usize].to_vec();
                    came.push(letter);
                    let kept = (0..=came.len()).find(|cut| text.starts_with(&came[*cut..])).map_or(0, |cut| came.len() - cut);
                    Some((kept as u32, kept == text.len()))
                }
                _ => None,
            };
            if let Some((step, done)) = to {
                next.push(if done { after } else { self.frame(part, step, after) });
            }
        }
        let to = self.state(next);
        self.states[from as usize].letters[usize::from(letter)] = to;
        to
    }

    fn word(&mut self, from: u32, word: u32) -> u32 {
        if from == SHUT {
            return SHUT;
        }
        if let Some(known) = self.states[from as usize].words.get(&word) {
            return *known;
        }
        let next = self.states[from as usize].ways.iter().map(|way| self.frames[*way as usize])
            .filter(|frame| matches!(self.rules.parts[frame.part as usize], Part::Word(due) if due == word)).map(|frame| frame.next).collect();
        let to = self.state(next);
        self.states[from as usize].words.insert(word, to);
        to
    }

    /// The state these frames open: only parts that take a letter or a word are left in it.
    fn state(&mut self, mut open: Vec<u32>) -> u32 {
        let (mut ways, mut seen, mut whole) = (BTreeSet::new(), HashSet::new(), false);
        while let Some(at) = open.pop() {
            if at == END {
                whole = true;
                continue;
            }
            if !seen.insert(at) {
                continue;
            }
            if seen.len() > WAYS || self.frames.len() > 2 * FRAMES {
                self.lost = true;
                return SHUT;
            }
            let Frame { part, step, next } = self.frames[at as usize];
            match &self.rules.parts[part as usize] {
                Part::Text(text) | Part::Until(text) if text.is_empty() => open.push(next),
                Part::Text(_) | Part::Until(_) | Part::Of(_) | Part::Word(_) => {
                    ways.insert(at);
                }
                Part::One(parts) => {
                    for part in parts.clone() {
                        open.push(self.frame(part as u32, 0, next));
                    }
                }
                Part::Row(parts) => {
                    let (one, last) = (parts.get(step as usize).copied(), step as usize + 1 >= parts.len());
                    open.push(match one {
                        None => next,
                        Some(one) => {
                            // Nothing is left to come back to after the last.
                            let after = if last { next } else { self.frame(part, step + 1, next) };
                            self.frame(one as u32, 0, after)
                        }
                    });
                }
                Part::Many(one, least, most) => {
                    let (one, least, most) = (*one, *least, *most);
                    if step >= least {
                        open.push(next);
                    }
                    if step < most {
                        // Without an end, times past the least are all alike.
                        let times = if most == u32::MAX { (step + 1).min(least) } else { step + 1 };
                        let after = self.frame(part, times, next);
                        open.push(self.frame(one as u32, 0, after));
                    }
                }
            }
        }
        if ways.is_empty() && !whole {
            return SHUT;
        }
        let ways: Box<[u32]> = ways.into_iter().collect();
        *self.named.entry((ways.clone(), whole)).or_insert_with(|| {
            self.states.push(State { ways, whole, letters: Box::new([UNKNOWN; 256]), words: HashMap::new() });
            self.states.len() as u32 - 1
        })
    }

    /// Forget all but where one is, once too much is remembered.
    fn tidy(&mut self) -> bool {
        if self.now == SHUT {
            return false;
        }
        if self.states.len() > STATES || self.frames.len() > FRAMES {
            let old = std::mem::take(&mut self.frames);
            let State { ways, whole, .. } = self.states.swap_remove(self.now as usize);
            (self.known, self.named) = (HashMap::new(), HashMap::new());
            self.states.clear();
            let mut open = if whole { vec![END] } else { Vec::new() };
            for way in ways {
                let mut chain = Vec::new();
                let mut at = way;
                while at != END {
                    chain.push(old[at as usize]);
                    at = old[at as usize].next;
                }
                open.push(chain.into_iter().rev().fold(END, |next, frame| self.frame(frame.part, frame.step, next)));
            }
            self.now = self.state(open);
        }
        true
    }
}
