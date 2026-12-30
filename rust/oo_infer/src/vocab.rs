//! The vocabulary of a model file: a text to its tokens, and tokens back to bytes.
//!
//! Three families are read, as llama.cpp reads them: pairs merged by rank (`gpt2` and `gemma4`), pieces merged by
//! score (`llama`), whole words (`bert`). A way of cutting words that is not known here is refused by its name, never
//! guessed: a model fed with other tokens than its own answers, and answers badly.
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::fmt;
use std::ops::Range;

use crate::cut::{cut_cased, cut_lines, cut_words, plain_words};
use crate::gguf::{Gguf, Number};
use crate::template::{Rendered, Value};

/// The mark that stands for a space in a vocabulary's tokens.
const SPACE: &str = "\u{2581}";
const NONE: u32 = u32::MAX;

/// Why a file's vocabulary is not used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unfit(pub String);

impl fmt::Display for Unfit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unfit {}

fn unfit<T>(why: impl Into<String>) -> Result<T, Unfit> {
    Err(Unfit(why.into()))
}

/// What a token is, as its file says or its text shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Nature {
    normal: bool,
    unknown: bool,
    control: bool,
    users: bool,
    byte: bool,
    /// A control word, by the file or by its name: letters a caller gave never make it.
    guarded: bool,
    /// The spaces after it go with it.
    takes_spaces: bool,
}

/// How a text is cut before pairs are merged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// Words, runs of at most `digits` digits, signs and spaces; a mark belongs to its word if `marks`.
    Words { digits: usize, marks: bool },
    /// The same, but that a word also ends where a capital follows a small letter.
    Cased,
    /// Lines alone.
    Lines,
}

enum Family {
    Pairs {
        cut: Cut,
        /// A word that is a token is taken whole, whatever its merges make of it.
        whole: bool,
        /// Both sides of a pair to its rank and what it makes.
        merges: HashMap<(u32, u32), (u32, u32)>,
        bytes: Box<[u32; 256]>,
    },
    Pieces { scores: Vec<f32>, leading_space: bool, bytes: Box<[u32; 256]> },
    Words { lowers: bool, strips: bool, longest: usize, unknown: u32 },
}

pub struct Vocab {
    tokens: Vec<Box<[u8]>>,
    ids: HashMap<Box<[u8]>, u32>,
    natures: Vec<Nature>,
    family: Family,
    /// The tokens looked for in a text before anything else, the longest first.
    special: Vec<u32>,
    start: Option<u32>,
    end: Option<u32>,
    starts: bool,
    ends: Option<u32>,
    stops: BTreeSet<u32>,
}

/// The ways of cutting words known here, by the name a file gives.
fn words_of(name: &str) -> Option<(Cut, bool, bool)> {
    Some(match name {
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "megrez" => (Cut::Words { digits: 1, marks: false }, false, false),
        "qwen35" => (Cut::Words { digits: 1, marks: true }, false, false),
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0" | "lfm2" => {
            (Cut::Words { digits: 3, marks: false }, true, true)
        }
        "gpt-4o" | "llama4" | "kanana2" | "talkie" => (Cut::Cased, false, false),
        _ => return None,
    })
}

const TURN_ENDS: [&str; 12] = [
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>", "<end_of_utterance>", "<|eom_id|>",
];
const OTHER_ENDS: [&str; 10] =
    ["<|eot|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "</s>", "[EOS]", "<eos>", "<turn|>", "<|tool_response>"];
/// The marks of a hole to fill, those that end a text and those that do not.
const HOLE_ENDS: [&str; 11] = [
    "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]", "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>",
    "<|file_sep|>",
];
const HOLES: [&str; 21] = [
    "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<\u{ff5c}fim\u{2581}begin\u{ff5c}>", "<PRE>", "\u{2581}<PRE>",
    "<|code_prefix|>", "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<\u{ff5c}fim\u{2581}hole\u{ff5c}>", "<SUF>",
    "\u{2581}<SUF>", "<|code_suffix|>", "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<\u{ff5c}fim\u{2581}end\u{ff5c}>", "<MID>",
    "\u{2581}<MID>", "<|code_middle|>",
];
/// Always shown, control or not.
const SHOWN: [&str; 4] = ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// The most tokens a vocabulary may have: the largest seen has a quarter of a million.
const MOST: usize = 1 << 20;
/// The longest a control word, or a word of BERT's, may be: each letter of a text is a place to look for all of them.
const LONGEST: usize = 256;

/// What the file says under a key of its vocabulary, read in the one way it may be written.
fn said<'f, T>(file: &'f Gguf, key: &str, read: impl Fn(&'f Gguf, &str) -> Option<T>) -> Result<Option<T>, Unfit> {
    let key = format!("tokenizer.ggml.{key}");
    match (read(file, &key), file.get(&key)) {
        (None, Some(_)) => unfit(format!("{key} is not written as it should be")),
        (value, _) => Ok(value),
    }
}

impl Vocab {
    pub fn load(file: &Gguf) -> Result<Vocab, Unfit> {
        let model = said(file, "model", Gguf::text)?.unwrap_or("");
        if !["gemma4", "gpt2", "llama", "bert"].contains(&model) {
            return unfit(format!("a vocabulary of \"{}\" is not known here", model.escape_debug()));
        }
        let named = said(file, "pre", Gguf::text)?.unwrap_or("");
        let words = words_of(named);
        if model == "gpt2" && words.is_none() {
            return unfit(format!("words cut as \"{}\" are not known here", named.escape_debug()));
        }
        let given = said(file, "tokens", Gguf::texts)?.ok_or_else(|| Unfit("the file holds no vocabulary".into()))?;
        if given.len() > MOST {
            return unfit(format!("a vocabulary of {} tokens", given.len()));
        }
        let mut natures = natures_of(file, given.len())?;
        let mut tokens: Vec<Box<[u8]>> = Vec::with_capacity(given.len());
        let mut ids: HashMap<Box<[u8]>, u32> = HashMap::with_capacity(given.len());
        for (id, token) in given.iter().enumerate() {
            let token: Box<[u8]> = if token.is_empty() { format!("[EMPTY_{id}]").into_bytes().into() } else { token.into() };
            if ids.insert(token.clone(), id as u32).is_some() {
                return unfit(format!("token {id} is in the vocabulary twice"));
            }
            tokens.push(token);
        }
        // Known by the file or by their names, control words are never found in a text by any other way.
        for name in TURN_ENDS.iter().chain(&OTHER_ENDS).chain(&HOLE_ENDS).chain(&HOLES).chain(&SHOWN) {
            if let Some(&id) = ids.get(name.as_bytes()) {
                natures[id as usize].guarded = true;
            }
        }
        let count = tokens.len();
        let known = |key: &str, default: Option<u32>| -> Result<Option<u32>, Unfit> {
            match said(file, &format!("{key}_token_id"), Gguf::whole)? {
                None => Ok(default.filter(|id| (*id as usize) < count)),
                Some(id) if (id as usize) < count => Ok(Some(id as u32)),
                Some(id) => unfit(format!("the {key} token is {id}, in a vocabulary of {count}")),
            }
        };
        // Those the file gives by their number end or start a text whatever kind it says they are of: no letters make them,
        // and the template's are looked for. One letter, or spaces alone, stays what it is: a text has no other for it.
        for key in ["bos", "eos", "eot", "eom", "fim_pad", "fim_rep", "fim_sep"] {
            // One that is none is refused further on, where it is of use.
            let Some(id) = said(file, &format!("{key}_token_id"), Gguf::whole)?.filter(|id| *id < count as u64) else { continue };
            let nature = &mut natures[id as usize];
            let letters = String::from_utf8_lossy(&tokens[id as usize]);
            let blank = |one: char| one.is_whitespace() || ['\u{2581}', '\u{120}', '\u{10a}'].contains(&one);
            if nature.byte || letters.chars().nth(1).is_none() || letters.chars().all(blank) {
                continue;
            }
            nature.guarded = true;
            if nature.normal {
                (nature.normal, nature.users) = (false, true);
            }
        }
        let (family, default_start, default_end, mut starts) = match (model, words) {
            ("gemma4", _) => (pairs(file, &ids, &natures, Cut::Lines, false)?, None, None, true),
            ("gpt2", Some((cut, whole, starts))) => (pairs(file, &ids, &natures, cut, whole)?, Some(11), Some(11), starts),
            ("llama", _) => (pieces(file, &ids, tokens.len())?, Some(1), Some(2), true),
            _ => {
                let lowers = said(file, "normalizer.lowercase", Gguf::truth)?.unwrap_or(true);
                let strips = said(file, "normalizer.strip_accents", Gguf::truth)?.unwrap_or(lowers);
                let longest = tokens.iter().map(|token| token.len()).max().unwrap_or(0);
                if longest > LONGEST {
                    return unfit(format!("a word of {longest} bytes"));
                }
                let unknown = known("unknown", Some(100))?.ok_or_else(|| Unfit("no token for an unknown word".into()))?;
                (Family::Words { lowers, strips, longest, unknown }, Some(101), None, true)
            }
        };
        let start = known("bos", default_start)?;
        let end = known("eos", default_end)?;
        let mut ending = match model {
            "bert" => Some(known("seperator", Some(102))?.ok_or_else(|| Unfit("no token between two texts".into()))?),
            _ => None,
        };
        let (adds, closes) = (said(file, "add_bos_token", Gguf::truth)?, said(file, "add_eos_token", Gguf::truth)?);
        if model != "bert" {
            starts = adds.unwrap_or(starts) || model == "gemma4";
            if closes == Some(true) {
                ending = Some(end.ok_or_else(|| Unfit("the end token is asked for, and there is none".into()))?);
            }
        }
        if starts && start.is_none() {
            return unfit("the start token is asked for, and there is none");
        }
        let mut made = Vocab {
            tokens, ids, natures, family, special: Vec::new(), start, end, starts, ends: ending, stops: BTreeSet::new(),
        };
        made.settle_stops([known("eot", None)?, known("eom", None)?, known("fim_pad", None)?, known("fim_rep", None)?, known("fim_sep", None)?]);
        made.settle_special(file.text("general.name").unwrap_or(""))?;
        Ok(made)
    }

    /// The tokens that end a text, by what the file says and by their own names, and those that are not shown.
    fn settle_stops(&mut self, said: [Option<u32>; 5]) {
        let id_of = |name: &str| self.ids.get(name.as_bytes()).copied();
        let mut stops: BTreeSet<u32> = said.into_iter().flatten().chain(self.end).collect();
        for name in TURN_ENDS.iter().chain(&OTHER_ENDS).chain(&HOLE_ENDS) {
            stops.extend(id_of(name));
        }
        let hidden: Vec<u32> = TURN_ENDS.iter().chain(&OTHER_ENDS).chain(&HOLE_ENDS).chain(&HOLES).filter_map(|name| id_of(name)).collect();
        let shown: Vec<u32> = SHOWN.iter().filter_map(|name| id_of(name)).collect();
        let has = |name: &str| id_of(name).is_some_and(|id| stops.contains(&id));
        // Where a turn ends by another word, this one only closes a part of it.
        let closes = (has("<|return|>") || has("<|flush|>")) && (has("<|call|>") || has("<|calls|>"));
        let part = id_of("<|end|>").filter(|_| closes);
        let plain = id_of("</s>").filter(|_| has("<|tool_response>"));
        for id in hidden {
            self.natures[id as usize].control = true;
        }
        for id in shown.into_iter().chain(part) {
            self.natures[id as usize] = Nature { users: true, guarded: true, ..Nature::default() };
        }
        if let Some(id) = plain {
            self.natures[id as usize] = Nature { normal: true, guarded: true, ..Nature::default() };
        }
        for id in part.into_iter().chain(plain) {
            stops.remove(&id);
        }
        self.stops = stops;
    }

    fn settle_special(&mut self, name: &str) -> Result<(), Unfit> {
        self.special = (0..self.tokens.len() as u32)
            .filter(|&id| {
                let nature = self.natures[id as usize];
                nature.control || nature.users || nature.unknown
            })
            .collect();
        self.special.sort_by_key(|&id| Reverse(self.tokens[id as usize].len()));
        let longest = self.special.first().map_or(0, |&id| self.tokens[id as usize].len());
        if longest > LONGEST {
            return unfit(format!("a control word of {longest} bytes"));
        }
        let name = name.to_ascii_lowercase();
        if name.contains("phi-3") || name.contains("phi3") {
            for &id in &self.special {
                let plain = [&b"<unk>"[..], b"<s>", b"<|endoftext|>"].contains(&&*self.tokens[id as usize]);
                self.natures[id as usize].takes_spaces = !plain;
            }
        }
        Ok(())
    }

    /// The token a stretch of plain text is, which is never a control word, nor a mark that is only letters there.
    fn plain(&self, text: &[u8], barred: &[u32]) -> Option<u32> {
        self.ids.get(text).copied().filter(|id| !self.natures[*id as usize].guarded && !barred.contains(id))
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The token whose text is `text`.
    pub fn id(&self, text: &str) -> Option<u32> {
        self.ids.get(text.as_bytes()).copied()
    }

    pub fn start(&self) -> Option<u32> {
        self.start
    }

    pub fn end(&self) -> Option<u32> {
        self.end
    }

    /// The tokens a model says to end its text.
    pub fn stops(&self) -> &BTreeSet<u32> {
        &self.stops
    }

    /// `text` as tokens: between the model's own start and end if `framed`; its control words read as such if
    /// `parsed`, which what a user wrote or a tool brought never is.
    pub fn encode(&self, text: &str, framed: bool, parsed: bool) -> Vec<u32> {
        let all = [0..text.len()];
        self.encoded(text, framed, if parsed { None } else { Some(Marked { given: &all, others: &[], source: "" }) })
    }

    /// What a template made of a conversation, as tokens. Its control words are read as such, but for one that holds a
    /// letter of the caller's: what a user or a tool wrote never opens nor ends a turn. Nor does it open or end a call,
    /// a tool's answer or a thought: those marks are often no control words to the file, and they are known by the
    /// template writing them itself. In what the model had written they are read, for it wrote them.
    pub fn conversation(&self, rendered: &Rendered) -> Vec<u32> {
        let mut out = self.goes_on(rendered);
        if let (true, Some(start)) = (self.starts && out.first() != self.start.as_ref(), self.start) {
            out.insert(0, start);
        }
        out
    }

    /// The same for what comes after something else, a picture for one: nothing opens it.
    pub fn goes_on(&self, rendered: &Rendered) -> Vec<u32> {
        let marked = Marked { given: &rendered.given, others: &rendered.others, source: &rendered.source };
        self.encoded(&rendered.text, false, Some(marked))
    }

    /// The names a template may ask of a vocabulary.
    pub fn names(&self) -> Vec<(String, Value)> {
        self.said().into_iter().map(|(name, said)| (name.to_string(), Value::own(said))).collect()
    }

    /// The same, as texts.
    pub fn said(&self) -> [(&'static str, String); 2] {
        let said = |id: Option<u32>| id.map_or_else(String::new, |id| String::from_utf8_lossy(&self.piece(id, true)).into_owned());
        [("bos_token", said(self.start)), ("eos_token", said(self.end))]
    }

    fn encoded(&self, text: &str, framed: bool, given: Option<Marked>) -> Vec<u32> {
        let mut out = Vec::new();
        if framed && self.starts {
            out.extend(self.start);
        }
        let mut alone = true;
        let (parts, barred) = self.parts(text, given);
        for part in parts {
            match part {
                Part::Token(id) => {
                    out.push(id);
                    alone = true;
                }
                Part::Text(text) => {
                    match &self.family {
                        Family::Pairs { cut, whole, merges, bytes } => self.pairs(text, *cut, *whole, merges, bytes, &barred, &mut out),
                        Family::Pieces { scores, leading_space, bytes } => {
                            self.pieces(text, *leading_space && alone, scores, bytes, &barred, &mut out);
                        }
                        Family::Words { lowers, strips, longest, unknown } => {
                            self.words(text, *lowers, *strips, *longest, *unknown, &barred, &mut out);
                        }
                    }
                    alone = false;
                }
            }
        }
        if framed {
            out.extend(self.ends);
        }
        out
    }

    /// The bytes a token stands for; a control token's own name if `control`, nothing otherwise.
    pub fn piece(&self, id: u32, control: bool) -> Cow<'_, [u8]> {
        let Some(token) = self.tokens.get(id as usize) else { return Cow::Borrowed(&[]) };
        let nature = self.natures[id as usize];
        if nature.control || nature.unknown {
            return Cow::Borrowed(if control { token } else { &[] });
        }
        if nature.users {
            return Cow::Borrowed(token);
        }
        if nature.byte {
            return Cow::Owned(byte_named(token).into_iter().collect());
        }
        if !nature.normal {
            return Cow::Borrowed(&[]);
        }
        match (&self.family, std::str::from_utf8(token)) {
            (Family::Pairs { cut: Cut::Words { .. } | Cut::Cased, .. }, Ok(text)) => Cow::Owned(text.chars().filter_map(byte_of).collect()),
            (_, Ok(text)) => Cow::Owned(text.replace(SPACE, " ").into_bytes()),
            // A part of a letter, that others complete.
            _ => Cow::Borrowed(token),
        }
    }

    /// The bytes of `ids`, one after the other.
    pub fn decode(&self, ids: &[u32], control: bool) -> Vec<u8> {
        ids.iter().flat_map(|&id| self.piece(id, control).into_owned()).collect()
    }

    /// `text` around the special tokens found in it. The longest is looked for first over all of the text, and among those
    /// of one length the first of the vocabulary; control words are not looked for in what was given. With them, the marks
    /// that are only letters somewhere in it: no merge is to make them again.
    fn parts<'a>(&self, text: &'a str, given: Option<Marked>) -> (Vec<Part<'a>>, Vec<u32>) {
        let mut barred = Vec::new();
        // Which two bytes follow each other in the text: most tokens are put aside without looking for them.
        let mut seen = vec![0u64; 1024];
        let mark = |pair: &[u8]| usize::from(pair[0]) << 8 | usize::from(pair[1]);
        text.as_bytes().windows(2).for_each(|pair| seen[mark(pair) >> 6] |= 1 << (mark(pair) & 63));
        let may = |id: &u32| {
            let token = &self.tokens[*id as usize];
            std::str::from_utf8(token).is_ok() && token.windows(2).all(|pair| seen[mark(pair) >> 6] >> (mark(pair) & 63) & 1 == 1)
        };
        let special: Vec<u32> = self.special.iter().copied().filter(may).collect();
        // What was found: where, up to where, up to where the spaces it takes go, and what.
        let mut found: BTreeMap<usize, (usize, usize, u32)> = BTreeMap::new();
        let mut places = Vec::new();
        for class in special.chunk_by(|&one, &two| self.tokens[one as usize].len() == self.tokens[two as usize].len()) {
            let length = self.tokens[class[0] as usize].len();
            let ranks: HashMap<&[u8], usize> = class.iter().enumerate().map(|(rank, &id)| (&*self.tokens[id as usize], rank)).collect();
            let mut first = [false; 256];
            class.iter().for_each(|&id| first[usize::from(self.tokens[id as usize][0])] = true);
            places.clear();
            let windows = text.as_bytes().windows(length).enumerate().filter(|(_, window)| first[usize::from(window[0])]);
            places.extend(windows.filter_map(|(at, window)| Some((*ranks.get(window)?, at))));
            places.sort_unstable();
            // Of the last token looked at, whether it is a mark of the template's: asked once for all its places.
            let mut asked = None;
            for (at, &(rank, start)) in places.iter().enumerate() {
                let id = class[rank];
                if let Some(given) = given.as_ref().filter(|_| asked.is_none_or(|(last, _)| last != rank)) {
                    let same = places[at..].iter().take_while(|place| place.0 == rank).map(|place| place.1..place.1 + length);
                    asked = Some((rank, self.marks(id, same, given)));
                }
                let end = start + length;
                let before = found.range(..end).next_back().is_some_and(|(_, other)| other.1 > start);
                let letters = given.as_ref().is_some_and(|given| {
                    given.within(if self.natures[id as usize].guarded { given.given } else { given.others }, &(start..end)) && asked.is_some_and(|(_, marks)| marks)
                });
                if letters && !barred.contains(&id) {
                    barred.push(id);
                    // With the space before it, it is another token of the same letters.
                    barred.extend(self.ids.get([SPACE.as_bytes(), &self.tokens[id as usize]].concat().as_slice()));
                }
                if before || letters {
                    continue;
                }
                let mut after = end;
                if self.natures[id as usize].takes_spaces {
                    let rest = text[end..].trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
                    after = text.len() - rest.len();
                }
                found.insert(start, (end, after, id));
            }
        }
        let mut parts = Vec::with_capacity(2 * found.len() + 1);
        let mut at = 0;
        for (start, (_, after, id)) in found {
            if start > at {
                parts.push(Part::Text(&text[at..start]));
            }
            parts.push(Part::Token(id));
            at = after;
        }
        if at < text.len() {
            parts.push(Part::Text(&text[at..]));
        }
        (parts, barred)
    }

    /// Whether this special token is one a user may not write: a control word, or a mark of the template's, which has it
    /// in its source or has just written it, from whatever parts.
    fn marks(&self, id: u32, mut places: impl Iterator<Item = Range<usize>>, marked: &Marked) -> bool {
        let token = std::str::from_utf8(&self.tokens[id as usize]).unwrap_or("");
        let guarded = self.natures[id as usize].guarded;
        guarded || !token.trim().is_empty() && (marked.source.contains(token) || places.any(|at| !marked.within(marked.given, &at)))
    }

    fn pairs(&self, text: &str, cut: Cut, whole: bool, merges: &HashMap<(u32, u32), (u32, u32)>, bytes: &[u32; 256], barred: &[u32], out: &mut Vec<u32>) {
        match cut {
            Cut::Words { .. } | Cut::Cased => {
                let words = if let Cut::Words { digits, marks } = cut { cut_words(text, digits, marks) } else { cut_cased(text) };
                let mut spelled = String::new();
                for word in words {
                    if whole {
                        spelled.clear();
                        spelled.extend(word.bytes().map(char_of));
                        if let Some(id) = self.plain(spelled.as_bytes(), barred) {
                            out.push(id);
                            continue;
                        }
                    }
                    merge(word.bytes().map(|byte| bytes[usize::from(byte)]).collect(), merges, barred, |id, _| out.push(id));
                }
            }
            Cut::Lines => {
                let text = text.replace(' ', SPACE);
                for line in cut_lines(&text) {
                    if line.starts_with('\n') {
                        if let Some(id) = self.plain(line.as_bytes(), barred) {
                            out.push(id);
                            continue;
                        }
                    }
                    let mut room = [0; 4];
                    let letters: Vec<char> = line.chars().collect();
                    let ids = letters.iter().map(|one| self.plain(one.encode_utf8(&mut room).as_bytes(), barred).unwrap_or(NONE));
                    merge(ids.collect(), merges, barred, |id, at| match id {
                        // A character with no token is given by its bytes.
                        NONE => out.extend(letters[at].encode_utf8(&mut [0; 4]).bytes().map(|byte| bytes[usize::from(byte)])),
                        id => out.push(id),
                    });
                }
            }
        }
    }

    /// Merge the two neighbours whose text is the token of the best score, until none is one.
    fn pieces(&self, text: &str, space: bool, scores: &[f32], bytes: &[u32; 256], barred: &[u32], out: &mut Vec<u32>) {
        let text = format!("{}{}", if space { SPACE } else { "" }, text.replace(' ', SPACE));
        // Where each piece starts and ends in the text; one merged into its left neighbour is empty.
        let mut held: Vec<Piece> = text
            .char_indices()
            .enumerate()
            .map(|(at, (start, one))| Piece { start, end: start + one.len_utf8(), left: at.wrapping_sub(1), right: at + 1 })
            .collect();
        let count = held.len();
        let mut queue: BinaryHeap<(Score, Reverse<usize>, usize, usize)> = BinaryHeap::new();
        let offer = |held: &[Piece], left: usize, right: usize, queue: &mut BinaryHeap<_>| {
            if left >= count || right >= count {
                return;
            }
            let whole = &text.as_bytes()[held[left].start..held[right].end];
            if let Some(id) = self.plain(whole, barred) {
                queue.push((Score(scores[id as usize]), Reverse(left), right, whole.len()));
            }
        };
        for right in 1..count {
            offer(&held, right - 1, right, &mut queue);
        }
        while let Some((_, Reverse(left), right, length)) = queue.pop() {
            let (one, two) = (held[left], held[right]);
            if one.start == one.end || two.start == two.end || one.end - one.start + two.end - two.start != length {
                continue;
            }
            held[left].end = two.end;
            held[left].right = two.right;
            held[right].end = two.start;
            if two.right < count {
                held[two.right].left = left;
            }
            offer(&held, one.left, left, &mut queue);
            offer(&held, left, two.right, &mut queue);
        }
        for piece in held.iter().filter(|piece| piece.start < piece.end) {
            let piece = &text.as_bytes()[piece.start..piece.end];
            match self.plain(piece, barred) {
                Some(id) => out.push(id),
                None => out.extend(piece.iter().map(|&byte| bytes[usize::from(byte)])),
            }
        }
    }

    /// Each word by the longest tokens that make it, or the unknown token for all of it.
    fn words(&self, text: &str, lowers: bool, strips: bool, longest: usize, unknown: u32, barred: &[u32], out: &mut Vec<u32>) {
        for word in plain_words(text, lowers, strips) {
            let word = format!("{SPACE}{word}").into_bytes();
            let (before, mut at) = (out.len(), 0);
            while at < word.len() {
                // The mark that starts a word's first token starts no other: in the text it is a sign like any.
                let most = if at > 0 && word[at..].starts_with(SPACE.as_bytes()) { at } else { word.len().min(at + longest) };
                let found = (at + 1..=most).rev().find_map(|end| Some((self.plain(&word[at..end], barred)?, end)));
                let Some((id, end)) = found else {
                    out.truncate(before);
                    out.push(unknown);
                    break;
                };
                out.push(id);
                at = end;
            }
        }
    }
}

enum Part<'a> {
    Text(&'a str),
    Token(u32),
}

/// Whose words a text is made of.
struct Marked<'a> {
    /// The caller's, where no control word is read.
    given: &'a [Range<usize>],
    /// Those of them no model had written, where no mark of the template's is read either.
    others: &'a [Range<usize>],
    /// The template.
    source: &'a str,
}

impl Marked<'_> {
    /// Whether one of these words has a letter there.
    fn within(&self, words: &[Range<usize>], at: &Range<usize>) -> bool {
        let near = words.partition_point(|words| words.end <= at.start);
        words.get(near).is_some_and(|words| words.start < at.end)
    }
}

#[derive(Clone, Copy)]
struct Piece {
    start: usize,
    end: usize,
    left: usize,
    right: usize,
}

/// A score, none of which is NaN: the file was refused otherwise.
#[derive(Clone, Copy, PartialEq)]
struct Score(f32);

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

fn natures_of(file: &Gguf, count: usize) -> Result<Vec<Nature>, Unfit> {
    let Some(kinds) = said(file, "token_type", Gguf::numbers)? else {
        return Ok(vec![Nature { normal: true, ..Nature::default() }; count]);
    };
    if kinds.len() < count {
        return unfit("fewer kinds than tokens");
    }
    let of = |number| {
        let mut nature = Nature::default();
        match number {
            Number::Whole(1) => nature.normal = true,
            Number::Whole(2) => (nature.unknown, nature.guarded) = (true, true),
            Number::Whole(3) => (nature.control, nature.guarded) = (true, true),
            Number::Whole(4) => nature.users = true,
            // One that has no kind, and one that is not used.
            Number::Whole(0 | 5) => {}
            Number::Whole(6) => nature.byte = true,
            _ => return unfit("a token of a kind that is none"),
        }
        Ok(nature)
    };
    kinds.iter().take(count).map(of).collect()
}

/// The family that merges pairs by rank. Every merge must be between tokens and make one, and every byte must have its
/// token: with that, any text has its tokens and nothing of it is lost.
fn pairs(file: &Gguf, ids: &HashMap<Box<[u8]>, u32>, natures: &[Nature], cut: Cut, whole: bool) -> Result<Family, Unfit> {
    let given = said(file, "merges", Gguf::texts)?.ok_or_else(|| Unfit("the file holds no merges".into()))?;
    let mut merges = HashMap::with_capacity(given.len());
    let mut made = Vec::new();
    for (rank, pair) in given.iter().enumerate() {
        // The first space parts the two, unless the pair starts with it.
        let Some(at) = pair.iter().skip(1).position(|&byte| byte == b' ') else { continue };
        let (left, right) = (&pair[..=at], &pair[at + 2..]);
        made.clear();
        made.extend_from_slice(left);
        made.extend_from_slice(right);
        let (Some(&one), Some(&two), Some(&both)) = (ids.get(left), ids.get(right), ids.get(&made[..])) else {
            return unfit(format!("merge {rank} is not between tokens"));
        };
        // Letters never make a control word, though the file has them do it.
        if !natures[both as usize].guarded {
            merges.entry((one, two)).or_insert((rank as u32, both));
        }
    }
    let bytes = match cut {
        Cut::Words { .. } | Cut::Cased => bytes_by(ids, |byte| char_of(byte).to_string())?,
        Cut::Lines => bytes_by(ids, |byte| format!("<0x{byte:02X}>"))?,
    };
    Ok(Family::Pairs { cut, whole, merges, bytes })
}

fn pieces(file: &Gguf, ids: &HashMap<Box<[u8]>, u32>, count: usize) -> Result<Family, Unfit> {
    let scores: Vec<f32> = match said(file, "scores", Gguf::numbers)? {
        None => vec![0.0; count],
        Some(given) => given
            .iter()
            .take(count)
            .map(|score| match score {
                Number::Real(score) => score as f32,
                Number::Whole(score) => score as f32,
                Number::Truth(_) => f32::NAN,
            })
            .collect(),
    };
    if scores.len() < count || scores.iter().any(|score| score.is_nan()) {
        return unfit("a token has no score");
    }
    let bytes = bytes_by(ids, |byte| format!("<0x{byte:02X}>"))?;
    let leading_space = said(file, "add_space_prefix", Gguf::truth)?.unwrap_or(true);
    Ok(Family::Pieces { scores, leading_space, bytes })
}

fn bytes_by(ids: &HashMap<Box<[u8]>, u32>, name: impl Fn(u8) -> String) -> Result<Box<[u32; 256]>, Unfit> {
    let mut bytes = Box::new([NONE; 256]);
    for byte in 0..=255u8 {
        let Some(&id) = ids.get(name(byte).as_bytes()) else { return unfit(format!("no token for the byte {byte}")) };
        bytes[usize::from(byte)] = id;
    }
    Ok(bytes)
}

/// The character that stands for a byte in the tokens of `gpt2`: itself where it can be seen, one past 255 otherwise.
fn char_of(byte: u8) -> char {
    let seen = |byte: u8| matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    if seen(byte) {
        return char::from(byte);
    }
    let rank = (0..byte).filter(|&other| !seen(other)).count() as u32;
    char::from_u32(256 + rank).unwrap_or('\0')
}

fn byte_of(given: char) -> Option<u8> {
    let point = u32::from(given);
    match point {
        0x100..=0x120 => Some(if point < 0x121 { (point - 0x100) as u8 } else { 0 }),
        0x121..=0x142 => Some((point - 0x121 + 0x7f) as u8),
        0x143 => Some(0xad),
        _ => u8::try_from(point).ok().filter(|&byte| char_of(byte) == given),
    }
}

/// The byte a token such as `<0x0A>` names.
fn byte_named(token: &[u8]) -> Option<u8> {
    let digits = std::str::from_utf8(token.strip_prefix(b"<0x")?.strip_suffix(b">")?).ok()?;
    u8::from_str_radix(digits, 16).ok()
}

/// Merge neighbours by rank, the lowest first and the leftmost among equals; `each` is given what is left, and the
/// place of its first symbol.
fn merge(mut ids: Vec<u32>, merges: &HashMap<(u32, u32), (u32, u32)>, barred: &[u32], mut each: impl FnMut(u32, usize)) {
    let count = ids.len();
    // Past the end for one with no neighbour, itself for one that was merged into its left.
    let mut right: Vec<usize> = (1..=count).collect();
    let mut left: Vec<usize> = (0..count).map(|at| at.wrapping_sub(1)).collect();
    let mut queue = BinaryHeap::new();
    let offer = |ids: &[u32], one: usize, two: usize, queue: &mut BinaryHeap<_>| {
        if one < count && two < count {
            if let Some(&(rank, both)) = merges.get(&(ids[one], ids[two])) {
                if !barred.contains(&both) {
                    queue.push(Reverse((rank, one, two, ids[one], ids[two], both)));
                }
            }
        }
    };
    for at in 1..count {
        offer(&ids, at - 1, at, &mut queue);
    }
    while let Some(Reverse((_, one, two, was_one, was_two, both))) = queue.pop() {
        // One of the two has changed since.
        if right[one] != two || ids[one] != was_one || ids[two] != was_two {
            continue;
        }
        ids[one] = both;
        right[one] = right[two];
        right[two] = two;
        if right[one] < count {
            left[right[one]] = one;
        }
        offer(&ids, left[one], one, &mut queue);
        offer(&ids, one, right[one], &mut queue);
    }
    let mut at = 0;
    while at < count {
        each(ids[at], at);
        at = right[at];
    }
}
