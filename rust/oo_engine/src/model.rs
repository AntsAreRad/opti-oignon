//! A model file, checked, then run by our own graph or by the installed llama.cpp.
use std::cell::{OnceCell, RefCell};
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use oo_ggml::{Card, Ggml};
use oo_infer::eyes::{Eyes, Sight};
use oo_infer::gguf::Gguf;
use oo_infer::parts::{Means, Nature, Unfit};
use oo_infer::picture::Picture as Points;
use oo_infer::template::Rendered;
use oo_infer::vocab::Vocab;
use oo_infer::writer::{Session as OwnSession, Want as Each, Writer};
use oo_llama::{Any, Llama, Part, Picture, Place, Session as AnySession, Want, NAMES};

use crate::flow::{Flow, Piece};
use crate::reading::{Reads, aside};
use crate::rule::Walk;
use crate::shape::{marked, Bit};

/// Which way a model is run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// Our own graph.
    Own,
    /// The installed llama.cpp, which stands in for the families we have no graph for yet.
    Stands,
}

impl Way {
    pub fn name(self) -> &'static str {
        match self {
            Way::Own => "own",
            Way::Stands => "llama.cpp",
        }
    }
}

/// What a model may take of this machine, and which way it is asked for.
#[derive(Clone, Debug)]
pub struct Asked {
    pub folder: PathBuf,
    /// ggml's folder of the cards to use, and how many layers they take: as many as have room where it is not said.
    pub cards: Option<String>,
    pub layers: Option<u16>,
    pub threads: u16,
    /// The longest text, and the most bytes of memory, its weights aside.
    pub room: u32,
    pub bytes: u64,
    pub way: Option<Way>,
    /// The files that follow the first, for a model that comes in several.
    pub parts: Vec<PathBuf>,
    /// The file that sees for it, if it has one.
    pub eyes: Option<PathBuf>,
}

/// The pictures of a question, each piece of them under a name that takes the place of words.
#[derive(Default)]
struct Seen {
    /// The marks of all that was seen: the same picture has the same names again, and is not read again.
    marks: Vec<String>,
    held: Vec<(u32, Rc<Shown>)>,
}

/// A picture, cut as the model reads it.
struct Shown {
    parts: Vec<Part>,
    mark: String,
    what: What,
}

enum What {
    /// Ready for llama.cpp's eyes, which look at it each time it is read.
    Theirs(Picture),
    /// Ready for ours, and what they made of it once they looked.
    Ours(Box<Sight>, OnceCell<Vec<f32>>),
}

/// Our own eyes, and the file they come from: a card that has no more room for them is left for the processor.
struct Sees {
    eyes: RefCell<Eyes>,
    path: PathBuf,
    ggml: &'static Ggml,
    /// The words that open a picture and those that close it.
    around: [Vec<u32>; 2],
}

impl Sees {
    fn look(&self, sight: &Sight, means: Means) -> Result<Vec<f32>, Unfit> {
        let made = self.eyes.borrow().look(sight, means);
        if made.is_ok() || !self.eyes.borrow().away() {
            return made;
        }
        // They leave the card only if it was the card: what the processor refuses too is not its fault.
        let near = Eyes::open(self.ggml, &self.path, None)?;
        let seen = near.look(sight, means)?;
        *self.eyes.borrow_mut() = near;
        Ok(seen)
    }
}

/// The pieces a picture may be cut in.
const PIECES: u32 = 1 << 12;

/// The settings a file may give, by our names and by its own.
const SETTINGS: [(&str, &str); 6] = [
    ("temperature", "temp"), ("top_k", "top_k"), ("top_p", "top_p"), ("min_p", "min_p"), ("repeat_last_n", "penalty_last_n"), ("repeat_penalty", "penalty_repeat"),
];

enum Runs {
    Own(Box<Writer>),
    Any(Any),
}

/// The words of a model: as we cut them, or as llama.cpp does where its vocabulary is of a kind we do not know.
enum Words {
    Own(Box<Vocab>),
    Any,
}

pub struct Model {
    asked: Asked,
    runs: Runs,
    words: Words,
    pub family: String,
    pub template: Option<String>,
    pub cards: Vec<Card>,
    /// How its author would have its words chosen: the name of a setting, and the number.
    pub settings: Vec<(&'static str, f64)>,
    /// What stood in the way of our own words or graph, for who asks why.
    pub why: Vec<String>,
    /// The layers put on the cards.
    pub layers: u32,
    /// The bytes it took of them, with a text begun.
    pub held: u64,
    /// The bytes the longest text takes of the machine's own memory, by what the file says.
    text: u64,
    seen: RefCell<Seen>,
    sees: Option<Sees>,
}

/// A part of what a template made, as if it had made that alone.
fn between(made: &Rendered, from: usize, upto: usize) -> Rendered {
    let cut = |all: &[Range<usize>]| all.iter().map(|one| one.start.clamp(from, upto) - from..one.end.clamp(from, upto) - from).filter(|one| !one.is_empty()).collect();
    Rendered { text: made.text[from..upto].into(), given: cut(&made.given), others: cut(&made.others), source: made.source.clone() }
}

/// What a card keeps for itself, for the numbers of a reading and for the screen.
const SPARE: u64 = 1 << 30;

/// The layers of a model, the bytes one of them keeps of a text of so many words, and one in how many keeps it.
fn text_of(head: &Gguf, room: u32) -> (u64, u64, u64) {
    let family = head.text("general.architecture").unwrap_or_default();
    let whole = |key: &str| head.whole(&format!("{family}.{key}"));
    let layers = whole("block_count").unwrap_or(0);
    let heads = whole("attention.head_count").unwrap_or(1).max(1);
    let width = whole("embedding_length").unwrap_or(0) / heads;
    // Where it is said layer by layer, all are taken to keep as much as the most there can be.
    let kept = whole("attention.head_count_kv").unwrap_or(heads).saturating_mul(whole("attention.key_length").unwrap_or(width) + whole("attention.value_length").unwrap_or(width));
    // One layer in so many may keep the text, the others a summary of it. The last ones go on the card, and the very last
    // may be one that keeps it.
    let every = whole("full_attention_interval").unwrap_or(1).max(1);
    (layers, kept.saturating_mul(2 * u64::from(room)), every)
}

/// The bytes of the machine's own memory a text of so many words takes, with so many of the last layers on a card.
pub fn holds(head: &Gguf, room: u32, away: u32) -> u64 {
    let (layers, text, every) = text_of(head, room);
    text.saturating_mul(layers.saturating_sub(u64::from(away)).div_ceil(every))
}

/// How many layers have room on a card with so many bytes free: the weights of each, and what it keeps of a text.
pub fn fitting(head: &Gguf, weights: u64, sees: u64, room: u32, free: u64) -> u16 {
    let (layers, text, every) = text_of(head, room);
    if layers == 0 || layers > 1000 {
        return 0;
    }
    let each = weights / layers;
    let left = free.saturating_sub(SPARE).saturating_sub(sees.saturating_mul(3) / 2);
    // One more than there are: what comes after the last goes there too.
    (1..=layers + 1).take_while(|&count| each.saturating_mul(count).saturating_add(text.saturating_mul(count.min(layers).div_ceil(every))) <= left).count() as u16
}

/// Layers to try after so many had no room.
fn fewer(layers: u16) -> u16 {
    if layers > 4 { layers * 2 / 3 } else { 0 }
}

fn number(head: &Gguf, name: &str) -> Option<f64> {
    let key = format!("general.sampling.{name}");
    head.real(&key).or_else(|| head.whole(&key).map(|whole| whole as f64)).filter(|number| number.is_finite())
}

impl Model {
    pub fn open(path: &Path, asked: Asked) -> Result<Model, String> {
        let ggml = Ggml::open(&asked.folder).map_err(|why| why.0)?;
        let cards = asked.cards.as_deref().map_or(Ok(Vec::new()), |kind| ggml.cards(kind)).map_err(|why| why.0)?;
        Model::open_on(ggml, path, asked, cards)
    }

    /// The same, on these cards.
    pub fn open_on(ggml: &'static Ggml, path: &Path, asked: Asked, cards: Vec<Card>) -> Result<Model, String> {
        // All of the header is checked before anything else sees a byte; then it is that very file that is read.
        let (file, head) = oo_infer::parts::open(path).map_err(|why| why.0)?;
        let mut why = Vec::new();
        let words = Vocab::load(&head).map_err(|no| why.push(format!("words: {}", no.0))).ok();
        let mut held = 0;
        let made = Model::runs(ggml, path, &file, &head, &asked, &cards, &mut why, &mut held);
        // Refused by all, it is for all of their reasons.
        let (runs, layers, cards, eyes) = made.map_err(|no| [vec![no], why.clone()].concat().join("; "))?;
        let words = match (words, &runs) {
            (Some(words), Runs::Any(any)) if words.len() != any.words as usize => return Err(format!("{} words, where llama.cpp reads {}", words.len(), any.words)),
            (Some(words), _) => Words::Own(Box::new(words)),
            (None, Runs::Any(_)) => Words::Any,
            (None, Runs::Own(_)) => return Err(why.join("; ")),
        };
        let sees = match (eyes, &words) {
            (Some((eyes, path)), Words::Own(own)) => {
                let around = ["<|vision_start|>", "<|vision_end|>"].map(|mark| own.encode(mark, false, true));
                Some(Sees { eyes: RefCell::new(eyes), path, ggml, around })
            }
            _ => None,
        };
        let family = head.text("general.architecture").unwrap_or_default().to_string();
        let template = head.text("tokenizer.chat_template").map(str::to_string);
        let settings = SETTINGS.into_iter().filter_map(|(ours, theirs)| Some((ours, number(&head, theirs)?))).collect();
        let text = holds(&head, asked.room, layers);
        Ok(Model { asked, runs, words, family, template, cards, settings, why, layers, held, text, seen: RefCell::default(), sees })
    }

    #[allow(clippy::too_many_arguments)]
    fn runs(ggml: &'static Ggml, path: &Path, file: &File, head: &Gguf, asked: &Asked, cards: &[Card], why: &mut Vec<String>, held: &mut u64) -> Result<(Runs, u32, Vec<Card>, Option<(Eyes, PathBuf)>), String> {
        // Our own graph is for one file so far.
        let alone = asked.parts.is_empty();
        let ours = alone && Nature::of(head) == Some(Nature::Writer);
        // Words that are not known here are the library's to cut, and it reads what it cuts.
        let own = asked.way != Some(Way::Stands) && ours && why.is_empty();
        if own || asked.way == Some(Way::Own) {
            match Model::own(ggml, path, file, head, asked, cards, why, held) {
                Ok((writer, layers, card, eyes)) => return Ok((Runs::Own(Box::new(writer)), layers, card.into_iter().collect(), eyes)),
                Err(no) if asked.way == Some(Way::Own) => return Err(no.0),
                Err(no) => why.push(format!("graph: {}", no.0)),
            }
        }
        if asked.way.is_none() && !ours {
            why.push(format!("graph: {}", if !asked.parts.is_empty() {
                "none of ours reads several files yet".into()
            } else {
                format!("none of ours is for the family {:?}", head.text("general.architecture").unwrap_or_default())
            }));
        }
        let free = || cards.iter().map(|card| ggml.room(card).0).sum::<u64>();
        let before = free();
        let llama = Llama::open(ggml).map_err(|why| why.0)?;
        let more: Result<Vec<_>, _> = asked.parts.iter().map(|part| oo_infer::parts::open(part).map(|(file, _)| file).map_err(|why| why.0)).collect();
        let more = more?;
        let files: Vec<&File> = [file].into_iter().chain(&more).collect();
        let eyes = asked.eyes.as_deref().map(oo_infer::parts::open).transpose().map_err(|why| why.0)?;
        if eyes.as_ref().is_some_and(|(_, head)| head.text("general.architecture") != Some("clip")) {
            return Err("the file that should see is none that does".into());
        }
        let weight = |file: &File| file.metadata().map_or(0, |seen| seen.len());
        let all = files.iter().map(|file| weight(file)).sum();
        let sees = eyes.as_ref().map_or(0, |(file, _)| weight(file));
        let mut layers = match asked.layers {
            _ if cards.is_empty() => 0,
            Some(layers) => layers,
            None => fitting(head, all, sees, asked.room, cards.iter().map(|card| ggml.room(card).0).sum()),
        };
        loop {
            let used = if layers > 0 { cards } else { &[] };
            let mut blind = None;
            // A room that cannot be made shows only once a text is begun.
            let made = Any::of_parts(llama, &files, Place { cards: used, layers }).and_then(|mut any| {
                if let Some((file, _)) = &eyes {
                    if let Err(no) = any.open_eyes(file, used, asked.threads) {
                        // Refused off the card too, it is not for want of room: they are not this model's.
                        if used.is_empty() || any.open_eyes(file, &[], asked.threads).is_err() {
                            blind = Some(no.0);
                        } else {
                            return Err(no);
                        }
                    }
                }
                if layers > 0 {
                    let _begun = any.session(asked.room.min(any.longest), asked.threads)?;
                    *held = before.saturating_sub(free());
                }
                Ok(any)
            });
            match made {
                Ok(any) => {
                    why.extend(blind.map(|no| format!("eyes: {no}")));
                    return Ok((Runs::Any(any), u32::from(layers), used.to_vec(), None));
                }
                // The card is not ours alone: what had room a moment ago may have none.
                Err(no) if layers > 0 && asked.layers.is_none() => {
                    why.push(format!("{layers} layers on the card: {}", no.0));
                    layers = fewer(layers);
                }
                Err(no) => return Err(no.0),
            }
        }
    }

    /// Our own graph, with the layers that have room on the card that has the most of it, how many those are, and its eyes.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn own(ggml: &'static Ggml, path: &Path, file: &File, head: &Gguf, asked: &Asked, cards: &[Card], why: &mut Vec<String>, held: &mut u64) -> Result<(Writer, u32, Option<Card>, Option<(Eyes, PathBuf)>), Unfit> {
        let card = cards.iter().max_by_key(|card| ggml.room(card).0);
        let before = card.map_or(0, |card| ggml.room(card).0);
        // The eyes first: what is left of the card is for the layers.
        let on = card.filter(|_| asked.layers != Some(0));
        let mut eyes = match &asked.eyes {
            None => None,
            Some(path) => {
                let made = Eyes::open(ggml, path, on.cloned()).or_else(|no| if on.is_some() { Eyes::open(ggml, path, None) } else { Err(no) });
                Some((made.map_err(|no| Unfit(format!("eyes: {no}")))?, path.clone()))
            }
        };
        if let (Some(card), Some(_)) = (on, eyes.as_ref().filter(|(eyes, _)| eyes.away())) {
            *held = before.saturating_sub(ggml.room(card).0);
        }
        // And room for what they work in, as much as half of their weights.
        let works = eyes.as_ref().filter(|(eyes, _)| eyes.away()).map_or(0, |(_, path)| path.metadata().map_or(0, |seen| seen.len() / 3));
        let weights = file.metadata().map_or(u64::MAX, |seen| seen.len());
        let mut layers = match (card, asked.layers) {
            (None, _) => 0,
            (_, Some(layers)) => layers,
            (Some(card), None) => fitting(head, weights, works, asked.room, ggml.room(card).0),
        };
        loop {
            let used = card.filter(|_| layers > 0).cloned();
            let made = Writer::open_on(ggml, path, used.clone().map(|card| (card, u64::from(layers)))).and_then(|writer| {
                if let Some((eyes, _)) = &eyes {
                    if writer.sizes.parts.is_none() || writer.sizes.width != eyes.sizes.out {
                        return Err(Unfit(format!("eyes: they give {} numbers, for another model than this one of {}", eyes.sizes.out, writer.sizes.width)));
                    }
                }
                if let Some(card) = &used {
                    // Room that cannot be had shows only once a text is begun.
                    let room = u64::from(asked.room).min(writer.sizes.longest) as usize;
                    let mut begun = writer.session(room, Means { threads: asked.threads, bytes: asked.bytes })?;
                    begun.read(&[0], Each::Last)?;
                    *held = before.saturating_sub(ggml.room(card).0);
                }
                Ok(writer)
            });
            match made {
                Ok(writer) => {
                    let layers = u64::from(layers).min(writer.sizes.layers + 1) as u32;
                    return Ok((writer, layers, used, eyes.take()));
                }
                Err(no) if layers > 0 && asked.layers.is_none() => {
                    why.push(format!("{layers} layers on the card: {}", no.0));
                    layers = fewer(layers);
                }
                Err(no) => return Err(no),
            }
        }
    }

    pub fn sees(&self) -> bool {
        self.sees.is_some() || matches!(&self.runs, Runs::Any(any) if any.sees())
    }

    /// One picture, cut as this model reads it: what was seen of it before, if it was among those of the last question.
    fn shown(&self, bytes: &[u8], before: &[(u32, Rc<Shown>)]) -> Result<Rc<Shown>, String> {
        let (parts, mark, what) = match (&self.sees, &self.runs) {
            (Some(sees), _) => {
                let points = Points::read(bytes, self.asked.bytes).map_err(|why| why.0)?;
                let mark = points.mark();
                if let Some((_, held)) = before.iter().find(|(_, held)| held.mark == mark) {
                    return Ok(held.clone());
                }
                let sight = sees.eyes.borrow().sight(&points).map_err(|why| why.0)?;
                let [opens, closes] = sees.around.clone().map(Part::Words);
                (vec![opens, Part::Seen { places: sight.places(), room: sight.room() }, closes], mark, What::Ours(Box::new(sight), OnceCell::new()))
            }
            (None, Runs::Any(any)) => {
                let picture = any.look(bytes).map_err(|why| why.0)?;
                (picture.parts.clone(), picture.mark.clone(), What::Theirs(picture))
            }
            (None, Runs::Own(_)) => return Err("this model sees no picture".into()),
        };
        Ok(Rc::new(Shown { parts, mark, what }))
    }

    /// The pictures of a question, in the order it names them: the words each is read as. Those of the question before
    /// are let go of.
    pub fn look(&self, pictures: &[Vec<u8>]) -> Result<Vec<Vec<u32>>, String> {
        let mut seen = self.seen.borrow_mut();
        let mut held: Vec<(u32, Rc<Shown>)> = Vec::new();
        let mut out = Vec::new();
        for bytes in pictures {
            let picture = self.shown(bytes, &seen.held)?;
            let at = seen.marks.iter().position(|mark| *mark == picture.mark).unwrap_or_else(|| {
                seen.marks.push(picture.mark.clone());
                seen.marks.len() - 1
            });
            let name = u32::try_from(at).ok().and_then(|at| at.checked_mul(PIECES)).filter(|name| *name < NAMES).ok_or("too many pictures")? + NAMES;
            if picture.parts.len() > PIECES as usize {
                return Err("a picture in too many pieces".into());
            }
            let mut words = Vec::new();
            for (part, at) in picture.parts.iter().zip(name..) {
                match part {
                    Part::Words(some) => words.extend(some),
                    Part::Seen { places, .. } => words.extend(std::iter::repeat_n(at, *places as usize)),
                }
            }
            out.push(words);
            held.push((name, picture));
        }
        seen.held = held;
        Ok(out)
    }

    /// The piece of a picture that goes by this name.
    fn piece(&self, name: u32) -> Option<(Rc<Shown>, usize)> {
        let seen = self.seen.borrow();
        let (first, picture) = seen.held.iter().find(|(first, _)| *first == name / PIECES * PIECES)?;
        Some((picture.clone(), (name - first) as usize))
    }

    /// How many of these go together: words, or the places of one piece of a picture, which is then given.
    #[allow(clippy::type_complexity)]
    fn run(&self, left: &[u32]) -> Result<(usize, Option<(Rc<Shown>, usize)>), String> {
        let Some(first) = left.first().copied().filter(|first| *first >= NAMES) else {
            return Ok((left.iter().take_while(|word| **word < NAMES).count(), None));
        };
        let (picture, part) = self.piece(first).ok_or("a picture that is not there any more")?;
        match picture.parts.get(part) {
            Some(Part::Seen { places, .. }) if left.get(..*places as usize).is_some_and(|run| run.iter().all(|word| *word == first)) => Ok((*places as usize, Some((picture, part)))),
            _ => Err("a piece of a picture that is not whole".into()),
        }
    }

    /// The place where a run of the same picture's piece starts, and where it ends, around a place in the middle of it.
    fn around(&self, words: &[u32], at: usize) -> (usize, usize) {
        let Some(name) = words.get(at).copied().filter(|name| *name >= NAMES) else { return (at, at) };
        let first = words[..at].iter().rev().take_while(|word| **word == name).count();
        let run = first + words[at..].iter().take_while(|word| **word == name).count();
        // The same piece twice in a row is two.
        let places = match self.piece(name).map(|(picture, part)| picture.parts[part].clone()) {
            Some(Part::Seen { places, .. }) => (places as usize).max(1),
            _ => run,
        };
        let into = first % places;
        if into == 0 { (at, at) } else { (at - into, at - into + places) }
    }

    /// The room these words take: a picture may take more than its places.
    pub fn takes(&self, words: &[u32]) -> usize {
        let mut more = 0;
        let mut at = 0;
        while at < words.len() {
            at += match (words[at] >= NAMES).then(|| self.piece(words[at])).flatten().map(|(picture, part)| picture.parts[part].clone()) {
                Some(Part::Seen { places, room }) => {
                    more += (room - places) as usize;
                    places as usize
                }
                _ => 1,
            };
        }
        words.len() + more
    }

    pub fn way(&self) -> Way {
        match self.runs {
            Runs::Own(_) => Way::Own,
            Runs::Any(_) => Way::Stands,
        }
    }

    /// The longest text it was made for.
    pub fn longest(&self) -> u64 {
        match &self.runs {
            Runs::Own(own) => own.sizes.longest,
            Runs::Any(any) => u64::from(any.longest),
        }
    }

    /// The words a text may have here.
    pub fn room(&self) -> u32 {
        self.asked.room.min(u32::try_from(self.longest()).unwrap_or(u32::MAX))
    }

    /// Our own vocabulary, if it is one we know.
    pub fn vocab(&self) -> Option<&Vocab> {
        match &self.words {
            Words::Own(own) => Some(own),
            Words::Any => None,
        }
    }

    /// The words of a text nobody but its author answers for: no control word is read in it.
    pub fn cut(&self, text: &str) -> Result<Vec<u32>, String> {
        match (&self.words, &self.runs) {
            (Words::Own(own), _) => Ok(own.encode(text, false, false)),
            (Words::Any, Runs::Any(any)) => any.cut(text, false, false).map_err(|why| why.0),
            (Words::Any, Runs::Own(_)) => Err("no vocabulary".into()),
        }
    }

    /// The words of a text a vector is asked for, between the marks its vocabulary puts around one.
    pub fn framed(&self, text: &str) -> Result<Vec<u32>, String> {
        match (&self.words, &self.runs) {
            (Words::Own(own), _) => Ok(own.encode(text, true, false)),
            (Words::Any, Runs::Any(any)) => any.cut(text, false, true).map_err(|why| why.0),
            (Words::Any, Runs::Own(_)) => Err("no vocabulary".into()),
        }
    }

    /// What a template made of a conversation, as words: those of the caller are never read as control words. `seen`:
    /// what stands for each picture in it, and the words it is read as.
    pub fn conversation(&self, made: &Rendered, seen: &[(String, Vec<u32>)]) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        let mut from = 0;
        let mut places: Vec<(usize, &(String, Vec<u32>))> = Vec::new();
        for one in seen {
            // In the caller's words alone, and once: a template that loses a picture would have it answered unseen.
            let mut found = made.text.match_indices(one.0.as_str()).map(|(at, _)| at);
            let (Some(at), None) = (found.next(), found.next()) else { return Err("this model's template does not take a picture there".into()) };
            places.push((at, one));
        }
        places.sort_unstable_by_key(|(at, _)| *at);
        for (at, (place, words)) in places {
            out.extend(self.said(&between(made, from, at), out.is_empty())?);
            out.extend(words);
            from = at + place.len();
        }
        if from == 0 {
            return self.said(made, true);
        }
        out.extend(self.said(&between(made, from, made.text.len()), out.is_empty())?);
        Ok(out)
    }

    fn said(&self, made: &Rendered, first: bool) -> Result<Vec<u32>, String> {
        if made.text.is_empty() {
            return Ok(Vec::new());
        }
        let any = match (&self.words, &self.runs) {
            (Words::Own(own), _) => return Ok(if first { own.conversation(made) } else { own.goes_on(made) }),
            (Words::Any, Runs::Any(any)) => any,
            (Words::Any, Runs::Own(_)) => return Err("no vocabulary".into()),
        };
        let mut out = Vec::new();
        let mut at = 0;
        for given in made.given.iter().chain([&(made.text.len()..made.text.len())]) {
            for (text, own) in [(&made.text[at..given.start], true), (&made.text[given.clone()], false)] {
                if !text.is_empty() {
                    out.extend(any.cut(text, own, first && out.is_empty()).map_err(|why| why.0)?);
                }
            }
            at = given.end;
        }
        Ok(out)
    }

    pub fn ends(&self, word: u32) -> bool {
        match (&self.words, &self.runs) {
            (Words::Own(own), _) => own.stops().contains(&word),
            (Words::Any, Runs::Any(any)) => any.ends(word),
            (Words::Any, Runs::Own(_)) => false,
        }
    }

    /// The letters of a word, and its name where it is a control word: one of the two is empty.
    fn letters(&self, word: u32) -> (Vec<u8>, Vec<u8>) {
        let (plain, whole) = match (&self.words, &self.runs) {
            (Words::Own(own), _) => (own.piece(word, false).into_owned(), own.piece(word, true).into_owned()),
            (Words::Any, Runs::Any(any)) => (any.letters(word, false), any.letters(word, true)),
            (Words::Any, Runs::Own(_)) => Default::default(),
        };
        if plain.is_empty() { (plain, whole) } else { (plain, Vec::new()) }
    }

    /// A word as `flat` writes it.
    pub fn flat(&self, word: u32) -> String {
        let (plain, name) = self.letters(word);
        if name.is_empty() { String::from_utf8_lossy(&plain).replace('\0', "") } else { marked(&String::from_utf8_lossy(&name)) }
    }

    /// A text of the program's own as this model writes it: where it is a control word, and where it is letters.
    pub fn spell(&self, text: &str) -> Result<Vec<Bit>, String> {
        let words = match (&self.words, &self.runs) {
            (Words::Own(own), _) => own.encode(text, false, true),
            (Words::Any, Runs::Any(any)) => any.cut(text, true, false).map_err(|why| why.0)?,
            (Words::Any, Runs::Own(_)) => return Err("no vocabulary".into()),
        };
        let mut out = Vec::new();
        let mut held = Vec::new();
        let flush = |held: &mut Vec<u8>, out: &mut Vec<Bit>| {
            if !held.is_empty() {
                out.push(Bit::Letters(String::from_utf8_lossy(&std::mem::take(held)).into_owned()));
            }
        };
        for word in words {
            let (plain, name) = self.letters(word);
            held.extend(plain);
            if !name.is_empty() {
                flush(&mut held, &mut out);
                out.push(Bit::Word(word, String::from_utf8_lossy(&name).into_owned()));
            }
        }
        flush(&mut held, &mut out);
        let said: String = out.iter().map(|bit| match bit { Bit::Letters(text) | Bit::Word(_, text) => text.as_str() }).collect();
        // Some vocabularies open a text with a space of their own.
        match (&mut out[..], said.strip_prefix(' ') == Some(text)) {
            _ if said == text => {}
            ([Bit::Letters(first), ..], true) => {
                first.remove(0);
            }
            _ => return Err("a text this model's words cannot spell".into()),
        }
        Ok(out)
    }

    /// The letters of every word, to try them all against a rule.
    pub fn alphabet(&self) -> Alphabet {
        let count = match (&self.words, &self.runs) {
            (Words::Own(own), _) => own.len(),
            (Words::Any, Runs::Any(any)) => any.words as usize,
            (Words::Any, Runs::Own(_)) => 0,
        };
        let mut all = Alphabet { letters: Vec::new(), ends: Vec::with_capacity(count), control: Vec::with_capacity(count) };
        for word in 0..count as u32 {
            let (plain, name) = self.letters(word);
            all.letters.extend(plain);
            all.ends.push(all.letters.len());
            all.control.push(!name.is_empty());
        }
        all
    }

    /// Put a word in what goes out: its letters, or its name where it is a control word.
    pub fn say(&self, word: u32, flow: &mut Flow) -> Vec<Piece> {
        let (plain, name) = self.letters(word);
        if !name.is_empty() {
            return flow.mark(&String::from_utf8_lossy(&name));
        }
        flow.letters(&plain).into_iter().collect()
    }

    pub fn session(&self) -> Result<Box<dyn Reads + '_>, String> {
        let Asked { threads, bytes, .. } = self.asked;
        match &self.runs {
            Runs::Own(own) => {
                let session = own.session(self.room() as usize, Means { threads, bytes }).map_err(|why| why.0)?;
                Ok(Box::new(Own { session, words: Vec::new(), ahead: 0, model: self }))
            }
            Runs::Any(any) => Ok(Box::new(Stands { session: any.session(self.room(), threads).map_err(|why| why.0)?, back: !any.sums_up, model: self })),
        }
    }

    /// The most bytes of readings that may be kept aside, where the longest text is held too.
    pub fn aside(&self) -> usize {
        aside(self.asked.bytes, match &self.runs {
            Runs::Own(own) => own.keeps_here(self.room() as usize),
            // The library says it of the words it holds alone: this is by the file's own numbers.
            Runs::Any(_) => self.text,
        })
    }

    /// One vector for this text.
    pub fn vector(&self, words: &[u32]) -> Result<Vec<f32>, String> {
        match &self.runs {
            Runs::Own(_) => Err("a model that writes gives no vector".into()),
            Runs::Any(any) => any.vector(words, self.asked.threads).map_err(|why| why.0),
        }
    }
}

/// The letters of every word of a model.
pub struct Alphabet {
    letters: Vec<u8>,
    ends: Vec<usize>,
    control: Vec<bool>,
}

impl Alphabet {
    fn of(&self, word: u32) -> Option<&[u8]> {
        let at = word as usize;
        let end = *self.ends.get(at)?;
        Some(&self.letters[at.checked_sub(1).map_or(0, |before| self.ends[before])..end])
    }

    /// Whether a word may come next. One without letters or name never does: nothing would come of it.
    pub fn may(&self, walk: &mut Walk, word: u32) -> bool {
        match self.of(word) {
            Some(_) if self.control[word as usize] => walk.may_word(word),
            Some(letters) => !letters.is_empty() && walk.may(letters),
            None => false,
        }
    }

    pub fn step(&self, walk: &mut Walk, word: u32) -> bool {
        match self.of(word) {
            Some(_) if self.control[word as usize] => walk.step_word(word),
            Some(letters) => walk.step(letters),
            None => false,
        }
    }
}

struct Own<'m> {
    session: OwnSession<'m>,
    /// What was read: words, and names of pieces of pictures, one for each place they take.
    words: Vec<u32>,
    /// How many of them were read ahead, and may not stay.
    ahead: usize,
    model: &'m Model,
}

impl Own<'_> {
    /// What our eyes make of a picture goes where words do.
    fn see(&mut self, picture: &Shown) -> Result<(), String> {
        let (What::Ours(sight, made), Some(sees)) = (&picture.what, &self.model.sees) else { return Err("a picture for other eyes".into()) };
        let vectors = match made.get() {
            Some(vectors) => vectors,
            None => {
                let Asked { threads, bytes, .. } = self.model.asked;
                let vectors = sees.look(sight, Means { threads, bytes }).map_err(|why| why.0)?;
                made.get_or_init(|| vectors)
            }
        };
        self.session.see(vectors, sight.wide as usize).map_err(|why| why.0)
    }
}

impl Reads for Own<'_> {
    fn words(&self) -> &[u32] {
        &self.words
    }
    fn goes_back(&self) -> bool {
        self.session.goes_back()
    }
    fn keep(&mut self, words: usize) -> usize {
        let words = words.min(self.words.len());
        // A picture takes more room than places, and what is held is counted by the room.
        let room = self.model.takes(&self.words[..words]);
        let kept = self.session.keep(room);
        self.words.truncate(if kept == room { words } else { 0 });
        if kept != room {
            self.session.keep(0);
        }
        self.words.len()
    }
    fn read(&mut self, words: &[u32]) -> Result<Vec<f32>, String> {
        let mut made = Vec::new();
        let mut left = words;
        while !left.is_empty() {
            let done = self.model.run(left).and_then(|(count, picture)| {
                made = match picture {
                    Some((picture, _)) => self.see(&picture).map(|()| Vec::new())?,
                    None => self.session.read(&left[..count], Each::Last).map_err(|why| why.0)?,
                };
                Ok(count)
            });
            match done {
                Ok(count) => {
                    self.words.extend(&left[..count]);
                    left = &left[count..];
                }
                Err(why) => {
                    // It may have had to forget them all.
                    if self.session.is_empty() {
                        self.words.clear();
                    }
                    return Err(why);
                }
            }
        }
        Ok(made)
    }
    fn whole(&self, words: &[u32], at: usize) -> (usize, usize) {
        self.model.around(words, at)
    }
    fn ahead(&mut self, words: &[u32]) -> Result<Option<Vec<f32>>, String> {
        let made = self.session.ahead(words).map_err(|why| why.0)?;
        if made.is_some() {
            self.words.extend(words);
            self.ahead = words.len();
        }
        Ok(made)
    }
    fn stay(&mut self, words: usize) -> Result<(), String> {
        self.words.truncate(self.words.len() - self.ahead.saturating_sub(words));
        self.ahead = 0;
        self.session.stay(words).map_err(|why| why.0)
    }
    fn weighs(&self) -> u64 {
        match &self.model.runs {
            Runs::Own(own) => own.keeps(self.session.len()),
            // Theirs is never held here.
            Runs::Any(_) => 0,
        }
    }
    fn save(&mut self) -> Result<Vec<u8>, String> {
        self.session.save().map_err(|why| why.0)
    }
    fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), String> {
        let made = self.session.restore_at(bytes, self.model.takes(words), words.len()).map_err(|why| why.0);
        self.words = if made.is_ok() { words.to_vec() } else { Vec::new() };
        made
    }
}

struct Stands<'m> {
    session: AnySession<'m>,
    back: bool,
    model: &'m Model,
}

impl Reads for Stands<'_> {
    fn words(&self) -> &[u32] {
        self.session.words()
    }
    fn goes_back(&self) -> bool {
        self.back
    }
    fn keep(&mut self, words: usize) -> usize {
        self.session.keep(words)
    }
    fn read(&mut self, words: &[u32]) -> Result<Vec<f32>, String> {
        let mut made = Vec::new();
        let mut left = words;
        while let Some(first) = left.first().copied() {
            let (count, picture) = self.model.run(left)?;
            made = match &picture {
                Some((picture, part)) => {
                    let What::Theirs(seen) = &picture.what else { return Err("a picture for other eyes".into()) };
                    self.session.see(seen, *part, first).map_err(|why| why.0)?;
                    Vec::new()
                }
                None => self.session.read(&left[..count], Want::Last).map_err(|why| why.0)?,
            };
            left = &left[count..];
        }
        Ok(made)
    }
    fn whole(&self, words: &[u32], at: usize) -> (usize, usize) {
        self.model.around(words, at)
    }
    fn weighs(&self) -> u64 {
        self.session.weighs()
    }
    fn save(&mut self) -> Result<Vec<u8>, String> {
        self.session.save().map_err(|why| why.0)
    }
    fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), String> {
        self.session.restore(bytes, words).map_err(|why| why.0)
    }
}
