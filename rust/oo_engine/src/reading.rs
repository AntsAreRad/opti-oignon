//! What a model has read, kept for the next question.
//!
//! Reading is what a long conversation costs. A question that starts as the last one did goes on from there. A family
//! that keeps a summary of what it read cannot go back to the middle of it: its state is saved where the next question
//! is likely to start from, and taken up again.
use std::time::Instant;

use crate::ahead::Ahead;

/// A text being read by a model, whichever way it is run.
pub trait Reads {
    fn words(&self) -> &[u32];
    /// Whether it can go back to the middle of what it read: one that keeps a summary cannot.
    fn goes_back(&self) -> bool;
    /// Where what cannot be cut starts and ends around this place: it is itself, but in the middle of a picture.
    fn whole(&self, _words: &[u32], at: usize) -> (usize, usize) {
        (at, at)
    }
    /// Forget all but the first words; how many are still held, which may be none.
    fn keep(&mut self, words: usize) -> usize;
    /// Read these after the others: how much each word is awaited next.
    fn read(&mut self, words: &[u32]) -> Result<Vec<f32>, String>;
    /// Read words that may not be what comes next: how much each word is awaited after each of them, one after the other.
    /// None if it cannot, and then nothing was read. `stay` says how many were right before anything else is asked.
    fn ahead(&mut self, _words: &[u32]) -> Result<Option<Vec<f32>>, String> {
        Ok(None)
    }
    fn stay(&mut self, _words: usize) -> Result<(), String> {
        Ok(())
    }
    fn save(&mut self) -> Result<Vec<u8>, String>;
    fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), String>;
}

struct Saved {
    words: Vec<u32>,
    bytes: Vec<u8>,
    used: u64,
}

/// How many words are read before one is asked whether to go on.
const PIECE: usize = 512;
/// How far past what is saved a question must part from the last one for that place to be saved too.
const APART: usize = 24;
/// The last texts a new one is held against, to find where it parts from one of its kind: two or three kinds of question
/// come in turn.
const LAST: usize = 6;

pub struct Reading<R> {
    reads: R,
    saved: Vec<Saved>,
    /// The most bytes that may be saved.
    room: usize,
    /// What the model says of itself, until it is seen not to be so.
    goes_back: bool,
    /// Where the question being read parts from what was held, past what is saved of it: the next one may part there too.
    parted: usize,
    /// The last texts read, the latest at the end.
    last: Vec<Vec<u32>>,
    clock: u64,
    guess: Option<Guess>,
    pub ahead: Ahead,
    /// How many words were not read alone, since the last question.
    pub spared: u64,
}

/// Words read ahead, the first of them known: how many were right so far, and what is awaited after each.
struct Guess {
    words: Vec<u32>,
    right: usize,
    awaited: Vec<f32>,
    began: Instant,
}

/// What a question cost.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cost {
    pub words: usize,
    /// Of them, those that were not read again.
    pub held: usize,
    pub seconds: f64,
}

fn shared(one: &[u32], two: &[u32]) -> usize {
    one.iter().zip(two).take_while(|(one, two)| one == two).count()
}

impl<R: Reads> Reading<R> {
    pub fn new(reads: R, room: usize) -> Reading<R> {
        Reading { goes_back: reads.goes_back(), reads, saved: Vec::new(), room, parted: 0, last: Vec::new(), clock: 0, guess: None, ahead: Ahead::default(), spared: 0 }
    }

    pub fn words(&self) -> &[u32] {
        self.reads.words()
    }

    /// The bytes saved.
    pub fn saved(&self) -> usize {
        self.saved.iter().map(|saved| saved.bytes.len()).sum()
    }

    /// Read `words`, whatever was held before; `turn` is where the question ends and the answer is opened, which the
    /// next question keeps (0: none goes on from there). How much each word is awaited after them. `go` is asked between two pieces of a long text,
    /// with how much is read: none is given if it says no, and what was read stays.
    pub fn reach(&mut self, words: &[u32], turn: usize, go: &mut dyn FnMut(usize) -> bool) -> Result<Option<(Vec<f32>, Cost)>, String> {
        // The last word is always read: what comes after it is not kept.
        let Some(most) = words.len().checked_sub(1) else { return Err("nothing to read".into()) };
        let began = Instant::now();
        self.settled()?;
        self.ahead.forget();
        self.spared = 0;
        let held = self.go_back(words, most);
        if self.last.len() == LAST {
            self.last.remove(0);
        }
        self.last.push(words.to_vec());
        let mut marks: Vec<usize> = [self.parted, turn].into_iter().map(|mark| self.reads.whole(words, mark.min(words.len())).0).filter(|mark| (held + 1..=most).contains(mark)).collect();
        marks.sort_unstable();
        marks.dedup();
        for mark in marks {
            if self.pieces(words, mark, go)?.is_none() {
                return Ok(None);
            }
            self.hold();
        }
        let awaited = self.pieces(words, words.len(), go)?;
        Ok(awaited.map(|awaited| (awaited, Cost { words: words.len(), held, seconds: began.elapsed().as_secs_f64() })))
    }

    /// Read on up to there, a piece at a time.
    fn pieces(&mut self, words: &[u32], upto: usize, go: &mut dyn FnMut(usize) -> bool) -> Result<Option<Vec<f32>>, String> {
        loop {
            let from = self.reads.words().len();
            // A picture is read whole.
            let next = upto.min(from + PIECE);
            let (starts, ends) = self.reads.whole(words, next);
            let next = if starts > from { starts } else { ends };
            let awaited = self.reads.read(&words[from..next])?;
            if next == upto {
                return Ok(Some(awaited));
            }
            if !go(next) {
                return Ok(None);
            }
        }
    }

    /// One more word, the one that was chosen: the last of `said`. No more than `most` are guessed after it, none of them
    /// `beyond` or past it.
    pub fn next(&mut self, said: &[u32], most: usize, beyond: u32) -> Result<Vec<f32>, String> {
        let Some(word) = said.last() else { return Err("no word to read".into()) };
        if let Some(guess) = &mut self.guess {
            if guess.words.get(guess.right) == Some(word) {
                guess.right += 1;
                self.spared += 1;
                let each = guess.awaited.len() / guess.words.len();
                return Ok(guess.awaited[(guess.right - 1) * each..guess.right * each].to_vec());
            }
            self.settle()?;
        }
        let began = Instant::now();
        let mut words = self.ahead.guess(said, most, beyond);
        if !words.is_empty() {
            words.insert(0, *word);
            if let Some(awaited) = self.reads.ahead(&words)? {
                let first = awaited[..awaited.len() / words.len()].to_vec();
                self.guess = Some(Guess { words, right: 1, awaited, began });
                return Ok(first);
            }
            self.ahead.failed();
        }
        let awaited = self.reads.read(&[*word])?;
        self.ahead.alone(began.elapsed().as_secs_f64());
        Ok(awaited)
    }

    /// What was guessed and not written was never read: told once no word follows, and when another than the guess does.
    pub fn settle(&mut self) -> Result<(), String> {
        if let Some(guess) = self.settled()? {
            self.ahead.guessed(guess.began.elapsed().as_secs_f64(), guess.words.len() - 1, guess.right);
        }
        Ok(())
    }

    fn settled(&mut self) -> Result<Option<Guess>, String> {
        let guess = self.guess.take();
        if let Some(guess) = &guess {
            self.reads.stay(guess.right)?;
        }
        Ok(guess)
    }

    fn go_back(&mut self, words: &[u32], most: usize) -> usize {
        let same = self.reads.whole(words, shared(self.reads.words(), words).min(most)).0;
        let all = self.reads.words().len();
        self.parted = 0;
        if same == all {
            return same;
        }
        let best = (0..self.saved.len()).filter(|at| self.saved[*at].words.len() <= most && words.starts_with(&self.saved[*at].words))
            .max_by_key(|at| self.saved[*at].words.len());
        let far = best.map_or(0, |at| self.saved[at].words.len());
        // A save is worth a few dozen words read, and parts the reading in two: a word or two alike is no place to save.
        let alike = self.last.iter().map(|one| shared(one, words)).max().unwrap_or(0).min(most).max(same);
        if alike >= far + APART {
            self.parted = alike;
        }
        if self.goes_back && same >= far {
            if self.reads.keep(same) == same {
                return same;
            }
            self.goes_back = false;
        }
        let Some(at) = best else {
            self.reads.keep(0);
            return 0;
        };
        self.clock += 1;
        self.saved[at].used = self.clock;
        let Saved { words, bytes, .. } = &self.saved[at];
        match self.reads.restore(bytes, words) {
            Ok(()) => far,
            Err(_) => {
                self.saved.remove(at);
                self.reads.keep(0);
                0
            }
        }
    }

    /// Save what is held, for a family that cannot go back to it. A save that fails costs a reading later, no more.
    fn hold(&mut self) {
        let words = self.reads.words();
        if self.goes_back || words.is_empty() {
            return;
        }
        self.clock += 1;
        if let Some(saved) = self.saved.iter_mut().find(|saved| saved.words == words) {
            saved.used = self.clock;
            return;
        }
        let words = words.to_vec();
        let Ok(bytes) = self.reads.save() else { return };
        if bytes.len() > self.room {
            return;
        }
        while self.saved() + bytes.len() > self.room {
            let Some(oldest) = (0..self.saved.len()).min_by_key(|at| self.saved[*at].used) else { return };
            self.saved.remove(oldest);
        }
        self.saved.push(Saved { words, bytes, used: self.clock });
    }
}
