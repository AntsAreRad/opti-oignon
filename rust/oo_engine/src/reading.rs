//! What a model has read, kept for the next question.
//!
//! Reading is what a long conversation costs. A question that starts as the last one did goes on from there. A family
//! that keeps a summary of what it read cannot go back to the middle of it: its state is saved where the next question
//! is likely to start from, and taken up again: where the last message begins, for what is looked up for a question is laid
//! in it and not repeated, and where it ends, for one laid with nothing. A long text left for another, which any family
//! does when a second conversation, a title or a search's question comes in between, is saved whole before it is forgotten.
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
    /// The bytes a save would take, or more; zero where nobody knows.
    fn weighs(&self) -> u64 {
        0
    }
    fn save(&mut self) -> Result<Vec<u8>, String>;
    fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), String>;
}

struct Saved {
    words: Vec<u32>,
    bytes: Vec<u8>,
    used: u64,
    /// Where a last message begins: every later question of the conversation starts with these words.
    sure: bool,
}

/// The most bytes of readings to keep aside, of the `granted` that may be written to, beside a text that takes `text`: half
/// of what is left, for a reading writes too, and 4 GB.
pub fn aside(granted: u64, text: u64) -> usize {
    usize::try_from((granted.saturating_sub(text) / 2).min(4 << 30)).unwrap_or(0)
}

/// How many words are read before one is asked whether to go on.
const PIECE: usize = 512;
/// How far past what is saved a question must part from the last one for that place to be saved too.
const APART: usize = 24;
/// The last texts a new one is held against, to find where it parts from one of its kind: two or three kinds of question
/// come in turn.
const LAST: usize = 6;
/// How many words that no save holds make a text worth saving when another one takes its place.
const LEFT: usize = 1024;

pub struct Reading<R> {
    reads: R,
    saved: Vec<Saved>,
    /// The most bytes that may be saved.
    room: usize,
    /// What the model says of itself, until it is seen not to be so.
    goes_back: bool,
    /// Where the question being read parts from what was held, past what is saved of it: the next one may part there too.
    parted: usize,
    /// See `LEFT`.
    pub left: usize,
    /// Where the last message of the text about to be read begins, told before each `reach` (0: not said).
    pub begins: usize,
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
        Reading { goes_back: reads.goes_back(), reads, saved: Vec::new(), room, parted: 0, left: LEFT, begins: 0, last: Vec::new(), clock: 0, guess: None, ahead: Ahead::default(), spared: 0 }
    }

    pub fn words(&self) -> &[u32] {
        self.reads.words()
    }

    /// Whether it goes back to the middle of what it read, as far as is known: it has no use for `begins` then.
    pub fn goes_back(&self) -> bool {
        self.goes_back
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
        let begins = std::mem::take(&mut self.begins);
        let held = self.go_back(words, most);
        if self.last.len() == LAST {
            self.last.remove(0);
        }
        self.last.push(words.to_vec());
        // Two places a few words apart are one: the first, which the next question keeps whatever it is laid with.
        let begins = if begins < held + APART && begins != held { 0 } else { begins };
        let turn = if begins > 0 && (begins..begins + APART).contains(&turn) { 0 } else { turn };
        let mut marks: Vec<usize> = [begins, self.parted, turn].into_iter().map(|mark| self.reads.whole(words, mark.min(words.len())).0).filter(|mark| (held + 1..=most).contains(mark)).collect();
        marks.sort_unstable();
        marks.dedup();
        for mark in marks {
            if self.pieces(words, mark, go)?.is_none() {
                return Ok(None);
            }
            self.hold(mark == begins);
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

    /// How much of a text that is held in whole can be taken up for these words: up to where they part, where one can go
    /// back to it; else all of it or nothing.
    fn serves(&self, held: &[u32], words: &[u32], most: usize) -> usize {
        let alike = self.reads.whole(words, shared(held, words).min(most)).0;
        if self.goes_back || alike == held.len() { alike } else { 0 }
    }

    fn go_back(&mut self, words: &[u32], most: usize) -> usize {
        let same = self.reads.whole(words, shared(self.reads.words(), words).min(most)).0;
        let all = self.reads.words().len();
        self.parted = 0;
        if same == all {
            return same;
        }
        let best = (0..self.saved.len()).map(|at| (self.serves(&self.saved[at].words, words, most), at)).max().filter(|(far, _)| *far > 0);
        let far = best.map_or(0, |(far, _)| far);
        // A save is worth a few dozen words read, and parts the reading in two: a word or two alike is no place to save.
        let alike = self.last.iter().map(|one| shared(one, words)).max().unwrap_or(0).min(most).max(same);
        if alike >= far + APART {
            self.parted = alike;
        }
        if self.goes_back && same >= far {
            self.leave(same, None);
            if self.reads.keep(same) == same {
                return same;
            }
            self.goes_back = false;
            self.reads.keep(0);
            return 0;
        }
        let Some((_, at)) = best else {
            self.leave(0, None);
            self.reads.keep(0);
            return 0;
        };
        self.clock += 1;
        let mut taken = self.saved.remove(at);
        taken.used = self.clock;
        self.leave(0, Some(&taken));
        if self.reads.restore(&taken.bytes, &taken.words).is_err() {
            self.reads.keep(0);
            return 0;
        }
        let whole = taken.words.len();
        self.saved.push(taken);
        if far < whole && self.reads.keep(far) != far {
            self.goes_back = false;
            self.reads.keep(0);
            return 0;
        }
        far
    }

    /// Another text takes the place of the one held, of which the first words stay: it is saved whole where that, and what
    /// is saved already, `taken` for the new one among it, would leave much of it to read again.
    fn leave(&mut self, stay: usize, taken: Option<&Saved>) {
        let words = self.reads.words();
        let held = self.saved.iter().chain(taken).map(|saved| self.serves(&saved.words, words, words.len())).max().unwrap_or(0);
        if words.len() - held.max(stay) >= self.left {
            self.store(taken.map_or(0, |taken| taken.bytes.len()), false);
        }
    }

    /// Save what is held, for a family that cannot go back to it.
    fn hold(&mut self, sure: bool) {
        if !self.goes_back {
            self.store(0, sure);
        }
    }

    /// Save what is held, where `beside` bytes are held besides; `sure` where a last message begins there. A save that fails
    /// costs a reading later, no more.
    fn store(&mut self, beside: usize, sure: bool) {
        let words = self.reads.words();
        let room = self.room.saturating_sub(beside);
        if words.is_empty() || self.reads.weighs() > room as u64 {
            return;
        }
        self.clock += 1;
        if let Some(saved) = self.saved.iter_mut().find(|saved| saved.words == words) {
            (saved.used, saved.sure) = (self.clock, saved.sure || sure);
            return;
        }
        let words = words.to_vec();
        // Where one can go back, a text holds all that it begins with.
        if self.goes_back {
            self.saved.retain(|saved| !words.starts_with(&saved.words));
        }
        // Room is made before there are two of them in memory, where it is known how much.
        if !self.fit(room.saturating_sub(self.reads.weighs() as usize), &words, sure) {
            return;
        }
        let Ok(bytes) = self.reads.save() else { return };
        if bytes.len() > room {
            return;
        }
        if self.fit(room - bytes.len(), &words, sure) {
            self.saved.push(Saved { words, bytes, used: self.clock, sure });
        }
    }

    /// Forget until so many bytes are left at most, to save `words`: first what a longer one goes on from and mostly is, then
    /// the least used. Where a last message begins, only another such place is a longer one: whether the next question goes
    /// on from the others is not known. It was used when one that starts with it was, and the last of them is not forgotten
    /// for one that is mostly the same: then nothing is, and no is the answer.
    fn fit(&mut self, most: usize, words: &[u32], sure: bool) -> bool {
        let from = |held: &[u32], longer: &[u32]| longer.len() > held.len() && longer.len() / 2 < held.len() && longer.starts_with(held);
        let place = self.saved.iter().filter(|saved| !sure && saved.sure && from(&saved.words, words)).max_by_key(|saved| saved.words.len());
        let (stays, its) = place.map_or((0, 0), |place| (place.words.len(), place.bytes.len()));
        if its > most {
            return false;
        }
        while self.saved() > most {
            let goes_on = |held: &Saved| (sure || !held.sure) && from(&held.words, words)
                || self.saved.iter().any(|saved| (saved.sure || !held.sure) && from(&held.words, &saved.words));
            let used = |held: &Saved| self.saved.iter().filter(|saved| held.sure && saved.words.starts_with(&held.words)).map(|saved| saved.used).fold(held.used, u64::max);
            let first = self.saved.iter().enumerate().filter(|(_, saved)| !(saved.sure && saved.words.len() == stays && words.starts_with(&saved.words)))
                .min_by_key(|(_, saved)| (!goes_on(saved), used(saved), saved.sure)).map(|(at, _)| at);
            let Some(first) = first else { return false };
            self.saved.remove(first);
        }
        true
    }
}
