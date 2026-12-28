//! Words guessed ahead: when the last words written were already said, what followed them then may well follow now.
//!
//! The model reads the guess at once with the word before it, and says of each place what it awaits there: words are
//! chosen from that one by one, as they would be without any guess, and the first that is not the one guessed ends it.
//! What is written is the model's own choice, never the guess's. Words read together give the numbers they give one by one
//! but for their last bits: where two words are as good as equal, the choice may fall on the other one, so who wants the
//! same text each time asks for no guess. Whether it is worth it is measured as it goes, on this
//! machine and this model: where words come no faster with guesses, none is made for a while.
use std::collections::HashMap;

/// How many words must be the same before what followed them is guessed.
const ALIKE: usize = 3;
/// The fewest and the most that are guessed at once.
const FEW: usize = 4;
const MOST: usize = 48;
/// How many words go alone, and how many guesses are timed, before one is compared with the other.
const TIMED: u32 = 4;
/// How many words go without a guess after they were found slower; twice as many each time it is found again.
const REST: u64 = 64;

/// A mean that forgets: seconds, and the words that came of them.
#[derive(Clone, Copy, Debug, Default)]
struct Pace {
    seconds: f64,
    words: f64,
    count: u32,
}

impl Pace {
    fn add(&mut self, seconds: f64, words: f64) {
        (self.seconds, self.words) = (self.seconds * 0.8 + seconds, self.words * 0.8 + words);
        self.count = self.count.saturating_add(1);
    }
    fn each(&self) -> f64 {
        self.seconds / self.words.max(f64::MIN_POSITIVE)
    }
}

#[derive(Debug)]
pub struct Ahead {
    /// Where the word after some words is, the last time these were said.
    after: HashMap<[u32; ALIKE], usize>,
    /// How many of the words were gone through.
    known: usize,
    many: usize,
    alone: Pace,
    guessed: Pace,
    rests: u64,
    rest: u64,
    /// Guess whatever it takes, never minding the time nor what failed.
    pub always: bool,
}

impl Default for Ahead {
    fn default() -> Ahead {
        Ahead { after: HashMap::new(), known: 0, many: 2 * FEW, alone: Pace::default(), guessed: Pace::default(), rests: 0, rest: REST, always: false }
    }
}

impl Ahead {
    /// The words are another text's from here on; the paces stay, they are the machine's.
    pub fn forget(&mut self) {
        self.after.clear();
        self.known = 0;
    }

    /// What may well follow `said`, no more than `most` words, none that is `beyond` or past it.
    pub fn guess(&mut self, said: &[u32], most: usize, beyond: u32) -> Vec<u32> {
        // Each place is entered once a word follows it: the end of the text is never found as its own past.
        for end in self.known.max(ALIKE)..said.len() {
            if let Ok(key) = <[u32; ALIKE]>::try_from(&said[end - ALIKE..end]) {
                self.after.insert(key, end);
            }
        }
        self.known = said.len();
        if self.rests > 0 && !self.always {
            self.rests -= 1;
            return Vec::new();
        }
        let from = said.len().checked_sub(ALIKE).and_then(|from| <[u32; ALIKE]>::try_from(&said[from..]).ok()).and_then(|key| self.after.get(&key));
        let Some(from) = from else { return Vec::new() };
        let many = self.many.min(most);
        if many < FEW {
            return Vec::new();
        }
        said[*from..].iter().take(many).take_while(|word| **word < beyond).copied().collect()
    }

    /// A guess could not be read: the next ones wait as if it had been slower.
    pub fn failed(&mut self) {
        self.many = FEW;
        (self.rests, self.rest) = (self.rest, (2 * self.rest).min(64 * REST));
    }

    /// How long a word that was read alone took.
    pub fn alone(&mut self, seconds: f64) {
        self.alone.add(seconds, 1.0);
    }

    /// How long a guess took, from its reading to its end, how many words it was of and how many came of it: those of it
    /// that were right, and the one that was read before them.
    pub fn guessed(&mut self, seconds: f64, of: usize, came: usize) {
        self.guessed.add(seconds, came as f64);
        self.many = if came > of { (2 * self.many).min(MOST) } else if 2 * came < of { (self.many / 2).max(FEW) } else { self.many };
        if self.alone.count >= TIMED && self.guessed.count >= TIMED {
            if self.guessed.each() > self.alone.each() {
                (self.rests, self.rest) = (self.rest, (2 * self.rest).min(64 * REST));
                self.guessed = Pace::default();
            } else {
                self.rest = REST;
            }
        }
    }
}
