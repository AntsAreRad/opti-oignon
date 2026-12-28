//! Which word comes next, given how much each is awaited.
//!
//! In the order llama.cpp and Ollama have made usual, so that a model's own settings mean here what they mean there:
//! what was said already weighs less, then the best few, then those that make up most of the chances, then those near
//! enough to the best, then warmth, then a draw.
use std::collections::HashMap;

/// How a word is chosen. As it stands by default: the most awaited one, always.
#[derive(Clone, Debug, PartialEq)]
pub struct Taste {
    /// Zero or less: no draw, the best one.
    pub warmth: f32,
    /// None if zero.
    pub best: usize,
    pub most: f32,
    pub near: f32,
    pub repeat: f32,
    pub present: f32,
    pub often: f32,
    /// How many of the last words weigh less.
    pub looks: usize,
    pub seed: u64,
}

impl Default for Taste {
    fn default() -> Taste {
        Taste { warmth: 0.0, best: 0, most: 1.0, near: 0.0, repeat: 1.0, present: 0.0, often: 0.0, looks: 64, seed: 0 }
    }
}

/// A word chosen, and how sure the model itself was of it, whatever the settings did after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Picked {
    pub word: u32,
    pub sure: f32,
}

/// How many words are tried against what may be said before all the others are.
const FIRST: usize = 512;
/// How many times less likely than the best a word is, as a power of e, when it is as good as never drawn: all the
/// words of a vocabulary together, that far, weigh less than what a number here can tell.
const NEVER: f32 = 32.0;

/// See `chances`: one and a half times the first number from which only whole ones are written.
const LARGE: f32 = 12_582_912.0;

/// The most of these numbers, those that are none left out.
fn top(numbers: &[f32]) -> f32 {
    let most = |held: f32, one: f32| if one > held && one < f32::INFINITY { one } else { held };
    let mut lanes = [f32::NEG_INFINITY; 16];
    let chunks = numbers.chunks_exact(16);
    let left = chunks.remainder().iter().copied().fold(f32::NEG_INFINITY, most);
    chunks.for_each(|chunk| lanes.iter_mut().zip(chunk).for_each(|(held, one)| *held = most(*held, *one)));
    lanes.into_iter().fold(left, most)
}

/// The sum of e to the power of how far each is below `top`, to a few parts in a million: a whole vocabulary is gone
/// through at each word, and the machine does several at once only of what has no call and no fork.
fn chances(numbers: &[f32], top: f32) -> f64 {
    let one = |number: f32| -> f32 {
        let far = number - top;
        let kept = if far > -80.0 && far <= 0.0 { 1.0 } else { 0.0 };
        let far = if far > -80.0 { far } else { -80.0 };
        let far = if far < 0.0 { far } else { 0.0 };
        // A whole power of two, and what is left of it: less than half of one, where a short sum is enough.
        // Added to a number this large, one keeps only what is whole of it, in its last bits.
        let held = far * std::f32::consts::LOG2_E + LARGE;
        let rest = far - (held - LARGE) * std::f32::consts::LN_2;
        let sum = 1.0 + rest * (1.0 + rest * (0.5 + rest * (1.0 / 6.0 + rest * (1.0 / 24.0 + rest * (1.0 / 120.0 + rest / 720.0)))));
        sum * f32::from_bits(held.to_bits().wrapping_add(127) << 23) * kept
    };
    numbers.chunks(1024).map(|part| {
        let mut lanes = [0f32; 16];
        let chunks = part.chunks_exact(16);
        let left: f32 = chunks.remainder().iter().map(|number| one(*number)).sum();
        chunks.for_each(|chunk| lanes.iter_mut().zip(chunk).for_each(|(held, number)| *held += one(*number)));
        f64::from(left) + lanes.iter().map(|lane| f64::from(*lane)).sum::<f64>()
    }).sum()
}

pub struct Picker {
    taste: Taste,
    state: u64,
    /// How much each word is awaited once what was said weighs less: kept from one word to the next for its room.
    room: Vec<f32>,
}

impl Picker {
    /// Settings that make no sense are brought back to ones that do: they often come from a model's file.
    pub fn new(mut taste: Taste) -> Picker {
        let sane = |number: f32, low: f32, high: f32, usual: f32| if number.is_finite() { number.clamp(low, high) } else { usual };
        taste.warmth = sane(taste.warmth, 0.0, 100.0, 0.0);
        taste.most = sane(taste.most, 0.0, 1.0, 1.0);
        taste.near = sane(taste.near, 0.0, 1.0, 0.0);
        taste.repeat = sane(taste.repeat, 0.01, 100.0, 1.0);
        taste.present = sane(taste.present, -100.0, 100.0, 0.0);
        taste.often = sane(taste.often, -100.0, 100.0, 0.0);
        Picker { state: taste.seed, taste, room: Vec::new() }
    }

    /// A number from zero to one, one left out (splitmix64).
    fn chance(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The next word, among those `may` lets by. None if there is none, or if the numbers are no numbers.
    pub fn pick(&mut self, awaited: &[f32], before: &[u32], may: Option<&mut dyn FnMut(u32) -> bool>) -> Option<Picked> {
        let top = top(awaited);
        if !top.is_finite() {
            return None;
        }
        let whole = chances(awaited, top);
        let sure = |word: u32| (f64::from(awaited[word as usize] - top).exp() / whole) as f32;
        let mut room = std::mem::take(&mut self.room);
        room.clear();
        room.extend_from_slice(awaited);
        self.weigh(&mut room, before);
        // Where all may be said, only those that a draw could give are looked at.
        let least = match may {
            Some(_) => f32::NEG_INFINITY,
            None if self.taste.warmth <= 0.0 => self::top(&room),
            None => self::top(&room) - NEVER * self.taste.warmth.max(1.0),
        };
        let mut words: Vec<(u32, f32)> = (0u32..).zip(room.iter().copied()).filter(|(_, one)| *one >= least && one.is_finite()).collect();
        self.room = room;
        // The first of the most awaited: so that no draw means the same word each time.
        let order = |one: &(u32, f32), two: &(u32, f32)| two.1.total_cmp(&one.1).then(one.0.cmp(&two.0));
        if let Some(may) = may {
            // The most awaited are tried first: nearly always one of them is let by, and the others weigh nothing.
            if words.len() > FIRST {
                words.select_nth_unstable_by(FIRST - 1, order);
            }
            let rest = words.split_off(words.len().min(FIRST));
            words.retain(|(word, _)| may(*word));
            if words.is_empty() {
                words = rest;
                words.retain(|(word, _)| may(*word));
            }
        }
        if self.taste.warmth <= 0.0 {
            return words.into_iter().min_by(order).map(|(word, _)| Picked { word, sure: sure(word) });
        }
        if self.taste.best > 0 && self.taste.best < words.len() {
            words.select_nth_unstable_by(self.taste.best - 1, order);
            words.truncate(self.taste.best);
        }
        let mut over = 0.0;
        // Those that make up most of the chances are nearly always few: the others need no order.
        if self.taste.most < 1.0 && words.len() > FIRST {
            let first = words.iter().map(|word| word.1).fold(f32::NEG_INFINITY, f32::max);
            let share = |words: &[(u32, f32)]| words.iter().map(|word| f64::from(word.1 - first).exp()).sum::<f64>();
            words.select_nth_unstable_by(FIRST - 1, order);
            let (few, rest) = words.split_at(FIRST);
            let few = share(few);
            // A little more than what is asked for, so that no rounding makes a difference.
            if few > (few + share(rest)) * (f64::from(self.taste.most) + 1e-6) {
                over = share(&words[FIRST..]);
                words.truncate(FIRST);
            }
        }
        words.sort_unstable_by(order);
        let first = words.first()?.1;
        let shares = |words: &[(u32, f32)], warmth: f32| -> (Vec<f64>, f64) {
            let shares: Vec<f64> = words.iter().map(|(_, one)| (f64::from(one - first) / f64::from(warmth)).exp()).collect();
            let whole = shares.iter().sum();
            (shares, whole)
        };
        if self.taste.most < 1.0 {
            let (parts, whole) = shares(&words, 1.0);
            let whole = whole + over;
            let mut sum = 0.0;
            let enough = parts.iter().position(|part| {
                sum += part / whole;
                sum >= f64::from(self.taste.most)
            });
            words.truncate(enough.map_or(words.len(), |at| at + 1));
        }
        if self.taste.near > 0.0 {
            let least = first + self.taste.near.ln();
            words.truncate(words.iter().position(|(_, one)| *one < least).unwrap_or(words.len()).max(1));
        }
        let (parts, whole) = shares(&words, self.taste.warmth);
        let mut left = self.chance() * whole;
        let at = parts.iter().position(|part| {
            left -= part;
            left < 0.0
        });
        // What the sum rounds away is the last one's.
        let word = words[at.unwrap_or(words.len() - 1)].0;
        Some(Picked { word, sure: sure(word) })
    }

    /// What was said lately weighs less.
    fn weigh(&self, awaited: &mut [f32], before: &[u32]) {
        let Taste { repeat, present, often, looks, .. } = self.taste;
        if repeat == 1.0 && present == 0.0 && often == 0.0 {
            return;
        }
        let mut said: HashMap<u32, f32> = HashMap::new();
        before[before.len().saturating_sub(looks)..].iter().for_each(|word| *said.entry(*word).or_default() += 1.0);
        for (word, times) in said {
            if let Some(one) = awaited.get_mut(word as usize) {
                *one = if *one <= 0.0 { *one * repeat } else { *one / repeat };
                *one -= times * often + present;
            }
        }
    }
}
