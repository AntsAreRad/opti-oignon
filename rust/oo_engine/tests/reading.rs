//! Contracts of what is kept of a reading.
//!
//!  * RD1 -- whatever was asked before, the numbers are those of the whole text read from its start.
//!  * RD2 -- a conversation that goes on is not read again, by a family that goes back as by one that sums up.
//!  * RD3 -- a text that changes always at one place is read again from there only, once that place is known.
//!  * RD4 -- what is saved stays within its room, the least used goes first, and a save that fails costs a reading.
//!  * RD7 -- where guesses bring words no faster than one by one, they stop, and are tried again later.
//!  * RD6 -- words read ahead change no number, whichever of them come: those that do not were never read.
//!  * RD8 -- many short questions that start alike cost one save and one reading each: none is saved where none starts.
//!  * RD5 -- a long reading that is no more wanted ends between two pieces; what was read is not read again.
use oo_engine::ahead::Ahead;
use oo_engine::reading::{Reading, Reads};

/// A model whose numbers are a sum of all it read, in order; it counts the words it is given.
#[derive(Default)]
struct Sum {
    words: Vec<u32>,
    back: bool,
    given: std::rc::Rc<std::cell::Cell<usize>>,
    /// A state that does not save, or is not taken up again.
    fails: (bool, bool),
    /// Whether it reads ahead; and how many words it holds that may not stay.
    may: bool,
    ahead: usize,
    /// The readings and the saves that were asked for.
    asked: std::rc::Rc<std::cell::Cell<(usize, usize)>>,
}

fn number(words: &[u32]) -> Vec<f32> {
    vec![words.iter().fold(7u32, |sum, word| sum.wrapping_mul(31).wrapping_add(*word)) as f32]
}

impl Reads for Sum {
    fn words(&self) -> &[u32] {
        &self.words
    }
    fn goes_back(&self) -> bool {
        self.back
    }
    fn keep(&mut self, words: usize) -> usize {
        if words < self.words.len() {
            self.words.truncate(if self.back { words } else { 0 });
        }
        self.words.len()
    }
    fn read(&mut self, words: &[u32]) -> Result<Vec<f32>, String> {
        assert!(!words.is_empty() && self.ahead == 0, "read on before what was guessed is settled");
        self.given.set(self.given.get() + words.len());
        self.asked.set((self.asked.get().0 + 1, self.asked.get().1));
        self.words.extend(words);
        Ok(number(&self.words))
    }
    fn ahead(&mut self, words: &[u32]) -> Result<Option<Vec<f32>>, String> {
        if !self.may {
            return Ok(None);
        }
        let made = words.iter().flat_map(|word| self.read(&[*word]).unwrap()).collect();
        self.ahead = words.len();
        Ok(Some(made))
    }
    fn stay(&mut self, words: usize) -> Result<(), String> {
        self.words.truncate(self.words.len() - self.ahead + words);
        self.ahead = 0;
        Ok(())
    }
    fn save(&mut self) -> Result<Vec<u8>, String> {
        self.asked.set((self.asked.get().0, self.asked.get().1 + 1));
        if self.fails.0 { Err("no".into()) } else { Ok(self.words.iter().flat_map(|word| word.to_le_bytes()).collect()) }
    }
    fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), String> {
        let own: Vec<u32> = bytes.chunks(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
        assert_eq!(own, words, "a state taken for another's");
        self.words = if self.fails.1 { Vec::new() } else { own };
        if self.fails.1 { Err("no".into()) } else { Ok(()) }
    }
}

fn made(back: bool, fails: (bool, bool), room: usize) -> (Reading<Sum>, std::rc::Rc<std::cell::Cell<usize>>) {
    let sum = Sum { back, fails, ..Sum::default() };
    let given = sum.given.clone();
    (Reading::new(sum, room), given)
}

#[test]
fn rd1_the_numbers_are_those_of_the_whole_text() {
    let mut chance = 5u64;
    let mut next = |most: usize| {
        chance = chance.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (chance >> 33) as usize % most
    };
    for (back, fails, room) in [(true, (false, false), 1000), (false, (false, false), 1000), (false, (false, true), 1000), (false, (true, false), 1000), (false, (false, false), 90)] {
        let (mut reading, _) = made(back, fails, room);
        for _ in 0..4000 {
            // Few words, and texts that often start alike.
            let count = 1 + next(24);
            let words: Vec<u32> = (0..count).map(|at| if at < 12 { next(4) as u32 / 3 } else { next(3) as u32 }).collect();
            let (awaited, cost) = reading.reach(&words, next(30), &mut |_| true).unwrap().unwrap();
            assert_eq!(awaited, number(&words));
            assert!(reading.words() == words && cost.words == count && cost.held < count);
            assert!(reading.saved() <= room);
            if next(3) == 0 {
                assert_eq!(reading.next(&[9], 0, 0).unwrap(), number(&[&words[..], &[9]].concat()));
            }
        }
        assert!(reading.reach(&[], 0, &mut |_| true).is_err());
    }
}

#[test]
fn rd2_a_conversation_that_goes_on_is_not_read_again() {
    for back in [true, false] {
        let (mut reading, given) = made(back, (false, false), 1 << 20);
        let mut talk: Vec<u32> = (0..500).collect();
        reading.reach(&[&talk[..], &[7, 7, 7]].concat(), talk.len(), &mut |_| true).unwrap().unwrap();
        for turn in 0..6u32 {
            // The answer, with thoughts the next question does not repeat.
            (0..40).for_each(|word| { reading.next(&[9000 + word], 0, 0).unwrap(); });
            talk.extend((0..30).map(|word| 1000 * (turn + 1) + word));
            given.set(0);
            // The question, then the few words that open the answer.
            let asked = [&talk[..], &[7, 7, 7]].concat();
            let (_, cost) = reading.reach(&asked, talk.len(), &mut |_| true).unwrap().unwrap();
            assert_eq!((given.get(), cost.held), (asked.len() - cost.held, cost.held), "{back}");
            assert_eq!(given.get(), 33, "{back}, turn {turn}");
        }
    }
}

#[test]
fn rd3_a_text_that_changes_at_one_place() {
    let (mut reading, given) = made(false, (false, false), 1 << 20);
    for turn in 0..6u32 {
        // Rules that stay, a memory that changes, a question.
        let words: Vec<u32> = (0..800).chain((0..50).map(|word| 5000 + 100 * turn + word)).collect();
        given.set(0);
        reading.reach(&words, words.len() - 3, &mut |_| true).unwrap().unwrap();
        assert!(turn < 2 || given.get() == 50, "turn {turn}: {} words", given.get());
    }
}

#[test]
fn rd8_many_short_questions_that_start_alike() {
    let asked = std::rc::Rc::new(std::cell::Cell::new((0, 0)));
    let mut reading = Reading::new(Sum { asked: asked.clone(), ..Sum::default() }, 1 << 20);
    // Two kinds of question in turn, each its own rules; the sentences after them often start with the same few words.
    for turn in 0..60u32 {
        // Halfway, two other kinds take their place.
        let (rules, new) = (if turn % 3 == 2 { 700 } else { 0 } + turn / 30 * 2000, turn % 30 < 9);
        let words: Vec<u32> = (0..60).chain((0..60).map(|word| rules + 100 + word)).chain((0..30).map(|word| if word < turn % 4 { word } else { 5000 + 100 * turn + word })).collect();
        // From the third of each kind: the second may share a word more with the first than its kind does.
        if new {
            asked.set((0, 0));
        }
        // One word is wanted of each: no conversation goes on from there.
        let (awaited, cost) = reading.reach(&words, 0, &mut |_| true).unwrap().unwrap();
        assert!(awaited == number(&words) && (new || cost.held >= 120), "{turn}: {cost:?}");
    }
    assert_eq!(asked.get(), (22, 0), "readings and saves of the last 22 questions");
}

#[test]
fn rd4_what_is_saved_has_a_room() {
    let (mut reading, given) = made(false, (false, false), 1000);
    let text = |of: u32| -> Vec<u32> { (0..101).map(|word| of * 1000 + word).collect() };
    // Each state of a hundred words is 400 bytes: two have room.
    for of in [1, 2, 1, 3] {
        reading.reach(&text(of), 100, &mut |_| true).unwrap().unwrap();
    }
    assert_eq!(reading.saved(), 800);
    let mut cost = |of: u32| {
        given.set(0);
        reading.reach(&text(of), 100, &mut |_| true).unwrap().unwrap();
        given.get()
    };
    assert_eq!((cost(1), cost(2)), (1, 101), "the one used last is kept, the other is gone");
    let (mut reading, _) = made(false, (false, false), 100);
    reading.reach(&text(1), 100, &mut |_| true).unwrap().unwrap();
    assert_eq!(reading.saved(), 0);
}

#[test]
fn rd5_a_reading_that_is_not_wanted_ends_between_two_pieces() {
    for back in [true, false] {
        let given = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut reading = Reading::new(Sum { back, given: given.clone(), ..Sum::default() }, 1 << 20);
        let words: Vec<u32> = (0..5000).map(|at| at * 7 % 40).collect();
        let mut seen = Vec::new();
        let made = reading.reach(&words, 4990, &mut |read| {
            seen.push(read);
            read < 1500
        });
        assert!(made.unwrap().is_none() && given.get() == *seen.last().unwrap() && seen.is_sorted() && (1500..2500).contains(&given.get()), "{seen:?}");
        let (awaited, cost) = reading.reach(&words, 4990, &mut |_| true).unwrap().unwrap();
        assert!(awaited == number(&words) && cost.held == *seen.last().unwrap() && given.get() == 5000, "{cost:?}");
    }
}

#[test]
fn rd6_words_read_ahead_change_no_number() {
    let said: Vec<u32> = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16].repeat(2);
    for (may, breaks) in [(true, 1000), (true, 5), (true, 2), (true, 1), (false, 7)] {
        let given = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut reading = Reading::new(Sum { back: true, may, given: given.clone(), ..Sum::default() }, 1 << 20);
        reading.ahead.always = true;
        for asked in 0..3u32 {
            let mut all = [&[90 + asked][..], &said].concat();
            reading.reach(&all, 1, &mut |_| true).unwrap().unwrap();
            for at in 0..60 {
                // It goes round again, but for a word now and then that no one could guess.
                let word = if at % breaks == breaks - 1 { 500 + at as u32 } else { all[all.len() - 16] };
                all.push(word);
                assert_eq!(reading.next(&all, 59 - at, 1000).unwrap(), number(&all), "{may}, {breaks}, {at}");
            }
            assert!((reading.spared > 0) == (may && breaks > 2), "{may} {breaks}: {}", reading.spared);
            // Left in the middle of a guess, the next question starts from what was written.
            if asked == 1 {
                reading.settle().unwrap();
                assert_eq!(reading.words(), all);
            }
        }
    }
    // None is guessed past the room, nor a name of a picture, nor where a guess is not wanted.
    let text = [1, 2, 3, 700, 5, 1, 2];
    for (most, beyond, spared) in [(9, 1000, 4), (9, 700, 3), (0, 1000, 0), (3, 1000, 0)] {
        let mut reading = Reading::new(Sum { may: true, ..Sum::default() }, 1 << 20);
        reading.ahead.always = true;
        reading.reach(&text, 1, &mut |_| true).unwrap();
        let mut all = text.to_vec();
        for word in [3, 700, 5, 1, 2] {
            all.push(word);
            assert_eq!(reading.next(&all, most, beyond).unwrap(), number(&all));
        }
        assert_eq!(reading.spared, spared, "{most} {beyond}");
    }
}

#[test]
fn rd7_guesses_that_take_longer_than_words_alone_stop() {
    let said: Vec<u32> = (0..40).cycle().take(400).collect();
    for (each, faster) in [(0.001, true), (1.0, false)] {
        let mut ahead = Ahead::default();
        ahead.guess(&said, 40, 1000);
        (0..8).for_each(|_| ahead.alone(0.1));
        let mut made = 0;
        for _ in 0..200 {
            let guess = ahead.guess(&said, 40, 1000);
            assert!(guess.is_empty() || guess[..] == said[..guess.len()], "it goes on as it did before");
            if !guess.is_empty() {
                made += 1;
                ahead.guessed(each * guess.len() as f64, guess.len(), guess.len() + 1);
            }
        }
        assert!(if faster { made == 200 } else { (4..20).contains(&made) }, "{each}: {made}");
    }
    // The more of it is right, the more is guessed at once; the less, the less.
    let mut ahead = Ahead::default();
    let mut long = |came: fn(usize) -> usize| (0..8).map(|_| {
        let many = ahead.guess(&said, 1000, 1000).len();
        ahead.guessed(0.1, many, came(many));
        many
    }).last().unwrap();
    assert_eq!((long(|of| of + 1), long(|_| 1)), (40, 4));
}
