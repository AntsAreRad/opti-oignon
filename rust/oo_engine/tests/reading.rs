//! Contracts of what is kept of a reading.
//!
//!  * RD1 -- whatever was asked before, the numbers are those of the whole text read from its start.
//!  * RD2 -- a conversation that goes on is not read again, by a family that goes back as by one that sums up.
//!  * RD3 -- a text that changes always at one place is read again from there only, once that place is known.
//!  * RD4 -- what is saved stays within its room, the least used goes first, and a save that fails costs a reading.
//!  * RD7 -- where guesses bring words no faster than one by one, they stop, and are tried again later.
//!  * RD6 -- words read ahead change no number, whichever of them come: those that do not were never read.
//!  * RD8 -- many short questions that start alike cost one save and one reading each: none is saved where none starts.
//!  * RD9 -- a long text left for another one is taken up again where it was, by any family; a short one costs no save.
//!  * RD10 -- what a save would take is asked before it is made, through whatever holds the reading: one past the room is never
//!    made, and room is made first for one that fits.
//!  * RD11 -- what is kept aside is at most half of what the memory granted leaves beside the text, and 4 GB.
//!  * RD12 -- a question laid with what is looked up for it, which the next one does not repeat, costs its last message and
//!    what was said since, no more; and the texts before it stay within reach whatever else is saved.
//!  * RD13 -- where one save alone has room, it is where the last message begins, unless most of the text is in that message.
//!  * RD14 -- the places where earlier questions began make room before anything else does: a talk laid with nothing looked
//!    up costs its last exchange, in any room for two saves.
//!  * RD15 -- a side question takes the room of the least useful save, never of the one place the next question starts from.
//!  * RD16 -- a place a few words from the start, or from the other one, is not saved as well.
//!  * RD5 -- a long reading that is no more wanted ends between two pieces; what was read is not read again.
use oo_engine::ahead::Ahead;
use oo_engine::reading::{Reading, Reads, aside};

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
    /// The saves that were taken up.
    taken: std::rc::Rc<std::cell::Cell<usize>>,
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
        self.taken.set(self.taken.get() + 1);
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
    for (back, fails, room) in [(true, (false, false), 1000), (true, (false, true), 1000), (true, (true, false), 1000), (true, (false, false), 90), (false, (false, false), 1000), (false, (false, true), 1000), (false, (true, false), 1000), (false, (false, false), 90)] {
        // A text of a few words is long here.
        let (mut reading, _) = made(back, fails, room);
        reading.left = 5;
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

/// A conversation of so many words, then a last message: what was looked up for the question, which changes, and the question.
fn with_looked_up(talk: &[u32], turn: u32, looked: u32) -> Vec<u32> {
    talk.iter().copied().chain((0..looked).map(|word| if word < 30 * (turn % 3) { word } else { 50_000 + 1000 * turn + word })).chain([7, 7, 7]).collect()
}

#[test]
fn rd12_what_is_looked_up_for_a_question_is_all_that_is_read_for_it() {
    // Room for many saves, then for two of them.
    for room in [1 << 20, 4 * 2600] {
        let (mut reading, given) = made(false, (false, false), room);
        let mut talk: Vec<u32> = (100..1100).collect();
        for turn in 0..12u32 {
            let words = with_looked_up(&talk, turn, 200);
            given.set(0);
            reading.begins = talk.len();
            let (awaited, _) = reading.reach(&words, words.len() - 3, &mut |_| true).unwrap().unwrap();
            assert_eq!(awaited, number(&words));
            // The last message; and, where the conversation went on, the question and the answer before it.
            let due = if turn % 2 == 0 { 203 + 40 } else { 203 };
            assert!(turn == 0 || given.get() <= due, "{room}, turn {turn}: {} words for {due}", given.get());
            (0..50).for_each(|word| { reading.next(&[9000 + word], 0, 0).unwrap(); });
            // Asked twice, then it goes on without what was looked up.
            if turn % 2 == 1 {
                talk.extend((0..40).map(|word| 20_000 + 100 * turn + word));
            }
        }
    }
}

#[test]
fn rd13_the_one_save_there_is_room_for() {
    for (before, last, due) in [(900, 90, 900), (100, 890, 987)] {
        let (mut reading, given) = made(false, (false, false), 4 * 1000);
        let talk: Vec<u32> = (100..100 + before).collect();
        let words = with_looked_up(&talk, 0, last - 3);
        reading.begins = talk.len();
        reading.reach(&words, words.len() - 3, &mut |_| true).unwrap().unwrap();
        assert_eq!(reading.saved(), 4 * due as usize, "one save");
        // The next one keeps the whole question where it is not laid otherwise, and the texts before it in any case.
        let next = [&words[..if due == before { before as usize } else { words.len() - 3 }], &[8; 20]].concat();
        given.set(0);
        reading.reach(&next, 0, &mut |_| true).unwrap().unwrap();
        assert_eq!(given.get(), 20);
    }
    // No other text is forgotten for a save that is not made after all.
    let (mut reading, _) = made(false, (false, false), 4 * 1400);
    let (other, talk): (Vec<u32>, Vec<u32>) = ((90_000..90_300).collect(), (100..1000).collect());
    reading.reach(&other, 299, &mut |_| true).unwrap().unwrap();
    reading.begins = talk.len();
    reading.reach(&with_looked_up(&talk, 0, 87), 987, &mut |_| true).unwrap().unwrap();
    assert_eq!(reading.saved(), 4 * (299 + 900));
}

#[test]
fn rd14_the_places_of_earlier_turns_make_room_first() {
    // A long talk, questions laid with nothing, room for a few saves: each turn costs its question and the answer before.
    for room in [4 * 4000, 4 * 5000, 4 * 7500] {
        let (mut reading, given) = made(false, (false, false), room);
        let mut talk: Vec<u32> = (100..1600).collect();
        for turn in 0..14u32 {
            let begins = talk.len();
            talk.extend((0..200).map(|word| 30_000 + 300 * turn + word));
            given.set(0);
            reading.begins = begins;
            reading.reach(&[&talk[..], &[7, 7, 7]].concat(), talk.len(), &mut |_| true).unwrap().unwrap();
            assert!(turn == 0 || given.get() <= 243 || talk.len() * 2 > room / 4, "{room}, turn {turn}: {} words", given.get());
            (0..50).for_each(|word| { reading.next(&[9000 + word], 0, 0).unwrap(); });
            talk.extend((0..40).map(|word| 20_000 + 100 * turn + word));
        }
    }
}

#[test]
fn rd15_a_side_question_costs_the_least_useful_save() {
    // Room for the conversation's place, its question, and little else.
    let (mut reading, given) = made(false, (false, false), 4 * 2600);
    let mut talk: Vec<u32> = (100..1100).collect();
    for turn in 0..8u32 {
        let words = with_looked_up(&talk, turn, 200);
        given.set(0);
        reading.begins = talk.len();
        reading.reach(&words, words.len() - 3, &mut |_| true).unwrap().unwrap();
        assert!(turn == 0 || given.get() <= 243, "turn {turn}: {} words", given.get());
        let side: Vec<u32> = (0..600).map(|word| 70_000 + 1000 * turn + word).collect();
        reading.begins = 40;
        reading.reach(&side, 590, &mut |_| true).unwrap().unwrap();
        talk.extend((0..40).map(|word| 20_000 + 100 * turn + word));
    }
}

#[test]
fn rd16_two_places_a_few_words_apart_cost_one_save() {
    let asked = std::rc::Rc::new(std::cell::Cell::new((0, 0)));
    for (begins, turn, due) in [(4, 300, 1), (290, 300, 1), (200, 300, 2)] {
        let mut reading = Reading::new(Sum { asked: asked.clone(), ..Sum::default() }, 1 << 20);
        let words: Vec<u32> = (0..303).collect();
        asked.set((0, 0));
        reading.begins = begins;
        reading.reach(&words, turn, &mut |_| true).unwrap().unwrap();
        assert_eq!(asked.get().1, due, "{begins}, {turn}");
    }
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
fn rd9_a_long_text_left_for_another_is_taken_up_again() {
    for back in [true, false] {
        let asked = std::rc::Rc::new(std::cell::Cell::new((0, 0)));
        let given = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut reading = Reading::new(Sum { back, asked: asked.clone(), given: given.clone(), ..Sum::default() }, 40_000);
        let long = |of: u32, count: u32| -> Vec<u32> { (0..20).chain((0..count).map(|word| of * 100_000 + word)).collect() };
        let mut ask = |words: &[u32]| {
            given.set(0);
            let (awaited, _) = reading.reach(words, words.len() - 1, &mut |_| true).unwrap().unwrap();
            assert_eq!(awaited, number(words));
            given.get()
        };
        // A conversation, a small question of another kind, then the conversation goes on; and two of them in turn.
        assert_eq!(ask(&long(1, 3000)), 3020);
        ask(&long(9, 200));
        assert!(ask(&long(1, 3100)) <= 101, "{back}");
        assert_eq!(ask(&long(2, 3000)), 3000 + if back { 0 } else { 20 }, "{back}");
        // What is not saved yet is less than what is worth a save, however long they go on.
        let less = if back { 1024 } else { 0 };
        for turn in 2..20 {
            assert!(ask(&long(1, 3000 + turn * 100)) <= 101 + less && ask(&long(2, 2900 + turn * 100)) <= 101 + less, "{back}, {turn}");
        }
        // Its last words changed, it is taken up as far as it says the same, by one that goes back.
        ask(&long(9, 200));
        let mut other = long(1, 2900);
        other.extend([7, 7, 7]);
        assert!(ask(&other) <= if back { 3 } else { 2923 }, "{back}");
        // What a save holds but for a few words is not saved again; nor is one taken up that parts from what is asked, where
        // nothing can be taken off it.
        let (asked, taken) = (std::rc::Rc::new(std::cell::Cell::new((0, 0))), std::rc::Rc::new(std::cell::Cell::new(0)));
        let mut reading = Reading::new(Sum { back, asked: asked.clone(), taken: taken.clone(), ..Sum::default() }, 40_000);
        let mut ask = |words: &[u32]| drop(reading.reach(words, words.len() - 1, &mut |_| true).unwrap().unwrap());
        [long(1, 3000), long(2, 3000), long(1, 3040)].iter().for_each(|words| ask(words));
        let (saves, takes) = (asked.get().1, taken.get());
        ask(&long(2, 3000));
        assert!(!back || asked.get().1 == saves, "{back}");
        assert!(taken.get() == takes + 1, "{back}");
        let mut half = long(1, 1500);
        half.push(7);
        ask(&half);
        assert_eq!(taken.get(), takes + if back { 2 } else { 1 }, "{back}");
        // Short ones are read again where one can go back: a save is not free.
        let (mut reading, _) = made(back, (false, false), 40_000);
        for of in [1, 2, 1, 2] {
            reading.reach(&long(of, 900), 0, &mut |_| true).unwrap().unwrap();
        }
        assert_eq!(reading.saved() == 0, back);
    }
}

/// One whose saves are large, and that says so.
struct Heavy {
    sum: Sum,
    /// The largest save made, and the most bytes there were of them at once.
    largest: std::rc::Rc<std::cell::Cell<usize>>,
}

impl Reads for Heavy {
    fn words(&self) -> &[u32] {
        self.sum.words()
    }
    fn goes_back(&self) -> bool {
        true
    }
    fn keep(&mut self, words: usize) -> usize {
        self.sum.keep(words)
    }
    fn read(&mut self, words: &[u32]) -> Result<Vec<f32>, String> {
        self.sum.read(words)
    }
    fn weighs(&self) -> u64 {
        self.sum.words.len() as u64 * 100
    }
    fn save(&mut self) -> Result<Vec<u8>, String> {
        self.largest.set(self.largest.get().max(self.sum.words.len() * 100));
        Ok(vec![0; self.sum.words.len() * 100])
    }
    fn restore(&mut self, _bytes: &[u8], words: &[u32]) -> Result<(), String> {
        self.sum.words = words.to_vec();
        Ok(())
    }
}

#[test]
fn rd10_a_save_past_the_room_is_never_made() {
    let text = |of: u32, count: u32| -> Vec<u32> { (0..count).map(|word| of * 100_000 + word).collect() };
    for (room, largest, kept) in [(250_000, 0, 0), (450_000, 300_000, 300_000)] {
        let made = std::rc::Rc::new(std::cell::Cell::new(0));
        // As the one who talks holds it.
        let boxed: Box<dyn Reads> = Box::new(Heavy { sum: Sum { back: true, ..Sum::default() }, largest: made.clone() });
        let mut reading = Reading::new(boxed, room);
        for of in [1, 2, 1, 2] {
            let words = text(of, 3000);
            assert_eq!(reading.reach(&words, 2999, &mut |_| true).unwrap().unwrap().0, number(&words));
        }
        assert_eq!((made.get(), reading.saved()), (largest, kept), "{room}");
    }
}

#[test]
fn rd11_what_may_be_kept_aside() {
    const GB: u64 = 1 << 30;
    assert_eq!(aside(20 * GB, 2 * GB), 4 << 30);
    assert_eq!(aside(5 * GB, 2 * GB), 3 << 29);
    assert_eq!((aside(2 * GB, 2 * GB), aside(GB, 2 * GB)), (0, 0));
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
