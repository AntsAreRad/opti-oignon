//! Every family of models the installed llama.cpp knows, behind a small checked surface.
//!
//! No family is named here: a model that comes out tomorrow needs a newer library, not a line of this. The library is
//! large, in C++, and reads the whole model file: it is for a process that has nothing to lose. What it is asked is
//! checked first all the same, and what it says it did is read back.
#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]
mod eyes;
mod table;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::File;
use std::marker::PhantomData;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;

pub use eyes::{Part, Picture};
use eyes::Eyes;
use oo_ggml::{Card, Fault, Ggml};

fn fault<T>(why: impl Into<String>) -> Result<T, Fault> {
    Err(Fault(why.into()))
}

/// What the library last complained of, since its functions only say that they failed.
static SAID: Mutex<String> = Mutex::new(String::new());
/// The most that is kept of it.
const SAYS: usize = 1 << 10;

/// The library's journal: its errors are kept for the refusal that follows, the rest is passed over.
unsafe extern "C" fn say(level: c_int, text: *const c_char, _: *mut c_void) {
    // 4 is an error, for ggml; the level 5 goes on with the line before.
    if level != 4 || text.is_null() {
        return;
    }
    // SAFETY: a text ended by a zero, for the time of this call.
    let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    let mut said = SAID.lock().unwrap_or_else(|held| held.into_inner());
    if said.len() < SAYS {
        said.extend(text.chars().filter(|sign| !sign.is_control()).take(SAYS / 4));
        said.push(' ');
    }
}

fn said(what: &str) -> Fault {
    let said = std::mem::take(&mut *SAID.lock().unwrap_or_else(|held| held.into_inner()));
    Fault(if said.is_empty() { what.into() } else { format!("{what}: {}", said.trim_end()) })
}

fn quiet() {
    SAID.lock().unwrap_or_else(|held| held.into_inner()).clear();
}

/// The library, loaded once for the life of the process.
pub struct Llama {
    table: table::Table,
    folder: PathBuf,
    pub version: String,
}

// SAFETY: the table is of functions that share nothing but what each is given.
unsafe impl Send for Llama {}
unsafe impl Sync for Llama {}

impl Llama {
    /// The llama.cpp of the folder this ggml comes from: they are of one build.
    pub fn open(ggml: &'static Ggml) -> Result<&'static Llama, Fault> {
        static HELD: Mutex<Option<&'static Llama>> = Mutex::new(None);
        let mut held = HELD.lock().unwrap_or_else(|held| held.into_inner());
        if held.is_none() {
            *held = Some(Box::leak(Box::new(Llama::load(ggml.folder())?)));
        }
        match *held {
            Some(held) if held.folder == ggml.folder() => Ok(held),
            _ => fault("another llama.cpp is in use"),
        }
    }

    fn load(folder: &Path) -> Result<Llama, Fault> {
        // SAFETY: a library of the folder whose ggml is loaded already, which the caller trusts.
        let table = unsafe { table::Table::open(&folder.join("libllama.so")) }?;
        // SAFETY: functions of no argument, and a journal that is a function of this crate.
        let (version, load, room) = unsafe {
            (table.llama_log_set)(Some(say), std::ptr::null_mut());
            (table.llama_backend_init)();
            let version = (table.llama_version)();
            let version = if version.is_null() { String::new() } else { CStr::from_ptr(version).to_string_lossy().into_owned() };
            (version, (table.llama_model_default_params)(), (table.llama_context_default_params)())
        };
        // The values every version starts from: other ones mean that the fields have moved.
        let load = (load.devices.is_null(), load.places.is_null(), load.layers, load.split);
        let room = (room.words, room.batch, room.step, room.texts);
        if load != (true, true, -1, 1) || room != (512, 2048, 512, 1) {
            return fault(format!("llama.cpp {version} takes its settings in another way: {load:?}, {room:?}"));
        }
        Ok(Llama { table, folder: folder.into(), version })
    }
}

/// Where a model is put.
#[derive(Clone, Debug, Default)]
pub struct Place<'c> {
    /// The cards it may use, none for the processor alone.
    pub cards: &'c [Card],
    /// The layers put on them, from the last one; what is left stays with the processor.
    pub layers: u16,
}

/// A model, whatever its family.
pub struct Any {
    eyes: Option<Eyes>,
    llama: &'static Llama,
    model: NonNull<table::Model>,
    vocab: NonNull<table::Vocab>,
    /// The words of its vocabulary, the longest text it was made for, its layers, and the numbers of its vectors.
    pub words: u32,
    pub longest: u32,
    pub layers: u32,
    pub width: u32,
    /// Whether it keeps a summary of what it read, and so cannot go back to the middle of it.
    pub sums_up: bool,
}

// SAFETY: a model is only read once it is loaded, and the library lets any thread do so.
unsafe impl Send for Any {}
unsafe impl Sync for Any {}

impl Drop for Any {
    fn drop(&mut self) {
        // What sees was made for this model: it goes first.
        self.eyes = None;
        // SAFETY: made by the library, given back once; no session outlives it.
        unsafe { (self.llama.table.llama_model_free)(self.model.as_ptr()) }
    }
}

impl Any {
    /// The model of this very file: the one that was checked, whatever its name has become since.
    pub fn open(llama: &'static Llama, file: &File, place: Place) -> Result<Any, Fault> {
        Any::of_parts(llama, &[file], place)
    }

    /// The same, for a model that comes in several files, in their order.
    pub fn of_parts(llama: &'static Llama, files: &[&File], place: Place) -> Result<Any, Fault> {
        let paths: Result<Vec<CString>, _> = files.iter().map(|file| CString::new(format!("/proc/self/fd/{}", file.as_raw_fd()))).collect();
        let paths = paths.map_err(|_| Fault("no such file".into()))?;
        let mut paths: Vec<*const c_char> = paths.iter().map(|path| path.as_ptr()).collect();
        let table = &llama.table;
        let mut devices: Vec<*mut c_void> = place.cards.iter().map(Card::device).collect();
        devices.push(std::ptr::null_mut());
        quiet();
        // SAFETY: the list of cards and the path live through the call; the pointers given back are checked.
        let (model, vocab) = unsafe {
            let mut load = (table.llama_model_default_params)();
            load.devices = devices.as_mut_ptr();
            load.layers = if place.cards.is_empty() { 0 } else { i32::from(place.layers) };
            let model = match paths[..] {
                [] => return fault("a model of no file"),
                [path] => (table.llama_model_load_from_file)(path, load),
                _ => (table.llama_model_load_from_splits)(paths.as_mut_ptr(), paths.len(), load),
            };
            let model = NonNull::new(model).ok_or_else(|| said("llama.cpp does not take this model"))?;
            (model, (table.llama_model_get_vocab)(model.as_ptr()))
        };
        // Freed from here on, however this ends.
        let mut any = Any { eyes: None, llama, model, vocab: NonNull::dangling(), words: 0, longest: 0, layers: 0, width: 0, sums_up: false };
        any.vocab = NonNull::new(vocab.cast_mut()).ok_or_else(|| Fault("a model with no vocabulary".into()))?;
        // SAFETY: plain questions to a model that is loaded.
        let (words, longest, layers, width, other) = unsafe {
            let model = any.model.as_ptr();
            let other = !(table.llama_model_has_decoder)(model) && !(table.llama_model_has_encoder)(model) || (table.llama_model_is_diffusion)(model);
            ((table.llama_vocab_n_tokens)(vocab), (table.llama_model_n_ctx_train)(model), (table.llama_model_n_layer)(model), (table.llama_model_n_embd_out)(model), other)
        };
        let whole = |count: i32, what: &str| u32::try_from(count).ok().filter(|count| *count > 0).ok_or_else(|| Fault(format!("a model of {count} {what}")));
        (any.words, any.longest, any.layers, any.width) = (whole(words, "words")?, whole(longest, "words a text")?, whole(layers, "layers")?, whole(width, "numbers a vector")?);
        // SAFETY: as above.
        any.sums_up = unsafe { (table.llama_model_is_recurrent)(any.model.as_ptr()) || (table.llama_model_is_hybrid)(any.model.as_ptr()) };
        if other {
            return fault("a model that writes in a way not known here");
        }
        Ok(any)
    }

    /// Have it see, with the file made for it.
    pub fn open_eyes(&mut self, file: &File, cards: &[Card], threads: u16) -> Result<(), Fault> {
        // SAFETY: the model lives as long as its eyes, which go before it, and both are of one folder.
        self.eyes = Some(unsafe { Eyes::open(&self.llama.folder, self.model.as_ptr(), file, cards, threads) }?);
        Ok(())
    }

    pub fn sees(&self) -> bool {
        self.eyes.is_some()
    }

    /// A picture as this model takes it, from the bytes of its file.
    pub fn look(&self, bytes: &[u8]) -> Result<Picture, Fault> {
        self.eyes.as_ref().ok_or_else(|| Fault("this model sees no picture".into()))?.look(bytes, self.words)
    }

    /// Whether this word ends an answer.
    pub fn ends(&self, word: u32) -> bool {
        // SAFETY: a word of the vocabulary.
        word < self.words && unsafe { (self.llama.table.llama_vocab_is_eog)(self.vocab.as_ptr(), word as i32) }
    }

    /// The words of a text, for a vocabulary that is not known better elsewhere. The names of control words are read as
    /// such only where the text is the program's own.
    pub fn cut(&self, text: &str, own: bool, start: bool) -> Result<Vec<u32>, Fault> {
        let len = i32::try_from(text.len()).ok().filter(|len| *len < 1 << 28).ok_or_else(|| Fault("too long a text".into()))?;
        // A word is a letter at the least, but for those that open and close.
        let mut words = vec![0i32; text.len() + 8];
        // SAFETY: a text and its length, a room and its size.
        let count = unsafe {
            (self.llama.table.llama_tokenize)(self.vocab.as_ptr(), text.as_ptr().cast(), len, words.as_mut_ptr(), words.len() as i32, start, own)
        };
        let count = usize::try_from(count).ok().filter(|count| *count <= words.len()).ok_or_else(|| Fault("a text that cannot be cut".into()))?;
        words[..count].iter().map(|word| u32::try_from(*word).ok().filter(|word| *word < self.words).ok_or_else(|| Fault("a word out of the vocabulary".into()))).collect()
    }

    /// The letters of a word, which may be a part of a sign only.
    pub fn letters(&self, word: u32, own: bool) -> Vec<u8> {
        let mut room = vec![0u8; 64];
        for _ in 0..2 {
            if word >= self.words {
                break;
            }
            // SAFETY: a word of the vocabulary, a room and its size.
            let count = unsafe {
                (self.llama.table.llama_token_to_piece)(self.vocab.as_ptr(), word as i32, room.as_mut_ptr().cast(), room.len() as i32, 0, own)
            };
            match usize::try_from(count) {
                Ok(count) if count <= room.len() => return room[..count].to_vec(),
                // It says how much it needs, below zero.
                Err(_) if count > -(1 << 20) => room.resize(count.unsigned_abs() as usize, 0),
                _ => break,
            }
        }
        Vec::new()
    }

    /// A text to be read by this model, of `room` words at most, by `threads` threads.
    pub fn session(&self, room: u32, threads: u16) -> Result<Session<'_>, Fault> {
        // What is seen may have to be read all at once.
        self.start(room, room.min(if self.sees() { SEEN } else { BATCH }), threads)
    }

    fn start(&self, room: u32, step: u32, threads: u16) -> Result<Session<'_>, Fault> {
        if room == 0 || room > self.longest || threads == 0 || threads > 512 {
            return fault(format!("a text of {room} words by {threads} threads, where the model takes {} words", self.longest));
        }
        let table = &self.llama.table;
        quiet();
        // SAFETY: a model that is loaded, and settings the library itself filled; the pointers given back are checked.
        let context = unsafe {
            let mut asked = (table.llama_context_default_params)();
            (asked.words, asked.batch, asked.step, asked.texts) = (room, step, step, 1);
            NonNull::new((table.llama_init_from_model)(self.model.as_ptr(), asked)).ok_or_else(|| said("llama.cpp does not start this model"))?
        };
        let mut session = Session { any: self, context, batch: NonNull::dangling(), read: Vec::new(), seen: Vec::new(), room, step: step as usize, _own: PhantomData };
        // SAFETY: questions to a context that is alive.
        let (seen, batch) = unsafe {
            let context = context.as_ptr();
            (table.llama_set_n_threads)(context, i32::from(threads), i32::from(threads));
            let seen = ((table.llama_n_ctx_seq)(context), (table.llama_n_batch)(context), (table.llama_n_ubatch)(context), (table.llama_n_seq_max)(context));
            (seen, (table.llama_batch_ext_init)(context))
        };
        session.batch = NonNull::new(batch).ok_or_else(|| Fault("llama.cpp has no room for a batch".into()))?;
        // It may give more than was asked, to round it up; not less, and not another thing.
        if seen.0 < room || seen.1 < step || seen.2 < step || seen.2 > seen.1 || seen.3 != 1 {
            return fault(format!("llama.cpp made a session of {seen:?}, where {room} words by {step} were asked"));
        }
        Ok(session)
    }

    /// One vector for this text, of a model made to give one.
    pub fn vector(&self, words: &[u32], threads: u16) -> Result<Vec<f32>, Fault> {
        let count = u32::try_from(words.len()).unwrap_or(u32::MAX);
        // The whole of it at once: each word may look at those after it.
        let mut session = self.start(count, count, threads)?;
        let table = &self.llama.table;
        let context = session.context.as_ptr();
        // SAFETY: a context that is alive; the vector is copied before anything else is asked of it.
        unsafe {
            if !(1..=3).contains(&(table.llama_pooling_type)(context)) {
                return fault("a model that does not give one vector for a text");
            }
            (table.llama_set_embeddings)(context, true);
            session.step(words, |_| true)?;
            let vector = (table.llama_get_embeddings_seq)(context, 0);
            if vector.is_null() {
                return fault("llama.cpp gave no vector");
            }
            Ok(std::slice::from_raw_parts(vector, self.width as usize).to_vec())
        }
    }
}

/// How many words go through the model at once.
const BATCH: u32 = 512;
/// The same, for a model that sees.
const SEEN: u32 = 2048;
/// From this one on, a word is not one of a vocabulary: it is a place of what was seen, under the name it was given.
pub const NAMES: u32 = 1 << 31;

/// Which words' next word is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    Last,
    Each,
}

/// A text being read or written: what the model keeps of the words it has read.
pub struct Session<'m> {
    any: &'m Any,
    context: NonNull<table::Context>,
    batch: NonNull<table::Batch>,
    /// The words it holds, in their order.
    read: Vec<u32>,
    /// What was seen among them: where it starts, how many places it takes, and how much room.
    seen: Vec<(usize, usize, usize)>,
    room: u32,
    step: usize,
    /// One thread at a time: what a reading gives is in the context until the next.
    _own: PhantomData<*mut ()>,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: both made by the library, given back once; a batch that was not made is not freed.
        unsafe {
            if self.batch != NonNull::dangling() {
                (self.any.llama.table.llama_batch_ext_free)(self.batch.as_ptr());
            }
            (self.any.llama.table.llama_free)(self.context.as_ptr());
        }
    }
}

impl Session<'_> {
    /// The words it holds.
    pub fn words(&self) -> &[u32] {
        &self.read
    }

    /// How much of its room is taken: what is seen may take more than its places.
    pub fn taken(&self) -> usize {
        self.read.len() + self.seen.iter().map(|(_, places, room)| room - places).sum::<usize>()
    }

    fn left(&self) -> usize {
        (self.room as usize).saturating_sub(self.taken())
    }

    /// Read what is seen in one piece of a picture, which is known from then on by this name, from `NAMES` on.
    pub fn see(&mut self, picture: &Picture, part: usize, name: u32) -> Result<(), Fault> {
        let Some(Part::Seen { places, room }) = picture.parts.get(part) else { return fault("nothing to see there") };
        let (places, room) = (*places as usize, *room as usize);
        let Some(eyes) = &self.any.eyes else { return fault("this model sees no picture") };
        if room > self.left() || name < NAMES {
            return fault(format!("a picture of {room} words, where {} have room", self.left()));
        }
        // The library stops the whole process rather than cut what is read at once.
        if room > self.step && eyes.at_once(picture, part) {
            return fault(format!("a picture of {room} words, where {} are read at once", self.step));
        }
        let from = self.read.len();
        // SAFETY: a context of this model, with the room just counted.
        let after = unsafe { eyes.show(picture, part, self.context.as_ptr(), from as i32, self.step as i32) };
        self.read.extend(std::iter::repeat_n(name, places));
        self.seen.push((from, places, room));
        match after {
            Ok(after) if after as usize == from + places => Ok(()),
            other => {
                self.keep(from);
                other.and_then(|after| fault(format!("a picture of {places} places ended at {after}, from {from}")))
            }
        }
    }

    /// Forget all but the first words. Not every family can: one that keeps a summary of what it read forgets it all, and
    /// the count of the words still held is given back.
    pub fn keep(&mut self, words: usize) -> usize {
        if words >= self.read.len() {
            return self.read.len();
        }
        // A picture is held whole or not at all.
        let words = self.seen.iter().find(|(from, places, _)| (from + 1..from + places).contains(&words)).map_or(words, |(from, ..)| *from);
        // Its places are not all counted as its last: after a picture and no word, the count says less.
        let last = self.seen.iter().find(|(from, places, _)| from + places == words).map_or(words as i32 - 1, |(from, ..)| *from as i32);
        let table = &self.any.llama.table;
        // SAFETY: the memory of a context that is alive, if it has one.
        unsafe {
            let memory = (table.llama_get_memory)(self.context.as_ptr());
            let kept = words > 0 && !memory.is_null() && (table.llama_memory_seq_rm)(memory, 0, words as i32, -1)
                && (last..words as i32).contains(&(table.llama_memory_seq_pos_max)(memory, 0));
            if !kept && !memory.is_null() {
                (table.llama_memory_clear)(memory, true);
            }
            self.read.truncate(if kept { words } else { 0 });
            let held = self.read.len();
            self.seen.retain(|(from, places, _)| from + places <= held);
        }
        self.read.len()
    }

    /// Read these words after those before; for the last, or for each, how much each word of the vocabulary is awaited
    /// next. A reading that fails leaves the words before it, or none: `words` says which.
    pub fn read(&mut self, words: &[u32], want: Want) -> Result<Vec<f32>, Fault> {
        if words.is_empty() || words.len() > self.left() {
            return fault(format!("{} words, where {} have room", words.len(), self.left()));
        }
        if let Some(word) = words.iter().find(|word| **word >= self.any.words) {
            return fault(format!("the word {word}, in a vocabulary of {}", self.any.words));
        }
        let before = self.read.len();
        let mut out = Vec::new();
        let steps = words.len().div_ceil(self.step);
        for (at, some) in words.chunks(self.step).enumerate() {
            let last = |place: usize| want == Want::Each || at + 1 == steps && place + 1 == some.len();
            if let Err(why) = self.step(some, last).and_then(|()| self.given(some.len(), last, &mut out)) {
                self.keep(before);
                return Err(why);
            }
        }
        Ok(out)
    }

    fn step(&mut self, words: &[u32], wanted: impl Fn(usize) -> bool) -> Result<(), Fault> {
        let table = &self.any.llama.table;
        let batch = self.batch.as_ptr();
        quiet();
        // SAFETY: a batch and a context that are alive; the places are those the library gives, and the position is read
        // within the call.
        let done = unsafe {
            (table.llama_batch_ext_clear)(batch);
            for (place, word) in words.iter().enumerate() {
                let position = (self.read.len() + place) as i32;
                let at = (table.llama_batch_ext_add_token)(batch, 0, *word as i32);
                if at != place as i32 || !(table.llama_batch_ext_set_pos)(batch, at, &position) || !(table.llama_batch_ext_set_output_logits)(batch, at, wanted(place)) {
                    return fault("llama.cpp does not take these words");
                }
            }
            // One that reads the whole text at once keeps nothing of it, and has another way in.
            let encodes = (table.llama_get_memory)(self.context.as_ptr()).is_null();
            (table.llama_process)(self.context.as_ptr(), c_int::from(!encodes), batch)
        };
        if done != 0 {
            // Some of these words may have been read: none is held to be.
            let held = self.read.len();
            self.read.push(0);
            self.keep(held);
            return Err(said(&format!("llama.cpp stopped with {done}")));
        }
        self.read.extend(words);
        Ok(())
    }

    fn given(&self, count: usize, wanted: impl Fn(usize) -> bool, out: &mut Vec<f32>) -> Result<(), Fault> {
        for place in (0..count).filter(|place| wanted(*place)) {
            // SAFETY: as many numbers as words in the vocabulary, or null; copied before the next reading.
            unsafe {
                let numbers = (self.any.llama.table.llama_get_logits_ith)(self.context.as_ptr(), place as i32);
                if numbers.is_null() {
                    return fault("llama.cpp gave no numbers for a word");
                }
                out.extend_from_slice(std::slice::from_raw_parts(numbers, self.any.words as usize));
            }
        }
        Ok(())
    }

    /// The bytes `save` would take now, or a little more.
    pub fn weighs(&self) -> u64 {
        // SAFETY: a question about a context that is there.
        let size = unsafe { (self.any.llama.table.llama_state_seq_get_size)(self.context.as_ptr(), 0) };
        (size + (self.seen.len() * 3 + 1) * 8) as u64
    }

    /// What the model holds of the words read, to be taken up again by this very model later.
    pub fn save(&mut self) -> Result<Vec<u8>, Fault> {
        let table = &self.any.llama.table;
        // SAFETY: a room of the size the library asks for.
        unsafe {
            let size = (table.llama_state_seq_get_size)(self.context.as_ptr(), 0);
            let mut bytes = Vec::new();
            if size == 0 || bytes.try_reserve_exact(size).is_err() {
                return fault(format!("what was read takes {size} bytes"));
            }
            bytes.resize(size, 0);
            let written = (table.llama_state_seq_get_data)(self.context.as_ptr(), bytes.as_mut_ptr(), size, 0);
            if written == 0 || written > size {
                return fault("what was read cannot be saved");
            }
            bytes.truncate(written);
            // Then what was seen, and how much of it: the library says nothing of it.
            for number in self.seen.iter().flat_map(|(from, places, room)| [*from, *places, *room]).chain([self.seen.len()]) {
                bytes.extend((number as u64).to_le_bytes());
            }
            Ok(bytes)
        }
    }

    /// Take up what `save` gave for these words. The library believes these bytes: they are only ever the caller's own,
    /// proved to be so before they come here.
    pub fn restore(&mut self, bytes: &[u8], words: &[u32]) -> Result<(), Fault> {
        self.keep(0);
        let mut bytes = bytes;
        let mut number = || {
            let (left, last) = bytes.split_last_chunk()?;
            bytes = left;
            usize::try_from(u64::from_le_bytes(*last)).ok()
        };
        let count = number().filter(|count| *count <= words.len());
        let seen: Option<Vec<_>> = count.and_then(|count| (0..count).map(|_| {
            let (room, places, from) = (number()?, number()?, number()?);
            (places <= room && room <= self.room as usize && from.checked_add(places)? <= words.len()).then_some((from, places, room))
        }).collect());
        let Some(mut seen) = seen else { return fault("what was read before is not whole") };
        seen.reverse();
        let named = |at: usize| seen.iter().any(|(from, places, _)| (*from..from + places).contains(&at));
        let more: usize = seen.iter().map(|(_, places, room)| room - places).sum();
        let known = words.iter().enumerate().all(|(at, word)| *word < self.any.words || *word >= NAMES && named(at));
        if words.is_empty() || words.len() + more > self.room as usize || !known {
            return fault("a reading of words that cannot be held here");
        }
        let table = &self.any.llama.table;
        quiet();
        // SAFETY: bytes and their count; the memory is asked what it holds after.
        let held = unsafe {
            let took = (table.llama_state_seq_set_data)(self.context.as_ptr(), bytes.as_ptr(), bytes.len(), 0);
            let memory = (table.llama_get_memory)(self.context.as_ptr());
            took == bytes.len() && !memory.is_null() && (table.llama_memory_seq_pos_max)(memory, 0) == words.len() as i32 - 1
        };
        (self.read, self.seen) = (words.to_vec(), seen);
        if !held {
            self.keep(0);
            return Err(said("what was read before is not of this model or this text"));
        }
        Ok(())
    }
}
