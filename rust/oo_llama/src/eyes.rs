//! What turns a picture into what a model reads: the installed libmtmd, and the file (a projector) made for the model.
//!
//! A picture is the most hostile thing a model is given: only the kinds whose readers are safe are let in, its size is
//! asked before a point of it is unfolded, and all of it is for a process that has nothing to lose.
use std::ffi::{c_char, c_int, CStr, CString};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::{null_mut, NonNull};
use std::sync::Mutex;

use oo_ggml::{Card, Fault};

use crate::table::{sight, Context, Model};
use crate::{fault, quiet, said, say};

/// The most points of a picture, and of one of its sides.
const POINTS: u64 = 1 << 26;
const SIDE: u32 = 1 << 15;

/// A kind of picture the library reads by itself. Others are handed by it to another program, or are no picture.
fn known(bytes: &[u8]) -> bool {
    [&b"\x89PNG\r\n\x1a\n"[..], b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM"].iter().any(|start| bytes.starts_with(start))
}

pub(crate) struct Eyes {
    table: sight::Table,
    /// One look at a time: the library keeps the last one in here.
    context: Mutex<NonNull<sight::Eyes>>,
}

// SAFETY: the context is only used by the one that holds the lock.
unsafe impl Send for Eyes {}
unsafe impl Sync for Eyes {}

impl Drop for Eyes {
    fn drop(&mut self) {
        let context = self.context.get_mut().unwrap_or_else(|held| held.into_inner());
        // SAFETY: made by the library, given back once.
        unsafe { (self.table.mtmd_free)(context.as_ptr()) }
    }
}

/// A piece of a picture, in the order a model reads them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    /// Words its family puts around or between: what opens it, what closes it.
    Words(Vec<u32>),
    /// What is seen: how many places it takes among the words, and how much room.
    Seen { places: u32, room: u32 },
}

/// A picture, cut as this model wants it.
pub struct Picture {
    list: NonNull<sight::Chunks>,
    free: unsafe extern "C" fn(*mut sight::Chunks),
    pub parts: Vec<Part>,
    /// The same for the same picture, whatever it is called.
    pub mark: String,
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: made by the library, given back once.
        unsafe { (self.free)(self.list.as_ptr()) }
    }
}

impl Eyes {
    /// # Safety
    /// `model` outlives what is made here, and `folder` is the one its library came from.
    pub(crate) unsafe fn open(folder: &Path, model: *const Model, file: &File, cards: &[Card], threads: u16) -> Result<Eyes, Fault> {
        // SAFETY: a library of the folder the caller trusts, whose others are loaded.
        let table = unsafe { sight::Table::open(&folder.join("libmtmd.so")) }?;
        let path = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd())).map_err(|_| Fault("no such file".into()))?;
        quiet();
        // SAFETY: settings the library fills itself, a path that lives through the call, a model that is alive.
        unsafe {
            (table.mtmd_helper_log_set)(Some(say), null_mut());
            let mut asked = (table.mtmd_context_params_default)();
            // The values every version starts from: other ones mean that the fields have moved.
            let seen = (asked.on_card, asked.card.is_null(), asked.threads, asked.old_mark.is_null(), asked.look, asked.least, asked.most);
            if seen != (1, true, 4, true, -1, -1, -1) {
                return fault(format!("libmtmd takes its settings in another way: {seen:?}"));
            }
            (asked.on_card, asked.timed, asked.warms) = (u8::from(!cards.is_empty()), 0, 0);
            asked.card = cards.first().map_or(null_mut(), Card::device);
            asked.threads = c_int::from(threads);
            let context = NonNull::new((table.mtmd_init_from_file)(path.as_ptr(), model, asked)).ok_or_else(|| said("this file does not see for this model"))?;
            let eyes = Eyes { table, context: Mutex::new(context) };
            if !(eyes.table.mtmd_support_vision)(context.as_ptr()) {
                return fault("this file sees no picture");
            }
            Ok(eyes)
        }
    }

    pub(crate) fn look(&self, bytes: &[u8], words: u32) -> Result<Picture, Fault> {
        if !known(bytes) {
            return fault("a picture is a PNG, a JPEG, a GIF or a BMP");
        }
        let table = &self.table;
        let context = self.context.lock().unwrap_or_else(|held| held.into_inner());
        let context = context.as_ptr();
        quiet();
        // SAFETY: bytes and their count, settings the library fills itself, and pointers that are checked; what it makes is
        // held by what gives it back.
        unsafe {
            let how = (table.mtmd_helper_init_opt_default)();
            let mut meta = sight::Meta::default();
            if (table.mtmd_helper_get_media_meta)(bytes.as_ptr(), bytes.len(), how, &mut meta) != 0 || meta.kind != 1 {
                return fault("this is no picture that can be read");
            }
            let (wide, high) = (meta.width, meta.height);
            if wide == 0 || high == 0 || wide > SIDE || high > SIDE || u64::from(wide) * u64::from(high) > POINTS {
                return fault(format!("a picture of {wide} by {high} points"));
            }
            let made = (table.mtmd_helper_bitmap_init_from_buf)(context, bytes.as_ptr(), bytes.len(), false, how);
            let bitmap = NonNull::new(made.bitmap).ok_or_else(|| said("this picture cannot be read"))?;
            let bitmap = Bitmap { table, at: bitmap };
            if !made.video.is_null() || (table.mtmd_bitmap_get_nx)(bitmap.at.as_ptr()) != wide || (table.mtmd_bitmap_get_ny)(bitmap.at.as_ptr()) != high {
                return fault("a picture that is not what it said to be");
            }
            let mark = text((table.mtmd_bitmap_get_id)(bitmap.at.as_ptr()));
            if mark.is_empty() {
                return fault("a picture without a mark");
            }
            let list = NonNull::new((table.mtmd_input_chunks_init)()).ok_or_else(|| Fault("no room for a picture".into()))?;
            let mut picture = Picture { list, free: table.mtmd_input_chunks_free, parts: Vec::new(), mark };
            let place = (table.mtmd_get_marker)(context);
            let asked = sight::Text { text: place, len: CStr::from_ptr(place).to_bytes().len(), start: false, own: true };
            let one = bitmap.at.as_ptr().cast_const();
            if (table.mtmd_tokenize)(context, list.as_ptr(), &asked, &one, 1) != 0 {
                return Err(said("this model does not take this picture"));
            }
            for at in 0..(table.mtmd_input_chunks_size)(list.as_ptr()) {
                let chunk = (table.mtmd_input_chunks_get)(list.as_ptr(), at);
                let part = match (table.mtmd_input_chunk_get_type)(chunk) {
                    0 => {
                        let mut count = 0;
                        let from = (table.mtmd_input_chunk_get_tokens_text)(chunk, &mut count);
                        if count == 0 {
                            Part::Words(Vec::new())
                        } else {
                            Part::Words(std::slice::from_raw_parts(from, count).iter().map(|word| *word as u32).collect())
                        }
                    }
                    1 => Part::Seen { places: (table.mtmd_input_chunk_get_n_pos)(chunk) as u32, room: u32::try_from((table.mtmd_input_chunk_get_n_tokens)(chunk)).unwrap_or(0) },
                    _ => return fault("a picture that is not only seen"),
                };
                match &part {
                    Part::Words(some) if some.iter().all(|word| *word < words) => {}
                    Part::Seen { places, room } if (1..=*room).contains(places) && *room < 1 << 20 => {}
                    _ => return fault(format!("a picture cut in a way that makes no sense: {part:?}")),
                }
                picture.parts.push(part);
            }
            Ok(picture)
        }
    }

    /// Whether what is seen is read all at once, each point of it looking at those after it too.
    pub(crate) fn at_once(&self, picture: &Picture, part: usize) -> bool {
        let context = self.context.lock().unwrap_or_else(|held| held.into_inner());
        // SAFETY: a piece of this picture, which is there.
        unsafe { part < picture.parts.len() && (self.table.mtmd_decode_use_non_causal)(context.as_ptr(), (self.table.mtmd_input_chunks_get)(picture.list.as_ptr(), part)) }
    }

    /// Have a model read what is seen in one piece of a picture, after what stands at the places before `from`.
    ///
    /// # Safety
    /// `reader` is alive and of the model these eyes were opened for, with room for this piece.
    pub(crate) unsafe fn show(&self, picture: &Picture, part: usize, reader: *mut Context, from: i32, step: i32) -> Result<i32, Fault> {
        let context = self.context.lock().unwrap_or_else(|held| held.into_inner());
        quiet();
        let mut after = from;
        // SAFETY: a piece of this picture, which the caller found to be there, and a reader as it says.
        let done = unsafe {
            let chunk = (self.table.mtmd_input_chunks_get)(picture.list.as_ptr(), part);
            (self.table.mtmd_helper_eval_chunk_single)(context.as_ptr(), reader, chunk, from, 0, step, false, &mut after)
        };
        if done != 0 { Err(said(&format!("the picture was not read: {done}"))) } else { Ok(after) }
    }
}

struct Bitmap<'t> {
    table: &'t sight::Table,
    at: NonNull<sight::Bitmap>,
}

impl Drop for Bitmap<'_> {
    fn drop(&mut self) {
        // SAFETY: made by the library, given back once.
        unsafe { (self.table.mtmd_bitmap_free)(self.at.as_ptr()) }
    }
}

/// # Safety
/// A text of the library's, ended by a zero, or null.
unsafe fn text(from: *const c_char) -> String {
    // SAFETY: as the caller says.
    if from.is_null() { String::new() } else { unsafe { CStr::from_ptr(from) }.to_string_lossy().into_owned() }
}
