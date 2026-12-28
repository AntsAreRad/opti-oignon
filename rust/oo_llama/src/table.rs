//! The functions of llama.cpp and of its libmtmd used here, as their headers declare them.
//!
//! Its settings go by value, in two structures that grow from one version to the next. Only their first fields are
//! written here, which have not moved; the room given is larger than any version's, and the rest is left as the
//! library itself fills it. What the first fields hold is checked as it is loaded, and what was understood is read back
//! from every session made.
use std::ffi::{c_char, c_int, c_void};
use std::path::Path;

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
use oo_ggml::Fault;

#[repr(C)]
pub struct Model(c_void);
#[repr(C)]
pub struct Context(c_void);
#[repr(C)]
pub struct Vocab(c_void);
#[repr(C)]
pub struct Memory(c_void);
#[repr(C)]
pub struct Batch(c_void);

/// The bytes after the fields known here: a version that needs more than this is not one of today's.
const MORE: usize = 1024;

/// The start of `llama_model_params`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Load {
    pub devices: *mut *mut c_void,
    pub places: *const c_void,
    pub layers: i32,
    pub split: c_int,
    more: [u64; MORE / 8],
}

/// The start of `llama_context_params`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Room {
    pub words: u32,
    pub batch: u32,
    pub step: u32,
    pub texts: u32,
    more: [u64; MORE / 8],
}

pub type Say = unsafe extern "C" fn(c_int, *const c_char, *mut c_void);

macro_rules! table {
    ($file:literal $($name:ident($($arg:ty),*) $(-> $out:ty)?;)*) => {
        #[allow(clippy::type_complexity)]
        pub struct Table { $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $out)?,)* _held: Library }

        impl Table {
            /// # Safety
            /// The file is the library built with the ggml already loaded: opening it runs its code.
            pub unsafe fn open(path: &Path) -> Result<Table, Fault> {
                // SAFETY: as the caller says; each name is one of the header, taken with the type it gives it.
                unsafe {
                    let held = Library::open(Some(path), RTLD_NOW | RTLD_LOCAL).map_err(|why| Fault(format!("{}: {why}", path.display())))?;
                    Ok(Table {
                        $($name: *held.get(concat!(stringify!($name), "\0").as_bytes())
                            .map_err(|_| Fault(concat!("this ", $file, " has no ", stringify!($name)).into()))?,)*
                        _held: held,
                    })
                }
            }
        }
    };
}

table! {
    "llama.cpp"
    llama_version() -> *const c_char;
    llama_log_set(Option<Say>, *mut c_void);
    llama_backend_init();
    llama_model_default_params() -> Load;
    llama_context_default_params() -> Room;
    llama_model_load_from_file(*const c_char, Load) -> *mut Model;
    llama_model_load_from_splits(*mut *const c_char, usize, Load) -> *mut Model;
    llama_model_free(*mut Model);
    llama_model_get_vocab(*const Model) -> *const Vocab;
    llama_model_n_ctx_train(*const Model) -> i32;
    llama_model_n_layer(*const Model) -> i32;
    llama_model_n_embd_out(*const Model) -> i32;
    llama_model_has_encoder(*const Model) -> bool;
    llama_model_has_decoder(*const Model) -> bool;
    llama_model_is_diffusion(*const Model) -> bool;
    llama_model_is_recurrent(*const Model) -> bool;
    llama_model_is_hybrid(*const Model) -> bool;
    llama_vocab_n_tokens(*const Vocab) -> i32;
    llama_vocab_is_eog(*const Vocab, i32) -> bool;
    llama_tokenize(*const Vocab, *const c_char, i32, *mut i32, i32, bool, bool) -> i32;
    llama_token_to_piece(*const Vocab, i32, *mut c_char, i32, i32, bool) -> i32;
    llama_init_from_model(*mut Model, Room) -> *mut Context;
    llama_free(*mut Context);
    llama_n_ctx_seq(*const Context) -> u32;
    llama_n_batch(*const Context) -> u32;
    llama_n_ubatch(*const Context) -> u32;
    llama_n_seq_max(*const Context) -> u32;
    llama_set_n_threads(*mut Context, i32, i32);
    llama_set_embeddings(*mut Context, bool);
    llama_pooling_type(*const Context) -> c_int;
    llama_get_memory(*const Context) -> *mut Memory;
    llama_memory_clear(*mut Memory, bool);
    llama_memory_seq_rm(*mut Memory, i32, i32, i32) -> bool;
    llama_memory_seq_pos_max(*mut Memory, i32) -> i32;
    llama_batch_ext_init(*mut Context) -> *mut Batch;
    llama_batch_ext_free(*mut Batch);
    llama_batch_ext_clear(*mut Batch);
    llama_batch_ext_add_token(*mut Batch, i32, i32) -> i32;
    llama_batch_ext_set_pos(*mut Batch, i32, *const i32) -> bool;
    llama_batch_ext_set_output_logits(*mut Batch, i32, bool) -> bool;
    llama_process(*mut Context, c_int, *mut Batch) -> i32;
    llama_get_logits_ith(*mut Context, i32) -> *mut f32;
    llama_get_embeddings_seq(*mut Context, i32) -> *mut f32;
    llama_state_seq_get_size(*mut Context, i32) -> usize;
    llama_state_seq_get_data(*mut Context, *mut u8, usize, i32) -> usize;
    llama_state_seq_set_data(*mut Context, *const u8, usize, i32) -> usize;
}

/// What reads pictures. Its settings grow as the others do: the same is done.
pub mod sight {
    use std::ffi::{c_char, c_int, c_void};
    use std::path::Path;

    use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    use oo_ggml::Fault;

    use super::{Context, Model, Say, MORE};

    #[repr(C)]
    pub struct Eyes(c_void);
    #[repr(C)]
    pub struct Bitmap(c_void);
    #[repr(C)]
    pub struct Chunks(c_void);
    #[repr(C)]
    pub struct Chunk(c_void);

    /// The start of `mtmd_context_params`; its truths are bytes here, so that any version's are read as they are.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Asked {
        pub on_card: u8,
        pub card: *mut c_void,
        pub timed: u8,
        pub threads: c_int,
        pub old_mark: *const c_char,
        pub mark: *const c_char,
        pub look: c_int,
        pub warms: u8,
        pub least: c_int,
        pub most: c_int,
        more: [u64; MORE / 8],
    }

    /// `mtmd_helper_init_opt`, passed on as the library filled it.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct How([u64; MORE / 8]);

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Meta {
        /// 1 is a picture.
        pub kind: c_int,
        pub width: u32,
        pub height: u32,
        rate: i32,
        lasts: f32,
        frames: i32,
        more: [u64; 8],
    }

    #[repr(C)]
    pub struct Made {
        pub bitmap: *mut Bitmap,
        pub video: *mut c_void,
    }

    #[repr(C)]
    pub struct Text {
        pub text: *const c_char,
        pub len: usize,
        pub start: bool,
        pub own: bool,
    }

    table! {
        "libmtmd"
        mtmd_helper_log_set(Option<Say>, *mut c_void);
        mtmd_context_params_default() -> Asked;
        mtmd_init_from_file(*const c_char, *const Model, Asked) -> *mut Eyes;
        mtmd_free(*mut Eyes);
        mtmd_support_vision(*const Eyes) -> bool;
        mtmd_get_marker(*const Eyes) -> *const c_char;
        mtmd_decode_use_non_causal(*const Eyes, *const Chunk) -> bool;
        mtmd_helper_init_opt_default() -> How;
        mtmd_helper_get_media_meta(*const u8, usize, How, *mut Meta) -> i32;
        mtmd_helper_bitmap_init_from_buf(*const Eyes, *const u8, usize, bool, How) -> Made;
        mtmd_bitmap_get_nx(*const Bitmap) -> u32;
        mtmd_bitmap_get_ny(*const Bitmap) -> u32;
        mtmd_bitmap_get_id(*const Bitmap) -> *const c_char;
        mtmd_bitmap_free(*mut Bitmap);
        mtmd_input_chunks_init() -> *mut Chunks;
        mtmd_input_chunks_size(*const Chunks) -> usize;
        mtmd_input_chunks_get(*const Chunks, usize) -> *const Chunk;
        mtmd_input_chunks_free(*mut Chunks);
        mtmd_input_chunk_get_type(*const Chunk) -> c_int;
        mtmd_input_chunk_get_tokens_text(*const Chunk, *mut usize) -> *const i32;
        mtmd_input_chunk_get_n_tokens(*const Chunk) -> usize;
        mtmd_input_chunk_get_n_pos(*const Chunk) -> i32;
        mtmd_tokenize(*const Eyes, *mut Chunks, *const Text, *const *const Bitmap, usize) -> i32;
        mtmd_helper_eval_chunk_single(*mut Eyes, *mut Context, *const Chunk, i32, i32, i32, bool, *mut i32) -> i32;
    }
}
