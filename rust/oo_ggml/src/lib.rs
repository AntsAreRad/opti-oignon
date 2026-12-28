//! ggml behind a small safe surface.
//!
//! ggml stops the process when it is asked for what makes no sense, and trusts every pointer. Here every operation is
//! checked against what it needs before ggml is called: what does not fit is a `Fault`. The library itself is found on
//! the machine, unmodified, and refused if it is not of the known series.
#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]
mod store;
mod table;
mod work;

use std::ffi::{c_char, c_int, CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

pub use store::{Shape, Store};
pub use work::{Again, Bend, Graph, Node, Rope, Runner, SUMMED_ON_CARDS};

/// Why something is not done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault(pub String);

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Fault {}

pub(crate) fn fault<T>(why: impl Into<String>) -> Result<T, Fault> {
    Err(Fault(why.into()))
}

/// How the numbers of a tensor are written: ggml's own number for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind(u32);

/// Every way of writing numbers a processor's kernels multiply by: how many go in a block, and its bytes.
const KINDS: [(u32, u64, u64); 22] = [
    (0, 1, 4), (1, 1, 2), (2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34), (10, 256, 84), (11, 256, 110), (12, 256, 144),
    (13, 256, 176), (14, 256, 210), (16, 256, 66), (17, 256, 74), (18, 256, 98), (19, 256, 50), (20, 32, 18), (21, 256, 110), (22, 256, 82),
    (23, 256, 136), (29, 256, 56), (30, 1, 2),
];

impl Kind {
    pub const F32: Kind = Kind(0);
    pub const F16: Kind = Kind(1);
    const I32: Kind = Kind(26);
    const I64: Kind = Kind(27);

    /// The kind of this number, if it is one a model's weights may have here.
    pub fn of(id: u32) -> Option<Kind> {
        KINDS.iter().any(|known| known.0 == id).then_some(Kind(id))
    }

    /// Numbers a block, and its bytes.
    pub fn block(self) -> (u64, u64) {
        let other = if self == Kind::I64 { 8 } else { 4 };
        KINDS.iter().find(|known| known.0 == self.0).map_or((1, other), |known| (known.1, known.2))
    }

    fn id(self) -> c_int {
        self.0 as c_int
    }

    /// The bytes of a tensor of these dimensions, if there is such a tensor.
    pub fn bytes(self, dims: [u64; 4]) -> Option<u64> {
        let (count, size) = self.block();
        if dims.contains(&0) || dims[0] % count != 0 {
            return None;
        }
        let bytes = dims[1..].iter().try_fold((dims[0] / count).checked_mul(size)?, |bytes, &dim| bytes.checked_mul(dim))?;
        (bytes <= i64::MAX as u64 / 2).then_some(bytes)
    }
}

/// How threads are made that stay from one graph to the next. Without them ggml makes and ends its threads for each
/// graph, and for each part of one that goes from a card to the processor.
#[derive(Clone, Copy)]
struct Crews {
    new: unsafe extern "C" fn(*mut table::CrewOf) -> *mut table::Crew,
    free: unsafe extern "C" fn(*mut table::Crew),
    give: unsafe extern "C" fn(*mut table::Backend, *mut table::Crew),
}

/// The library, loaded once for the life of the process.
pub struct Ggml {
    pub(crate) table: table::Table,
    pub(crate) processor: NonNull<table::Device>,
    set_threads: unsafe extern "C" fn(*mut table::Backend, c_int),
    crews: Option<Crews>,
    folder: PathBuf,
    pub version: String,
}

// SAFETY: the table is of functions ggml lets any thread call, and the device is one of its own that never goes away.
unsafe impl Send for Ggml {}
unsafe impl Sync for Ggml {}

/// A graphics card a model may be put on.
#[derive(Clone, Debug)]
pub struct Card {
    device: NonNull<table::Device>,
    pub name: String,
    pub model: String,
    pub ggml: String,
}

// SAFETY: a device of ggml's own list, which never goes away and which any thread may name.
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

impl Card {
    /// ggml's own name for it, for a library that shares this ggml.
    pub fn device(&self) -> *mut std::ffi::c_void {
        self.device.as_ptr().cast()
    }
}

impl fmt::Debug for Ggml {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ggml {} of {}", self.version, self.folder.display())
    }
}

impl Ggml {
    /// The ggml of this folder, which the caller trusts as it would a program it starts: opening it runs it.
    pub fn open(folder: &Path) -> Result<&'static Ggml, Fault> {
        // A folder that is refused leaves nothing behind it: another may be tried.
        static HELD: Mutex<Option<&'static Ggml>> = Mutex::new(None);
        let mut held = HELD.lock().unwrap_or_else(|held| held.into_inner());
        let held = match *held {
            Some(held) => held,
            None => held.insert(Box::leak(Box::new(Ggml::load(folder)?))),
        };
        if held.folder != folder {
            return fault(format!("another ggml is in use, that of {}", held.folder.display()));
        }
        Ok(held)
    }

    /// The folder it comes from.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// The cards of this machine, through the libraries of one of ggml's own folders (`cuda_v13`, `vulkan`). None is
    /// asked for before this is called, and one that is not there is no error: the list is empty.
    pub fn cards(&self, kind: &str) -> Result<Vec<Card>, Fault> {
        // One library a kind, once: ggml counts its devices again each time it is loaded.
        static LOADED: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let mut loaded = LOADED.lock().unwrap_or_else(|held| held.into_inner());
        let Some((family, _)) = kind.split_once('_').or(Some((kind, ""))).filter(|kind| ["cuda", "vulkan"].contains(&kind.0)) else {
            return fault(format!("the kind of card {} is not known here", kind.escape_debug()));
        };
        if loaded.iter().any(|other| other != kind && other.starts_with(family)) {
            return fault("another library for these cards is in use");
        }
        if !loaded.iter().any(|other| other == kind) {
            let path = self.folder.join(kind).join(format!("libggml-{family}.so"));
            let path = CString::new(path.into_os_string().into_encoded_bytes()).map_err(|_| Fault("a path with a zero in it".into()))?;
            // SAFETY: a library of the folder the caller trusts; null says it finds no card or does not open.
            if unsafe { (self.table.ggml_backend_load)(path.as_ptr()) }.is_null() {
                return Ok(Vec::new());
            }
            loaded.push(kind.into());
        }
        // SAFETY: the devices are ggml's own and never go away; its texts are ended by a zero.
        unsafe {
            let mut cards = Vec::new();
            for at in 0..(self.table.ggml_backend_dev_count)() {
                let Some(device) = NonNull::new((self.table.ggml_backend_dev_get)(at)) else { continue };
                let text = |text: *const c_char| if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() };
                let name = text((self.table.ggml_backend_dev_name)(device.as_ptr()));
                // 1 is a card with a memory of its own.
                if (self.table.ggml_backend_dev_type)(device.as_ptr()) != 1 || !name.to_lowercase().starts_with(family) {
                    continue;
                }
                cards.push(Card { device, name, model: text((self.table.ggml_backend_dev_description)(device.as_ptr())), ggml: self.version.clone() });
            }
            Ok(cards)
        }
    }

    /// The processor under the name of a card: what is on it and what is off it are then two, as they are with one, on a
    /// machine that has none.
    pub fn processor_as_card(&self) -> Card {
        Card { device: self.processor, name: "CPU".into(), model: "the processor".into(), ggml: self.version.clone() }
    }

    /// The memory of a card, free and in all, as it is now.
    pub fn room(&self, card: &Card) -> (u64, u64) {
        let (mut free, mut all) = (0, 0);
        // SAFETY: a device of ggml, and two places to write to.
        unsafe { (self.table.ggml_backend_dev_memory)(card.device.as_ptr(), &mut free, &mut all) };
        (free as u64, all as u64)
    }

    fn load(folder: &Path) -> Result<Ggml, Fault> {
        // A name with no folder would be looked for all over the machine.
        if !folder.is_absolute() {
            return fault("a folder of ggml with no whole path");
        }
        // SAFETY: the libraries of one folder, which the caller trusts.
        let table = unsafe { table::Table::open(&folder.join("libggml-base.so"), &folder.join("libggml.so")) }?;
        let version = table.check()?;
        for (id, count, size) in KINDS {
            // SAFETY: plain functions of a number below ggml's own count of kinds.
            let own = unsafe { ((table.ggml_blck_size)(id as c_int), (table.ggml_type_size)(id as c_int)) };
            if own != (count as i64, size as usize) {
                return fault(format!("ggml {version} writes the kind {id} in another way"));
            }
        }
        let best = best_for_this_processor(folder)?;
        let best = CString::new(best.into_os_string().into_encoded_bytes()).map_err(|_| Fault("a path with a zero in it".into()))?;
        // SAFETY: a library of the same folder; the device and the function are checked for null before they are used.
        unsafe {
            if (table.ggml_backend_load)(best.as_ptr()).is_null() {
                return fault("ggml does not take its own library for this processor");
            }
            let processor = NonNull::new((table.ggml_backend_dev_by_type)(0)).ok_or_else(|| Fault("ggml finds no processor".into()))?;
            let registry = (table.ggml_backend_dev_backend_reg)(processor.as_ptr());
            let set = (table.ggml_backend_reg_get_proc_address)(registry, c"ggml_backend_set_n_threads".as_ptr());
            if set.is_null() {
                return fault("ggml does not let its threads be counted");
            }
            let set_threads = std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(*mut table::Backend, c_int)>(set);
            let known = |name: &CStr| Some((table.ggml_backend_reg_get_proc_address)(registry, name.as_ptr())).filter(|found| !found.is_null());
            let crews = match (known(c"ggml_threadpool_new"), known(c"ggml_threadpool_free"), known(c"ggml_backend_cpu_set_threadpool")) {
                (Some(new), Some(free), Some(give)) => Some(Crews {
                    new: std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(*mut table::CrewOf) -> *mut table::Crew>(new),
                    free: std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(*mut table::Crew)>(free),
                    give: std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(*mut table::Backend, *mut table::Crew)>(give),
                }),
                _ => None,
            };
            Ok(Ggml { table, processor, set_threads, crews, folder: folder.into(), version })
        }
    }
}

/// The library made for a processor nearest to this one: ggml's own way of choosing, over this folder alone.
fn best_for_this_processor(folder: &Path) -> Result<PathBuf, Fault> {
    let list = std::fs::read_dir(folder).map_err(|why| Fault(format!("{}: {why}", folder.display())))?;
    let mut best: Option<(c_int, PathBuf)> = None;
    for path in list.flatten().map(|entry| entry.path()) {
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        if !name.starts_with("libggml-cpu") || !name.ends_with(".so") {
            continue;
        }
        // SAFETY: as in `load`; a library with no score is the only one of its folder.
        let score = unsafe {
            let Ok(library) = Library::open(Some(&path), RTLD_NOW | RTLD_LOCAL) else { continue };
            let score = library.get::<unsafe extern "C" fn() -> c_int>(b"ggml_backend_score\0").map_or(1, |score| score());
            score
        };
        if score > 0 && best.as_ref().is_none_or(|best| (score, &path) > (best.0, &best.1)) {
            best = Some((score, path));
        }
    }
    best.map(|best| best.1).ok_or_else(|| Fault(format!("no ggml for this processor in {}", folder.display())))
}

/// A number no other store nor graph of this process has.
pub(crate) fn fresh() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn name_of(name: &str) -> [c_char; 64] {
    let mut out = [0; 64];
    name.bytes().filter(|byte| *byte != 0).take(63).enumerate().for_each(|(at, byte)| out[at] = byte as c_char);
    out
}
