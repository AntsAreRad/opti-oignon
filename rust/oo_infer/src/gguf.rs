//! The reader of GGUF files, versions 2 and 3: the metadata, kept with their types, and the table of tensors.
//!
//! No length a file declares is believed: it is held to the bytes left in the file, then to the bounds below, before
//! anything is allocated. A refusal carries one reason of a closed set, those of the application's reference reader
//! (`opti_oignon/model_manager.py`) and four that ggml's own reader makes: an empty key, a key given twice, an array
//! of arrays, tensors that do not follow each other.
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

/// ggml's own limits: a tensor's name in bytes, its dimensions.
const MAX_NAME: u64 = 63;
const MAX_DIMS: u32 = 4;
/// A key's length, as the format says.
const MAX_KEY: u64 = 65_535;
/// What a header may ask for, far above any model: its tensors, its pairs, the elements of all its arrays, its bytes.
const MAX_TENSORS: u64 = 1 << 17;
const MAX_PAIRS: u64 = 1 << 16;
const MAX_ELEMENTS: u64 = 1 << 24;
const MAX_HEADER: u64 = 1 << 28;
const DEFAULT_ALIGNMENT: u64 = 32;
/// The most that is allocated ahead of the bytes that fill it.
const AHEAD: usize = 1 << 20;

/// Why a file is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    BadMagic,
    UnsupportedVersion,
    TooManyTensors,
    TooManyPairs,
    NameTooLong,
    ArrayTooLong,
    HeaderTooLong,
    NestedArray,
    UnknownValueType,
    BadText,
    EmptyKey,
    DuplicateKey,
    BadAlignment,
    BadDimensions,
    UnknownTensorType,
    PartialBlock,
    MisalignedOffset,
    MisplacedTensor,
    PastEndOfFile,
    DuplicateTensor,
    Truncated,
    NotAFile,
    Unreadable,
}

impl Reason {
    pub const ALL: [Reason; 23] = [
        Reason::BadMagic,
        Reason::UnsupportedVersion,
        Reason::TooManyTensors,
        Reason::TooManyPairs,
        Reason::NameTooLong,
        Reason::ArrayTooLong,
        Reason::HeaderTooLong,
        Reason::NestedArray,
        Reason::UnknownValueType,
        Reason::BadText,
        Reason::EmptyKey,
        Reason::DuplicateKey,
        Reason::BadAlignment,
        Reason::BadDimensions,
        Reason::UnknownTensorType,
        Reason::PartialBlock,
        Reason::MisalignedOffset,
        Reason::MisplacedTensor,
        Reason::PastEndOfFile,
        Reason::DuplicateTensor,
        Reason::Truncated,
        Reason::NotAFile,
        Reason::Unreadable,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Reason::BadMagic => "bad_magic",
            Reason::UnsupportedVersion => "unsupported_version",
            Reason::TooManyTensors => "too_many_tensors",
            Reason::TooManyPairs => "too_many_pairs",
            Reason::NameTooLong => "name_too_long",
            Reason::ArrayTooLong => "array_too_long",
            Reason::HeaderTooLong => "header_too_long",
            Reason::NestedArray => "nested_array",
            Reason::UnknownValueType => "unknown_value_type",
            Reason::BadText => "bad_text",
            Reason::EmptyKey => "empty_key",
            Reason::DuplicateKey => "duplicate_key",
            Reason::BadAlignment => "bad_alignment",
            Reason::BadDimensions => "bad_dimensions",
            Reason::UnknownTensorType => "unknown_tensor_type",
            Reason::PartialBlock => "partial_block",
            Reason::MisalignedOffset => "misaligned_offset",
            Reason::MisplacedTensor => "misplaced_tensor",
            Reason::PastEndOfFile => "past_end_of_file",
            Reason::DuplicateTensor => "duplicate_tensor",
            Reason::Truncated => "truncated",
            Reason::NotAFile => "not_a_file",
            Reason::Unreadable => "unreadable",
        }
    }
}

/// A file refused, and what was seen of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub reason: Reason,
    pub detail: String,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.reason.name())?;
        if self.detail.is_empty() {
            return Ok(());
        }
        write!(f, ": {}", self.detail)
    }
}

impl std::error::Error for Refusal {}

fn refuse<T>(reason: Reason, detail: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal { reason, detail: detail.into() })
}

/// How a tensor's elements are laid out: `block` elements in `bytes` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub id: u32,
    pub name: &'static str,
    pub block: u64,
    pub bytes: u64,
}

/// ggml's tensor types, by their number in a file. ggml withdrew 4, 5, 31 to 33 and 36 to 38.
pub const LAYOUTS: [Layout; 36] = [
    layout(0, "F32", 1, 4),
    layout(1, "F16", 1, 2),
    layout(2, "Q4_0", 32, 18),
    layout(3, "Q4_1", 32, 20),
    layout(6, "Q5_0", 32, 22),
    layout(7, "Q5_1", 32, 24),
    layout(8, "Q8_0", 32, 34),
    layout(9, "Q8_1", 32, 36),
    layout(10, "Q2_K", 256, 84),
    layout(11, "Q3_K", 256, 110),
    layout(12, "Q4_K", 256, 144),
    layout(13, "Q5_K", 256, 176),
    layout(14, "Q6_K", 256, 210),
    layout(15, "Q8_K", 256, 292),
    layout(16, "IQ2_XXS", 256, 66),
    layout(17, "IQ2_XS", 256, 74),
    layout(18, "IQ3_XXS", 256, 98),
    layout(19, "IQ1_S", 256, 50),
    layout(20, "IQ4_NL", 32, 18),
    layout(21, "IQ3_S", 256, 110),
    layout(22, "IQ2_S", 256, 82),
    layout(23, "IQ4_XS", 256, 136),
    layout(24, "I8", 1, 1),
    layout(25, "I16", 1, 2),
    layout(26, "I32", 1, 4),
    layout(27, "I64", 1, 8),
    layout(28, "F64", 1, 8),
    layout(29, "IQ1_M", 256, 56),
    layout(30, "BF16", 1, 2),
    layout(34, "TQ1_0", 256, 54),
    layout(35, "TQ2_0", 256, 66),
    layout(39, "MXFP4", 32, 17),
    layout(40, "NVFP4", 64, 36),
    layout(41, "Q1_0", 128, 18),
    layout(42, "Q2_0", 64, 18),
    layout(43, "F8_E4M3", 1, 1),
];

const fn layout(id: u32, name: &'static str, block: u64, bytes: u64) -> Layout {
    Layout { id, name, block, bytes }
}

/// The type of a value that is neither a text nor an array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    U64,
    I64,
    F64,
}

impl Kind {
    fn of(id: u32) -> Option<Kind> {
        Some(match id {
            0 => Kind::U8,
            1 => Kind::I8,
            2 => Kind::U16,
            3 => Kind::I16,
            4 => Kind::U32,
            5 => Kind::I32,
            6 => Kind::F32,
            7 => Kind::Bool,
            10 => Kind::U64,
            11 => Kind::I64,
            12 => Kind::F64,
            _ => return None,
        })
    }

    fn width(self) -> usize {
        match self {
            Kind::U8 | Kind::I8 | Kind::Bool => 1,
            Kind::U16 | Kind::I16 => 2,
            Kind::U32 | Kind::I32 | Kind::F32 => 4,
            Kind::U64 | Kind::I64 | Kind::F64 => 8,
        }
    }

    fn read(self, raw: &[u8]) -> Number {
        let mut wide = [0u8; 8];
        wide[..self.width()].copy_from_slice(&raw[..self.width()]);
        let bits = u64::from_le_bytes(wide);
        // Each cast keeps the low bytes of the width that was read.
        match self {
            Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64 => Number::Whole(i128::from(bits)),
            Kind::I8 => Number::Whole(i128::from(bits as u8 as i8)),
            Kind::I16 => Number::Whole(i128::from(bits as u16 as i16)),
            Kind::I32 => Number::Whole(i128::from(bits as u32 as i32)),
            Kind::I64 => Number::Whole(i128::from(bits as i64)),
            Kind::F32 => Number::Real(f64::from(f32::from_bits(bits as u32))),
            Kind::F64 => Number::Real(f64::from_bits(bits)),
            Kind::Bool => Number::Truth(bits != 0),
        }
    }
}

const TEXT: u32 = 8;
const ARRAY: u32 = 9;

/// A value that is neither a text nor an array.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    Whole(i128),
    Real(f64),
    Truth(bool),
}

/// Texts one after the other in one block: a vocabulary has hundreds of thousands. They are bytes: a token may be a
/// part of a character.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Texts {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

impl Texts {
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get(&self, at: usize) -> Option<&[u8]> {
        let end = *self.ends.get(at)?;
        let start = if at == 0 { 0 } else { self.ends[at - 1] };
        Some(&self.bytes[start..end])
    }

    pub fn iter(&self) -> impl Iterator<Item = &[u8]> {
        (0..self.len()).filter_map(|at| self.get(at))
    }
}

/// Numbers of one type, as the file holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Numbers {
    kind: Kind,
    raw: Vec<u8>,
}

impl Numbers {
    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn len(&self) -> usize {
        self.raw.len() / self.kind.width()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = Number> + '_ {
        self.raw.chunks_exact(self.kind.width()).map(|raw| self.kind.read(raw))
    }
}

/// What a key says.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    One(Kind, Number),
    Text(Vec<u8>),
    Numbers(Numbers),
    Texts(Texts),
}

/// A tensor: where its bytes are, from the start of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    /// Its four dimensions, those the file does not give being 1.
    pub dims: [u64; 4],
    pub layout: Layout,
    pub at: u64,
    pub bytes: u64,
}

/// What a file says it holds, all of it checked.
#[derive(Clone, Debug, PartialEq)]
pub struct Gguf {
    pub version: u32,
    pub alignment: u64,
    /// Where the tensors' bytes start.
    pub data: u64,
    pub pairs: Vec<(String, Value)>,
    pub tensors: Vec<Tensor>,
    keys: HashMap<String, usize>,
    names: HashMap<String, usize>,
}

impl Gguf {
    /// Read the file at `path`: a regular file, not through a link, without waiting on a pipe.
    pub fn open(path: &Path) -> Result<Gguf, Refusal> {
        use rustix::fs::{Mode, OFlags};

        let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
        let file = match rustix::fs::open(path, flags, Mode::empty()) {
            Ok(held) => File::from(held),
            Err(rustix::io::Errno::LOOP) => return refuse(Reason::NotAFile, "a link"),
            Err(why) => return refuse(Reason::Unreadable, why.to_string()),
        };
        let seen = file.metadata().map_err(|why| Refusal { reason: Reason::Unreadable, detail: why.to_string() })?;
        if !seen.is_file() {
            return refuse(Reason::NotAFile, "");
        }
        Gguf::read(BufReader::with_capacity(AHEAD, file), seen.len())
    }

    /// Read the header of a file of `size` bytes.
    pub fn read(source: impl Read, size: u64) -> Result<Gguf, Refusal> {
        let mut from = Source { source, at: 0, size, elements: MAX_ELEMENTS };
        if from.take(4)? != b"GGUF" {
            return refuse(Reason::BadMagic, "");
        }
        let version = from.u32()?;
        if version != 2 && version != 3 {
            return refuse(Reason::UnsupportedVersion, version.to_string());
        }
        let tensor_count = from.u64()?;
        if tensor_count > MAX_TENSORS {
            return refuse(Reason::TooManyTensors, tensor_count.to_string());
        }
        let pair_count = from.u64()?;
        if pair_count > MAX_PAIRS {
            return refuse(Reason::TooManyPairs, pair_count.to_string());
        }
        let mut pairs: Vec<(String, Value)> = Vec::new();
        let mut keys = HashMap::new();
        for _ in 0..pair_count {
            let key = from.name(MAX_KEY)?;
            if key.is_empty() {
                return refuse(Reason::EmptyKey, "");
            }
            let value = from.value()?;
            if keys.insert(key.clone(), pairs.len()).is_some() {
                return refuse(Reason::DuplicateKey, key);
            }
            pairs.push((key, value));
        }
        let alignment = match keys.get("general.alignment").map(|&at| &pairs[at].1) {
            None => DEFAULT_ALIGNMENT,
            Some(Value::One(Kind::U32, Number::Whole(given))) => u64::try_from(*given).unwrap_or(0),
            Some(_) => return refuse(Reason::BadAlignment, "not a u32"),
        };
        if !alignment.is_power_of_two() {
            return refuse(Reason::BadAlignment, alignment.to_string());
        }
        let mut tensors = Vec::new();
        let mut seen = HashSet::new();
        // Each tensor starts where the one before it ends, filled up to the alignment.
        let mut next: u64 = 0;
        for _ in 0..tensor_count {
            let tensor = from.tensor(alignment)?;
            if !seen.insert(tensor.name.clone()) {
                return refuse(Reason::DuplicateTensor, tensor.name);
            }
            if tensor.at != next {
                return refuse(Reason::MisplacedTensor, format!("{} at {}, expected {next}", tensor.name, tensor.at));
            }
            next = match next.checked_add(tensor.bytes).and_then(|end| end.checked_next_multiple_of(alignment)) {
                Some(end) => end,
                None => return refuse(Reason::PastEndOfFile, tensor.name),
            };
            tensors.push(tensor);
        }
        // The header is at most MAX_HEADER bytes, and the alignment a u32: neither sum can overflow.
        let data = from.at.next_multiple_of(alignment);
        for tensor in &mut tensors {
            tensor.at = match tensor.at.checked_add(data) {
                Some(at) if at.checked_add(tensor.bytes).is_some_and(|end| end <= size) => at,
                _ => return refuse(Reason::PastEndOfFile, tensor.name.clone()),
            };
        }
        let names = tensors.iter().enumerate().map(|(at, tensor)| (tensor.name.clone(), at)).collect();
        Ok(Gguf { version, alignment, data, pairs, tensors, keys, names })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.keys.get(key).map(|&at| &self.pairs[at].1)
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.names.get(name).map(|&at| &self.tensors[at])
    }

    /// The text of `key`; None when it is absent, of another type, or not UTF-8.
    pub fn text(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            Value::Text(bytes) => std::str::from_utf8(bytes).ok(),
            _ => None,
        }
    }

    /// The whole number of `key`, when it is one that is not negative and fits.
    pub fn whole(&self, key: &str) -> Option<u64> {
        match self.get(key)? {
            Value::One(_, Number::Whole(given)) => u64::try_from(*given).ok(),
            _ => None,
        }
    }

    pub fn real(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::One(_, Number::Real(given)) => Some(*given),
            _ => None,
        }
    }

    pub fn truth(&self, key: &str) -> Option<bool> {
        match self.get(key)? {
            Value::One(_, Number::Truth(given)) => Some(*given),
            _ => None,
        }
    }

    pub fn texts(&self, key: &str) -> Option<&Texts> {
        match self.get(key)? {
            Value::Texts(given) => Some(given),
            _ => None,
        }
    }

    pub fn numbers(&self, key: &str) -> Option<&Numbers> {
        match self.get(key)? {
            Value::Numbers(given) => Some(given),
            _ => None,
        }
    }
}

/// Little-endian reads that never go past the file's end, nor past what a header may be.
struct Source<R> {
    source: R,
    at: u64,
    size: u64,
    /// The array elements the header may still declare.
    elements: u64,
}

impl<R: Read> Source<R> {
    /// Hold `count` more bytes to the file and to a header's bound.
    fn room(&mut self, count: u64) -> Result<usize, Refusal> {
        if count > self.size - self.at {
            return refuse(Reason::Truncated, format!("{count} bytes wanted at {} of {}", self.at, self.size));
        }
        if count > MAX_HEADER - self.at {
            return refuse(Reason::HeaderTooLong, format!("over {MAX_HEADER} bytes"));
        }
        Ok(count as usize)
    }

    fn append(&mut self, count: u64, out: &mut Vec<u8>) -> Result<(), Refusal> {
        let count = self.room(count)?;
        out.reserve(count.min(AHEAD));
        let got = (&mut self.source).take(count as u64).read_to_end(out);
        self.at += count as u64;
        match got {
            Ok(got) if got == count => Ok(()),
            Ok(_) => refuse(Reason::Truncated, "the file ended before its size"),
            Err(why) => refuse(Reason::Unreadable, why.to_string()),
        }
    }

    fn take(&mut self, count: u64) -> Result<Vec<u8>, Refusal> {
        let mut out = Vec::new();
        self.append(count, &mut out)?;
        Ok(out)
    }

    fn word<const N: usize>(&mut self) -> Result<[u8; N], Refusal> {
        self.room(N as u64)?;
        let mut out = [0; N];
        self.at += N as u64;
        match self.source.read_exact(&mut out) {
            Ok(()) => Ok(out),
            Err(why) if why.kind() == io::ErrorKind::UnexpectedEof => refuse(Reason::Truncated, "the file ended before its size"),
            Err(why) => refuse(Reason::Unreadable, why.to_string()),
        }
    }

    fn u32(&mut self) -> Result<u32, Refusal> {
        Ok(u32::from_le_bytes(self.word()?))
    }

    fn u64(&mut self) -> Result<u64, Refusal> {
        Ok(u64::from_le_bytes(self.word()?))
    }

    /// A key or a tensor's name: UTF-8, at most `bound` bytes.
    fn name(&mut self, bound: u64) -> Result<String, Refusal> {
        let count = self.u64()?;
        if count > bound {
            return refuse(Reason::NameTooLong, format!("{count} bytes"));
        }
        let raw = self.take(count)?;
        String::from_utf8(raw).or_else(|_| refuse(Reason::BadText, "a name that is not UTF-8"))
    }

    fn value(&mut self) -> Result<Value, Refusal> {
        match self.u32()? {
            TEXT => {
                let count = self.u64()?;
                Ok(Value::Text(self.take(count)?))
            }
            ARRAY => self.array(),
            id => {
                let kind = kind_of(id)?;
                let raw = self.take(kind.width() as u64)?;
                Ok(Value::One(kind, kind.read(&raw)))
            }
        }
    }

    fn array(&mut self) -> Result<Value, Refusal> {
        let id = self.u32()?;
        let count = self.u64()?;
        if id == ARRAY {
            return refuse(Reason::NestedArray, "");
        }
        let kind = if id == TEXT { None } else { Some(kind_of(id)?) };
        if count > self.elements {
            return refuse(Reason::ArrayTooLong, format!("{count} elements"));
        }
        self.elements -= count;
        if let Some(kind) = kind {
            // At most MAX_ELEMENTS times eight.
            let raw = self.take(count * kind.width() as u64)?;
            return Ok(Value::Numbers(Numbers { kind, raw }));
        }
        let mut texts = Texts::default();
        for _ in 0..count {
            let length = self.u64()?;
            self.append(length, &mut texts.bytes)?;
            texts.ends.push(texts.bytes.len());
        }
        Ok(Value::Texts(texts))
    }

    /// One line of the table; `at` is still counted from the start of the tensors' bytes.
    fn tensor(&mut self, alignment: u64) -> Result<Tensor, Refusal> {
        let name = self.name(MAX_NAME)?;
        let given = self.u32()?;
        if given > MAX_DIMS {
            return refuse(Reason::BadDimensions, format!("{name}: {given} dimensions"));
        }
        let mut dims = [1u64; 4];
        for dim in dims.iter_mut().take(given as usize) {
            *dim = self.u64()?;
        }
        // Without the zeros: a shape that is only empty by one of them is refused for what the others ask.
        let mut most: u64 = 1;
        for &dim in &dims {
            most = match most.checked_mul(dim.max(1)) {
                Some(more) if more <= i64::MAX as u64 => more,
                _ => return refuse(Reason::BadDimensions, format!("{name}: {dims:?}")),
            };
        }
        let elements = if dims.contains(&0) { 0 } else { most };
        let id = self.u32()?;
        let Some(&layout) = LAYOUTS.iter().find(|layout| layout.id == id) else {
            return refuse(Reason::UnknownTensorType, format!("{name}: {id}"));
        };
        if dims[0] % layout.block != 0 {
            return refuse(Reason::PartialBlock, format!("{name}: {dims:?} in blocks of {}", layout.block));
        }
        let Some(bytes) = (elements / layout.block).checked_mul(layout.bytes) else {
            return refuse(Reason::BadDimensions, format!("{name}: {dims:?}"));
        };
        let at = self.u64()?;
        if at % alignment != 0 {
            return refuse(Reason::MisalignedOffset, format!("{name}: {at} against {alignment}"));
        }
        Ok(Tensor { name, dims, layout, at, bytes })
    }
}

fn kind_of(id: u32) -> Result<Kind, Refusal> {
    Kind::of(id).ok_or_else(|| Refusal { reason: Reason::UnknownValueType, detail: id.to_string() })
}
