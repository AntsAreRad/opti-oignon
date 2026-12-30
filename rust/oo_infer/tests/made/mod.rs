//! A GGUF file made by hand, for the suites.
#![allow(dead_code)]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use oo_ggml::Ggml;
use oo_infer::parts::Means;

/// A GGUF file written piece by piece, as ggml writes it.
#[derive(Clone)]
pub struct Made {
    pub version: u32,
    pub pairs: Vec<Vec<u8>>,
    pub tensors: Vec<Vec<u8>>,
    pub alignment: usize,
    /// The tensors' bytes.
    pub data: usize,
}

pub fn text(words: &[u8]) -> Vec<u8> {
    [&(words.len() as u64).to_le_bytes()[..], words].concat()
}

pub fn pair(key: &str, kind: u32, value: &[u8]) -> Vec<u8> {
    [&text(key.as_bytes())[..], &kind.to_le_bytes(), value].concat()
}

pub fn array(kind: u32, count: u64, raw: &[u8]) -> Vec<u8> {
    [&kind.to_le_bytes()[..], &count.to_le_bytes(), raw].concat()
}

pub fn tensor(name: &str, dims: &[u64], kind: u32, at: u64) -> Vec<u8> {
    let mut out = text(name.as_bytes());
    out.extend((dims.len() as u32).to_le_bytes());
    dims.iter().for_each(|dim| out.extend(dim.to_le_bytes()));
    out.extend(kind.to_le_bytes());
    out.extend(at.to_le_bytes());
    out
}

impl Made {
    pub fn new() -> Made {
        Made { version: 3, pairs: Vec::new(), tensors: Vec::new(), alignment: 32, data: 0 }
    }

    pub fn with(mut self, key: &str, kind: u32, value: &[u8]) -> Made {
        self.pairs.push(pair(key, kind, value));
        self
    }

    /// The same, this key said otherwise.
    pub fn instead(mut self, key: &str, kind: u32, value: &[u8]) -> Made {
        self.pairs.retain(|pair| !pair.starts_with(&text(key.as_bytes())));
        self.with(key, kind, value)
    }

    pub fn holding(mut self, name: &str, dims: &[u64], kind: u32, at: u64, data: usize) -> Made {
        self.tensors.push(tensor(name, dims, kind, at));
        self.data = data;
        self
    }

    pub fn header(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.pairs.len() as u64).to_le_bytes());
        out.extend(self.pairs.concat());
        out.extend(self.tensors.concat());
        out
    }

    pub fn file(&self) -> Vec<u8> {
        let mut out = self.header();
        out.resize(out.len().next_multiple_of(self.alignment) + self.data, 0);
        out
    }
    /// The file of a small model: its tensors one after the other, each of the kind `kind` gives for its name.
    pub fn model(mut self, tensors: &Tensors, kind: impl Fn(&str) -> u32) -> PathBuf {
        let mut data = Vec::new();
        for (name, width, numbers) in tensors {
            let kind = kind(name);
            // Matrices for some of the words each, six in one tensor.
            let rows = (numbers.len() / width) as u64;
            let dims = if name.contains("_exps") {
                vec![*width as u64, rows / 6, 6]
            } else if name.starts_with("v.patch_embd.weight") {
                // What looks at a square of a picture, in three colours.
                vec![*width as u64, *width as u64, 3, rows / *width as u64 / 3]
            } else {
                vec![*width as u64, rows]
            };
            self = self.holding(name, &dims, kind, data.len() as u64, 0);
            data.extend(numbers.iter().flat_map(|number| number.to_le_bytes()).take(if kind == 1 { 2 * numbers.len() } else { usize::MAX }));
            data.resize(data.len().next_multiple_of(32), 0);
        }
        let mut raw = self.header();
        raw.resize(raw.len().next_multiple_of(32), 0);
        raw.extend(data);
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!("oo_infer_{}_{}.gguf", std::process::id(), NEXT.fetch_add(1, Relaxed)));
        std::fs::write(&path, raw).unwrap();
        path
    }
}

/// Tensors by name: the width of a row, and the numbers.
pub type Tensors = Vec<(String, usize, Vec<f32>)>;

pub fn rows<'t>(tensors: &'t Tensors, name: &str) -> Vec<&'t [f32]> {
    let (_, width, numbers) = tensors.iter().find(|tensor| tensor.0 == name).unwrap();
    numbers.chunks(*width).collect()
}

/// Each row of a matrix with a vector.
pub fn through(tensors: &Tensors, name: &str, x: &[f32]) -> Vec<f32> {
    rows(tensors, name).iter().map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// Numbers from minus a half to a half, the same each time.
pub fn chances() -> impl FnMut() -> f32 {
    let mut state = 7u64;
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// The widest gap between two rows of numbers.
pub fn far(one: &[f32], two: &[f32]) -> f32 {
    assert_eq!(one.len(), two.len());
    one.iter().zip(two).map(|(one, two)| (one - two).abs()).fold(0.0, |most, one| if one.is_nan() { f32::INFINITY } else { most.max(one) })
}

/// The ggml that Ollama ships, if this machine has one.
pub fn ggml() -> Option<&'static Ggml> {
    let folder = ["/usr/local/lib/ollama", "/usr/lib/ollama"].into_iter().find(|folder| Path::new(folder).join("libggml-base.so").exists());
    if folder.is_none() {
        println!("NOT PLAYED: no ggml on this machine");
    }
    folder.map(|folder| Ggml::open(Path::new(folder)).unwrap())
}

/// So many threads, and more memory than any model of these suites takes.
pub fn on(threads: u16) -> Means {
    Means { threads, bytes: 1 << 30 }
}
