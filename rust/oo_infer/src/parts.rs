//! What every kind of model is put together from: the numbers its file says of itself, and its tensors, each looked for
//! by the name and the dimensions those numbers call for.
use std::fmt;
use std::fs::File;
use std::path::Path;

use oo_ggml::{Card, Fault, Ggml, Kind, Node, Shape, Store};
use rustix::fs::{Mode, OFlags};

use crate::gguf::Gguf;

/// Why a model is not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unfit(pub String);

impl fmt::Display for Unfit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unfit {}

impl From<Fault> for Unfit {
    fn from(why: Fault) -> Unfit {
        Unfit(why.0)
    }
}

pub(crate) fn unfit<T>(why: impl Into<String>) -> Result<T, Unfit> {
    Err(Unfit(why.into()))
}

/// What a model may take of the machine it runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Means {
    pub threads: u16,
    /// The most memory it takes, its weights aside: a small file may ask for any amount.
    pub bytes: u64,
}

/// What a model gives, and so what it costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nature {
    /// A text word by word: it keeps what it read.
    Writer,
    /// One vector for a text, read whole.
    Encoder,
    /// A vector from a vector: no words, and nothing kept.
    Predictor,
}

impl Nature {
    /// By the family the file says it is of; none if it is not known here.
    pub fn of(file: &Gguf) -> Option<Nature> {
        match file.text("general.architecture")? {
            "nomic-bert" => Some(Nature::Encoder),
            "latent-predictor" => Some(Nature::Predictor),
            // One made to give a vector writes nothing, and is not run here.
            family if crate::writer::known(family) => file.whole(&format!("{family}.pooling_type")).is_none_or(|how| how == 0).then_some(Nature::Writer),
            _ => None,
        }
    }
}

/// The header of a model file, read from the very file that is then mapped.
pub fn open(path: &Path) -> Result<(File, Gguf), Unfit> {
    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC;
    let file = File::from(rustix::fs::open(path, flags, Mode::empty()).map_err(|why| Unfit(why.to_string()))?);
    let seen = file.metadata().map_err(|why| Unfit(why.to_string()))?;
    // A pipe with no one at its other end would be waited for.
    if !seen.is_file() {
        return unfit("this is not a file");
    }
    let size = seen.len();
    let head = Gguf::read(&file, size).map_err(|why| Unfit(format!("{why}")))?;
    Ok((file, head))
}

/// What a file says of itself under the name of its family.
pub(crate) struct Keys<'f> {
    pub file: &'f Gguf,
    family: &'static str,
}

impl<'f> Keys<'f> {
    pub fn of(file: &'f Gguf, family: &'static str) -> Result<Keys<'f>, Unfit> {
        match file.text("general.architecture") {
            Some(said) if said == family => Ok(Keys { file, family }),
            said => unfit(format!("the family \"{}\" is not known here", said.unwrap_or_default().escape_debug())),
        }
    }

    pub fn name(&self, key: &str) -> String {
        format!("{}.{key}", self.family)
    }

    pub fn says(&self, key: &str) -> bool {
        self.file.get(&self.name(key)).is_some()
    }

    /// A whole number from one to `most`.
    pub fn whole(&self, key: &str, most: u64) -> Result<u64, Unfit> {
        match self.file.whole(&self.name(key)) {
            Some(whole) if (1..=most).contains(&whole) => Ok(whole),
            said => unfit(format!("{key} is {said:?}")),
        }
    }

    /// The same, or what is usual where the file says nothing.
    pub fn whole_or(&self, key: &str, most: u64, usual: u64) -> Result<u64, Unfit> {
        if self.says(key) { self.whole(key, most) } else { Ok(usual) }
    }

    pub fn real_or(&self, key: &str, usual: f32) -> Result<f32, Unfit> {
        if self.says(key) { self.real(key) } else { Ok(usual) }
    }

    /// A number above zero.
    pub fn real(&self, key: &str) -> Result<f32, Unfit> {
        match self.file.real(&self.name(key)) {
            Some(real) if (real as f32).is_finite() && real as f32 > 0.0 => Ok(real as f32),
            said => unfit(format!("{key} is {said:?}")),
        }
    }

    pub fn truth(&self, key: &str) -> Result<bool, Unfit> {
        self.file.truth(&self.name(key)).ok_or_else(|| Unfit(format!("{key} is not said to be or not to be")))
    }

    /// What would change the numbers and is not done here is refused, not passed over: under this start, no other keys.
    pub fn only(&self, start: &str, known: &[&str]) -> Result<(), Unfit> {
        let start = self.name(start);
        // One that ends with a point stands for all that start with it.
        let is = |key: &String, known: &str| if known.ends_with('.') { key.starts_with(&self.name(known)) } else { *key == self.name(known) };
        let other = |key: &&String| key.starts_with(&start) && !known.iter().any(|known| is(key, known));
        match self.file.pairs.iter().map(|pair| &pair.0).find(other) {
            Some(key) => unfit(format!("{} is not known here", key.escape_debug())),
            None => Ok(()),
        }
    }
}

/// The tensors a model asks for, one after the other.
pub(crate) struct Parts<'f> {
    file: &'f Gguf,
    shapes: Vec<Shape>,
    /// How the names start of tensors that are of another model in the same file: what sees, what writes ahead.
    aside: Vec<String>,
}

impl<'f> Parts<'f> {
    pub fn of(file: &'f Gguf) -> Parts<'f> {
        Parts { file, shapes: Vec::with_capacity(file.tensors.len()), aside: Vec::new() }
    }

    /// The place this one has in the store. What levels or shifts numbers is asked for in full precision.
    pub fn tensor(&mut self, name: String, dims: [u64; 2], level: bool) -> Result<usize, Unfit> {
        self.many(name, [dims[0], dims[1], 1], level)
    }

    /// The same, for as many matrices in one tensor.
    pub fn many(&mut self, name: String, dims: [u64; 3], level: bool) -> Result<usize, Unfit> {
        self.block(name, [dims[0], dims[1], dims[2], 1], level)
    }

    /// The same, in four dimensions.
    pub fn block(&mut self, name: String, dims: [u64; 4], level: bool) -> Result<usize, Unfit> {
        let Some(found) = self.file.tensor(&name) else { return unfit(format!("the file has no {name}")) };
        if found.dims != dims {
            return unfit(format!("{name} is of {:?}, not {dims:?}", found.dims));
        }
        let kind = Kind::of(found.layout.id).filter(|kind| !level || *kind == Kind::F32);
        let Some(kind) = kind else { return unfit(format!("{name} is written in {}", found.layout.name)) };
        self.shapes.push(Shape { name, kind, dims: found.dims, at: found.at });
        Ok(self.shapes.len() - 1)
    }

    /// The same, if the file has it.
    pub fn maybe(&mut self, name: String, dims: [u64; 2], level: bool) -> Result<Option<usize>, Unfit> {
        if self.file.tensor(&name).is_some() { self.tensor(name, dims, level).map(Some) } else { Ok(None) }
    }

    /// Those whose name starts so are of no use here, and that is as it should be.
    pub fn leave(&mut self, start: impl Into<String>) {
        self.aside.push(start.into());
    }

    /// A tensor that has its place, once more: one that is of use on a card and off it.
    pub fn again(&mut self, at: usize) -> usize {
        self.shapes.push(self.shapes[at].clone());
        self.shapes.len() - 1
    }

    /// All of them, read where they lie in the file.
    pub fn done(self, ggml: &'static Ggml, file: &File) -> Result<Store, Unfit> {
        self.used()?;
        Ok(Store::mapped(ggml, file, &self.shapes)?)
    }

    /// The same, those that `there` says brought to a card.
    pub fn placed(self, ggml: &'static Ggml, file: &File, card: Option<&Card>, there: impl Fn(usize, &str) -> bool) -> Result<Split, Unfit> {
        self.used()?;
        let there = |at: usize, shape: &Shape| card.is_some() && there(at, &shape.name);
        Split::of(&self.shapes, there, |shapes| Store::mapped(ggml, file, shapes), |shapes| match card {
            Some(card) => Store::carried(ggml, card, file, shapes),
            None => Err(Fault("no card".into())),
        })
    }

    /// One that was not asked for is refused.
    fn used(&self) -> Result<(), Unfit> {
        let asked: std::collections::HashSet<&str> = self.shapes.iter().map(|shape| shape.name.as_str()).collect();
        let aside = |name: &str| self.aside.iter().any(|start| name.starts_with(start.as_str()));
        if let Some(other) = self.file.tensors.iter().find(|other| !asked.contains(other.name.as_str()) && !aside(&other.name)) {
            return unfit(format!("{} has no use here", other.name.escape_debug()));
        }
        Ok(())
    }
}

/// Tensors of one list, some of them on a card.
pub(crate) struct Split {
    here: Store,
    there: Option<Store>,
    /// Of each: whether it is there, and its place.
    at: Vec<(bool, usize)>,
}

impl Split {
    pub fn of(
        shapes: &[Shape], there: impl Fn(usize, &Shape) -> bool, here: impl FnOnce(&[Shape]) -> Result<Store, Fault>,
        carried: impl FnOnce(&[Shape]) -> Result<Store, Fault>,
    ) -> Result<Split, Unfit> {
        let mut parts = [Vec::new(), Vec::new()];
        let at = shapes.iter().enumerate().map(|(at, shape)| {
            let there = there(at, shape);
            let part = &mut parts[usize::from(there)];
            part.push(shape.clone());
            (there, part.len() - 1)
        }).collect();
        let there = if parts[1].is_empty() { None } else { Some(carried(&parts[1])?) };
        Ok(Split { here: here(&parts[0])?, there, at })
    }

    pub fn len(&self) -> usize {
        self.at.len()
    }

    fn store(&self, at: usize) -> (&Store, usize) {
        match (self.at[at], &self.there) {
            ((true, at), Some(there)) => (there, at),
            ((_, at), _) => (&self.here, at),
        }
    }

    pub fn node(&self, at: usize) -> Node {
        let (store, at) = self.store(at);
        store.node(at)
    }

    pub fn stores(&self) -> Vec<&Store> {
        [Some(&self.here), self.there.as_ref()].into_iter().flatten().collect()
    }

    pub fn stores_mut(&mut self) -> Vec<&mut Store> {
        [Some(&mut self.here), self.there.as_mut()].into_iter().flatten().collect()
    }

    pub fn clear(&mut self) {
        self.stores_mut().into_iter().for_each(Store::clear);
    }

    pub fn save(&self, at: usize, rows: u64, out: &mut Vec<u8>) -> Result<(), Fault> {
        let (store, at) = self.store(at);
        store.save(at, rows, out)
    }

    pub fn restore<'b>(&mut self, at: usize, rows: u64, from: &'b [u8]) -> Result<&'b [u8], Fault> {
        match (self.at[at], &mut self.there) {
            ((true, at), Some(there)) => there.restore(at, rows, from),
            ((_, at), _) => self.here.restore(at, rows, from),
        }
    }
}

/// A vector brought to a length of one.
pub(crate) fn unit(mut vector: Vec<f32>) -> Result<Vec<f32>, Unfit> {
    let length = vector.iter().map(|one| f64::from(*one) * f64::from(*one)).sum::<f64>().sqrt();
    if !length.is_finite() || length == 0.0 {
        return unfit("a vector with no direction");
    }
    vector.iter_mut().for_each(|one| *one = (f64::from(*one) / length) as f32);
    Ok(vector)
}
