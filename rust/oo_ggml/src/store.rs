//! Tensors that outlive a graph: the weights of a model, read where its file lies, and what a graph writes for later.
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::ptr::NonNull;

use rustix::mm::{mmap, munmap, MapFlags, ProtFlags};

use crate::table::{Context, Pool, Room};
use crate::work::Node;
use crate::{fault, fresh, name_of, Card, Fault, Ggml, Kind};

/// How much of a file is brought to a card at a time.
const CARRIED: usize = 1 << 24;
/// ggml's own number for a pool of weights: what is made with them is made where they are.
const WEIGHTS: i32 = 1;
/// What ggml asks of the address of a tensor.
const ALIGNED: u64 = 32;

/// A tensor to be held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub name: String,
    pub kind: Kind,
    pub dims: [u64; 4],
    /// Where its bytes start in the file; of no use to a store of its own.
    pub at: u64,
}

/// A file in memory, read only.
struct Map {
    at: NonNull<c_void>,
    size: usize,
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: what `mmap` gave, whole, once; the pool over it was freed before (see `Store::drop`).
        let _ = unsafe { munmap(self.at.as_ptr(), self.size) };
    }
}

pub struct Store {
    ggml: &'static Ggml,
    pub(crate) id: u64,
    context: NonNull<Context>,
    pool: Option<NonNull<Pool>>,
    _map: Option<Map>,
    nodes: Vec<Node>,
    pub(crate) written: bool,
    /// Its tensors are in the memory of a card.
    pub(crate) away: bool,
}

// SAFETY: after it is made a store changes only through a graph's run, which borrows it mutably if it writes to it.
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

impl Drop for Store {
    fn drop(&mut self) {
        // SAFETY: both are ours, and nothing that borrowed the store lives.
        unsafe {
            if let Some(pool) = self.pool {
                (self.ggml.table.ggml_backend_buffer_free)(pool.as_ptr());
            }
            (self.ggml.table.ggml_free)(self.context.as_ptr());
        }
    }
}

/// All of these tensors lie in a file of so many bytes, where ggml can read them.
fn within(shapes: &[Shape], size: u64) -> Result<(), Fault> {
    for shape in shapes {
        let end = shape.kind.bytes(shape.dims).and_then(|bytes| shape.at.checked_add(bytes));
        if shape.at % ALIGNED != 0 || end.is_none_or(|end| end > size) {
            return fault(format!("{}: its bytes are not all in the file, or not where ggml can read them", shape.name));
        }
    }
    Ok(())
}

impl Store {
    fn declared(ggml: &'static Ggml, shapes: &[Shape], written: bool) -> Result<Store, Fault> {
        // SAFETY: a plain function.
        let room = unsafe { (ggml.table.ggml_tensor_overhead)() }.checked_mul(shapes.len() + 1).ok_or_else(|| Fault("too many tensors".into()))?;
        // SAFETY: ggml owns the memory it takes; null is checked.
        let context = unsafe { (ggml.table.ggml_init)(Room { size: room, at: std::ptr::null_mut(), no_alloc: true }) };
        let context = NonNull::new(context).ok_or_else(|| Fault("no memory for the tensors".into()))?;
        let mut store = Store { ggml, id: fresh(), context, pool: None, _map: None, nodes: Vec::with_capacity(shapes.len()), written, away: false };
        for shape in shapes {
            let bytes = shape.kind.bytes(shape.dims).ok_or_else(|| Fault(format!("{}: no tensor is of these dimensions", shape.name)))?;
            let dims = shape.dims.map(|dim| dim as i64);
            // SAFETY: the kind is one of ggml's, the dimensions multiply within its bounds, and the context has the room.
            unsafe {
                let raw = (ggml.table.ggml_new_tensor)(context.as_ptr(), shape.kind.id(), 4, dims.as_ptr());
                let raw = NonNull::new(raw).ok_or_else(|| Fault("no memory for a tensor".into()))?;
                (ggml.table.ggml_set_name)(raw.as_ptr(), name_of(&shape.name).as_ptr());
                if (ggml.table.ggml_nbytes)(raw.as_ptr()) as u64 != bytes {
                    return fault(format!("{}: ggml counts its bytes in another way", shape.name));
                }
                store.nodes.push(Node { raw, owner: store.id, base: store.id, dims: shape.dims, kind: shape.kind, below: 0 });
            }
        }
        Ok(store)
    }

    /// Tensors that lie in a file, used where they are.
    pub fn mapped(ggml: &'static Ggml, file: &File, shapes: &[Shape]) -> Result<Store, Fault> {
        let mut store = Store::declared(ggml, shapes, false)?;
        let size = file.metadata().map_err(|why| Fault(why.to_string()))?.len();
        within(shapes, size)?;
        let size = usize::try_from(size).map_err(|_| Fault("too large a file".into()))?;
        if size == 0 {
            return fault("an empty file");
        }
        // SAFETY: a new mapping, read only and private; ggml only reads weights. A file cut short under it would stop
        // the process, as it does llama.cpp.
        let map = unsafe { mmap(std::ptr::null_mut(), size, ProtFlags::READ, MapFlags::PRIVATE, file, 0) };
        let map = Map { at: NonNull::new(map.map_err(|why| Fault(why.to_string()))?).ok_or_else(|| Fault("no mapping".into()))?, size };
        let start = map.at.as_ptr();
        // Held by the store from here on, so that whatever is refused below the pool goes first.
        store._map = Some(map);
        // SAFETY: the pool is over the whole mapping, which outlives it, and each tensor was found to lie in it.
        unsafe {
            let pool = (ggml.table.ggml_backend_dev_buffer_from_host_ptr)(ggml.processor.as_ptr(), start, size, 0);
            store.pool = Some(NonNull::new(pool).ok_or_else(|| Fault("ggml takes no file in memory".into()))?);
            for (node, shape) in store.nodes.iter().zip(shapes) {
                let at = start.cast::<u8>().add(shape.at as usize).cast();
                if (ggml.table.ggml_backend_tensor_alloc)(pool, node.raw.as_ptr(), at) != 0 {
                    return fault(format!("{}: ggml does not take it", shape.name));
                }
            }
            // Or ggml may bring all of a tensor to a card at each step, to have it read there.
            (ggml.table.ggml_backend_buffer_set_usage)(pool, WEIGHTS);
        }
        Ok(store)
    }

    /// Tensors of a file, brought to the memory of a card.
    pub fn carried(ggml: &'static Ggml, card: &Card, file: &File, shapes: &[Shape]) -> Result<Store, Fault> {
        within(shapes, file.metadata().map_err(|why| Fault(why.to_string()))?.len())?;
        let mut store = Store::declared(ggml, shapes, false)?;
        store.pooled(Some(card), WEIGHTS)?;
        let mut held = Vec::new();
        for (node, shape) in store.nodes.iter().zip(shapes) {
            let bytes = shape.kind.bytes(shape.dims).unwrap_or(0) as usize;
            for from in (0..bytes).step_by(CARRIED) {
                held.resize(CARRIED.min(bytes - from), 0u8);
                file.read_exact_at(&mut held, shape.at + from as u64).map_err(|why| Fault(format!("{}: {why}", shape.name)))?;
                // SAFETY: a part of this tensor, no longer than what is left of it.
                unsafe { (ggml.table.ggml_backend_tensor_set)(node.raw.as_ptr(), held.as_ptr().cast(), from, held.len()) }
            }
        }
        Ok(store)
    }

    /// Memory for all of its tensors, on a card or for the processor.
    fn pooled(&mut self, card: Option<&Card>, usage: i32) -> Result<(), Fault> {
        if self.nodes.is_empty() {
            return Ok(());
        }
        self.away = card.is_some();
        let table = &self.ggml.table;
        let device = card.map_or(self.ggml.processor, |card| card.device);
        // SAFETY: the context's tensors have no memory yet; the pool is ours and freed with the store.
        unsafe {
            let kind = (table.ggml_backend_dev_buffer_type)(device.as_ptr());
            let pool = (table.ggml_backend_alloc_ctx_tensors_from_buft)(self.context.as_ptr(), kind);
            self.pool = Some(NonNull::new(pool).ok_or_else(|| Fault("no memory for these tensors".into()))?);
            (table.ggml_backend_buffer_set_usage)(pool, usage);
        }
        Ok(())
    }

    /// Tensors of zeros, which a graph may write to.
    pub fn blank(ggml: &'static Ggml, card: Option<&Card>, shapes: &[Shape]) -> Result<Store, Fault> {
        let mut store = Store::declared(ggml, shapes, true)?;
        if shapes.is_empty() {
            return Ok(store);
        }
        store.pooled(card, 0)?;
        store.clear();
        Ok(store)
    }

    /// Every number zero again.
    pub fn clear(&mut self) {
        if let Some(pool) = self.pool.filter(|_| self.written) {
            // SAFETY: a pool of our own memory, and no graph holds it while it is borrowed here.
            unsafe { (self.ggml.table.ggml_backend_buffer_clear)(pool.as_ptr(), 0) }
        }
    }

    /// The bytes of the first rows of a tensor.
    fn rows(&self, at: usize, rows: u64) -> Result<(Node, usize), Fault> {
        let node = *self.nodes.get(at).ok_or_else(|| Fault("no such tensor".into()))?;
        let bytes = if rows == 0 { Some(0) } else { node.kind.bytes([node.dims[0], rows, 1, 1]) };
        match bytes.and_then(|bytes| usize::try_from(bytes).ok()) {
            Some(bytes) if self.written && rows <= node.dims[1] && node.dims[2..] == [1, 1] => Ok((node, bytes)),
            _ => fault(format!("no {rows} rows of {:?}", node.dims)),
        }
    }

    /// What is held in the first rows of a tensor of memory of our own, at the end of `out`.
    pub fn save(&self, at: usize, rows: u64, out: &mut Vec<u8>) -> Result<(), Fault> {
        let (node, bytes) = self.rows(at, rows)?;
        let start = out.len();
        out.resize(start + bytes, 0);
        if bytes > 0 {
            // SAFETY: whole rows of this tensor, and as much room to put them.
            unsafe { (self.ggml.table.ggml_backend_tensor_get)(node.raw.as_ptr(), out[start..].as_mut_ptr().cast(), 0, bytes) }
        }
        Ok(())
    }

    /// Put back what `save` gave; what is left of `from`.
    pub fn restore<'b>(&mut self, at: usize, rows: u64, from: &'b [u8]) -> Result<&'b [u8], Fault> {
        let (node, bytes) = self.rows(at, rows)?;
        let Some((own, left)) = from.split_at_checked(bytes) else { return fault("bytes that end too soon") };
        if bytes > 0 {
            // SAFETY: whole rows of this tensor, of memory that is ours alone while it is borrowed here.
            unsafe { (self.ggml.table.ggml_backend_tensor_set)(node.raw.as_ptr(), own.as_ptr().cast(), 0, bytes) }
        }
        Ok(left)
    }

    /// How many tensors it holds.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The tensor of this place in the list the store was made of.
    pub fn node(&self, at: usize) -> Node {
        self.nodes[at]
    }
}
