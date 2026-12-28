//! Graphs: operations put together, each checked against what ggml needs of it, then run.
use std::ffi::c_int;
use std::marker::PhantomData;
use std::ptr::{null, null_mut, NonNull};

use crate::table::{Backend, Context, Crew, CrewOf, Plan, PoolKind, Room, Sched, Tensor};
use crate::{fault, fresh, Card, Fault, Ggml, Kind, Store};

/// A tensor of a store or of a graph. It is of use only to the graph that made it, or that was given its store.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub(crate) raw: NonNull<Tensor>,
    pub(crate) owner: u64,
    /// The store whose bytes these are, if they are a store's.
    pub(crate) base: u64,
    pub(crate) dims: [u64; 4],
    pub(crate) kind: Kind,
    /// Whole numbers all known to be below this one; zero where nothing is known.
    pub(crate) below: u64,
}

// SAFETY: a node is a name: its pointer is read only by a graph that holds what it points to.
unsafe impl Send for Node {}
unsafe impl Sync for Node {}

impl Node {
    pub fn dims(&self) -> [u64; 4] {
        self.dims
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }
}

/// How positions turn a vector.
#[derive(Clone, Copy, Debug)]
pub struct Rope {
    /// How many of its numbers turn.
    pub dims: u64,
    /// Two numbers that turn together stand half a vector apart, not side by side.
    pub halves: bool,
    pub base: f32,
    pub scale: f32,
    /// How much slower each pair turns than its place in the vector says, where the model has its own.
    pub factors: Option<Node>,
}

pub struct Graph<'s> {
    ggml: &'static Ggml,
    id: u64,
    context: NonNull<Context>,
    plan: NonNull<Plan>,
    room: usize,
    size: usize,
    made: usize,
    read: Vec<&'s Store>,
    written: Vec<&'s mut Store>,
    /// What is to be put in a tensor once it has its memory. Of rows' numbers, `below` says which are rows.
    given: Vec<(Node, Vec<u8>)>,
    /// The bytes of all that was made, as if none took the place of another.
    held: u64,
    /// The most working memory one operation asks for: for all threads together, and for each.
    shared: u64,
    each: u64,
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        // SAFETY: the context is ours, and the plan is in it.
        unsafe { (self.ggml.table.ggml_free)(self.context.as_ptr()) }
    }
}

const LARGEST: usize = 1 << 20;
/// The widths of a summary that cards know.
pub const SUMMED_ON_CARDS: [u64; 4] = [16, 32, 64, 128];
/// What a tensor may take more than its bytes, and each thread more than its working memory.
const APART: u64 = 128;
/// Working memory ggml may ask for that is not counted here, for each thread: some of its kernels keep a tile of it.
const SPARE: u64 = 1 << 20;

/// Zero where one may look, and minus infinity where it may not, in half precision.
fn sights(lookers: u64, seen: u64, may: impl Fn(u64, u64) -> bool) -> Vec<u8> {
    let each = (0..lookers).flat_map(|looker| (0..seen).map(move |other| (looker, other)));
    each.flat_map(|(looker, other)| if may(looker, other) { [0, 0] } else { [0, 0xfc] }).collect()
}

fn unfit<T>(what: &str, nodes: &[Node]) -> Result<T, Fault> {
    let shapes: Vec<_> = nodes.iter().map(|node| format!("{:?} of kind {}", node.dims, node.kind.0)).collect();
    fault(format!("{what} of {}", shapes.join(" and ")))
}

impl<'s> Graph<'s> {
    /// A graph of `room` operations at most, over the stores it reads and those it may also write to.
    pub fn new(ggml: &'static Ggml, room: usize, read: Vec<&'s Store>, written: Vec<&'s mut Store>) -> Result<Graph<'s>, Fault> {
        let held: usize = read.iter().map(|store| store.len()).chain(written.iter().map(|store| store.len())).sum();
        let size = room.saturating_add(held);
        if room == 0 || size > LARGEST {
            return fault("a graph of nothing, or too large a one");
        }
        // SAFETY: plain functions, then memory that ggml owns; null is checked. The room is that of every tensor that
        // `next` lets be made, and of the plan.
        unsafe {
            let table = &ggml.table;
            let bytes = (table.ggml_tensor_overhead)() * (room + 1) + (table.ggml_graph_overhead_custom)(size, false);
            let context = (table.ggml_init)(Room { size: bytes, at: null_mut(), no_alloc: true });
            let context = NonNull::new(context).ok_or_else(|| Fault("no memory for a graph".into()))?;
            let Some(plan) = NonNull::new((table.ggml_new_graph_custom)(context.as_ptr(), size, false)) else {
                (table.ggml_free)(context.as_ptr());
                return fault("no memory for a graph");
            };
            Ok(Graph { ggml, id: fresh(), context, plan, room, size, made: 0, read, written, given: Vec::new(), held: 0, shared: 0, each: 0 })
        }
    }

    /// The pointer of a node this graph may use.
    fn raw(&self, node: Node) -> Result<*mut Tensor, Fault> {
        let held = node.owner == self.id
            || self.read.iter().any(|store| store.id == node.owner)
            || self.written.iter().any(|store| store.id == node.owner);
        if !held {
            return fault("a tensor of another graph, or of a store this one was not given");
        }
        Ok(node.raw.as_ptr())
    }

    /// The strides of a node this graph may use.
    fn strides(&self, node: Node) -> Result<[u64; 4], Fault> {
        let raw = self.raw(node)?;
        // SAFETY: what `raw` lets through is a tensor whose context lives.
        Ok(unsafe { (*raw).nb }.map(|stride| stride as u64))
    }

    /// Whether the numbers of a row follow one another.
    fn rows_whole(&self, node: Node) -> Result<bool, Fault> {
        Ok(self.strides(node)?[0] == node.kind.block().1)
    }

    /// Whether the whole tensor lies in one piece, in order.
    fn whole(&self, node: Node) -> Result<bool, Fault> {
        let (strides, (count, size)) = (self.strides(node)?, node.kind.block());
        let mut due = size;
        for (at, stride) in strides.into_iter().enumerate() {
            if stride != due && node.dims[at] != 1 {
                return Ok(false);
            }
            due *= if at == 0 { node.dims[0] / count } else { node.dims[at] };
        }
        Ok(true)
    }

    fn plain(&self, node: Node) -> Result<bool, Fault> {
        Ok(self.rows_whole(node)? && node.kind == Kind::F32)
    }

    fn next(&mut self) -> Result<(), Fault> {
        if self.made == self.room {
            return fault("a graph larger than it was said to be");
        }
        self.made += 1;
        Ok(())
    }

    /// A tensor ggml just made, read once for what it is.
    fn made(&mut self, raw: *mut Tensor, base: u64) -> Result<Node, Fault> {
        let raw = NonNull::new(raw).ok_or_else(|| Fault("ggml makes no such tensor".into()))?;
        // SAFETY: of this graph's context, which lives.
        let seen = unsafe { raw.as_ref() };
        let node = Node { raw, owner: self.id, base, dims: seen.ne.map(|dim| dim as u64), kind: Kind(seen.kind as u32), below: 0 };
        if seen.view_src.is_null() {
            // What lines it up in memory is counted with it.
            self.held = self.held.saturating_add(node.kind.bytes(node.dims).unwrap_or(u64::MAX)).saturating_add(APART);
        }
        Ok(node)
    }

    fn input(&mut self, kind: Kind, dims: [u64; 2], bytes: Vec<u8>) -> Result<Node, Fault> {
        self.next()?;
        // SAFETY: a small known kind, two dimensions whose product is the length of what is given.
        let raw = unsafe {
            let raw = (self.ggml.table.ggml_new_tensor)(self.context.as_ptr(), kind.id(), 2, dims.map(|dim| dim as i64).as_ptr());
            if !raw.is_null() {
                (self.ggml.table.ggml_set_input)(raw);
            }
            raw
        };
        let node = self.made(raw, 0)?;
        self.given.push((node, bytes));
        Ok(node)
    }

    /// What was given last is numbers of rows, all below this one.
    fn bound(&mut self, below: u64) {
        if let Some((node, _)) = self.given.last_mut() {
            node.below = below;
        }
    }

    /// How many things were given to this graph: the place, among them, of the next one (see `Again`).
    pub fn inputs(&self) -> usize {
        self.given.len()
    }

    /// Numbers given to the graph, `width` a row.
    pub fn numbers(&mut self, numbers: &[f32], width: u64) -> Result<Node, Fault> {
        if width == 0 || numbers.is_empty() || numbers.len() as u64 % width != 0 {
            return fault("rows of numbers that are not whole");
        }
        self.input(Kind::F32, [width, numbers.len() as u64 / width], numbers.iter().flat_map(|number| number.to_le_bytes()).collect())
    }

    /// The place of each vector in its text.
    pub fn places(&mut self, places: &[i32]) -> Result<Node, Fault> {
        if places.is_empty() {
            return fault("no places");
        }
        self.input(Kind::I32, [places.len() as u64, 1], places.iter().flat_map(|place| place.to_le_bytes()).collect())
    }

    /// Which of `seen` each of `lookers` may look at.
    pub fn sight(&mut self, lookers: u64, seen: u64, may: impl Fn(u64, u64) -> bool) -> Result<Node, Fault> {
        if lookers == 0 || seen == 0 || lookers.checked_mul(seen).is_none_or(|all| all > 1 << 32) {
            return fault("a look at nothing, or at too much");
        }
        self.input(Kind::F16, [seen, lookers], sights(lookers, seen, may))
    }

    /// Rows of a table, by their numbers.
    pub fn rows(&mut self, table: Node, rows: &[u32]) -> Result<Node, Fault> {
        let from = self.raw(table)?;
        if table.dims[2..] != [1, 1] || !self.rows_whole(table)? || table.kind == Kind::I32 {
            return unfit("no rows are taken", &[table]);
        }
        if rows.is_empty() || rows.iter().any(|&row| u64::from(row) >= table.dims[1] || row > i32::MAX as u32) {
            return fault(format!("a row past the {} of a table, or none", table.dims[1]));
        }
        let rows = self.input(Kind::I32, [rows.len() as u64, 1], rows.iter().flat_map(|row| row.to_le_bytes()).collect())?;
        self.bound(table.dims[1].min(1 << 31));
        self.next()?;
        // SAFETY: a table of two dimensions, and whole numbers each found to be one of its rows.
        let raw = unsafe { (self.ggml.table.ggml_get_rows)(self.context.as_ptr(), from, rows.raw.as_ptr()) };
        self.made(raw, 0)
    }

    /// Each row of `right` through the matrix `left`.
    pub fn through(&mut self, left: Node, right: Node) -> Result<Node, Fault> {
        let (one, two) = (self.raw(left)?, self.raw(right)?);
        let (l, r, strides) = (left.dims, right.dims, self.strides(left)?);
        let fits = l[0] == r[0] && r[2] % l[2] == 0 && r[3] % l[3] == 0;
        if !fits || left.kind == Kind::I32 || !self.rows_whole(left)? || strides[0] > strides[1] || !self.plain(right)? {
            return unfit("no product", &[left, right]);
        }
        self.next()?;
        if left.kind != Kind::F32 {
            // The right side is written again, in what the left is multiplied by: four bytes a number at most.
            self.shared = self.shared.max(right.dims.iter().fold(4, |all: u64, dim| all.saturating_mul(*dim)));
        }
        // SAFETY: what `ggml_mul_mat` and the processor's kernel assert was checked just above.
        let raw = unsafe { (self.ggml.table.ggml_mul_mat)(self.context.as_ptr(), one, two) };
        self.made(raw, 0)
    }

    fn pair(&mut self, what: &str, sum: bool, one: Node, two: Node) -> Result<Node, Fault> {
        let (left, right) = (self.raw(one)?, self.raw(two)?);
        let repeats = one.dims.iter().zip(two.dims).all(|(one, two)| one % two == 0);
        if !repeats || !self.plain(one)? || !self.plain(two)? {
            return unfit(what, &[one, two]);
        }
        self.next()?;
        let make = if sum { self.ggml.table.ggml_add } else { self.ggml.table.ggml_mul };
        // SAFETY: plain numbers, and the second repeats into the first.
        let raw = unsafe { make(self.context.as_ptr(), left, right) };
        self.made(raw, 0)
    }

    pub fn add(&mut self, one: Node, two: Node) -> Result<Node, Fault> {
        self.pair("no sum", true, one, two)
    }

    pub fn times(&mut self, one: Node, two: Node) -> Result<Node, Fault> {
        self.pair("no product number by number", false, one, two)
    }

    /// Each row brought to a mean square of one, around its mean if `centered`.
    pub fn leveled(&mut self, node: Node, least: f32, centered: bool) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if !self.plain(node)? || !(least >= 0.0 && least.is_finite()) {
            return unfit("no level", &[node]);
        }
        self.next()?;
        let make = if centered { self.ggml.table.ggml_norm } else { self.ggml.table.ggml_rms_norm };
        // SAFETY: plain numbers, and a bound that is not below zero.
        let raw = unsafe { make(self.context.as_ptr(), raw, least) };
        self.made(raw, 0)
    }

    /// Each number so many times larger.
    pub fn scaled(&mut self, node: Node, by: f32) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if !self.whole(node)? || node.kind != Kind::F32 || !by.is_finite() {
            return unfit(&format!("no {by} times"), &[node]);
        }
        self.next()?;
        // SAFETY: plain numbers in one piece.
        let raw = unsafe { (self.ggml.table.ggml_scale)(self.context.as_ptr(), raw, by) };
        self.made(raw, 0)
    }

    /// Each number bent on its own.
    pub fn bent(&mut self, node: Node, how: Bend) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if !self.whole(node)? || node.kind != Kind::F32 {
            return unfit("no activation", &[node]);
        }
        self.next()?;
        let make = match how {
            Bend::Silu => self.ggml.table.ggml_silu,
            Bend::Gelu => self.ggml.table.ggml_gelu,
            Bend::GeluExact => self.ggml.table.ggml_gelu_erf,
            Bend::Tanh => self.ggml.table.ggml_tanh,
            Bend::Sigmoid => self.ggml.table.ggml_sigmoid,
            Bend::Softplus => self.ggml.table.ggml_softplus,
        };
        // SAFETY: plain numbers in one piece.
        let raw = unsafe { make(self.context.as_ptr(), raw) };
        self.made(raw, 0)
    }

    /// `gate` bent, times `up`: in one step where ggml has one, which a card does together with what made the two.
    pub fn gated(&mut self, gate: Node, up: Node, bend: Bend) -> Result<Node, Fault> {
        let make = match bend {
            Bend::Silu => self.ggml.table.ggml_swiglu_split,
            Bend::Gelu => self.ggml.table.ggml_geglu_split,
            _ => return self.bent(gate, bend).and_then(|gate| self.times(gate, up)),
        };
        if gate.dims != up.dims || !self.plain(gate)? || !self.plain(up)? {
            return self.bent(gate, bend).and_then(|gate| self.times(gate, up));
        }
        let (first, second) = (self.raw(gate)?, self.raw(up)?);
        self.next()?;
        // SAFETY: plain numbers, as many on both sides.
        let raw = unsafe { make(self.context.as_ptr(), first, second) };
        self.made(raw, 0)
    }

    /// A table with its rows as columns: the same numbers, not a copy.
    pub fn flipped(&mut self, node: Node) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if node.kind != Kind::F32 || node.dims[2..] != [1, 1] {
            return unfit("not flipped", &[node]);
        }
        self.next()?;
        // SAFETY: a table of plain numbers.
        let raw = unsafe { (self.ggml.table.ggml_transpose)(self.context.as_ptr(), raw) };
        self.made(raw, node.base)
    }

    /// Each row of the first, then the row of the second of the same place.
    pub fn longer(&mut self, one: Node, two: Node) -> Result<Node, Fault> {
        let (first, second) = (self.raw(one)?, self.raw(two)?);
        if one.dims[1] != two.dims[1] || one.dims[2..] != [1, 1] || two.dims[2..] != [1, 1] || [one, two].iter().any(|node| node.kind != Kind::F32) {
            return unfit("not joined", &[one, two]);
        }
        self.next()?;
        // SAFETY: plain numbers, wherever each of them is, in as many rows.
        let raw = unsafe { (self.ggml.table.ggml_concat)(self.context.as_ptr(), first, second, 0) };
        self.made(raw, 0)
    }

    /// `count` numbers in one row, from the one of place `first`, whatever the rows they were in: not a copy.
    pub fn strip(&mut self, node: Node, first: u64, count: u64) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        let all = node.dims.iter().product::<u64>();
        if node.kind != Kind::F32 || count == 0 || first.checked_add(count).is_none_or(|end| end > all) || !self.whole(node)? {
            return unfit(&format!("no {count} numbers from {first}"), &[node]);
        }
        self.next()?;
        // SAFETY: numbers in one piece, none past their end.
        let raw = unsafe { (self.ggml.table.ggml_view_2d)(self.context.as_ptr(), raw, count as i64, 1, 4 * count as usize, 4 * first as usize) };
        self.made(raw, node.base)
    }

    /// The same numbers in other dimensions.
    pub fn shaped(&mut self, node: Node, dims: [u64; 4]) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if node.kind.bytes(dims).is_none() || node.kind.bytes(dims) != node.kind.bytes(node.dims) || !self.whole(node)? {
            return unfit(&format!("no {dims:?} is made"), &[node]);
        }
        self.next()?;
        let [a, b, c, d] = dims.map(|dim| dim as i64);
        // SAFETY: a tensor in one piece, and as many numbers.
        let raw = unsafe { (self.ggml.table.ggml_reshape_4d)(self.context.as_ptr(), raw, a, b, c, d) };
        self.made(raw, node.base)
    }

    /// The dimensions in another order: the one of place `at` goes to place `to[at]`.
    pub fn turned(&mut self, node: Node, to: [u8; 4]) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        let mut order = to;
        order.sort_unstable();
        if order != [0, 1, 2, 3] || node.kind.block().0 != 1 {
            return unfit(&format!("no order {to:?}"), &[node]);
        }
        self.next()?;
        let [a, b, c, d] = to.map(c_int::from);
        // SAFETY: four places, each once.
        let raw = unsafe { (self.ggml.table.ggml_permute)(self.context.as_ptr(), raw, a, b, c, d) };
        self.made(raw, node.base)
    }

    /// `count` rows of a table, from the one of place `first`: the same numbers, not a copy.
    pub fn part(&mut self, node: Node, first: u64, count: u64) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        let ends = first.checked_add(count).is_some_and(|end| end <= node.dims[1]);
        if !ends || count == 0 || node.dims[2..] != [1, 1] || !self.whole(node)? {
            return unfit(&format!("no {count} rows from {first}"), &[node]);
        }
        let stride = self.strides(node)?[1];
        self.next()?;
        // SAFETY: whole rows of a table in one piece, none past its end.
        let raw = unsafe {
            (self.ggml.table.ggml_view_2d)(self.context.as_ptr(), raw, node.dims[0] as i64, count as i64, stride as usize, (first * stride) as usize)
        };
        self.made(raw, node.base)
    }

    /// Of each row, or of each table with `rows`, `count` numbers or rows from the one of place `first`: the same
    /// numbers, not a copy.
    pub fn slice(&mut self, node: Node, rows: bool, first: u64, count: u64) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        let along = usize::from(rows);
        let ends = first.checked_add(count).is_some_and(|end| end <= node.dims[along]);
        if !ends || count == 0 || node.kind.block().0 != 1 || !self.rows_whole(node)? {
            return unfit(&format!("no {count} from {first}"), &[node]);
        }
        let strides = self.strides(node)?.map(|stride| stride as usize);
        self.next()?;
        let mut dims = node.dims.map(|dim| dim as i64);
        dims[along] = count as i64;
        let [a, b, c, d] = dims;
        // SAFETY: the rows of this tensor, none longer nor further than it goes.
        let raw = unsafe {
            (self.ggml.table.ggml_view_4d)(self.context.as_ptr(), raw, a, b, c, d, strides[1], strides[2], strides[3], first as usize * strides[along])
        };
        self.made(raw, node.base)
    }

    /// The same numbers, laid down again in one piece and in order.
    pub fn laid(&mut self, node: Node) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if node.kind != Kind::F32 {
            return unfit("no copy", &[node]);
        }
        self.next()?;
        self.each = self.each.max(4 * node.dims[0]);
        // SAFETY: plain numbers, wherever each of them is.
        let raw = unsafe { (self.ggml.table.ggml_cont)(self.context.as_ptr(), raw) };
        self.made(raw, 0)
    }

    /// The rows of the first, then those of the second.
    pub fn joined(&mut self, one: Node, two: Node) -> Result<Node, Fault> {
        let (first, second) = (self.raw(one)?, self.raw(two)?);
        let same = one.dims[0] == two.dims[0] && one.dims[2..] == two.dims[2..];
        if !same || !self.plain(one)? || !self.plain(two)? {
            return unfit("not joined", &[one, two]);
        }
        self.next()?;
        // SAFETY: plain numbers in rows of one length.
        let raw = unsafe { (self.ggml.table.ggml_concat)(self.context.as_ptr(), first, second, 1) };
        self.made(raw, 0)
    }

    /// Each row of `over` seen through a window of a few numbers that slides on it, weighed by the row of `by` of the same
    /// place: one number a step, those of a step in a row.
    pub fn swept(&mut self, over: Node, by: Node) -> Result<Node, Fault> {
        let (text, kernel) = (self.raw(over)?, self.raw(by)?);
        let fits = over.dims[1] == by.dims[1] && over.dims[0] >= by.dims[0] && over.dims[2..] == [1, 1] && by.dims[2..] == [1, 1];
        if !fits || [over, by].iter().any(|node| node.kind != Kind::F32) || !self.whole(over)? || !self.whole(by)? {
            return unfit("not swept", &[over, by]);
        }
        self.next()?;
        // SAFETY: what `ggml_ssm_conv` and the processor's kernel assert was checked just above.
        let raw = unsafe { (self.ggml.table.ggml_ssm_conv)(self.context.as_ptr(), text, kernel) };
        self.made(raw, 0)
    }

    /// What a summary of all that came before answers, word after word, each word changing it: `asks` and `keys` are
    /// `[width, some heads, words]`, `values` `[width, heads, words]`, `fades` and `takes` `[1, heads, words]`, the
    /// summary `[width, width, heads]`. In rows of all the heads: the answers, one a word, then the summary as it is
    /// left.
    pub fn summed(&mut self, [asks, keys, values]: [Node; 3], fades: Node, takes: Node, summary: Node) -> Result<Node, Fault> {
        let all = [asks, keys, values, fades, takes, summary];
        let raws = all.iter().map(|node| self.raw(*node)).collect::<Result<Vec<_>, _>>()?;
        let [width, heads, words, _] = values.dims;
        // ggml does not look at the first two before it reads them.
        let mut fits = values.dims[3] == 1 && fades.dims == [1, heads, words, 1] && takes.dims == [1, heads, words, 1] && summary.dims == [width, width, heads, 1];
        // A card has kernels for these widths alone, and stops the process at any other.
        fits &= SUMMED_ON_CARDS.contains(&width) || !self.read.iter().any(|store| store.away) && !self.written.iter().any(|store| store.away);
        for node in [asks, keys] {
            fits &= node.dims[0] == width && heads % node.dims[1] == 0 && node.dims[2..] == [words, 1];
        }
        for node in [asks, keys, values] {
            fits &= self.plain(node)?;
        }
        for node in [fades, takes, summary] {
            fits &= node.kind == Kind::F32 && self.whole(node)?;
        }
        if !fits {
            return unfit("no summary", &all);
        }
        self.next()?;
        self.each = self.each.max(4 * width);
        let none = null_mut();
        // SAFETY: what `ggml_gated_delta_net_ext` and the processor's kernel assert was checked just above, and what they
        // do not.
        let raw = unsafe {
            (self.ggml.table.ggml_gated_delta_net_ext)(self.context.as_ptr(), raws[0], raws[1], raws[2], raws[3], raws[4], raws[5], none, none, none, none, false)
        };
        self.made(raw, 0)
    }

    /// Each row as shares of one.
    pub fn shares(&mut self, node: Node) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if node.kind != Kind::F32 || !self.whole(node)? {
            return unfit("no shares", &[node]);
        }
        self.next()?;
        self.each = self.each.max(4 * node.dims[0]);
        // SAFETY: plain numbers in one piece.
        let raw = unsafe { (self.ggml.table.ggml_soft_max)(self.context.as_ptr(), raw) };
        self.made(raw, 0)
    }

    /// The places of the `count` largest numbers of each row, in no order.
    pub fn best(&mut self, node: Node, count: u64) -> Result<Node, Fault> {
        let raw = self.raw(node)?;
        if count == 0 || count > node.dims[0] || node.dims[2..] != [1, 1] || node.dims[0] > i32::MAX as u64 || !self.plain(node)? {
            return unfit(&format!("no {count} best"), &[node]);
        }
        self.next()?;
        self.each = self.each.max(4 * node.dims[0]);
        // Not by sorting them all: with numbers that are no numbers, which a hostile file can bring about, ggml's sort
        // goes past the ends of its row. This one keeps a heap, whose places are counted and not compared.
        // SAFETY: plain numbers in rows, and no more of them than there are.
        let raw = unsafe { (self.ggml.table.ggml_top_k)(self.context.as_ptr(), raw, count as c_int) };
        let mut made = self.made(raw, 0)?;
        made.below = node.dims[0];
        Ok(made)
    }

    /// For each row of `places`, the rows of the table of the same place: `[width, rows, tables]` and `[some, tables]`.
    pub fn picked(&mut self, tables: Node, places: Node) -> Result<Node, Fault> {
        let (from, at) = (self.raw(tables)?, self.raw(places)?);
        let fits = places.kind == Kind::I32 && places.below > 0 && places.below <= tables.dims[1] && places.dims[1..] == [tables.dims[2], 1, 1];
        if !fits || tables.dims[3] != 1 || !self.plain(tables)? || !self.whole(places)? {
            return unfit("nothing picked", &[tables, places]);
        }
        self.next()?;
        // SAFETY: a row of places for each table, each place found below the count of its rows.
        let raw = unsafe { (self.ggml.table.ggml_get_rows)(self.context.as_ptr(), from, at) };
        self.made(raw, 0)
    }

    /// Each text's rows, `[width, one or some, texts]`, through the matrices of `left` that `places` names for it,
    /// `[some, texts]`: a row for each.
    pub fn through_some(&mut self, left: Node, right: Node, places: Node) -> Result<Node, Fault> {
        let (one, two, at) = (self.raw(left)?, self.raw(right)?, self.raw(places)?);
        let (l, r, p, strides) = (left.dims, right.dims, places.dims, self.strides(left)?);
        let mut fits = l[0] == r[0] && l[3] == 1 && r[3] == 1 && p == [p[0], r[2], 1, 1] && p[0] % r[1] == 0;
        fits &= places.kind == Kind::I32 && places.below > 0 && places.below <= l[2] && self.whole(places)?;
        fits &= left.kind != Kind::I32 && self.rows_whole(left)? && strides.is_sorted() && self.whole(right)? && right.kind == Kind::F32;
        if !fits {
            return unfit("no product through some", &[left, right, places]);
        }
        self.next()?;
        // The right side written again, then which rows go through which matrix.
        let (rows, all) = (p[0].saturating_mul(p[1]), r.iter().fold(4, |all: u64, dim| all.saturating_mul(*dim)));
        self.shared = self.shared.max(all.saturating_add(l[2].saturating_mul(rows.saturating_mul(8).saturating_add(128))).saturating_add(256));
        // SAFETY: what `ggml_mul_mat_id` and the processor's kernel assert was checked just above.
        let raw = unsafe { (self.ggml.table.ggml_mul_mat_id)(self.context.as_ptr(), one, two, at) };
        self.made(raw, 0)
    }

    /// Put numbers in the memory of a store this graph may write to. What is run after it sees them there.
    pub fn write(&mut self, to: Node, from: Node) -> Result<(), Fault> {
        let (target, source) = (self.raw(to)?, self.raw(from)?);
        if !self.written.iter().any(|store| store.id == to.base && store.written) {
            return fault("a write where this graph may not");
        }
        let numbers = [Kind::F32, Kind::F16];
        let count = |node: Node| node.dims.iter().product::<u64>();
        // In another shape, they are laid down in the order they are read in.
        if to.dims != from.dims && (count(to) != count(from) || to.kind != from.kind) || !numbers.contains(&to.kind) || !numbers.contains(&from.kind) || !self.whole(to)? || !self.rows_whole(from)? {
            return unfit("no copy", &[to, from]);
        }
        self.next()?;
        self.each = self.each.max(4 * to.dims[0]);
        // SAFETY: as many numbers on both sides, of kinds ggml copies to one another; the store is ours alone.
        unsafe {
            let raw = (self.ggml.table.ggml_cpy)(self.context.as_ptr(), source, target);
            let made = self.made(raw, to.base)?;
            (self.ggml.table.ggml_build_forward_expand)(self.plan.as_ptr(), made.raw.as_ptr());
        }
        Ok(())
    }

    /// Put rows into those of a store that have these numbers, which are given to the graph; at what place among what is
    /// given.
    pub fn place(&mut self, to: Node, from: Node, rows: &[u64]) -> Result<usize, Fault> {
        let (target, source) = (self.raw(to)?, self.raw(from)?);
        if !self.written.iter().any(|store| store.id == to.base && store.written) {
            return fault("a write where this graph may not");
        }
        let count = rows.len() as u64;
        let fits = [Kind::F32, Kind::F16].contains(&to.kind) && from.kind == Kind::F32 && to.dims[2..] == [1, 1];
        if !fits || count.checked_mul(to.dims[0]) != Some(from.dims.iter().product()) || !self.whole(to)? || !self.whole(from)? {
            return unfit("no rows are put", &[to, from]);
        }
        if rows.is_empty() || rows.iter().any(|row| *row >= to.dims[1]) {
            return fault(format!("a row past the {} of a table, or none", to.dims[1]));
        }
        let bytes: Vec<u8> = rows.iter().flat_map(|row| row.to_le_bytes()).collect();
        // The same numbers are given once, however many tables they are for.
        let same = self.given.iter().position(|(node, given)| node.kind == Kind::I64 && *given == bytes && node.below == to.dims[1]);
        let place = match same {
            Some(place) => place,
            None => {
                self.input(Kind::I64, [count, 1], bytes)?;
                self.bound(to.dims[1]);
                self.given.len() - 1
            }
        };
        let at = self.given[place].0;
        self.next()?;
        self.next()?;
        self.each = self.each.max(4 * to.dims[0]);
        // SAFETY: as many numbers as these rows hold, in one piece; numbers each found to be a row; the store is ours alone.
        unsafe {
            let table = &self.ggml.table;
            let flat = (table.ggml_view_2d)(self.context.as_ptr(), source, to.dims[0] as i64, count as i64, 4 * to.dims[0] as usize, 0);
            let flat = self.made(flat, from.base)?;
            let raw = (table.ggml_set_rows)(self.context.as_ptr(), target, flat.raw.as_ptr(), at.raw.as_ptr());
            let made = self.made(raw, to.base)?;
            (table.ggml_build_forward_expand)(self.plan.as_ptr(), made.raw.as_ptr());
        }
        Ok(place)
    }

    /// Vectors turned by their places: `[width, heads, places]`.
    pub fn rope(&mut self, node: Node, places: Node, how: Rope) -> Result<Node, Fault> {
        let (raw, at) = (self.raw(node)?, self.raw(places)?);
        let sane = how.dims > 0 && how.dims % 2 == 0 && how.dims <= node.dims[0] && how.base > 0.0 && how.base.is_finite() && how.scale.is_finite();
        if !sane || places.kind != Kind::I32 || places.dims != [node.dims[2], 1, 1, 1] || !self.plain(node)? {
            return unfit(&format!("no turn {how:?}"), &[node, places]);
        }
        let factors = match how.factors {
            Some(factors) if factors.dims[0] >= how.dims / 2 && factors.dims[1..] == [1, 1, 1] && self.plain(factors)? => self.raw(factors)?,
            Some(factors) => return unfit("no factors of a turn", &[factors]),
            None => null_mut(),
        };
        self.next()?;
        self.each = self.each.max(4 * node.dims[0]);
        let mode = if how.halves { 2 } else { 0 };
        // SAFETY: a place for each vector, and an even count of numbers to turn, no more than there are.
        let raw = unsafe {
            (self.ggml.table.ggml_rope_ext)(self.context.as_ptr(), raw, at, factors, how.dims as c_int, mode, 0, how.base, how.scale, 0.0, 1.0, 32.0, 1.0)
        };
        self.made(raw, 0)
    }

    /// Vectors turned by four places each, as what is seen in a picture is: `[width, heads, places]`, and the four places one
    /// after the other, each for all the vectors. `parts` says how many pairs of numbers turn with each of the four: one after
    /// the other in turn where `mixed`, as among words; else in four blocks, each with all of the speeds, which is how a
    /// picture is turned on its own.
    pub fn rope_by_four(&mut self, node: Node, places: Node, how: Rope, parts: [u32; 4], mixed: bool) -> Result<Node, Fault> {
        let (raw, at) = (self.raw(node)?, self.raw(places)?);
        let all = parts.iter().fold(0u64, |all, part| all + u64::from(*part));
        let mut sane = how.dims > 0 && how.dims % 2 == 0 && how.base > 0.0 && how.base.is_finite() && how.scale.is_finite() && how.factors.is_none();
        sane &= node.dims[0] <= 1 << 20 && node.dims[0] % 2 == 0 && parts[..3].iter().any(|part| *part > 0);
        sane &= if mixed { how.dims <= node.dims[0] && all <= node.dims[0] } else { 2 * how.dims == node.dims[0] && all == node.dims[0] };
        if !sane || places.kind != Kind::I32 || Some(places.dims[0]) != node.dims[2].checked_mul(4) || places.dims[1..] != [1, 1, 1] || !self.plain(node)? {
            return unfit(&format!("no turn {how:?} by {parts:?}"), &[node, places]);
        }
        self.next()?;
        self.each = self.each.max(4 * node.dims[0]);
        let mut parts = parts.map(|part| part as c_int);
        // SAFETY: four places for each vector, an even count of numbers to turn, no more than there are, and parts that ggml
        // copies, of which one is not zero and which together are no more than the numbers.
        let raw = unsafe {
            (self.ggml.table.ggml_rope_multi)(
                self.context.as_ptr(), raw, at, null_mut(), how.dims as c_int, parts.as_mut_ptr(), if mixed { 40 } else { 24 }, 0, how.base, how.scale, 0.0, 1.0, 32.0, 1.0,
            )
        };
        self.made(raw, 0)
    }

    /// What each looker takes from what it may look at: `[width, lookers, heads]`, `[width, seen, heads]` twice.
    pub fn look(&mut self, asks: Node, keys: Node, values: Node, sight: Option<Node>, scale: f32) -> Result<Node, Fault> {
        let raws = [self.raw(asks)?, self.raw(keys)?, self.raw(values)?];
        let sees = sight.map(|sight| self.raw(sight)).transpose()?;
        let (q, k, v) = (asks.dims, keys.dims, values.dims);
        let mut fits = q[0] == k[0] && k[1..] == v[1..] && q[2] % k[2] == 0 && q[3] == 1 && k[3] == 1 && scale.is_finite();
        fits &= sight.is_none_or(|sight| sight.kind == Kind::F16 && sight.dims == [k[1], q[1], 1, 1]);
        fits &= self.strides(asks)?[1..].iter().all(|stride| stride % 16 == 0) && self.plain(asks)?;
        for node in [keys, values] {
            fits &= [Kind::F32, Kind::F16].contains(&node.kind) && self.rows_whole(node)?;
        }
        if let Some(sight) = sight {
            fits &= self.whole(sight)?;
        }
        if !fits {
            return unfit("no look", &[asks, keys, values]);
        }
        self.next()?;
        // Sixty-four rows of each at a time, their products and what hides them; or one row for each head.
        let (tiled, one) = (128 * (k[0] + v[0]) + 2 * 64 * 64, q[2].saturating_mul(2 + v[0]) + k[0] + 2 * v[0]);
        self.each = self.each.max(tiled.max(one).saturating_mul(4));
        // SAFETY: what `ggml_flash_attn_ext` and the processor's kernel assert was checked just above, and that there
        // are as many values as keys, which they do not.
        let raw = unsafe {
            (self.ggml.table.ggml_flash_attn_ext)(self.context.as_ptr(), raws[0], raws[1], raws[2], sees.unwrap_or(null_mut()), scale, 0.0, 0.0)
        };
        self.made(raw, 0)
    }
}

/// How a number is bent between two matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bend {
    Silu,
    /// By the hyperbolic tangent, from a table in half precision.
    Gelu,
    /// By the error function itself.
    GeluExact,
    Tanh,
    Sigmoid,
    /// The logarithm of one more than its exponential.
    Softplus,
}

/// What runs graphs: a number of threads, and the memory between two operations, kept from one graph to the next.
pub struct Runner {
    ggml: &'static Ggml,
    /// The cards', then the processor's, which does what none of them can.
    backends: Vec<NonNull<Backend>>,
    sched: Option<NonNull<Sched>>,
    /// The processor's threads, which stay from one graph to the next; None where this ggml makes them each time.
    crew: Option<NonNull<Crew>>,
    size: usize,
    threads: usize,
    /// The most bytes a graph may take.
    bytes: u64,
    /// What ggml knows of its memory is not so: it was measured for a graph and not taken, or could not be.
    stale: bool,
    /// Its threads are its own, one run at a time.
    _alone: PhantomData<*mut ()>,
    /// Which graph holds the memory of the last run: a number no other has; zero for none.
    turn: u64,
}

// SAFETY: ggml binds nothing of it to a thread, and a run borrows it mutably.
unsafe impl Send for Runner {}

/// A graph that was run and may be run again as it is, with other things given to it. It holds no store: those it was
/// made over are shown again each time.
pub struct Again {
    ggml: &'static Ggml,
    context: NonNull<Context>,
    plan: NonNull<Plan>,
    given: Vec<(Node, Vec<u8>)>,
    wanted: Vec<Node>,
    read: Vec<u64>,
    written: Vec<u64>,
    /// The turn of the runner that holds its memory.
    turn: u64,
}

impl Drop for Again {
    fn drop(&mut self) {
        // SAFETY: the context is ours, and the plan is in it; a runner forgets a graph without looking at it.
        unsafe { (self.ggml.table.ggml_free)(self.context.as_ptr()) }
    }
}

impl Again {
    /// Other rows of a table, in the place of those given after so many things (see `Graph::inputs`).
    pub fn rows(&mut self, at: usize, rows: &[u32]) -> Result<(), Fault> {
        self.give(at, Kind::I32, rows.iter().flat_map(|row| row.to_le_bytes()).collect())
    }

    /// Other rows of a store to be written (see `Graph::place`).
    pub fn place(&mut self, at: usize, rows: &[u64]) -> Result<(), Fault> {
        self.give(at, Kind::I64, rows.iter().flat_map(|row| row.to_le_bytes()).collect())
    }

    /// Other places in a text.
    pub fn places(&mut self, at: usize, places: &[i32]) -> Result<(), Fault> {
        self.give(at, Kind::I32, places.iter().flat_map(|place| place.to_le_bytes()).collect())
    }

    /// Another look at as many.
    pub fn sight(&mut self, at: usize, may: impl Fn(u64, u64) -> bool) -> Result<(), Fault> {
        let Some([seen, lookers, ..]) = self.given.get(at).map(|(node, _)| node.dims) else { return fault("nothing was given there") };
        self.give(at, Kind::F16, sights(lookers, seen, may))
    }

    fn give(&mut self, at: usize, kind: Kind, bytes: Vec<u8>) -> Result<(), Fault> {
        let Some((node, held)) = self.given.get_mut(at) else { return fault("nothing was given there") };
        let fits = match node.kind {
            _ if node.kind != kind || held.len() != bytes.len() => false,
            _ if node.below == 0 => true,
            Kind::I64 => bytes.chunks_exact(8).all(|row| row.try_into().is_ok_and(|row| u64::from_le_bytes(row) < node.below)),
            _ => bytes.chunks_exact(4).all(|row| row.try_into().is_ok_and(|row| u64::from(u32::from_le_bytes(row)) < node.below)),
        };
        if !fits {
            return fault("an input of another length, or a row that is none");
        }
        *held = bytes;
        Ok(())
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        // SAFETY: both are ours, and freed once.
        unsafe {
            if let Some(sched) = self.sched {
                (self.ggml.table.ggml_backend_sched_free)(sched.as_ptr());
            }
            self.backends.iter().for_each(|backend| (self.ggml.table.ggml_backend_free)(backend.as_ptr()));
            if let (Some(crews), Some(crew)) = (self.ggml.crews, self.crew) {
                (crews.free)(crew.as_ptr());
            }
        }
    }
}

impl Runner {
    /// For graphs that hold, with the tensors of their stores, `size` at most, on `threads` of the cores this process may
    /// use, or all of them if there are fewer: ggml's threads wait for one another without sleeping. A graph that would
    /// take more than `bytes`, with what it gives back, is refused before any is taken.
    /// What lies on one of these cards is worked on there.
    pub fn new(ggml: &'static Ggml, cards: &[Card], threads: u16, size: usize, bytes: u64) -> Result<Runner, Fault> {
        if threads == 0 || threads > 512 || size == 0 || size > LARGEST || cards.len() > 15 {
            return fault("no thread, too many, or a size that is none");
        }
        let threads = usize::from(threads).min(std::thread::available_parallelism().map_or(1, usize::from));
        // Held from here on, so that whatever was started is ended if what follows is refused.
        let mut runner = Runner { ggml, backends: Vec::new(), sched: None, crew: None, size, threads, bytes, stale: false, turn: 0, _alone: PhantomData };
        // SAFETY: devices ggml gave; null is checked; the list is as long as said, and the processor is its last.
        unsafe {
            for device in cards.iter().map(|card| card.device).chain([ggml.processor]) {
                let backend = NonNull::new((ggml.table.ggml_backend_dev_init)(device.as_ptr(), null()));
                runner.backends.push(backend.ok_or_else(|| Fault("ggml does not start on this machine".into()))?);
            }
            // The processor, and where it stands for a card, in the tests: left alone it would take four threads of its own.
            for (at, backend) in runner.backends.iter().enumerate() {
                if cards.get(at).is_none_or(|card| card.device == ggml.processor) {
                    (ggml.set_threads)(backend.as_ptr(), threads as c_int);
                }
            }
            if let (Some(crews), true) = (ggml.crews, threads > 1) {
                let mut of: CrewOf = std::mem::zeroed();
                (ggml.table.ggml_threadpool_params_init)(&mut of, threads as c_int);
                // Written where it is read here, or it is not the structure known here.
                if of.count == threads as c_int && of.watch <= 100 && !of.paused {
                    runner.crew = NonNull::new((crews.new)(&mut of));
                }
                if let Some(crew) = runner.crew {
                    (crews.give)(runner.backends[cards.len()].as_ptr(), crew.as_ptr());
                }
            }
            // What the processor makes for a card, and the card for it, lies in memory the card reads by itself.
            let mut pools: Vec<*mut PoolKind> = cards.iter().map(|card| (ggml.table.ggml_backend_dev_buffer_type)(card.device.as_ptr())).collect();
            let shared = cards.first().map_or(null_mut(), |card| (ggml.table.ggml_backend_dev_host_buffer_type)(card.device.as_ptr()));
            pools.push(if shared.is_null() { (ggml.table.ggml_backend_dev_buffer_type)(ggml.processor.as_ptr()) } else { shared });
            let mut all: Vec<*mut Backend> = runner.backends.iter().map(|backend| backend.as_ptr()).collect();
            // Many words read at once are worth bringing a layer's weights to a card that does not hold them.
            let sched = (ggml.table.ggml_backend_sched_new)(all.as_mut_ptr(), pools.as_mut_ptr(), all.len() as c_int, size * 2, false, !cards.is_empty());
            runner.sched = Some(NonNull::new(sched).ok_or_else(|| Fault("ggml plans no work".into()))?);
        }
        Ok(runner)
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    fn plans(&self) -> Result<*mut Sched, Fault> {
        self.sched.map(NonNull::as_ptr).ok_or_else(|| Fault("a runner that was not started".into()))
    }

    /// Have the memory of this graph taken, if it is no more than it may be.
    fn take(&mut self, graph: &Graph<'_>, back: u64) -> Result<(), Fault> {
        let (table, sched, plan) = (&self.ggml.table, self.plans()?, graph.plan.as_ptr());
        let threads = self.threads as u64;
        let working = graph.shared.saturating_add(graph.each.saturating_add(APART).saturating_mul(threads));
        let apart = working.saturating_add(back);
        let over = |held: u64| held.saturating_add(apart) > self.bytes;
        // SAFETY: the plan and the scheduler live, and there is a size for each of its processors: one, sixteen at most.
        self.turn = fresh();
        unsafe {
            (table.ggml_backend_sched_reset)(sched);
            // Each time it is shown a graph, ggml puts copies of its own in the place of what goes from one device to
            // another, and lets go of those it made the time before: what each step reads is put back in between.
            let steps: Vec<_> = (0..(table.ggml_graph_n_nodes)(plan)).map(|at| (table.ggml_graph_node)(plan, at)).map(|step| (step, (*step).src)).collect();
            let again = || steps.iter().for_each(|(step, src)| (**step).src = *src);
            if over(graph.held) {
                // Many take the place of others: ggml says how many bytes that makes. It then holds none itself, though
                // a graph of the same shape may then be run as if it did (ggml 0.29 does so, 1.3 does not): `stale` until
                // it is told to take them.
                let mut sizes = [0usize; 16];
                self.stale = true;
                (table.ggml_backend_sched_reserve_size)(sched, plan, sizes.as_mut_ptr());
                again();
                let held = sizes.iter().fold(0u64, |all, size| all.saturating_add(*size as u64));
                if over(held) {
                    (table.ggml_backend_sched_reset)(sched);
                    return fault(format!("a graph of {} bytes, where {} may be taken", held.saturating_add(apart), self.bytes));
                }
            }
            if self.stale {
                if !(table.ggml_backend_sched_reserve)(sched, plan) {
                    return fault("no memory to run a graph");
                }
                again();
                self.stale = false;
            }
            if !(table.ggml_backend_sched_alloc_graph)(sched, plan) {
                self.stale = true;
                return fault("no memory to run a graph");
            }
        }
        // ggml takes its working memory in a way that stops the process where there is none: it is asked for here first,
        // when all else is taken, and given back.
        let mut room = Vec::<u8>::new();
        let working = usize::try_from(working.saturating_add(SPARE * threads)).unwrap_or(usize::MAX);
        if room.try_reserve_exact(working).is_err() || std::hint::black_box(&room).capacity() < working {
            return fault("no memory to run a graph");
        }
        Ok(())
    }

    /// Run a graph, and give the numbers of these nodes of it.
    pub fn run(&mut self, graph: Graph<'_>, wanted: &[Node]) -> Result<Vec<Vec<f32>>, Fault> {
        let made = self.first(&graph, wanted);
        self.turn = 0;
        // SAFETY: the scheduler lives.
        unsafe { (self.ggml.table.ggml_backend_sched_reset)(self.plans()?) };
        made
    }

    fn first(&mut self, graph: &Graph<'_>, wanted: &[Node]) -> Result<Vec<Vec<f32>>, Fault> {
        if graph.size > self.size {
            return fault("a graph larger than its runner was made for");
        }
        let table = &self.ggml.table;
        let plan = graph.plan.as_ptr();
        let mut back = 0u64;
        for &node in wanted {
            let raw = graph.raw(node)?;
            if node.owner != graph.id || node.kind != Kind::F32 || !graph.whole(node)? {
                return unfit("no numbers are given back", &[node]);
            }
            back = back.saturating_add(node.kind.bytes(node.dims).unwrap_or(u64::MAX));
            // SAFETY: a tensor of this graph; the plan has room for all that was made.
            unsafe {
                (table.ggml_set_output)(raw);
                (table.ggml_build_forward_expand)(plan, raw);
            }
        }
        // SAFETY: a plain function of a plan that lives.
        if unsafe { (table.ggml_graph_n_nodes)(plan) } == 0 {
            return fault("a graph that does nothing");
        }
        self.take(graph, back)?;
        self.work(plan, &graph.given, wanted)
    }

    /// The same, and the graph as it is, to be run again.
    pub fn run_kept(&mut self, graph: Graph<'_>, wanted: &[Node]) -> Result<(Vec<Vec<f32>>, Again), Fault> {
        let mut graph = std::mem::ManuallyDrop::new(graph);
        // From here on the context is the kept graph's to free; the rest of the graph is dropped at the end.
        let mut kept = Again {
            ggml: self.ggml, context: graph.context, plan: graph.plan, given: Vec::new(), wanted: wanted.to_vec(), turn: 0,
            read: graph.read.iter().map(|store| store.id).collect(), written: graph.written.iter().map(|store| store.id).collect(),
        };
        let made = self.first(&graph, wanted);
        kept.given = std::mem::take(&mut graph.given);
        kept.turn = self.turn;
        drop((std::mem::take(&mut graph.read), std::mem::take(&mut graph.written)));
        Ok((made?, kept))
    }

    /// Run once more a graph that this runner ran last, over the same stores.
    pub fn again(&mut self, kept: &Again, read: &[&Store], written: &[&mut Store]) -> Result<Vec<Vec<f32>>, Fault> {
        let same = kept.read.iter().eq(read.iter().map(|store| &store.id)) && kept.written.iter().eq(written.iter().map(|store| &store.id));
        if kept.turn != self.turn || !same {
            return fault("a graph that is no longer the last one run, or other stores");
        }
        self.work(kept.plan.as_ptr(), &kept.given, &kept.wanted)
    }

    /// Run what has its memory. Whatever is refused here leaves nothing to be run again.
    fn work(&mut self, plan: *mut Plan, given: &[(Node, Vec<u8>)], wanted: &[Node]) -> Result<Vec<Vec<f32>>, Fault> {
        let turn = std::mem::replace(&mut self.turn, 0);
        let sched = self.plans()?;
        let table = &self.ggml.table;
        // SAFETY: the plan and the scheduler live; a tensor is written or read only if it was given memory, over its
        // own length.
        unsafe {
            for (node, bytes) in given {
                let raw = node.raw.as_ptr();
                // What nothing uses has no memory.
                if (*raw).buffer.is_null() || (*raw).data.is_null() {
                    continue;
                }
                if (table.ggml_nbytes)(raw) != bytes.len() {
                    return fault("an input of another length than its tensor");
                }
                (table.ggml_backend_tensor_set)(raw, bytes.as_ptr().cast(), 0, bytes.len());
            }
            let ended = (table.ggml_backend_sched_graph_compute)(sched, plan);
            if ended != 0 {
                return fault(format!("ggml did not run the graph: status {ended}"));
            }
            let mut out = Vec::with_capacity(wanted.len());
            for node in wanted {
                let count = node.dims.iter().product::<u64>() as usize;
                let mut numbers = Vec::new();
                numbers.try_reserve_exact(count).map_err(|_| Fault("no memory for what a graph gives".into()))?;
                numbers.resize(count, 0f32);
                let bytes = size_of_val(&numbers[..]);
                if (*node.raw.as_ptr()).data.is_null() || (table.ggml_nbytes)(node.raw.as_ptr()) != bytes {
                    return fault("a result with no memory");
                }
                (table.ggml_backend_tensor_get)(node.raw.as_ptr(), numbers.as_mut_ptr().cast(), 0, bytes);
                out.push(numbers);
            }
            self.turn = turn;
            Ok(out)
        }
    }
}
