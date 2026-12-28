//! What a run holds and what it goes through, counted where texts and values are made and read, so that no operation
//! has to think of it. Once one of the two is spent everything made is empty, what was asked ends, and the run is a
//! fault at its next step.
use std::cell::Cell;

/// The most bytes a run may hold at once, over what its names held, and the most it may go through.
const HELD: usize = 160 << 20;
const WORK: usize = 1 << 30;

/// The most of its thread's stack that reading or running a template may use: a thread has two million bytes by itself,
/// and some have less.
const STACK: usize = 1 << 19;

struct Meter {
    held: Cell<usize>,
    most: Cell<usize>,
    left: Cell<usize>,
    spent: Cell<Option<&'static str>>,
    /// Where the stack was when what is under way started.
    start: Cell<usize>,
}

thread_local! {
    // Values are of one thread, and so is what they hold.
    static METER: Meter = const {
        Meter { held: Cell::new(0), most: Cell::new(usize::MAX), left: Cell::new(usize::MAX), spent: Cell::new(None), start: Cell::new(0) }
    };
}

/// About where the stack is.
#[inline(never)]
fn place() -> usize {
    let here = 0u8;
    std::ptr::from_ref(std::hint::black_box(&here)).addr()
}

/// The stack is counted from here.
pub(super) fn start() {
    METER.with(|meter| meter.start.set(place()));
}

/// Whether one more call into itself would be too many. How large a call is depends on how this was built.
pub(super) fn deep() -> bool {
    METER.with(|meter| meter.start.get().abs_diff(place()) > STACK)
}

/// A run under way: its bounds end with it.
pub(super) struct Run(());

impl Run {
    pub(super) fn start() -> Run {
        start();
        METER.with(|meter| {
            meter.most.set(meter.held.get().saturating_add(HELD));
            meter.left.set(WORK);
            meter.spent.set(None);
        });
        Run(())
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        METER.with(|meter| {
            meter.most.set(usize::MAX);
            meter.left.set(usize::MAX);
            meter.spent.set(None);
        });
    }
}

/// Why nothing more is made, if so it is.
pub(super) fn spent() -> Option<&'static str> {
    METER.with(|meter| meter.spent.get())
}

/// Nothing more is made in this run.
pub(super) fn spend(why: &'static str) {
    METER.with(|meter| {
        // Out of a run nothing asks for it, and nothing would take it away.
        if meter.most.get() != usize::MAX && meter.spent.get().is_none() {
            meter.spent.set(Some(why));
        }
    });
}

/// Go through this many bytes: whether that may be.
pub(super) fn work(bytes: usize) -> bool {
    METER.with(|meter| {
        match meter.left.get().checked_sub(bytes) {
            Some(left) => meter.left.set(if meter.left.get() == usize::MAX { usize::MAX } else { left }),
            None => spend("the template does not end"),
        }
        meter.spent.get().is_none()
    })
}

/// Hold this many bytes more, once they were gone through: whether that may be. If so they are to be released.
pub(super) fn hold(bytes: usize) -> bool {
    if !work(bytes) {
        return false;
    }
    METER.with(|meter| {
        let held = meter.held.get().saturating_add(bytes);
        if held > meter.most.get() {
            spend("the template holds too much at once");
            return false;
        }
        meter.held.set(held);
        true
    })
}

pub(super) fn release(bytes: usize) {
    // A thread that ends drops its values in any order.
    let _ = METER.try_with(|meter| meter.held.set(meter.held.get().saturating_sub(bytes)));
}
