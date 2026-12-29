//! The garden around the componion: its sky, its ground and what lives there.
//!
//! This crate never reads a clock, never touches a file or the network and
//! holds no float: the seed, the date and the state are arguments, every
//! quantity is an integer, and every draw is addressed by content, by the keys
//! of `allium`. Its one entry point is a byte protocol, `call(&[u8]) -> Vec<u8>`,
//! canonical JSON in and out; a request it cannot answer is refused by name.
//!
//! It keeps another promise than the componion's engine. The componion is
//! replayed from its birth and has a Python twin for every step. The garden is
//! a state saved now and then and carried on by this engine alone: exact and
//! repeatable within one version of it. Only the sky has a twin
//! (`opti_oignon/hortus/sky.py`), because the componion drinks from it too.
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod flora;
pub mod fruit;
pub mod fungi;
pub mod garden;
pub mod ginkgo;
pub mod ground;
pub mod guests;
pub mod insects;
pub mod life;
pub mod light;
pub mod onion;
pub mod plot;
pub mod pollen;
pub mod protocol;
pub mod saplings;
pub mod sky;
pub mod year;

pub use protocol::call;

/// The version of the garden's engine.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
