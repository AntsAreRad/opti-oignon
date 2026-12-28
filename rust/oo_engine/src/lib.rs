//! One model, loaded and served to Opti-Oignon alone.
//!
//! A model is run by our own graph where its family has one, or by the installed llama.cpp, which stands in until it
//! does: what is above -- words, turns, choices, what is kept of a reading -- is the same code for both, and ours.
#![forbid(unsafe_code)]

pub mod ahead;
pub mod flow;
pub mod model;
pub mod pick;
pub mod reading;
pub mod rule;
pub mod said;
pub mod schema;
pub mod shape;
pub mod talk;
