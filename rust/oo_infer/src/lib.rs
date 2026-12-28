//! The inference engine of Opti-Oignon.
//!
//! A model file is hostile data: `gguf` checks all of it before anything else sees a byte. This crate holds no unsafe
//! code; what calls ggml lives in a crate of its own.
#![forbid(unsafe_code)]

pub mod cut;
pub mod encoder;
pub mod eyes;
pub mod gguf;
pub mod parts;
pub mod picture;
pub mod predictor;
pub mod template;
pub mod unicode;
mod unicode_tables;
pub mod vocab;
pub mod writer;
