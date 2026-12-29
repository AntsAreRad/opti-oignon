//! `oo code`: the agent at work on a copy of a folder, from the terminal.
//!
//! A client of the server: no engine, no sandbox and no tool of its own. The behaviour is the one of
//! `opti_oignon/cli/code.py`, its reference; the contracts of both run over the same cases.

#![forbid(unsafe_code)]

pub mod api;
pub mod contract;
pub mod folder;
pub mod live;
pub mod look;
pub mod menu;
pub mod review;
pub mod session;
pub mod show;
pub mod suggest;
pub mod terminal;
pub mod write;
