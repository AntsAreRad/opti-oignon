//! The chat template of a model file: the messages of a conversation to the text its model was made to read.
//!
//! A template is a program that came with the file, so it is run by a small interpreter of its own: the part of Jinja
//! that chat templates use, with the rules of Hugging Face's (`trim_blocks`, `lstrip_blocks`, its `tojson`). What is
//! not known here is refused as the template is read, by its name; what runs is bounded in steps, depth and size.
//!
//! The text that comes out remembers which of its words were given by the caller (a user's message, a tool's answer)
//! and which are the template's own: only in its own are a model's control words read as such.
pub mod apart;
mod meter;
mod run;
mod syntax;
mod value;

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

pub use value::{Value, Words};

/// Why a template is not used, or did not end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault(pub String);

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Fault {}

fn fault<T>(why: impl Into<String>) -> Result<T, Fault> {
    Err(Fault(why.into()))
}

/// The date a template may ask for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Now {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

pub struct Template {
    body: Vec<syntax::Line>,
    source: Arc<str>,
}

/// What a template made of a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    /// Where in `text` the caller's words are, in order.
    pub given: Vec<Range<usize>>,
    /// Those of them that no model had written: a user's, a tool's.
    pub others: Vec<Range<usize>>,
    /// The template, which says what marks its model's texts are made of.
    pub source: Arc<str>,
}

impl Template {
    pub fn read(source: &str) -> Result<Template, Fault> {
        Ok(Template { body: syntax::read(source)?, source: source.into() })
    }

    /// Run the template in this very process, which is for the one shut in and for tools: a program that serves takes
    /// `apart::Apart`. The names are `messages`, `tools`, `add_generation_prompt` and what else it may ask for.
    pub fn render(&self, names: Vec<(String, Value)>, now: Now) -> Result<Rendered, Fault> {
        let words = run::render(&self.body, names, now)?;
        let (text, marks) = words.into_parts();
        let mut given: Vec<Range<usize>> = Vec::with_capacity(marks.len());
        for mark in &marks {
            match given.last_mut() {
                Some(last) if last.end == mark.start => last.end = mark.end,
                _ => given.push(mark.start..mark.end),
            }
        }
        let others = marks.iter().filter(|mark| !mark.model).map(|mark| mark.start..mark.end).collect();
        Ok(Rendered { text, given, others, source: Arc::clone(&self.source) })
    }
}
