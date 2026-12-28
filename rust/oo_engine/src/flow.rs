//! What a model writes, as it goes out: whole letters, and nothing of a text that ends it.

/// A piece of what is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Text(String),
    /// A control word of the model itself. Text that spells one out is text: the two are never taken for each other.
    Mark(String),
}

/// Letters that are not whole yet, and a text that may be the start of an ending, are held back.
pub struct Flow {
    stops: Vec<String>,
    raw: Vec<u8>,
    held: String,
    pub ended: bool,
    /// No text ends it for now: what is written has a form of its own to end by.
    pub held_to: bool,
}

impl Flow {
    pub fn new(stops: Vec<String>) -> Flow {
        Flow { stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(), raw: Vec::new(), held: String::new(), ended: false, held_to: false }
    }

    /// The letters of one more word.
    pub fn letters(&mut self, letters: &[u8]) -> Option<Piece> {
        if self.ended {
            return None;
        }
        self.raw.extend_from_slice(letters);
        loop {
            match std::str::from_utf8(&self.raw) {
                Ok(text) => {
                    self.held.push_str(text);
                    self.raw.clear();
                    break;
                }
                Err(why) => {
                    let good = why.valid_up_to();
                    self.held.push_str(&String::from_utf8_lossy(&self.raw[..good]));
                    let Some(bad) = why.error_len() else {
                        // The start of a letter: the rest may come with the next word.
                        self.raw.drain(..good);
                        break;
                    };
                    self.held.push('\u{fffd}');
                    self.raw.drain(..good + bad);
                }
            }
        }
        self.ready(false)
    }

    /// A control word: what was held back is no start of an ending any more.
    pub fn mark(&mut self, name: &str) -> Vec<Piece> {
        let mut out: Vec<Piece> = self.close().into_iter().collect();
        if !self.ended {
            out.push(Piece::Mark(name.into()));
        }
        out
    }

    /// No more words: what was held back goes out.
    pub fn close(&mut self) -> Option<Piece> {
        if !std::mem::take(&mut self.raw).is_empty() && !self.ended {
            self.held.push('\u{fffd}');
        }
        self.ready(true)
    }

    fn ready(&mut self, all: bool) -> Option<Piece> {
        if self.ended {
            return None;
        }
        let mut upto = self.held.len();
        if self.held_to {
        } else if let Some(at) = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str())).min() {
            self.ended = true;
            upto = at;
        } else if !all {
            // The longest end of what is held that begins an ending.
            let begins = |at: &usize| self.stops.iter().any(|stop| stop.as_bytes().starts_with(&self.held.as_bytes()[*at..]));
            let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
            let from = self.held.len().saturating_sub(longest);
            upto = (from..self.held.len()).filter(|at| self.held.is_char_boundary(*at)).find(begins).unwrap_or(upto);
        }
        let rest = self.held.split_off(upto);
        let out = std::mem::replace(&mut self.held, if self.ended { String::new() } else { rest });
        (!out.is_empty()).then_some(Piece::Text(out))
    }
}
