//! A model that goes from a vector to a vector: from what is asked to what would answer it. It has no words, and keeps
//! nothing: `z = q + out(bend(in(q)))`, the question being of length one.
use std::path::Path;

use oo_ggml::{Bend, Ggml, Graph, Runner, Store};

use crate::parts::{open, unfit, unit, Keys, Means, Parts, Unfit};

pub struct Predictor {
    ggml: &'static Ggml,
    weights: Store,
    pub width: u64,
    pub inner: u64,
    bend: Bend,
    /// Whether what is made is of length one.
    unit: bool,
}

/// The operations of its graph, with some to spare.
const STEPS: usize = 16;
/// How many vectors go through the graph at once.
const BATCH: usize = 512;

impl Predictor {
    pub fn open(ggml: &'static Ggml, path: &Path) -> Result<Predictor, Unfit> {
        let (file, head) = open(path)?;
        let keys = Keys::of(&head, "latent-predictor")?;
        keys.only("", &["embedding_length", "feed_forward_length", "activation", "unit_output"])?;
        let (width, inner) = (keys.whole("embedding_length", 1 << 16)?, keys.whole("feed_forward_length", 1 << 20)?);
        let bend = match head.text(&keys.name("activation")) {
            Some("gelu_tanh") => Bend::Gelu,
            Some("gelu_erf") => Bend::GeluExact,
            said => return unfit(format!("the activation {said:?} is not known here")),
        };
        let unit = keys.truth("unit_output")?;
        let mut parts = Parts::of(&head);
        // By their places: `forward` counts on this order.
        parts.tensor("in.weight".into(), [width, inner], false)?;
        parts.tensor("in.bias".into(), [inner, 1], true)?;
        parts.tensor("out.weight".into(), [inner, width], false)?;
        parts.tensor("out.bias".into(), [width, 1], true)?;
        Ok(Predictor { ggml, weights: parts.done(ggml, &file)?, width, inner, bend, unit })
    }

    pub fn runner(&self, means: Means) -> Result<Runner, Unfit> {
        Ok(Runner::new(self.ggml, &[], means.threads, STEPS + self.weights.len(), means.bytes)?)
    }

    /// What is awaited for each of these vectors.
    pub fn forward(&self, runner: &mut Runner, asked: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, Unfit> {
        if let Some(other) = asked.iter().find(|one| one.len() as u64 != self.width) {
            return unfit(format!("a vector of {} numbers, where the model takes {}", other.len(), self.width));
        }
        let mut out = Vec::with_capacity(asked.len());
        for some in asked.chunks(BATCH) {
            let some = some.iter().map(|one| unit(one.clone())).collect::<Result<Vec<_>, _>>()?.concat();
            let mut g = Graph::new(self.ggml, STEPS, vec![&self.weights], vec![])?;
            let asked = g.numbers(&some, self.width)?;
            let inner = g.through(self.weights.node(0), asked)?;
            let inner = g.add(inner, self.weights.node(1))?;
            let inner = g.bent(inner, self.bend)?;
            let made = g.through(self.weights.node(2), inner)?;
            let made = g.add(made, self.weights.node(3))?;
            let made = g.add(made, asked)?;
            let made = runner.run(g, &[made])?.remove(0);
            let rows = made.chunks(self.width as usize).map(|row| if self.unit { unit(row.to_vec()) } else { Ok(row.to_vec()) });
            out.extend(rows.collect::<Result<Vec<_>, _>>()?);
        }
        Ok(out)
    }
}
