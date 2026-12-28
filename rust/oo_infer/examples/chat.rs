//! Conversations through templates: `cargo run --example chat CASES.json`, a list of `{"template", "names"}`. A tool to
//! compare this interpreter with another: one JSON line a case, the text or why there is none. With a model file as second
//! argument, also how many tokens its vocabulary makes of the text, and whether marking the caller's words changed them.
use oo_infer::gguf::Gguf;
use oo_infer::template::{Fault, Now, Template, Value};
use oo_infer::vocab::Vocab;

fn said(name: &str, value: &serde_json::Value) -> Result<Value, Fault> {
    match (name, value) {
        ("messages", messages) => Value::messages(messages),
        ("documents" | "tools", value) => Value::given(value),
        (_, value) => Value::own_json(value),
    }
}

fn main() {
    let raw = std::fs::read_to_string(std::env::args().nth(1).expect("the cases")).expect("a file");
    let cases: serde_json::Value = serde_json::from_str(&raw).expect("JSON");
    let now = Now { year: 2026, month: 12, day: 28, hour: 14, minute: 5, second: 9 };
    let file = std::env::args().nth(2).map(|path| Gguf::open(path.as_ref()).expect("a model"));
    let vocab = file.as_ref().map(|file| Vocab::load(file).expect("a vocabulary"));
    // A case with no template of its own goes through the model's.
    let own = file.as_ref().and_then(|file| file.text("tokenizer.chat_template")).unwrap_or("{{ raise_exception('no template') }}");
    let mut read = std::collections::HashMap::new();
    for case in cases["cases"].as_array().expect("cases") {
        let source = cases["templates"][case["template"].as_str().expect("a name")].as_str().unwrap_or(own);
        let template = read.entry(source).or_insert_with(|| Template::read(source));
        let names = case["names"].as_object().expect("names").iter();
        let made = template.as_ref().map_err(Clone::clone).and_then(|template| {
            let names = names.map(|(name, value)| Ok((name.clone(), said(name, value)?))).collect::<Result<_, _>>()?;
            template.render(names, now)
        });
        println!("{}", match made {
            Ok(made) => serde_json::json!({"tokens": vocab.as_ref().map(|vocab| {
                let (marked, whole) = (vocab.conversation(&made), vocab.encode(&made.text, false, true));
                let own = whole.first() == marked.first();
                (marked.len(), marked[usize::from(!own)..] == whole[..], vocab.decode(&marked, true) == vocab.decode(&whole, true))
            }), "text": made.text, "given": made.given.iter().map(|mark| [mark.start, mark.end]).collect::<Vec<_>>()}),
            Err(why) => serde_json::json!({"fault": why.0}),
        });
    }
}
