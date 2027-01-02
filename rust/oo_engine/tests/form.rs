//! Contracts of what a model may write, and of how what it writes is told apart.
//!
//!  * FM1 -- what a schema's rule lets by is JSON that fits it, and JSON that fits it is let by, letter after letter.
//!  * FM2 -- a schema that asks for more than is held to says so by name; one that means nothing, or too much, is refused.
//!  * FM3 -- the form of a thought and of a call is learned from the template, whatever its family's way.
//!  * FM4 -- a call is written in that form alone: one of these tools, with what it asks; and it is read back the same.
//!  * FM5 -- a control word is not the letters that spell it, neither in a rule nor in what is heard.
//!  * FM6 -- thoughts, answers and calls are told apart however the text is cut, and nothing said is lost.
//!  * FM7 -- a long walk forgets what it no longer needs, and stands where it stood.
//!  * FM8 -- a model whose thoughts, answers and calls are messages of their own is learned, held and heard as the others.
//!  * FM9 -- so is one whose messages say whom they are for, end otherwise within a turn than after it, and name the tool
//!    twice: before the message, and in it.
//!  * FM10 -- where nothing is to be thought, such a model is kept from a message to itself from the first letter that says so,
//!    and from nothing else: whom it answers, a tool whose name begins that way, what is said within a message.
use oo_engine::flow::Piece;
use oo_engine::rule::{of, Part, Rules, Walk};
use oo_engine::said::{Listener, Said, State};
use oo_engine::schema::Schemas;
use oo_engine::shape::{flat, learn, Args, Bit, Heads, Kit, Shape};
use oo_infer::template::{Now, Template, Value};
use serde_json::{json, Value as Json};

const NOW: Now = Now { year: 2026, month: 12, day: 28, hour: 1, minute: 2, second: 3 };

fn walk(schema: &Json) -> Result<(Walk, Vec<String>), String> {
    let mut rules = Rules::default();
    let mut schemas = Schemas::new(&mut rules, schema);
    let (start, loose) = (schemas.rule(schema)?, schemas.loose);
    Ok((Walk::new(rules, start), loose.into_iter().collect()))
}

/// Whether the whole of this may be written.
fn fits(schema: &Json, text: &str) -> bool {
    let mut walk = walk(schema).unwrap().0;
    text.bytes().all(|byte| walk.may(&[byte]) && walk.step(&[byte])) && walk.whole()
}

#[test]
fn fm1_a_schema_is_held_to_letter_after_letter() {
    let person = json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}, "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2}}, "required": ["name"]});
    let tree = json!({"$ref": "#/$defs/t", "$defs": {"t": {"type": "object", "properties": {"v": {"type": "number"}, "in": {"type": "array", "items": {"$ref": "#/$defs/t"}}}, "required": ["v"]}}});
    let either = json!({"anyOf": [{"type": "null"}, {"const": {"a": 1}}, {"type": ["boolean", "string"], "maxLength": 3}]});
    let both = json!({"allOf": [{"properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"properties": {"b": {"type": "null"}}, "required": ["b"]}], "type": "object"});
    let open = json!({"type": "object", "additionalProperties": {"type": "integer"}});
    for (schema, good, bad) in [
        (&person, vec![r#"{"name": "x"}"#, "{\"name\":\"\u{e9}\\n\\u00e9\u{1f600}\\ud83d\\ude00\", \"age\": 12,\"tags\": [\"a\", \"b\"]}", "{\n  \"name\": \"\",\n  \"tags\": []\n}", r#"{"name": "x", "tags": ["b"]}"#],
            vec![r#"{"age": 1}"#, r#"{"name": 1}"#, r#"{"name": "x", "age": -1}"#, r#"{"name": "x", "age": 1.5}"#, r#"{"name": "x", "age": 012}"#, r#"{"name": "x", "tags": ["c"]}"#, r#"{"name": "x", "tags": ["a","a","a"]}"#, r#"{"name": "x", "more": 1}"#, r#"{"name": "x",}"#, r#"{"name": "\q"}"#, r#"{"name": "\ud83d"}"#, "{\"name\": \"a\nb\"}", r#"{"name": "x"} "#, r#"{, "name": "x"}"#]),
        (&tree, vec![r#"{"v": 1}"#, r#"{"v": -0.5e+7, "in": [{"v": 0}, {"v": 2, "in": [{"v": 3}]}]}"#], vec![r#"{"in": []}"#, r#"{"v": 1, "in": [1]}"#, r#"{"v": 1, "in": [{"in": []}]}"#, r#"{"v": .5}"#, r#"{"v": 1.}"#]),
        (&either, vec!["null", r#"{"a":1}"#, "true", r#""abc""#], vec!["nul", r#""abcd""#, "1", r#"{"a":2}"#]),
        (&both, vec![r#"{"a": 1, "b": null}"#], vec![r#"{"a": 1}"#, r#"{"b": null}"#]),
        (&open, vec!["{}", r#"{"x": 1, "y": 2}"#], vec![r#"{"x": "1"}"#, r#"{x: 1}"#]),
        (&json!({}), vec!["1", "[]", r#"[1, "a", {"b": [null, true]}]"#, r#"{"a": {}}"#], vec!["[1,]", "", "tru", "[1 2]", "01"]),
        (&json!({"type": "array", "items": {"type": "integer"}, "minItems": 2}), vec!["[1,2]", "[1, 2, 3, 4]"], vec!["[]", "[1]"]),
        (&json!({"type": "string", "minLength": 2}), vec![r#""ab""#, "\"\u{e9}\u{e9}\""], vec![r#""a""#, "\"\u{e9}\""]),
    ] {
        for text in good {
            assert!(fits(schema, text), "{text} is refused by {schema}");
            serde_json::from_str::<Json>(text).unwrap();
        }
        for text in bad {
            assert!(!fits(schema, text), "{text} is let by {schema}");
        }
    }
    // What looks like a sign and is none.
    for raw in [&b"\"\xc3\""[..], b"\"\xc0\x80\"", b"\"\xed\xa0\x80\"", b"\"\xf5\x80\x80\x80\"", b"\"\x80\"", b"\"\x00\""] {
        assert!(!walk(&json!({"type": "string"})).unwrap().0.may(raw), "{raw:?}");
    }
}

#[test]
fn fm2_what_is_not_held_to_is_said_and_what_means_nothing_is_refused() {
    let asked = json!({"type": "object", "properties": {"day": {"type": "string", "pattern": "^x"}, "n": {"type": "integer", "minimum": 0, "maximum": 9}}});
    assert_eq!(walk(&asked).unwrap().1, ["maximum", "pattern"]);
    assert_eq!(walk(&json!({"type": "integer", "minimum": 0})).unwrap().1, Vec::<String>::new());
    let mut deep = json!({"type": "integer"});
    for _ in 0..100 {
        deep = json!({"type": "array", "items": deep});
    }
    let wide: Vec<Json> = (0..200_000).map(|at| json!(at)).collect();
    for none in [json!(false), json!(1), json!({"type": "thing"}), json!({"enum": []}), json!({"$ref": "https://x"}), json!({"$ref": "#/no"}), json!({"allOf": [{"type": "string"}, {"type": "null"}]}), deep, json!({"enum": wide})] {
        assert!(walk(&none).is_err(), "{}", &none.to_string()[..60.min(none.to_string().len())]);
    }
    // One that is only itself has no way through, and one of a million times is walked as any other.
    assert!(!walk(&json!({"$ref": "#"})).unwrap().0.may(b"1"));
    assert!(fits(&json!({"type": "string", "maxLength": 1_000_000}), &format!("\"{}\"", "a".repeat(5000))));
    // Too many ways at once: it says that it is lost, and lets nothing by.
    let many: Vec<Json> = (0..5000).map(|at| json!({"type": "object", "properties": {"a": {"type": "string", "minLength": at}}, "required": ["a"]})).collect();
    let mut lost = walk(&json!({"anyOf": many})).unwrap().0;
    assert!(!lost.may(b"{") && lost.lost());
}

const THINKS: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.role == 'assistant' %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}{{ m.content }}";
const ENDS: &str = "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";

/// Templates that write calls in the ways one meets, without any of their models' texts.
fn ways() -> Vec<(&'static str, String)> {
    let tools = "{% if tools %}<|im_start|>system\n{{ tools|tojson }}<|im_end|>\n{% endif %}";
    let calls = |body: &str| format!("{tools}{THINKS}{{% for c in m.tool_calls %}}{body}{{% endfor %}}{ENDS}");
    vec![
        ("one object", calls("\n<tool_call>\n{\"name\": \"{{ c.function.name }}\", \"arguments\": {{ c.function.arguments|tojson }}}\n</tool_call>")),
        ("by tags", calls("\n<tool_call>\n<function={{ c.function.name }}>\n{% for k, v in c.function.arguments|items %}<parameter={{ k }}>\n{{ v if v is string else v|tojson }}\n</parameter>\n{% endfor %}</function>\n</tool_call>")),
        ("a text of JSON", calls("[TOOL_CALLS]{{ c.function.name }}[ARGS]{{ c.function.arguments + '' }}")),
        ("a number of its own", calls("[TOOL_CALLS][{\"name\": \"{{ c.function.name }}\", \"arguments\": {{ c.function.arguments|tojson }}, \"id\": \"{{ c.id }}\"}]")),
        ("quotes that are words", calls("<|call|>call:{{ c.function.name }}{{ '{' }}{% for k, v in c.function.arguments|items %}{{ k }}:{{ '<|q|>' + v + '<|q|>' if v is string else v|tojson }}{% if not loop.last %},{% endif %}{% endfor %}{{ '}' }}<|done|>")),
    ]
}

fn learned(source: &str) -> Shape {
    let template = Template::read(source).unwrap();
    learn(source, |messages, tools, opens| {
        let mut names = vec![("messages".into(), Value::messages(messages).unwrap()), ("add_generation_prompt".into(), Value::own_json(&json!(opens)).unwrap())];
        if tools.as_array().is_some_and(|tools| !tools.is_empty()) {
            names.push(("tools".into(), Value::given(tools).unwrap()));
        }
        template.render(names, NOW).map(|made| made.text).map_err(|why| why.0)
    })
}

/// The control words of these templates' models; the rest is letters.
fn spell(text: &str) -> Result<Vec<Bit>, String> {
    let words = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "[TOOL_CALLS]", "[ARGS]", "<|call|>", "<|done|>", "<|q|>", "<|start|>", "<|kind|>", "<|text|>", "<|end|>"];
    let mut out: Vec<Bit> = Vec::new();
    let mut left = text;
    while !left.is_empty() {
        if let Some(at) = words.iter().position(|word| left.starts_with(word)) {
            out.push(Bit::Word(at as u32, words[at].into()));
            left = &left[words[at].len()..];
            continue;
        }
        let letter = left.chars().next().unwrap();
        match out.last_mut() {
            Some(Bit::Letters(text)) => text.push(letter),
            _ => out.push(Bit::Letters(letter.into())),
        }
        left = &left[letter.len_utf8()..];
    }
    Ok(out)
}

#[test]
fn fm3_the_forms_are_learned_from_the_template() {
    for (way, source) in ways() {
        let shape = learned(&source);
        assert_eq!(shape.thought, Some(["<think>".into(), "</think>".into()]), "{way}");
        let calls = shape.calls.unwrap_or_else(|| panic!("{way}: no call"));
        assert_eq!(calls.as_text, way == "a text of JSON", "{way}");
        assert_eq!(matches!(calls.args, Args::Each { .. }), way == "by tags" || way == "quotes that are words", "{way}");
        assert!(calls.open.starts_with(['<', '[']) && !calls.open.contains("think") && !calls.open.contains("im_"), "{way}: {:?}", calls.open);
    }
    // An empty thought that only a turn with a call shows is not the beginning of the call.
    let quiet = learned(&ways()[0].1.replace("{% if m.role == 'assistant' %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}", "{% if m.tool_calls %}<think>\n\n</think>\n\n{% elif m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}"));
    assert_eq!(quiet.calls.map(|calls| calls.open), Some("<tool_call>\n{\"name\": \"".into()));
    // One that opens the thought by itself, one that never shows any, one that says of no call.
    let own = learned("{% for m in messages %}<{{ m.role }}>{% if m.reasoning_content %}[THINK]{{ m.reasoning_content }}[/THINK]{% endif %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}");
    assert_eq!(own, Shape { thought: Some(["[THINK]".into(), "[/THINK]".into()]), heads: None, calls: None });
    let hides = learned("{% for m in messages %}<{{ m.role }}>{{ m.content.split('</think>')[-1] }}{% endfor %}");
    assert_eq!(hides.thought, Some(["<think>".into(), "</think>".into()]));
    assert_eq!(learned("{% for m in messages %}{{ m.content }}{% endfor %}"), Shape { thought: None, heads: None, calls: None });
    assert_eq!(learned("{{ raise_exception('no') }}"), Shape { thought: None, heads: None, calls: None });
}

fn tools() -> Json {
    json!([
        {"type": "function", "function": {"name": "read", "description": "d", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "from": {"type": "integer"}, "how": {"type": "string", "enum": ["all", "part"]}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "read_all", "description": "d", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "sum", "description": "d", "parameters": {"type": "object", "properties": {"of": {"type": "array", "items": {"type": "number"}}, "then": {"type": ["string", "null"]}}, "required": ["of", "then"]}}},
    ])
}

/// Write this in the walk, control words as such.
fn write(walk: &mut Walk, text: &str) -> bool {
    spell(text).unwrap().iter().all(|bit| match bit {
        Bit::Word(word, _) => walk.may_word(*word) && walk.step_word(*word),
        Bit::Letters(text) => text.bytes().all(|byte| walk.may(&[byte]) && walk.step(&[byte])),
    })
}

#[test]
fn fm4_a_call_is_written_in_its_form_alone_and_read_back() {
    for (way, source) in ways() {
        let shape = learned(&source);
        let kit = Kit::new(&shape, &tools(), "<|im_start|>assistant\n<think>\n", &spell).unwrap();
        let template = Template::read(&source).unwrap();
        let as_text = shape.calls.as_ref().unwrap().as_text;
        // As the template itself writes it, which is how the model learned to.
        let written = |name: &str, args: &Json| {
            let given = if as_text { json!(args.to_string()) } else { args.clone() };
            let said = json!([{"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "abcDEF123", "function": {"name": name, "arguments": given}}]}]);
            let made = template.render(vec![("messages".into(), Value::messages(&said).unwrap())], NOW).unwrap().text;
            let made = flat(&spell(made.strip_suffix("<|im_end|>\n").unwrap()).unwrap());
            made.split_once(kit.head.as_str()).unwrap_or_else(|| panic!("{way}: {made:?} without {:?}", kit.head)).1.to_string()
        };
        let plain = |raw: &str| raw.replace('\0', "");
        for (name, args) in [
            ("read", json!({"path": "a b.txt"})), ("read", json!({"path": "\u{e9} <x> {1}\nline", "from": 12})), ("read", json!({"path": "p", "how": "part"})), ("read", json!({"path": "p", "from": 1, "how": "all"})),
            ("read_all", json!({})), ("sum", json!({"of": [1, 2.5], "then": "go"})),
        ] {
            let raw = written(name, &args);
            let mut walk = kit.walk();
            assert!(write(&mut walk, &plain(&raw)), "{way}: {raw:?} is refused");
            assert!(walk.whole() && walk.over(), "{way}: {raw:?} is not all");
            assert_eq!(kit.read(&raw), Some((name.to_string(), args)), "{way}: {raw:?}");
        }
        for (name, args) in [("delete", json!({"path": "a"})), ("read", json!({"from": 1})), ("read", json!({"path": "p", "from": "x"})), ("read", json!({"path": "p", "how": "none"})), ("read", json!({"path": "p", "more": 1})), ("read_all", json!({"path": "p"})), ("sum", json!({"of": ["a"], "then": "go"}))] {
            assert!(!write(&mut kit.walk(), &plain(&written(name, &args))), "{way}: {name} {args} is let by");
        }
    }
    // Tools whose names or asks would end what holds them, and a model that writes no call.
    let shape = learned(&ways()[1].1);
    for bad in [json!([{"name": "a>b"}]), json!([{"name": ""}]), json!([{"parameters": {}}]), json!({}), json!([{"name": "a", "parameters": {"type": "object", "properties": {"x>\n": {"type": "string"}}}}]), json!([{"name": "a", "parameters": {"type": "object", "required": ["x"]}}])] {
        assert!(Kit::new(&shape, &bad, "", &spell).is_err(), "{bad}");
    }
    assert!(Kit::new(&Shape { thought: None, heads: None, calls: None }, &tools(), "", &spell).is_err());
}

#[test]
fn fm5_a_control_word_is_not_its_letters() {
    let shape = learned(&ways()[0].1);
    let kit = Kit::new(&shape, &tools(), "", &spell).unwrap();
    assert_eq!(kit.head, "\0<tool_call>\0");
    let call = "\n{\"name\": \"read_all\", \"arguments\": {}}\n";
    let mut walk = kit.walk();
    assert!(write(&mut walk, call) && !walk.whole());
    // The letters that spell its end do not end it, nor does another control word.
    assert!(!walk.may(b"<") && !walk.may_word(1) && walk.may_word(3));
    // Nor is a control word let into a text.
    let mut walk = kit.walk();
    assert!(write(&mut walk, "\n{\"name\": \"read\", \"arguments\": {\"path\": \"a") && !walk.may_word(1) && !walk.may_word(3) && walk.may(b"</tool_call>"));
    // The letters that spell its beginning do not begin one.
    let mut listener = Listener::new(None, Some(&kit), false);
    let said = [listener.hear(&Piece::Text("say <tool_call> so".into())), listener.end()].concat();
    assert_eq!((said, listener.state), (vec![Said::Answer("say <tool_call> so".into())], State::Answer));
    // The control word does.
    let mut listener = Listener::new(None, Some(&kit), false);
    assert_eq!((listener.hear(&Piece::Mark("<tool_call>".into())), listener.state), (Vec::new(), State::Call));
}

/// The same things said, however they were cut.
fn joined(all: Vec<Said>) -> Vec<Said> {
    let mut out: Vec<Said> = Vec::new();
    for one in all {
        match (out.last_mut(), one) {
            (Some(Said::Thought(all)), Said::Thought(more)) | (Some(Said::Answer(all)), Said::Answer(more)) => all.push_str(&more),
            (_, one) => out.push(one),
        }
    }
    out
}

#[test]
fn fm6_what_is_said_is_told_apart_however_it_is_cut() {
    let shape = learned(&ways()[1].1);
    let kit = Kit::new(&shape, &tools(), "<think>\n", &spell).unwrap();
    let marks = || Some(["<think>".to_string(), "</think>".to_string()]);
    let call = "\n<function=read>\n<parameter=path>\nx < y\n</parameter>\n</function>\n";
    let text = |said: &str| Piece::Text(said.into());
    for cut in [1, 2, 3, 7, 1000] {
        let pieces = |said: &str| said.chars().collect::<Vec<_>>().chunks(cut).map(|some| text(&some.iter().collect::<String>())).collect::<Vec<_>>();
        let mut all = pieces("Hm <b> </thin k>\n\n</think>\n\n First <a>.\n");
        all.push(Piece::Mark("<tool_call>".into()));
        all.extend(pieces(call));
        all.push(Piece::Mark("</tool_call>".into()));
        all.extend(pieces("\nThen <think> no."));
        all.push(Piece::Mark("<x>".into()));
        let mut listener = Listener::new(marks(), Some(&kit), true);
        let mut said = Vec::new();
        for piece in &all {
            said.extend(listener.hear(piece));
            if listener.state == State::Call && *piece == Piece::Mark("</tool_call>".into()) {
                said.extend(listener.call(&kit));
            }
        }
        said.extend(listener.end());
        let due = vec![
            Said::Thought("Hm <b> </thin k>".into()), Said::Answer("First <a>.".into()), Said::Call("read".into(), json!({"path": "x < y"})), Said::Answer("\nThen <think> no.".into()), Said::Mark("<x>".into()),
        ];
        assert_eq!(joined(said), due, "cut by {cut}");
        // A thought the model opens by itself; one that is never closed; an answer that only looks like one.
        for (written, opened, due) in [
            (" <think>\na</think>b", false, vec![Said::Thought("a".into()), Said::Answer("b".into())]), ("a\n</think", true, vec![Said::Thought("a\n</think".into())]),
            ("<think>a</think><think>b</think>", false, vec![Said::Thought("a".into()), Said::Answer("<think>b</think>".into())]),
            ("<thinks> b", false, vec![Said::Answer("<thinks> b".into())]), ("b </think> c", false, vec![Said::Answer("b </think> c".into())]),
        ] {
            let mut listener = Listener::new(marks(), None, opened);
            let mut said: Vec<Said> = pieces(written).iter().flat_map(|piece| listener.hear(piece)).collect();
            said.extend(listener.end());
            assert_eq!(joined(said), due, "{written:?} cut by {cut}");
        }
    }
    // A call that is none, and one that is not finished: what was written is told, not lost.
    for whole in [true, false] {
        let mut listener = Listener::new(None, Some(&kit), false);
        let mut said = listener.hear(&Piece::Mark("<tool_call>".into()));
        said.extend(listener.hear(&text("\n<function=rea")));
        said.extend(if whole { listener.call(&kit) } else { listener.end() });
        assert_eq!(said, [Said::Mark("<tool_call>".into()), Said::Answer("\n<function=rea".into())]);
    }
}

#[test]
fn fm7_a_long_walk_stands_where_it_stood() {
    let mut rules = Rules::default();
    let a = rules.add(of(&[(b'a', b'a')])).unwrap();
    // A state for each time it is written: more of them than are remembered.
    let all = rules.add(Part::Many(a, 20_000, 20_000)).unwrap();
    let end = rules.text("b").unwrap();
    let start = rules.row(&[all, end]).unwrap();
    let mut walk = Walk::new(rules, start);
    for at in 0..20_000 {
        assert!(!walk.may(b"b") && walk.step(b"a"), "{at}");
    }
    assert!(!walk.may(b"a") && !walk.whole() && walk.step(b"b") && walk.whole() && walk.over() && !walk.lost());
    assert!(!walk.step(b"b") && walk.over() && !walk.whole());
}

/// What is told of an answer written a letter at a time, its calls held to their rule.
fn heard(kit: &Kit, heads: &Heads, text: &str) -> Vec<Said> {
    let mut listener = Listener::new(None, Some(kit), false).headed(Some(heads.clone()));
    let mut walk = None;
    let mut said = Vec::new();
    for bit in spell(text).unwrap() {
        let pieces: Vec<Piece> = match &bit {
            Bit::Word(_, name) => vec![Piece::Mark(name.clone())],
            Bit::Letters(text) => text.chars().map(|one| Piece::Text(one.into())).collect(),
        };
        for piece in pieces {
            let was = listener.state;
            said.extend(listener.hear(&piece));
            if listener.state != State::Call {
                continue;
            }
            let held = walk.get_or_insert_with(|| kit.walk());
            if was == State::Call {
                assert!(match (&piece, &bit) { (Piece::Text(text), _) => held.step(text.as_bytes()), (_, Bit::Word(word, _)) => held.step_word(*word), _ => false }, "{text:?} at {piece:?}");
            }
            if held.over() {
                said.extend(listener.call(kit));
                walk = None;
            }
        }
    }
    said.extend(listener.end());
    joined(said)
}

#[test]
fn fm8_messages_that_say_what_they_are() {
    let source = |call: &str| format!("{{% for m in messages %}}{{% if m.role != 'assistant' %}}<|start|>{{{{ m.role }}}}<|text|>{{{{ m.content }}}}<|end|>{{% elif m.tool_calls %}}<|start|>assistant{call}{{{{ m.tool_calls[0].function.arguments|tojson }}}}<|call|>\
{{% else %}}{{% if m.thinking %}}<|start|>assistant<|kind|>inner<|text|>{{{{ m.thinking }}}}<|end|>{{% endif %}}<|start|>assistant<|kind|>last<|text|>{{{{ m.content }}}}<|done|>{{% endif %}}{{% endfor %}}\
{{% if add_generation_prompt %}}<|start|>assistant{{% endif %}}");
    let name = "{{ m.tool_calls[0].function.name }}";
    let first = format!(" to=tools.{name}<|kind|>asks json<|text|>");
    let second = format!("<|kind|>asks to=tools.{name} json<|text|>");
    for (template, other) in [(source(&first), &second), (source(&second), &first)] {
        let shape = learned(&template);
        let heads = Heads { between: "<|end|><|start|>assistant".into(), thought: "<|kind|>inner<|text|>".into(), answer: "<|kind|>last<|text|>".into(), body: "<|text|>".into() };
        assert_eq!(shape.heads, Some(heads.clone()), "{template}");
        let kit = Kit::new(&shape, &tools(), "<|end|><|start|>assistant", &spell).unwrap();
        assert_eq!(kit.head, "to=tools.");
        let bits = |text: &str| flat(&spell(text).unwrap());
        let spelt = Heads { between: bits(&heads.between), thought: bits(&heads.thought), answer: bits(&heads.answer), body: bits(&heads.body) };
        let hear = |text: &str| heard(&kit, &spelt, text);
        let (thought, answer) = (|text: &str| Said::Thought(text.into()), |text: &str| Said::Answer(text.into()));
        assert_eq!(hear("<|kind|>inner<|text|>Hm to=tools.read\n<|end|><|start|>assistant<|kind|>last<|text|>So: to=tools.read."), [thought("Hm to=tools.read"), answer("So: to=tools.read.")]);
        assert_eq!(hear("<|kind|>last<|text|>Yes.<|end|>"), [answer("Yes.")]);
        assert_eq!(hear("<|kind|>asks<|text|>I look.<|end|><|start|>assistant<|kind|>last<|text|>Done."), [answer("I look.\n\nDone.")]);
        assert_eq!(hear("No head."), [answer("No head.")]);
        // One that goes on and on is told, not waited for.
        let mut endless = Listener::new(None, Some(&kit), false).headed(Some(spelt.clone()));
        let told = [Piece::Mark("<|kind|>".into()), Piece::Text("so ".repeat(300))].iter().any(|piece| !endless.hear(piece).is_empty());
        assert!(told, "a head without an end is waited for");
        // Whichever order its template shows, a model may write the other.
        for form in [&first, &second, other] {
            let call = format!("<|kind|>inner<|text|>Hm<|end|><|start|>assistant{}{{\"path\": \"a\"}}<|call|>", form.replace(name, "read"));
            assert_eq!(hear(&call), [thought("Hm"), Said::Call("read".into(), json!({"path": "a"}))], "{call}");
        }
        assert!(!write(&mut kit.walk(), "delete") && !write(&mut kit.walk(), "read json<|text|>{\"from\""));
    }
}

#[test]
fn fm9_messages_that_say_whom_they_are_for() {
    let source = "{% for m in messages %}{% if m.role != 'assistant' %}<|start|>{{ m.role }}<|text|>{{ m.content }}<|done|>\
{% elif m.tool_calls %}{% for c in m.tool_calls %}<|start|>assistant to={{ c.function.name }}<|text|><calls>\n<call name=\"{{ c.function.name }}\">\n\
{% for k, v in c.function.arguments|items %}<arg name=\"{{ k }}\">{{ v if v is string else v|tojson }}</arg>\n{% endfor %}</call>\n</calls><|done|>{% endfor %}\
{% else %}{% if m.thinking %}<|start|>assistant to=self<|text|>{{ m.thinking }}<|end|>{% endif %}<|start|>assistant to=user<|text|>{{ m.content }}<|done|>{% endif %}{% endfor %}\
{% if add_generation_prompt %}<|start|>assistant{% endif %}";
    let shape = learned(source);
    let heads = Heads { between: "<|end|><|start|>assistant".into(), thought: "to=self<|text|>".into(), answer: " to=user<|text|>".into(), body: "<|text|>".into() };
    assert_eq!(shape.heads, Some(heads.clone()));
    let kit = Kit::new(&shape, &tools(), "<|done|><|start|>assistant", &spell).unwrap();
    assert_eq!(kit.head, "<calls>\n<call name=\"");
    let bits = |text: &str| flat(&spell(text).unwrap());
    let spelt = Heads { between: bits(&heads.between), thought: bits(&heads.thought), answer: bits(&heads.answer), body: bits(&heads.body) };
    let hear = |text: &str| heard(&kit, &spelt, text);
    let (thought, answer) = (|text: &str| Said::Thought(text.into()), |text: &str| Said::Answer(text.into()));
    let read = |path: &str| format!(" to=read<|text|><calls>\n<call name=\"read\">\n<arg name=\"path\">{path}</arg>\n</call>\n</calls>");
    let called = |path: &str| Said::Call("read".into(), json!({"path": path}));
    let next = "<|end|><|start|>assistant";
    assert_eq!(hear(&format!(" to=self<|text|>Hm, to=user or read.{next} to=user<|text|>Yes: to=self.")), [thought("Hm, to=user or read."), answer("Yes: to=self.")]);
    assert_eq!(hear(" to=user<|text|>Yes."), [answer("Yes.")]);
    // Several calls, each a message, after one that says what is done; what comes between two answers is not left alone.
    assert_eq!(hear(&format!(" to=self<|text|>Hm{next} to=commentary<|text|>I look.{next}{}{next}{}", read("a"), read("b </arg>\n b"))),
        [thought("Hm"), answer("I look."), called("a"), called("b </arg>\n b")]);
    assert_eq!(hear(&format!("{}{next} to=user<|text|>Done.", read("a"))), [called("a"), answer("Done.")]);
    assert_eq!(hear(&format!(" to=commentary<|text|>One.{next}{}{next} to=user<|text|>Two.", read("a"))), [answer("One."), called("a"), answer("\n\nTwo.")]);
    // A thought about a call calls nothing, and a call that is cut short is told as it was written.
    assert_eq!(hear(&format!(" to=self<|text|>{}", &read("a")[16..])), [thought(&read("a")[16..])]);
    assert_eq!(hear(&read("a")[..52]), [answer(&read("a")[16..52])]);
    // After a call its message goes on until it ends: what is thought next is no answer, and nothing said is lost.
    assert_eq!(hear(&format!("{}\n{next} to=self<|text|>private{next} to=user<|text|>End.", read("a"))), [called("a"), thought("private"), answer("End.")]);
    assert_eq!(hear(&format!("{} so.{}", read("a"), &read("b")[16..])), [called("a"), answer(" so."), called("b")]);
    // A call shown to the person is none.
    let shown = format!("I call it so: {} and that is all.", &read("a")[16..]);
    assert_eq!(hear(&format!(" to=user<|text|>{shown}{next} to=self<|text|>secret")), [answer(&shown), thought("secret")]);
    // What only looks like the beginning of a mark is told in the end.
    for cut in ["Use the operator <", "It opens with <calls>\n<ca", "One\n"] {
        for head in [" to=user<|text|>", " to=commentary<|text|>"] {
            assert_eq!(hear(&format!("{head}{cut}")), [answer(cut.trim_end())], "{head}");
        }
    }
    assert_eq!(hear(&format!(" to=self<|text|>One.{next} to=self<|text|>Two.{next} to=user<|text|>Yes.")), [thought("One.\n\nTwo."), answer("Yes.")]);
    // An answer that goes on is given its head, and needs none; a question that opened a thought has it closed.
    assert_eq!((shape.answers("<|done|><|start|>assistant"), shape.answers("<|start|>assistant to=user<|text|>")), (heads.answer.clone(), String::new()));
    let mut on = Listener::new(None, Some(&kit), false).headed(Some(spelt.clone())).answering();
    let more = [on.hear(&Piece::Text(format!("the rest, {}", &shown[14..]))), on.end()].concat();
    assert_eq!(more, [answer(&format!("the rest, {}", &shown[14..]))], "nothing in it is called");
    // In one breath, where the marks are letters to the model: the call comes first, and is heard first.
    let mut breath = Listener::new(None, Some(&kit), false).headed(Some(heads));
    breath.hear(&Piece::Text(format!("{}{next} to=user<|text|>x", read("a"))));
    assert_eq!(breath.state, State::Call);
    // A thought the question itself opened is of the same message as the answer: there are none that say what they are.
    let opened = learned("{% for m in messages %}<|start|>{{ m.role }}<|text|>{% if m.role == 'assistant' %}<|kind|>think<|text|>{{ m.thinking }}<|end|>think<|text|><|kind|>reply<|text|>{% endif %}{{ m.content }}<|done|>{% endfor %}\
{% if add_generation_prompt %}<|start|>assistant<|text|><|kind|>think<|text|>{% endif %}");
    assert!(opened.heads.is_none() && opened.thought.is_some(), "{opened:?}");
    assert!(!write(&mut kit.walk(), "delete\"") && !write(&mut kit.walk(), "read\">\n<arg name=\"from"));
}

#[test]
fn fm10_nothing_is_thought_where_nothing_is_to_be() {
    let bits = |text: &str| flat(&spell(text).unwrap());
    let heads = Heads { between: bits("<|end|><|start|>assistant"), thought: bits("to=self<|text|>"), answer: bits(" to=user<|text|>"), body: bits("<|text|>") };
    let listener = |names: &[&str]| Listener::new(None, None, false).headed(Some(heads.clone())).still(names.iter().map(|name| name.to_string()).collect());
    let tell = |listener: &mut Listener, told: &str| for bit in spell(told).unwrap() {
        listener.hear(&match bit { Bit::Word(_, name) => Piece::Mark(name), Bit::Letters(text) => Piece::Text(text) });
    };
    let after = |told: &str, names: &[&str]| {
        let mut listener = listener(names);
        tell(&mut listener, told);
        listener
    };
    for (told, next, names, strays) in [
        ("", " to", &[][..], false), ("", " to=", &[], false), (" to=", "u", &[], false), (" to=", "user", &[], false), (" to=", "commentary", &[], false),
        (" to=", "s", &[], true), (" to=", "self", &[], true), (" to", "=self", &[], true), ("", " to=self<|text|>", &[], true), ("", "to=self", &[], true),
        (" to=", "s", &["search"], false), (" to=", "se", &["read", "search"], false), (" to=se", "arch", &["search"], false), (" to=se", "l", &["search"], true),
        (" to=", "self", &["self_test"], false), (" to=self", "_test", &["self_test"], false), (" to=self", "<|text|>", &["self_test"], true), (" to=", "s", &["read"], true),
    ] {
        assert_eq!(after(told, names).strays(&bits(next)), strays, "{told:?} then {next:?}, {names:?}");
    }
    // Within a message nobody is addressed; after it somebody is.
    let mut said = after(" to=user<|text|>I say to=", &[]);
    assert!(!said.still_heads() && !said.strays("self"));
    tell(&mut said, "<|end|><|start|>assistant to=");
    assert!(said.still_heads() && said.strays("self") && !said.strays("user"));
    // A model that writes no head, or that may think, is left alone.
    assert!(!Listener::new(None, None, false).still(Vec::new()).still_heads());
    let free = Listener::new(None, None, false).headed(Some(heads.clone()));
    assert!(!free.still_heads() && !free.strays(" to=self"));
    // So is one whose messages are of a kind and not for someone: it would say its thought under another kind, and aloud.
    let kinds = Heads { between: bits("<|end|><|start|>assistant"), thought: bits("<|kind|>inner<|text|>"), answer: bits("<|kind|>last<|text|>"), body: bits("<|text|>") };
    let kind = Listener::new(None, None, false).headed(Some(kinds)).still(Vec::new());
    assert!(!kind.still_heads() && !kind.strays(&bits("<|kind|>inner")));
}
