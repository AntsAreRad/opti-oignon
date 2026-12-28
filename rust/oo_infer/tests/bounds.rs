//! What a hostile model file can cost: the memory of this process is counted while its template or its vocabulary is
//! used, and each has a time to come back in.
//!
//!  * BN1 -- a template of a few letters holds a bounded memory and ends, whatever it does to long texts.
//!  * BN2 -- so it is when the texts and the objects are the caller's: a large one is no hang.
//!  * BN3 -- a vocabulary is loaded for a few times its size, and refused before it costs if it cannot be used.
//!  * BN4 -- a text is cut into tokens in a time that grows as the text does, whatever the vocabulary.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use oo_infer::gguf::Gguf;
use oo_infer::template::{Now, Template, Value};
use oo_infer::vocab::Vocab;
use serde_json::json;

mod made;
use made::{array, text, Made};

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
/// One contract at a time: they share the count.
static ALONE: Mutex<()> = Mutex::new(());

struct Counted;

fn add(size: usize) {
    MOST.fetch_max(HELD.fetch_add(size, Relaxed) + size, Relaxed);
}

// SAFETY: the system's own allocator, counted.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        // SAFETY: as the caller says.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        // SAFETY: as the caller says.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTED: Counted = Counted;

/// Run this on a thread of its own, and say the most memory it took over what there was, in millions of bytes.
fn cost<T: Send + 'static>(what: &str, seconds: u64, run: impl FnOnce() -> T + Send + 'static) -> (T, usize) {
    let before = HELD.load(Relaxed);
    MOST.store(before, Relaxed);
    let (tell, told) = std::sync::mpsc::channel();
    let start = Instant::now();
    let thread = std::thread::spawn(move || tell.send(run()));
    let made = told.recv_timeout(Duration::from_secs(seconds)).unwrap_or_else(|why| panic!("{what}: {why:?} after {:?}", start.elapsed()));
    let _ = thread.join();
    (made, (MOST.load(Relaxed) - before) / 1_000_000)
}

const LARGEST: usize = 420;

fn bounded(source: String, names: serde_json::Value) {
    let start = source.chars().take(110).collect::<String>();
    let (_, most) = cost(&start, 12, move || {
        let names = names.as_object().unwrap().iter().map(|(name, value)| (name.clone(), Value::given(value).unwrap())).collect();
        Template::read(&source).map_err(|why| why.0)?.render(names, Now::default()).map(|made| made.text.len()).map_err(|why| why.0)
    });
    assert!(most < LARGEST, "{start}: {most} MB");
}

#[test]
fn bn1_a_short_template_holds_little_and_ends() {
    let _alone = ALONE.lock().unwrap_or_else(|held| held.into_inner());
    let doubled = "{% set ns=namespace(l=[a]) %}{% for i in range(12) %}{% set ns.l=ns.l+ns.l %}{% endfor %}";
    for body in [
        // Values made by a filter for each item, or by the filter itself.
        &format!("{doubled}{{{{ ns.l|sort|length }}}}"), &format!("{doubled}{{{{ ns.l|min|length }}}}"), &format!("{doubled}{{{{ ns.l|map('upper')|list|length }}}}"),
        "{{ (('y,'*4096).split(',')|map('replace','y',a)|list)|length }}", "{{ (a|list)|length }}", "{{ a|map('upper')|list|length }}",
        // An indent as long as a text can be, once a level.
        "{% set ns=namespace(l=[1]) %}{% for i in range(90) %}{% set ns.l=[ns.l] %}{% endfor %}{{ ns.l|tojson(indent=a) }}", "{{ [1,2,3]|tojson(separators=[a,a]) }}",
        // As many pieces as letters.
        "{% for c in a %}{% endfor %}", "{{ a.split('x')|length }}", "{{ ('\\n'*16000000)|indent }}", "{{ ('\\n'*16000000).splitlines()|length }}", "{{ ('x '*8000000)|wordcount }}",
        "{{ ('x '*8000000).split()|length }}", "{{ ('x '*8000000).replace(' ', '')|length }}", "{{ a.replace('', '-')|length }}", "{{ a|title|length }}", "{{ a[::-1]|length }}", "{{ a[::2]|length }}",
        "{% set ns=namespace(l=[]) %}{% for i in range(99) %}{% set ns.l=ns.l+[('x'*1000000).split('x')] %}{% endfor %}", "{{ ('['~('1,'*8000000)~'1]')|from_json|length }}",
        "{% macro m(n) %}{% set b %}{{a}}{% if n %}{{ m(n-1) }}{% endif %}{% endset %}{% endmacro %}{{ m(80) }}",
        // Thirty thousand texts that differ by their last letter.
        "{% set b=a[:16000] %}{% set ns=namespace(l=[b~'x',b~'y']) %}{% for i in range(14) %}{% set ns.l=ns.l+ns.l %}{% endfor %}{{ ns.l|sort(case_sensitive=true)|length }}",
        // Compared, looked for or copied again and again, at one step each.
        "{% set b='x'*15999999~'x' %}{% for i in range(99999) %}{% if a is eq(b) %}{% endif %}{% endfor %}", "{% set b='x'*15999999~'x' %}{{ (range(99999)|map('default',1)|map('string')|list+[b])|select('in',[a]*99999)|list|length }}",
        "{% set b='x'*15999999~'y' %}{{ b in [a]*1000000 }}", "{% set b='x'*15999999~'x' %}{% set l=[a]*262144 %}{{ l == [b]*262144 }}", "{% for i in range(99999) %}{% if a.count('xy') %}{% endif %}{% endfor %}",
        "{% for i in range(99999) %}{% if a|length %}{% endif %}{% endfor %}", "{% for i in range(99999) %}{% if a.isdigit() or a is upper %}{% endif %}{% endfor %}", "{% for i in range(99999) %}{% if a[-1] %}{% endif %}{% endfor %}",
        "{% set l=[a]*1000 %}{% for i in range(99999) %}{% if l|sort|first == 1 %}{% endif %}{% endfor %}",
    ] {
        // A list that is multiplied is not known here: it is made by doubling.
        let body = match body.contains("[a]*") || body.contains("[b]*") {
            true => format!("{{% macro no() %}}{{% endmacro %}}{}", body.replace("[a]*1000000", "g20a").replace("[a]*99999", "g17a").replace("[a]*262144", "g18a").replace("[b]*262144", "g18b").replace("[a]*1000", "g10a")),
            false => body.to_string(),
        };
        let mut source = "{% set a='x'*16000000 %}".to_string();
        for (name, turns) in [("g20a", 20), ("g17a", 17), ("g18a", 18), ("g10a", 10)] {
            if body.contains(name) {
                source += &format!("{{% set ns=namespace(l=[a]) %}}{{% for i in range({turns}) %}}{{% set ns.l=ns.l+ns.l %}}{{% endfor %}}{{% set {name}=ns.l %}}");
            }
        }
        if body.contains("g18b") {
            source += "{% set ns=namespace(l=['x'*15999999~'x']) %}{% for i in range(18) %}{% set ns.l=ns.l+ns.l %}{% endfor %}{% set g18b=ns.l %}";
        }
        bounded(source + &body, json!({}));
    }
    // A text a megabyte long in the template itself, asked for again and again.
    bounded(format!("{{% for i in range(99999) %}}{{% if '{}' %}}{{% endif %}}{{% endfor %}}", "x".repeat(1_000_000)), json!({}));
}

#[test]
fn bn2_a_large_conversation_is_no_hang() {
    let _alone = ALONE.lock().unwrap_or_else(|held| held.into_inner());
    let large: serde_json::Map<_, _> = (0..100_000).map(|at| (format!("key{at}"), json!(1))).collect();
    bounded("{% for k in d %}{% if d[k] %}{% endif %}{% endfor %}".into(), json!({"d": large}));
    // One as large as may be met is gone through whole.
    let some: serde_json::Map<_, _> = (0..4_000).map(|at| (format!("key{at}"), json!(1))).collect();
    let made = Template::read("{% for k in d %}{% if d[k] %}{{ d.get(k) }}{% endif %}{% endfor %}").unwrap();
    assert_eq!(made.render(vec![("d".into(), Value::given(&json!(some)).unwrap())], Now::default()).unwrap().text.len(), 4_000);
}

fn vocabulary(model: &str, tokens: &[Vec<u8>], kinds: impl Fn(usize) -> i32) -> Vec<u8> {
    let raw: Vec<u8> = tokens.iter().flat_map(|one| text(one)).collect();
    let kinds: Vec<u8> = (0..tokens.len()).flat_map(|at| kinds(at).to_le_bytes()).collect();
    let count = tokens.len() as u64;
    Made::new().with("tokenizer.ggml.model", 8, &text(model.as_bytes())).with("tokenizer.ggml.pre", 8, &text(b"qwen2")).with("tokenizer.ggml.tokens", 9, &array(8, count, &raw))
        .with("tokenizer.ggml.token_type", 9, &array(5, count, &kinds)).file()
}

#[test]
fn bn3_a_vocabulary_costs_a_few_times_its_size() {
    let _alone = ALONE.lock().unwrap_or_else(|held| held.into_inner());
    // Empty tokens, eight bytes each in the file.
    let raw = vocabulary("gpt2", &vec![Vec::new(); 6_000_000], |_| 1);
    let (size, file) = (raw.len() / 1_000_000, Gguf::read(&raw[..], raw.len() as u64).unwrap());
    drop(raw);
    let (said, most) = cost("empty tokens", 10, move || Vocab::load(&file).err().map(|why| why.0));
    assert!(said.is_some() && most < size, "{said:?}: {most} MB for {size}");
}

fn hex_bytes() -> Vec<Vec<u8>> {
    (0..256).map(|byte| format!("<0x{byte:02X}>").into_bytes()).collect()
}

#[test]
fn bn4_a_text_is_cut_in_a_time_that_grows_as_it_does() {
    let _alone = ALONE.lock().unwrap_or_else(|held| held.into_inner());
    let loaded = |raw: Vec<u8>| Gguf::read(&raw[..], raw.len() as u64).map_err(|why| format!("{why}")).and_then(|file| Vocab::load(&file).map_err(|why| why.0));
    let mut hostile = Vec::new();
    // Tens of thousands of control tokens, all of them in the text.
    let many: Vec<Vec<u8>> = hex_bytes().into_iter().chain((0..40_000).map(|at| format!("<{at:05}>").into_bytes())).collect();
    hostile.push(("many", vocabulary("llama", &many, |at| if at < 256 { 6 } else { 3 }), (0..40_000).map(|at| format!("<{at:05}>.")).collect::<String>()));
    // One of a thousand letters that is almost everywhere, and those of every length below it.
    let long: Vec<Vec<u8>> = hex_bytes().into_iter().chain((1..=1_000).map(|count| [vec![b'a'; count], vec![b'b']].concat())).collect();
    hostile.push(("long", vocabulary("llama", &long, |at| if at < 256 { 6 } else { 3 }), "a".repeat(200_000)));
    // BERT's words, each looked for from the longest.
    let words: Vec<Vec<u8>> = ["[UNK]", "[SEP]", "[CLS]", "\u{2581}a", "a"].iter().map(|one| one.as_bytes().to_vec()).chain([[b"\xe2\x96\x81".to_vec(), vec![b'a'; 20_000], vec![b'b']].concat()]).collect();
    hostile.push(("words", vocabulary("bert", &words, |at| if at < 3 { 3 } else { 1 }), "a".repeat(100_000)));
    for (name, raw, given) in hostile {
        let vocab = loaded(raw);
        // Refused as it is loaded, or used in a time that is no hang.
        assert_eq!(vocab.is_ok(), name == "many", "{name}");
        let Ok(vocab) = vocab else { continue };
        let whole = given.clone();
        let (bytes, most) = cost(name, 5, move || vocab.decode(&vocab.encode(&given, false, true), true).len());
        assert!(bytes >= whole.len() && most < LARGEST, "{name}: {bytes} bytes, {most} MB");
    }
}
