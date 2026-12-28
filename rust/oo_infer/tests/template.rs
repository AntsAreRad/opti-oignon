//! A model file's chat template: what it writes, what is refused, what it can cost, and whose words are whose.
//! What a template of these writes was read from Hugging Face's own engine.
use oo_infer::template::{Now, Template, Value};
use serde_json::json;

const NOW: Now = Now { year: 2026, month: 12, day: 28, hour: 14, minute: 5, second: 9 };

fn names() -> Vec<(String, Value)> {
    let names = json!({
        "s": "Hello World", "e": "", "n": 7, "neg": -7, "f": 2.5, "l": [3, 1, 2], "w": ["b", "A", "c", "a"], "z": null, "t": true,
        "d": {"b": 1, "a": [1, null, true, "x'y"], "C": {"k": 1.0}}, "nest": [[1, 2], [3, 4]], "sp": "  a b  c \n", "u": "d\u{e9} \u{1f600}\u{200b}",
        "o": [{"n": "x", "v": 2, "in": {"k": 5}}, {"n": "y", "v": 1, "in": {"k": 4}}, {"n": "X", "v": 3}], "q": "it's \"q\" \\ \n\t\u{1}",
    });
    names.as_object().unwrap().iter().map(|(name, value)| (name.clone(), Value::given(value).unwrap())).collect()
}

fn run(source: &str) -> Result<String, String> {
    let template = Template::read(source).map_err(|why| why.0)?;
    template.render(names(), NOW).map(|made| made.text).map_err(|why| why.0)
}

/// One expression a line, and what it is written as.
fn table(rows: &[(&str, &str)]) {
    for (expr, said) in rows {
        assert_eq!(run(&format!("{{{{ {expr} }}}}")).as_deref(), Ok(*said), "{expr}");
    }
}

fn refused(source: &str, why: &str) {
    let said = run(source).expect_err(source);
    assert!(said.contains(why), "{source}: {said}");
}

#[test]
fn tp1_an_expression_is_worth_what_jinja_says() {
    table(&[
        ("1+2*3", "7"), ("(1+2)*3", "9"), ("neg//2", "-4"), ("7//-2", "-4"), ("neg%3", "2"), ("7%-3", "-2"), ("2**3**2", "64"), ("6/2", "3.0"),
        ("-n|string", "-7"), ("(-n)|abs", "7"), ("'a'~1~2.0~none", "a12.0None"), ("'a'~n*2", "a14"), ("'ab'*3", "ababab"), ("'a' 'b'", "ab"),
        ("1<2<3", "True"), ("1<2>3", "False"), ("1==1.0", "True"), ("l==[3,1,2]", "True"), ("5 not in l", "True"), ("'a' in d", "True"),
        ("not 1==2", "True"), ("0 and 2", "0"), ("none or 'x'", "x"), ("1 if z else 2", "2"), ("1 if z", ""), ("'a' if t else 'b' ~ 'c'", "a"),
        ("s[-1]", "d"), ("s[99]", ""), ("s[1:4]", "ell"), ("s[::-1]", "dlroW olleH"), ("s[4:1:-1]", "oll"), ("l[-2:]", "[1, 2]"), ("l[5:]", "[]"),
        ("d.b", "1"), ("d['zz']", ""), ("d.get('zz',3)", "3"), ("d.get('zz')", "None"), ("nest[1][0]", "3"), ("(1,2)", "(1, 2)"), ("(1,)", "(1,)"),
        ("{16384: 1, 'a': 2}[16384]", "1"), ("{16384: 1}", "{16384: 1}"), ("s.split('o')[-1].lstrip('r')", "ld"), ("(o|first).n", "x"),
        ("missing|default('x')", "x"), ("e|default('x')", ""), ("e|default('x',true)", "x"), ("missing|length", "0"), ("u|length", "5"),
        ("w|sort", "['A', 'a', 'b', 'c']"), ("w|sort(case_sensitive=true)", "['A', 'a', 'b', 'c']"), ("w|sort(reverse=true)", "['c', 'b', 'A', 'a']"),
        ("['B','a']|sort(case_sensitive=true)", "['B', 'a']"), ("o|sort(attribute='v')|map(attribute='n')|join", "yxX"), ("w|unique|list", "['b', 'A', 'c']"),
        ("o|map(attribute='in.k',default=0)|list", "[5, 4, 0]"), ("w|map('replace','a','z')|list", "['b', 'A', 'c', 'z']"),
        ("o|selectattr('n','equalto','x')|list|length", "1"), ("o|rejectattr('v','gt',1)|map(attribute='n')|list", "['y']"), ("l|select('odd')|list", "[3, 1]"),
        ("z|selectattr('a')|list", "[]"), ("l|max", "3"), ("w|min", "A"), ("l|sum", "6"), ("d|dictsort|first", "('a', [1, None, True, \"x'y\"])"),
        ("'3.7'|int", "3"), ("'x'|int(5)", "5"), ("2.5|round", "2.0"), ("2.1|round(method='ceil')", "3.0"), ("'a\\n\\nb'|indent(2)", "a\n\n  b"),
        ("sp|trim", "a b  c"), ("'xxaxx'|trim('x')", "a"), ("sp.split()", "['a', 'b', 'c']"), ("s.split('o',1)", "['Hell', ' World']"), ("s.rsplit('o',1)", "['Hello W', 'rld']"),
        ("'a,b,,c'.split(',')", "['a', 'b', '', 'c']"), ("s.startswith(('x','He'))", "True"), ("s.find('zz')", "-1"), ("s.rfind('o')", "7"), ("u.find('\u{200b}')", "4"),
        ("s.replace('l','L',1)", "HeLlo World"), ("'ab'.replace('','-')", "-a-b-"), ("'hello wORLD-foo'|title", "Hello World-Foo"), ("'hELLO wORLD'|capitalize", "Hello world"),
        ("'<{}{b}{{}}>'.format(1,b='x')", "<1x{}>"), ("range(5,0,-2)|list", "[5, 3, 1]"), ("dict(d,z=1)|length", "4"),
        ("t is number", "True"), ("t is integer", "False"), ("d is sequence", "True"), ("l is mapping", "False"), ("missing is iterable", "True"), ("z is not none", "False"),
        ("n is divisibleby 7", "True"), ("n is odd or z", "True"), ("not n is odd", "False"), ("1 is true", "False"), ("range is defined", "True"), ("strftime_now is defined", "True"),
        ("d.items is callable", "True"), ("'ABC' is upper", "True"), ("'12' is upper", "False"), ("1 is in l", "True"), ("d['b'] == d.b is defined", "True"),
        ("'[\"a\", 1]'|from_json|last", "1"),
    ]);
    refused("{{ d.zz.y }}", "undefined");
    refused("{{ missing[1:] }}", "undefined");
    refused("{{ 1 < 'a' }}", "no order between");
    refused("{{ 'a' ~ n + 1 }}", "no such sum");
    refused("{{ 9223372036854775807 + 1 }}", "no result");
    refused("{{ 1 // 0 }}", "no result");
}

#[test]
fn tp2_the_spaces_around_a_tag_go_as_they_do_there() {
    for (source, said) in [
        ("a\n{% if t %}\nb\n{% endif %}\nc\n", "a\nb\nc"), ("a\n  {% if t %}\n  b\n  {% endif %}\nc\n\n", "a\n  b\nc\n"), ("a {%- if t -%} b {%- endif -%} c", "abc"),
        ("a\n  {%+ if t %}\nb{% endif +%}\nc", "a\n  b\nc"), ("x {{- n -}} y", "x7y"), ("x\n  {{ n }}\n  y", "x\n  7\n  y"), ("  {# c #}  \na", "  \na"),
        ("{# c #}\na{#- c -#} b", "ab"), ("{% if t %}a{% endif %}  {% if t %}b{% endif %}", "a  b"), ("{{ n }}  {% if t %}b{% endif %}", "7  b"),
        ("{# c +#}\nx", "\nx"), ("{# c -#}\n x", "x"), ("a\n  {#+ c #}\nx", "a\n  x"), ("{% raw %}a\n  {% endraw %}b", "a\nb"), ("{% raw %}a\n  {%+ endraw %}b", "a\n  b"),
        ("{% raw %}a  {%- endraw -%}  b", "ab"), ("{% raw -%}  a{% endraw +%}\nb", "a\nb"), ("{% raw %}  {% endraw %}b", "  b"), ("{% raw %}x{% endraw %}\n  {% if t %}y{% endif %}", "xy"),
        ("a\r\nb\rc\n", "a\nb\nc"), ("{% raw %}\n{{ n }}\n{% endraw %}\nx", "\n{{ n }}\nx"), ("{{ '}}' }}{{ {'a': {'b': 1}}['a']['b'] }}", "}}1"), ("{ {{ n }} { %", "{ 7 { %"),
    ] {
        assert_eq!(run(source).as_deref(), Ok(said), "{source:?}");
    }
}

#[test]
fn tp3_blocks_loops_macros_and_what_they_set() {
    for (source, said) in [
        ("{% if z %}1{% elif t %}2{% else %}3{% endif %}", "2"), ("{% for x in [] %}a{% else %}none{% endfor %}", "none"),
        ("{% for k, v in d.items() %}{{k}}{{v}};{% endfor %}", "b1;a[1, None, True, \"x'y\"];C{'k': 1.0};"),
        ("{% for x in l if x > 1 %}{{loop.index}}{{x}}{{loop.length}} {% endfor %}", "132 222 "),
        ("{% for x in l %}{{loop.index0}}{{loop.revindex}}{{loop.last}}{{loop.previtem}}{{loop.nextitem}}{{loop.cycle('a','b')}} {% endfor %}", "03False1a 12False32b 21True1a "),
        ("{% for x in l %}{% if x == 1 %}{% continue %}{% endif %}{{x}}{% endfor %}", "32"), ("{% for x in l %}{% if x == 1 %}{% break %}{% endif %}{{x}}{% endfor %}", "3"),
        ("{% for x in l %}{% set a = x %}{% endfor %}{{a is defined}}", "False"), ("{% if t %}{% set a = 1 %}{% endif %}{{a}}", "1"),
        ("{% set g = 1 %}{% for x in l %}{% set g = g + 1 %}{{g}}{% endfor %}{{g}}", "2221"), ("{% set a, b = 1, 2 %}{{b}}{{a}}", "21"),
        ("{% set ns = namespace(a=0) %}{% for x in l %}{% set ns.a = ns.a + x %}{% endfor %}{{ns.a}}", "6"), ("{% set a %}x{{n}}{% endset %}{{a|length}}{{a}}", "2x7"),
        ("{% macro m(a, b=2) %}{{a}}-{{b}} {% endmacro %}{{m(1)}}{{m(1, 3)}}{{m(b=1, a=2)}}{{m()}}", "1-2 1-3 2-1 -2 "),
        ("{% macro m(a) %}{% if a > 0 %}{{a}}{{m(a - 1)}}{% endif %}{% endmacro %}{{m(3)}}", "321"), ("{% macro m() %}{{q2}}{% endmacro %}{% set q2 = 1 %}{{m()}}", "1"),
        ("{% macro m() %}{{x}}{% endmacro %}{% for x in l %}[{{m()}}]{% endfor %}", "[][][]"), ("{% generation %}a{{n}}{% endgeneration %}b", "a7b"),
    ] {
        assert_eq!(run(source).as_deref(), Ok(said), "{source}");
    }
    refused("{% set d.b = 3 %}", "no namespace");
    refused("{% for a, b in l %}{% endfor %}", "loop over a integer");
}

#[test]
fn tp4_values_are_written_as_python_writes_them() {
    table(&[
        ("d", "{'b': 1, 'a': [1, None, True, \"x'y\"], 'C': {'k': 1.0}}"), ("[q]", "['it\\'s \"q\" \\\\ \\n\\t\\x01']"), ("[u]", "['d\u{e9} \u{1f600}\\u200b']"),
        ("1e16", "1e+16"), ("1e15", "1000000000000000.0"), ("0.1+0.2", "0.30000000000000004"), ("0.0001", "0.0001"), ("0.00001", "1e-05"), ("1e22*10", "1e+23"),
        ("d|tojson", "{\"b\": 1, \"a\": [1, null, true, \"x'y\"], \"C\": {\"k\": 1.0}}"), ("q|tojson", "\"it's \\\"q\\\" \\\\ \\n\\t\\u0001\""), ("u|tojson", "\"d\u{e9} \u{1f600}\u{200b}\""),
        ("u|tojson(ensure_ascii=true)", "\"d\\u00e9 \\ud83d\\ude00\\u200b\""), ("{'a': [1], 'b': {}}|tojson(indent=2)", "{\n  \"a\": [\n    1\n  ],\n  \"b\": {}\n}"),
        ("{'b': 1, 'a': [2, 3]}|tojson(sort_keys=true, separators=(',', ':'))", "{\"a\":[2,3],\"b\":1}"), ("'</a>&'|tojson", "\"</a>&\""), ("{1: 2}|tojson", "{\"1\": 2}"),
        ("strftime_now('%Y-%m-%d %H:%M:%S')", "2026-12-28 14:05:09"), ("strftime_now('%A, %-d %B %b %I %p %%')", "Monday, 28 December Dec 02 PM %"),
    ]);
    // The day of the week, over the ends of months, years and centuries.
    for (year, month, day, said) in [(2000, 2, 29, "Tue"), (2000, 3, 1, "Wed"), (1999, 12, 31, "Fri"), (2100, 3, 1, "Mon"), (2027, 1, 3, "Sun"), (2024, 2, 29, "Thu")] {
        let made = Template::read("{{ strftime_now('%a') }}").unwrap().render(Vec::new(), Now { year, month, day, ..NOW });
        assert_eq!(made.unwrap().text, said, "{year}-{month}-{day}");
    }
    refused("{{ missing|tojson }}", "no JSON");
    refused("{{ d.items() }}", "no text");
}

#[test]
fn tp5_what_is_not_known_is_refused_by_its_name_before_anything_runs() {
    for (source, why) in [
        ("{% if false %}{{ s|attr('x') }}{% endif %}", "filter \"attr\""), ("{% if false %}{{ s is filter }}{% endif %}", "test \"filter\""),
        ("{% if false %}{% include 'x' %}{% endif %}", "tag \"include\""), ("{% import 'x' as y %}", "tag \"import\""), ("{{ self }}", "self"),
        ("{% if t %}", "no \"endif\""), ("{% endif %}", "tag \"endif\""), ("{% if t %}a{% endfor %}", "tag \"endfor\""), ("{{ n", "no \"}}\""), ("{{ }}", "no value"),
        ("{{ n n }}", "after the end"), ("{{ n) }}", "nothing it closes"), ("{{ 'a }}", "no end"), ("{# a", "no end"), ("{{ `n` }}", "in a tag"), ("{% break %}", "out of a loop"),
        ("{% for x in l %}{% macro m() %}{% break %}{% endmacro %}{% endfor %}", "out of a loop"), ("{{ n is odd is true }}", "test of a test"), ("{{ '\\N{BULLET}' }}", "escape"),
    ] {
        let said = Template::read(source).err().unwrap_or_else(|| panic!("{source} is read")).0;
        assert!(said.contains(why), "{source}: {said}");
    }
    refused("{{ s.__class__.__mro__ }}", "undefined");
    refused("{{ s.encode() }}", "\"encode\" of a string");
    refused("{{ d.pop('b') }}", "\"pop\" of a dict");
    refused("{{ varargs }}", "name \"varargs\"");
    refused("{% macro m() %}{% endmacro %}{{ m.name }}", "\"name\" of a macro");
    for number in ["012", "1__0", "1_", "1_.5", "1.5_"] {
        refused(&format!("{{{{ {number} }}}}"), "");
    }
    refused("{{ lipsum() }}", "function \"lipsum\"");
    refused("{{ raise_exception('no ' ~ n) }}", "the template refuses: no 7");
    refused("{{ s|trim('x', 1) }}", "more than it is known");
    refused("{{ strftime_now('%j') }}", "a date in a way");
}

#[test]
fn tp6_a_hostile_template_ends_and_stays_small() {
    let deep = |open: &str, close: &str, count: usize| format!("{}1{}", open.repeat(count), close.repeat(count));
    for (source, why) in [
        ("{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}".to_string(), "does not end"),
        ("{% macro m(a) %}{% if a > 0 %}{{ m(a - 1) }}{% endif %}{% endmacro %}{{ m(1000) }}".into(), "too deep"),
        ("{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}".into(), "too deep"),
        ("{% set ns = namespace(a='ab') %}{% for x in range(99) %}{% set ns.a = ns.a ~ ns.a %}{% endfor %}".into(), "too long a text"),
        ("{% set ns = namespace(a=[1]) %}{% for x in range(99) %}{% set ns.a = ns.a + ns.a %}{% endfor %}".into(), "too large a value"),
        ("{% set ns = namespace(a=[1]) %}{% for x in range(99) %}{% set ns.a = [ns.a, ns.a] %}{% endfor %}".into(), "too large a value"),
        ("{% set ns = namespace(a=1) %}{% for x in range(200) %}{% set ns.a = [ns.a] %}{% endfor %}".into(), "too large a value"),
        // As many long texts as there are turns: none too long, and the memory of all of them.
        ("{% set ns = namespace(a=[]) %}{% for x in range(99) %}{% set ns.a = ns.a + ['a' * 9999999] %}{% endfor %}".into(), "does not end"),
        ("{% set ns = namespace(a=[]) %}{% for x in range(99999) %}{% set ns.a = [range(99999)|list] + ns.a %}{% endfor %}".into(), "too large a value"),
        ("{% set a = 'a' * 9999999 %}{% for x in range(99999) %}{% if a in a ~ 'b' %}{% endif %}{% endfor %}".into(), "does not end"),
        ("{% set ns = namespace() %}{% set ns.a = ns %}".into(), "held by another"), ("{{ range(100001) }}".into(), "too long"), ("{{ 9 ** 99 }}".into(), "no result"),
        (deep("{{ (", ") }}", 1).replace('1', &deep("(", ")", 5000)), "too deep"), (format!("{{{{ {}1 }}}}", "not ".repeat(5000)), "too long"),
        (format!("{{{{ {}1 }}}}", "-".repeat(5000)), "too long"), (format!("{{{{ 1{} }}}}", "+1".repeat(5000)), "too long"), (format!("{{{{ s{} }}}}", ".a".repeat(5000)), "too long"),
        // Steps that make nothing.
        ("{% set r = range(99999) %}{% for a in r %}{% for b in r %}{% if b %}{% endif %}{% endfor %}{% endfor %}".into(), "does not end"),
        (deep("{% if t %}", "{% endif %}", 5000), "blocks too deep"), ("a".repeat(1 << 20) + "b", "too long a template"),
    ] {
        let start = source[..60.min(source.len())].to_string();
        let (tell, told) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new().stack_size(64 << 20).spawn(move || tell.send(run(&source)));
        let said = told.recv_timeout(std::time::Duration::from_secs(25)).unwrap_or_else(|_| panic!("{start} does not come back"));
        thread.unwrap().join().unwrap().unwrap();
        let said = said.expect_err(&start);
        assert!(said.contains(why), "{start}: {said}");
    }
    // What is spent by the very last step is no empty answer.
    let last = Template::read("{% set a = 'x' * 15000000 %}{% for i in range(n) %}{% if a|length %}{% endif %}{% endfor %}{{ a }}").unwrap();
    let made: Vec<_> = (50..72).map(|n| last.render(vec![("n".into(), Value::given(&json!(n)).unwrap())], NOW).map(|made| made.text.len())).collect();
    assert!(made.iter().all(|made| made.as_ref().is_err() || made == &Ok(15_000_000)), "{made:?}");
    assert!(made[0].is_ok() && made[21].is_err());
    // What is long and ends: a conversation of ten thousand turns.
    let talk: Vec<_> = (0..10_000).map(|at| json!({"role": "user", "content": format!("{at} {}", "word ".repeat(100))})).collect();
    let source = "{% for m in messages %}{% if messages[0].role == 'user' and m.content is string %}{{ m.role + '\\n' + m.content | trim }}{% endif %}{% endfor %}";
    let made = Template::read(source).unwrap().render(vec![("messages".into(), Value::messages(&json!(talk)).unwrap())], NOW).unwrap();
    assert!(made.text.len() > 5_000_000 && made.given.len() == 10_000);
}

#[test]
fn tp7_the_callers_words_are_known_whatever_is_done_to_them() {
    // Capital letters are the caller's in what comes out, and all others the template's.
    let names = || {
        let list = Value::given(&json!(["AB", "CD"])).unwrap();
        let held = Value::given(&json!({"K": "V", "W": ["X\nY\"", 1]})).unwrap();
        vec![("g".to_string(), Value::from("  AB,CD  ")), ("l".to_string(), list), ("d".to_string(), held), ("o".to_string(), Value::own("own"))]
    };
    for (expr, said) in [
        ("'a' ~ g|trim ~ 'b'", "aAB,CDb"), ("g.strip()[1:4]", "B,C"), ("g.strip()[::-1]", "DC,BA"), ("g.strip().split(',')[1] + o", "CDown"), ("l|join('-')", "AB-CD"), ("l", "['AB', 'CD']"),
        ("d|tojson", "{\"K\": \"V\", \"W\": [\"X\\nY\\\"\", 1]}"), ("d", "{'K': 'V', 'W': ['X\\nY\"', 1]}"), ("g.strip().replace('B', 'xx')", "Axx,CD"), ("'a-b'.replace('-', l[0])", "aABb"),
        ("'{}:{}'.format(l[0], 1)", "AB:1"), ("(l[0] ~ 'x')|indent(1, true)", " ABx"), ("g|string|trim", "AB,CD"), ("l|map('trim')|list|first", "AB"), ("'x' if l[0] == 'AB' else g", "x"),
        ("(l[0]|tojson|from_json)", "AB"), ("(l[0] * 2)", "ABAB"), ("l[0].lower().upper()", "AB"), ("l[0]|first", "A"), ("d.items()|list|first|last", "V"), ("d|dictsort|first|first", "K"),
    ] {
        let made = Template::read(&format!("{{% macro m(a) %}}<{{{{ a }}}}>{{% endmacro %}}{{% set b %}}{{{{ m({expr}) }}}}{{% endset %}}{{{{ b }}}}")).unwrap();
        let made = made.render(names(), NOW).unwrap();
        assert_eq!(made.text, format!("<{said}>"), "{expr}");
        for (at, letter) in made.text.char_indices().filter(|pair| pair.1.is_ascii_alphabetic()) {
            // The escapes of a caller's text are the caller's too.
            let given = made.given.iter().any(|mark| mark.contains(&at));
            assert_eq!(given, letter.is_ascii_uppercase() || made.text[..at].ends_with('\\'), "{expr}: {letter} at {at} of {} {:?}", made.text, made.given);
        }
        assert!(made.given.windows(2).all(|pair| pair[0].end < pair[1].start), "{expr}: {:?}", made.given);
    }
    // Who speaks is the template's word where it is one of the few names, and the caller's where it is not.
    let talk = Value::messages(&json!([{"role": "user", "content": "A"}, {"role": "im_end", "content": "B"}])).unwrap();
    let made = Template::read("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}").unwrap().render(vec![("messages".into(), talk)], NOW).unwrap();
    assert_eq!((made.text.as_str(), made.given), ("<|user|>A<|im_end|>B", vec![8..9, 11..17, 19..20]));
}

#[test]
fn tp8_what_a_filter_gives_is_gone_through_once() {
    // It is something, though nothing be in it: Python's generators are.
    table(&[
        ("'has' if o|selectattr('n','equalto','zz') else 'no'", "has"), ("'no' if not o|selectattr('n','equalto','zz') else 'has'", "has"), ("'has' if o|selectattr('n','equalto','zz')|list else 'no'", "no"),
        ("(w|map('upper'))[0]", ""), ("w|map('upper')|first", "B"), ("w|unique|join", "bAc"), ("l|select('odd')|sum", "4"), ("'A' in w|map('upper')", "True"), ("l|select('odd') is iterable", "True"),
        ("l|select('odd') is sequence", "False"), ("w|reverse|reverse|list", "['b', 'A', 'c', 'a']"), ("(w|reverse) == (w|reverse)", "False"), ("d|items|list|length", "3"), ("'x' if missing|items else 'y'", "x"), ("'x' if []|unique else 'y'", "x"),
    ]);
    for (source, said) in [
        ("{% set x = w|map('upper') %}{% for a in x %}{{a}}{% endfor %}|{% for a in x %}{{a}}{% endfor %}", "BACA|"), ("{% set x = w|map('upper') %}{{ x|first }}{{ x|list }}{{ x|list }}", "B['A', 'C', 'A'][]"),
        ("{% set x = w|map('upper') %}{{ 'A' in x }}{{ x|list }}", "True['C', 'A']"), ("{% for a in w|map('upper') %}{{a}}{% break %}{% endfor %}", "B"), ("{% for a in w|map('upper') %}{{loop.length}}{% endfor %}", "4444"),
    ] {
        assert_eq!(run(source).as_deref(), Ok(said), "{source}");
    }
    refused("{{ w|map('upper') }}", "generator has no text");
    refused("{{ w|map('upper')|length }}", "no length");
    refused("{{ w|map('upper')|last }}", "no last");
    refused("{{ w|map('upper')|tojson }}", "no JSON");
    refused("{{ (w|map('upper')) + w }}", "no such sum");
    refused("{% set x = w|map('upper') %}{% for a in x %}{% break %}{% endfor %}{{ x|list }}", "what a loop left");
}

#[test]
fn tp9_numbers_are_those_the_caller_gave_and_pythons() {
    let given = json!({"id": 1, "far": 1});
    let raw = serde_json::to_string(&given).unwrap().replace("\"id\":1", "\"id\":12345678901234567890").replace("\"far\":1", "\"far\":[-98765432109876543210,120889959.80580641,1e5,-0]");
    let made = Template::read("{{ d|tojson }}{{ d.id }}{{ d.id == d.id }}{{ d.id is integer }}{{ d.id == 1 }}").unwrap();
    let made = made.render(vec![("d".into(), Value::given(&serde_json::from_str(&raw).unwrap()).unwrap())], NOW).unwrap();
    assert_eq!(made.text, "{\"id\": 12345678901234567890, \"far\": [-98765432109876543210, 120889959.80580641, 100000.0, 0]}12345678901234567890TrueTrueFalse");
    table(&[
        ("7|round", "7"), ("2.675|round(2)", "2.67"), ("0.125|round(2)", "0.12"), ("7|round(0,'ceil')", "7.0"), ("-2.5|round", "-2.0"), ("1.0 // 0.1", "9.0"), ("1.0 % 0.1", "0.09999999999999995"), ("-7.5 // 2", "-4.0"), ("7.5 % -2", "-0.5"),
        ("[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]|sum", "1.0"), ("[1e100, 1.0, -1e100]|sum", "1.0"), ("[1, 0.5]|sum", "1.5"), ("[true, 2]|sum", "3"), ("'inf'|int", "0"), ("'nan'|int(5)", "5"), ("'1_000'|int", "1000"), ("'1__0'|int(3)", "3"),
        ("'99999999999999999999'|int", "99999999999999999999"), ("'-0099999999999999999999'|int", "-99999999999999999999"), ("'x'|int(none)", "None"), ("' +12 '|int", "12"), ("'1e3'|int", "1000"), ("none|int(4)", "4"), ("'x'|float(none)", "None"),
        ("l[true]", "1"), ("s[true]", "e"), ("(1,)+(2,)", "(1, 2)"), ("[missing]", "[Undefined]"), ("range(3) == [0,1,2]", "False"), ("range(9)[2:4]|list", "[2, 3]"), ("d|tojson(separators=',:')|length", "45"), ("0_0", "0"), ("1_0.2_5", "10.25"),
        ("'a-b c_d'|wordcount", "3"), ("'\u{39f}\u{394}\u{39f}\u{3a3}'|capitalize", "\u{39f}\u{3b4}\u{3bf}\u{3c2}"), ("'\u{df}a'|capitalize", "Ssa"), ("'\u{130}x'|capitalize", "\u{130}x"), ("'\u{df}a \u{39f}\u{3a3}'|title", "SSa \u{39f}\u{3c3}"),
    ]);
    refused("{{ missing|int }}", "undefined");
    refused("{{ missing|float }}", "undefined");
    refused("{{ 1e30|int }}", "too large a number");
    refused("{{ '\u{b2}'.isdigit() }}", "digits that are not known");
    refused("{{ '99999999999999999999'|int + 1 }}", "no such sum");
    refused("{{ [1] + (2,) }}", "no such sum");
    refused("{{ range(3) }}", "a range has no text");
    refused("{{ d.items()|tojson }}", "no JSON");
}

#[test]
fn tp10_names_methods_and_lines_are_pythons() {
    for (source, said) in [
        ("{% for x in [] %}{% else %}{% set a = 1 %}{% endfor %}{{a}}", ""), ("{% set a = 0 %}{% generation %}{% set a = 1 %}{{a}}{% endgeneration %}{{a}}", "10"), ("{% if t %}{% macro m() %}1{% endmacro %}{% endif %}{{m()}}", "1"),
        ("{% for x in l %}{% for y in [] %}{% else %}{% break %}{% endfor %}{{x}}{% endfor %}", ""),
    ] {
        assert_eq!(run(source).as_deref(), Ok(said), "{source}");
    }
    refused("{% for x in l %}{% macro m() %}{{x}}{% endmacro %}{{m()}}{% endfor %}", "a macro made in");
    refused("{% macro o(x) %}{% macro i() %}{{x}}{% endmacro %}{{i()}}{% endmacro %}{{o(5)}}", "a macro made in");
    table(&[
        ("s.split is defined", "True"), ("s.upper is callable", "True"), ("s.nothing is defined", "False"), ("l.index is defined", "True"), ("l.append is defined", "False"), ("d.update is defined", "False"), ("{'pop': 1}['pop']", "1"),
        ("{'pop': 1}.pop is defined", "False"), ("{'items': 3}['items']", "3"), ("{'a': 3}['items'] is defined", "True"), ("{'a': 3}['pop'] is defined", "False"),
        ("'a\\r\\nb\\rc\\x0bd\\u2028e\\x85f\\n\\ng'.splitlines()", "['a', 'b', 'c', 'd', 'e', 'f', '', 'g']"), ("'a\\r\\nb'|indent(1)", "a\n b"), ("'a\\n'|indent(1)", "a\n"), ("'a\\r'|indent(1, true)", " a"), ("''|indent(2, true)", "  "), ("''.splitlines()", "[]"),
        ("'abcde'[::-2]", "eca"), ("'\u{e9}\u{4e2d}a'[-2]", "\u{4e2d}"), ("'\u{e9}\u{4e2d}a'[1:]", "\u{4e2d}a"), ("'abc'[-4]", ""), ("[1,2,3][::-2]", "[3, 1]"), ("'aaa'.replace('a','')", ""), ("''.replace('','x')", "x"),
    ]);
}

#[test]
fn tp11_words_given_as_a_way_of_writing_stay_the_callers() {
    let names = || vec![("g".to_string(), Value::from("<M>")), ("t".to_string(), Value::messages(&json!([{"role": "assistant", "content": "SAID", "tool_calls": [{"arguments": "ARGS"}]}, {"role": "tool", "content": "GIVEN"}])).unwrap())];
    for (expr, said, given) in [
        ("strftime_now(g ~ '%Y')", "<M>2026", vec![0..3]), ("'a\nb'|indent(g)", "a\n<M>b", vec![2..5]), ("[1]|tojson(indent=g)", "[\n<M>1\n]", vec![2..5]), ("[1,2]|tojson(separators=[g,':'])", "[1<M>2]", vec![2..5]),
        ("{'a':1}|tojson(separators=[',', g])", "{\"a\"<M>1}", vec![4..7]), ("g|capitalize", "<m>", vec![0..3]), ("g|title", "<M>", vec![0..3]), ("g.replace('M','x')", "<x>", vec![0..1, 2..3]), ("g[::2]", "<>", vec![0..2]), ("g[1]", "M", vec![0..1]),
        ("(g ~ '\nb').splitlines()|join('-')", "<M>-b", vec![0..3]),
    ] {
        let made = Template::read(&format!("{{{{ {expr} }}}}")).unwrap().render(names(), NOW).unwrap();
        assert_eq!((made.text.as_str(), &made.given), (said, &given), "{expr}");
        assert_eq!(made.others, given, "{expr}");
    }
    // What the model had said is the caller's to give, and told from what a user, a tool or a call's arguments hold.
    let made = Template::read("{{ t[0].content }}{{ t[1].content }}{{ t[0].tool_calls[0].arguments }}").unwrap().render(names(), NOW).unwrap();
    assert_eq!((made.text.as_str(), made.given, made.others), ("SAIDGIVENARGS", vec![0..13], vec![4..13]));
}

#[test]
fn tp12_what_is_long_and_ends_is_run() {
    // As it is built for use: with no optimization a call takes more of the stack, and the longest are refused.
    assert_eq!(run(&format!("{{{{ 1{} }}}}", "+1".repeat(300))).as_deref(), Ok("301"));
    assert_eq!(run(&format!("{}1{}", "{% if t %}".repeat(90), "{% endif %}".repeat(90))).as_deref(), Ok("1"));
}

#[test]
fn tp14_whole_and_real_numbers_have_one_order() {
    // Past two to the fifty-third a real number has no room for every whole one.
    let past = 1i64 << 53;
    let numbers: Vec<String> = (0..200).map(|at: i64| { let one = past + at * 7 % 12; if at % 3 == 0 { format!("{one}.0") } else { one.to_string() } }).collect();
    let source = format!("{{% for a in [{}]|sort %}}{{{{ a|int }}}} {{% endfor %}}", numbers.join(","));
    let made = run(&source).unwrap();
    let read: Vec<i64> = made.split_whitespace().map(|one| one.parse().unwrap()).collect();
    assert!(read.len() == 200 && read.windows(2).all(|two| two[0] <= two[1]), "{read:?}");
    for (source, due) in [
        ("{{ 9007199254740993 == 9007199254740992.0 }}", "False"), ("{{ 9007199254740993 > 9007199254740992.0 }}", "True"), ("{{ 9007199254740992 == 9007199254740992.0 }}", "True"),
        ("{{ 1 < 1.5 }}{{ 2 > 1.5 }}{{ -1 > -1.5 }}{{ -2 < -1.5 }}{{ 1.5 > 1 }}{{ 1.5 < 2 }}", "TrueTrueTrueTrueTrueTrue"), ("{{ 5 < 1e300 }}{{ 5 > -1e300 }}{{ true == 1.0 }}", "TrueTrueTrue"),
    ] {
        assert_eq!(run(source).unwrap(), due, "{source}");
    }
    // A key by which the reader of JSON holds a number of its own is no key of a template's.
    refused("{{ '{\"$serde_json::private::Number\": \"5\"}'|from_json }}", "from_json");
    refused("{{ '{\"\\\\u0024serde_json::private::Numbe\\\\u0072\": \"5\"}'|from_json }}", "from_json");
    assert_eq!(run("{{ '{\"\\\\u0024a\": \"5\"}'|from_json }}").unwrap(), "{'$a': '5'}");
    // A sort that is stopped half way is refused, and no more than that.
    let keys = |count: usize| format!("{{% set a='x'*8000000 %}}{{% for i in range({count}) %}}{{% if a|length %}}{{% endif %}}{{% endfor %}}{{{{ d|tojson(sort_keys=true)|length }}}}");
    let long = "k".repeat(60_000);
    let dict: serde_json::Map<String, serde_json::Value> = (0..200u64).map(|at| (format!("{long}{:09}", at * 7_919 % 1_000), json!(1))).collect();
    let dict = Value::given(&json!(dict)).unwrap();
    let ends: Vec<bool> = (108..136).map(|count| Template::read(&keys(count)).unwrap().render(vec![("d".into(), dict.clone())], NOW).is_ok()).collect();
    assert!(ends[0] && !ends[27], "the meter does not run out there: {ends:?}");
}

#[test]
fn tp13_the_deepest_a_template_goes_fits_in_the_stack_of_a_thread() {
    // With no optimization a call takes ten times more of it: this contract is to be played so too
    // (CARGO_PROFILE_TEST_OPT_LEVEL=0).
    refused("{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}", "too deep");
    refused(&format!("{{% macro m() %}}{{{{ ((((((m()|trim)|trim)|trim)|trim)|trim) ~ 'a')|join }}}}{{% endmacro %}}{}{{{{ m() }}}}{}", "{% if t %}".repeat(90), "{% endif %}".repeat(90)), "too deep");
}
