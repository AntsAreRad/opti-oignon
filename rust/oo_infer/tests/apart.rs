//! A template is run in a process of its own, which cannot take more than it may.
//!
//!  * AP1 -- what comes back is what the same template gives here, and whose words are whose.
//!  * AP2 -- templates that escape the meter end in a few seconds, whatever they do, and the next one is served.
//!  * AP3 -- the process is shut in before it reads a word: memory, time, files, processes, and it cannot get more.
//!  * AP4 -- a program that hangs, answers anything else or is not there is a refusal; nothing of ours goes to it.
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use oo_infer::template::apart::{Apart, Whose};
use oo_infer::template::{Now, Template, Value};
use serde_json::json;

const NOW: Now = Now { year: 2026, month: 12, day: 28, hour: 1, minute: 2, second: 3 };

fn apart() -> Apart {
    Apart::new(env!("CARGO_BIN_EXE_oo_template"))
}

fn shell(does: &str) -> Apart {
    Apart { args: vec!["-c".into(), does.into()], wait: Duration::from_secs(1), ..Apart::new("/bin/sh") }
}

#[test]
fn ap1_what_comes_back_is_what_is_made_here() {
    let messages = json!([{"role": "user", "content": "h\u{e9} <|end|> \u{1f600}"}, {"role": "assistant", "content": "<think>a"}, {"role": "tool", "content": 12345678901234567890u64}]);
    let (tools, own) = (json!([{"name": "f", "at": 1.50}]), json!("<|end|>"));
    let source = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{{ end }}{% endfor %}{{ tools|tojson }}{{ strftime_now('%Y-%m-%d %H:%M:%S') }}";
    let here = Template::read(source).unwrap();
    let names = vec![("messages".into(), Value::messages(&messages).unwrap()), ("tools".into(), Value::given(&tools).unwrap()), ("end".into(), Value::own_json(&own).unwrap())];
    let here = here.render(names, NOW).unwrap();
    let there = apart().render(source, &[("messages", Whose::Messages, &messages), ("tools", Whose::Given, &tools), ("end", Whose::Own, &own)], NOW).unwrap();
    assert_eq!(there, here);
    assert!(there.others.len() > 2 && there.given.len() > there.others.len() - 2 && there.given != there.others && there.text.ends_with("2026-12-28 01:02:03"));
    // What is refused here is refused there, in the same words.
    for source in ["{{ x.y.z }}", "{% nothing %}", "{{ raise_exception('no') }}"] {
        let here = Template::read(source).and_then(|made| made.render(vec![], NOW)).unwrap_err();
        assert_eq!(apart().render(source, &[], NOW).unwrap_err(), here, "{source}");
    }
}

/// What the second review found, and what one can write of the same kind.
fn attacks() -> Vec<(&'static str, String)> {
    let a = "{% set a='x'*16000000 %}";
    let d = "{% set d=('{\"'~(range(99999)|join('\":0,\"'))~'\":0}')|from_json %}";
    let each = |does: &str| format!("{{% for i in range(99999) %}}{does}{{% endfor %}}");
    let twice = |one: &str, times: usize| format!("{{% set ns=namespace(l={one}) %}}{{% for i in range({times}) %}}{{% set ns.l=ns.l+ns.l %}}{{% endfor %}}");
    let name = "z".repeat(900_000);
    let spaces: String = (0..20).map(|at| format!("{{% set x{at}=namespace(d) %}}")).collect();
    vec![
        ("missing texts", format!("{a}{{% set ns=namespace(l=[]) %}}{{% for i in range(400) %}}{{% set ns.l=ns.l+[1[a]] %}}{{% endfor %}}")),
        ("missing names", format!("{{% set ns=namespace(l=[]) %}}{{% for i in range(5000) %}}{{% set ns.l=ns.l+[{name}] %}}{{% endfor %}}")),
        ("spaces", format!("{d}{{% macro r(n) %}}{spaces}{{% if n %}}{{{{ r(n-1) }}}}{{% endif %}}{{% endmacro %}}{{{{ r(40) }}}}")),
        ("strip", format!("{a}{{{{ a.strip('y'*1000000~'x')|length }}}}")),
        ("strip of spaces", format!("{{% set a=' '*16000000 %}}{}", each("{% if a.strip() %}{% endif %}"))),
        ("startswith", format!("{a}{{% set b='x'*15999999~'y' %}}{}", each("{% if a.startswith(b) %}{% endif %}"))),
        ("long numbers", format!("{{% set n=('9'*16000000)|int %}}{{% set m=('9'*15999999~'9')|int %}}{}", each("{% if n==m %}{% endif %}"))),
        ("split", format!("{a}{}", each("{% if 'x'.split(a) %}{% endif %}"))),
        ("replace", format!("{a}{}", each("{% if 'x'.replace(a,'') %}{% endif %}"))),
        ("a missing one", format!("{a}{}", each("{% if 1[a] %}{% endif %}"))),
        ("a sort", format!("{a}{}{{{{ ns.l|sort(case_sensitive=true)|length }}}}", twice("[a,'x']", 17))),
        ("a long name", each(&format!("{{% if {name} %}}{{% endif %}}"))),
        ("a path", "{% set l=('y,'*4000).split(',') %}{{ l|map(attribute='0.'*8000000~'0')|list|length }}".into()),
        ("namespaces", format!("{d}{}", each("{% set x=namespace(d) %}"))),
    ]
}

#[test]
fn ap2_what_escapes_the_meter_ends_all_the_same() {
    let attacks = attacks();
    let stopped = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for some in attacks.chunks(attacks.len().div_ceil(4)) {
            let stopped = &stopped;
            scope.spawn(move || {
                for (what, source) in some {
                    let began = Instant::now();
                    let made = apart().render(source, &[], NOW);
                    let took = began.elapsed().as_secs_f64();
                    println!("{what}: {took:.2} s, {:?}", made.as_ref().map(|made| made.text.len()).map_err(|why| why.0.chars().take(80).collect::<String>()));
                    // By the time it computes for, or by the time it is waited for where the cores are shared.
                    assert!(took < 12.0, "{what}: {took} s");
                    let bounds = ["the template takes more than it may", "the template does not end"];
                    stopped.fetch_add(usize::from(made.is_err_and(|why| bounds.contains(&why.0.as_str()))), std::sync::atomic::Ordering::Relaxed);
                    assert_eq!(apart().render("{{ 1 + 1 }}", &[], NOW).unwrap().text, "2", "after {what}");
                }
            });
        }
    });
    assert!(stopped.into_inner() > 5, "the kernel stopped too few: these are no longer attacks");
}

#[test]
#[cfg(target_os = "linux")]
fn ap3_the_process_is_shut_in_before_it_reads() {
    // It waits for its first word: what it did before is all there is to see.
    let mut child = Command::new(env!("CARGO_BIN_EXE_oo_template")).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let see = |what: &str| std::fs::read_to_string(format!("/proc/{}/{what}", child.id())).unwrap_or_default();
    let began = Instant::now();
    while !see("limits").lines().any(|line| line.starts_with("Max open files") && line.split_whitespace().nth(3) == Some("0")) && began.elapsed().as_secs() < 5 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let limits = see("limits");
    let both = |what: &str| {
        let line = limits.lines().find(|line| line.starts_with(what)).unwrap_or_default();
        line[what.len()..].split_whitespace().take(2).map(str::to_string).collect::<Vec<_>>()
    };
    let seen = ["Max address space", "Max cpu time", "Max core file size", "Max file size", "Max processes", "Max open files"].map(both);
    let privileges = see("status").lines().any(|line| line.split_whitespace().eq(["NoNewPrivs:", "1"]));
    drop(child.stdin.take());
    let mut said = Vec::new();
    child.stdout.take().unwrap().read_to_end(&mut said).unwrap();
    child.wait().unwrap();
    assert_eq!(seen, [["1073741824"; 2], ["5"; 2], ["0"; 2], ["0"; 2], ["0"; 2], ["0"; 2]].map(|pair| pair.map(str::to_string).to_vec()));
    assert!(privileges, "it may still be given privileges");
    assert_eq!(said, b"\x01a template is not asked for that way");
    // A file its parent left open is one it could read.
    let left = shell(&format!("exec 7</dev/null; exec '{}'", env!("CARGO_BIN_EXE_oo_template")));
    assert_eq!(left.render("{{ 1 }}", &[], NOW).unwrap_err().0, "the program that runs templates was left files open");
}

#[test]
fn ap4_what_is_not_an_answer_is_a_refusal() {
    let refused = |how: Apart, why: &str| {
        let began = Instant::now();
        let said = how.render("{{ 1 }}", &[], NOW).unwrap_err().0;
        assert!(said.contains(why) && began.elapsed() < Duration::from_secs(3), "{how:?}: {said} in {:?}", began.elapsed());
    };
    refused(Apart::new("/nonexistent/program"), "does not start");
    refused(shell("exec sleep 30"), "does not end");
    // It reads nothing of a request larger than a pipe.
    let large = json!("x".repeat(1 << 20));
    let began = Instant::now();
    assert!(shell("exec sleep 30").render("{{ 1 }}", &[("x", Whose::Given, &large)], NOW).is_err() && began.elapsed() < Duration::from_secs(3));
    refused(shell("exit 1"), "more than it may");
    // An empty text, then answers that lie: letters or marks that are not there, out of order, in the middle of a letter, more.
    let whole = |at: u64| at.to_le_bytes().iter().map(|byte| format!("\\{byte:03o}")).collect::<String>();
    let answer = |text: &str, given: &[u64], others: &[u64], more: &str| {
        let counts = [text.len() as u64, given.len() as u64 / 2, others.len() as u64 / 2].map(whole).concat();
        let marks: String = given.iter().chain(others).map(|at| whole(*at)).collect();
        shell(&format!("printf '\\000{counts}{text}{marks}{more}'"))
    };
    let good = answer("h\u{e9}!", &[0, 3, 3, 4], &[3, 4], "").render("{{ 1 }}", &[], NOW).unwrap();
    assert_eq!((good.text.as_str(), &good.given[..], &good.others[..]), ("h\u{e9}!", &[0..3, 3..4][..], &[3..4][..]));
    for (how, what) in [
        (answer("abc", &[0, 4], &[], ""), "past the text"), (answer("abc", &[2, 1], &[], ""), "backwards"), (answer("abc", &[1, 2, 0, 1], &[], ""), "out of order"),
        (answer("abc", &[], &[1, 3, 2, 3], ""), "twice"), (answer("h\u{e9}!", &[0, 2], &[], ""), "half a letter"), (answer("abc", &[], &[], "z"), "one more"),
        (shell(&format!("printf '\\000{}{}{}abc'", whole(9), whole(0), whole(0))), "letters that are not there"),
        (shell(&format!("printf '\\000{}{}{}abc'", whole(3), whole(u64::MAX), whole(0))), "marks that are not there"),
        (shell(&format!("printf '\\000{}{}{}\\377'", whole(1), whole(0), whole(0))), "no letter"), (shell("printf '\\007'"), "another word"), (shell("cat"), "what it was asked"),
    ] {
        let said = how.render("{{ 1 }}", &[], NOW);
        assert!(said.as_ref().is_err_and(|why| why.0.contains("no such thing")), "{what}: {said:?}");
    }
    // It knows neither our environment nor our folder.
    std::env::set_var("OO_APART_SECRET", "kept");
    refused(shell("printf '\\001seen:%s:%s.' \"$OO_APART_SECRET$HOME\" \"$(pwd)\""), "seen::/.");
}
