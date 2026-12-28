//! The engine: see `oo_engine::talk`. It starts itself again, as `oo_engine template`, to run a model's template shut in.
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::Duration;

use oo_engine::talk::{lines, open, opened, say, Talk};
use oo_infer::template::apart::{serve, Apart};
use serde_json::json;

/// How long what is under way has to end by itself, once no one asks any more.
const GRACE: Duration = Duration::from_secs(5);

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("template") => return serve(),
        Some(_) => return ExitCode::FAILURE,
    }
    // By this name it is the very same program, even if another took its place on the disk.
    let templates = Apart { args: vec!["template".into()], ..Apart::new("/proc/self/exe") };
    let (tell, asked) = mpsc::sync_channel(64);
    // What is asked is read apart, so that a text being written can be stopped.
    std::thread::spawn(move || {
        lines(std::io::stdin().lock(), |one| tell.send(one).is_ok());
        // Who asked is gone, or makes no sense any more. What is under way sees it at its next word: this is for what
        // does not come to one.
        drop(tell);
        std::thread::sleep(GRACE);
        std::process::exit(1);
    });
    let mut out = std::io::stdout().lock();
    let Ok(first) = asked.recv() else { return ExitCode::FAILURE };
    let model = match open(&first["open"]) {
        Ok(model) => model,
        Err(why) => {
            let _ = say(&mut out, &json!({"refused": why}));
            return ExitCode::FAILURE;
        }
    };
    let aside = first["open"]["aside"].as_u64().and_then(|aside| usize::try_from(aside).ok()).unwrap_or(1 << 30);
    let served = say(&mut out, &opened(&model)).and_then(|()| Talk::new(&model, templates, aside).serve(&asked, &mut out));
    if served.is_ok() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
