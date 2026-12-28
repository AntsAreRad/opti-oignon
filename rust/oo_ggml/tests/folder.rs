//! Contract of how the library is found, alone in its process: what was tried first must not decide for good.
//!
//!  * GF1 -- a folder with no ggml is refused and says why, and the right one is then taken; one process has one ggml.
use std::path::Path;

use oo_ggml::Ggml;

fn folder() -> Option<&'static Path> {
    let folder = ["/usr/local/lib/ollama", "/usr/lib/ollama"].into_iter().map(Path::new).find(|folder| folder.join("libggml-base.so").exists());
    if folder.is_none() {
        println!("NOT PLAYED: no ggml on this machine");
    }
    folder
}

#[test]
fn gf1_a_wrong_folder_is_refused_and_the_right_one_then_taken() {
    let Some(folder) = folder() else { return };
    let empty = std::env::temp_dir().join(format!("oo_ggml_folder_{}", std::process::id()));
    std::fs::create_dir(&empty).unwrap();
    let mut said = vec![Ggml::open(Path::new("")), Ggml::open(Path::new("relative")), Ggml::open(&empty)];
    for name in ["libggml-base.so", "libggml.so"] {
        std::fs::write(empty.join(name), "not a library").unwrap();
    }
    said.push(Ggml::open(&empty));
    std::fs::remove_dir_all(&empty).unwrap();
    let said: Vec<String> = said.into_iter().map(|said| said.err().map(|why| why.0).unwrap_or_default()).collect();
    assert!(said[..2].iter().all(|said| said.contains("whole path")), "{said:?}");
    assert!(said[2..].iter().all(|said| said.contains("libggml-base.so")), "{said:?}");
    let ggml = Ggml::open(folder).unwrap();
    assert!(std::ptr::eq(ggml, Ggml::open(folder).unwrap()));
    assert!(Ggml::open(Path::new("/nonexistent")).err().is_some_and(|why| why.0.contains("another ggml")));
}
