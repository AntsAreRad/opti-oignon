//! The folder a session copies: what is refused, what is named first, and the project's own instructions.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SECRET_NAMES: &[&str] = &[".env", ".netrc", "id_rsa", "id_ed25519", "credentials.json"];
const SECRET_ENDS: &[&str] = &[".pem", ".key", ".p12", ".jks", ".kdbx"];
const LOOKED: usize = 20_000;
pub const INSTRUCTIONS: &[&str] = &["AGENTS.md", "OO.md"];
pub const READ: usize = 30_000;

/// Why `folder` is not one to copy whole, or None: not a folder, the root, the home folder or one above it.
pub fn refused(folder: &Path, home: &Path) -> Option<String> {
    if !folder.is_dir() {
        return Some(format!("{} is not a folder", folder.display()));
    }
    if folder.parent().is_none() || home.starts_with(folder) {
        return Some(format!("{} holds your whole home: choose a project's folder", folder.display()));
    }
    None
}

/// What git ignores in `folder`, a whole folder by its one name; nothing where git does not answer.
pub fn ignored(folder: &Path) -> Vec<String> {
    // The folder's own settings could name a program for git to run (fsmonitor): that one is turned off.
    let said = Command::new("git")
        .args(["-c", "core.fsmonitor=false", "-C"])
        .arg(folder)
        .args(["ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"])
        .output();
    let Some(said) = said.ok().filter(|said| said.status.success()) else { return Vec::new() };
    String::from_utf8_lossy(&said.stdout)
        .split('\0')
        .map(|name| name.trim_end_matches('/').to_string())
        .filter(|name| !name.is_empty() && name != ".")
        .take(LOOKED)
        .collect()
}

/// The files whose name says they may hold a secret, among the first ones met; no link is followed.
pub fn secrets(folder: &Path, left_out: &[String]) -> Vec<PathBuf> {
    let away: HashSet<PathBuf> = left_out.iter().map(|name| folder.join(name)).collect();
    let (mut found, mut seen, mut left) = (Vec::new(), 0usize, vec![folder.to_path_buf()]);
    while let Some(place) = left.pop() {
        let Ok(entries) = fs::read_dir(&place) else { continue };
        for entry in entries.flatten() {
            seen += 1;
            if seen > LOOKED || found.len() >= 10 {
                return found;
            }
            if away.contains(&entry.path()) {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                left.push(entry.path());
            } else if SECRET_NAMES.contains(&name.as_str())
                || name.starts_with(".env.")
                || SECRET_ENDS.iter().any(|end| name.ends_with(end))
            {
                found.push(entry.path().strip_prefix(folder).unwrap_or(&place).to_path_buf());
            }
        }
    }
    found
}

/// The project's instructions: the first of their names the folder holds as a file of its own, and its words.
pub fn instructions(folder: &Path) -> Option<(&'static str, String)> {
    INSTRUCTIONS.iter().find_map(|name| {
        let path = folder.join(name);
        fs::symlink_metadata(&path).ok().filter(|kind| kind.is_file())?;
        let words = String::from_utf8_lossy(&fs::read(&path).ok()?).chars().take(READ).collect();
        Some((*name, words))
    })
}
