//! The folder a session copies: what is refused, what is named first, and the project's own instructions.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::show;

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
        return Some(format!("{} holds your whole home: choose a project's folder, or start from nothing with --empty", folder.display()));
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

/// The entries looked at to say what weighs in a folder.
pub const WEIGHED: usize = 400_000;

/// The git projects a folder holds, three folders down at most, by name; what a project holds is its own. They are looked
/// for nearest first, so that a heavy folder beside one does not hide it.
fn projects(folder: &Path, away: &HashSet<PathBuf>, looked: usize) -> Vec<String> {
    let (mut found, mut seen, mut level) = (Vec::new(), 0, vec![folder.to_path_buf()]);
    for depth in 0..4 {
        let mut below = Vec::new();
        for place in level {
            if seen > looked {
                break;
            }
            let Ok(entries) = fs::read_dir(&place) else { continue };
            let entries: Vec<_> = entries.flatten().collect();
            seen += entries.len();
            if depth > 0 && entries.iter().any(|entry| entry.file_name() == ".git") {
                found.push(show::line(&place.strip_prefix(folder).unwrap_or(&place).to_string_lossy()));
                continue;
            }
            let folders = entries.iter().filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir())).map(|entry| entry.path());
            below.extend(folders.filter(|path| !away.contains(path)));
        }
        below.sort();
        level = below;
    }
    found.sort();
    found
}

/// What is said of a folder the server finds too large to copy: what weighs in it, and the git projects it holds.
pub fn too_large(folder: &Path, left_out: &[String], looked: usize) -> String {
    let away: HashSet<PathBuf> = left_out.iter().map(|name| folder.join(name)).collect();
    let mut weights: BTreeMap<String, (u64, usize)> = BTreeMap::new();
    let mut projects = projects(folder, &away, looked);
    let (mut seen, mut left) = (0usize, vec![(folder.to_path_buf(), None::<String>)]);
    while seen < looked {
        let Some((place, top)) = left.pop() else { break };
        let Ok(entries) = fs::read_dir(&place) else { continue };
        for entry in entries.flatten() {
            seen += 1;
            if seen > looked {
                break;
            }
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_symlink() || away.contains(&entry.path()) {
                continue;
            }
            let name = top.clone().unwrap_or_else(|| entry.file_name().to_string_lossy().into_owned());
            let held = weights.entry(name.clone()).or_default();
            if kind.is_dir() {
                left.push((entry.path(), Some(name)));
            } else if let (true, Ok(seen)) = (kind.is_file(), entry.metadata()) {
                held.0 = held.0.saturating_add(seen.len());
                held.1 += 1;
            }
        }
    }
    let least = if seen > looked || !left.is_empty() { "at least " } else { "" };
    let mut rows = vec![format!("{} is too large to copy. What weighs most in it:", show::line(&folder.to_string_lossy()))];
    let mut heavy: Vec<_> = weights.into_iter().collect();
    heavy.sort_by_key(|(_, (size, _))| std::cmp::Reverse(*size));
    for (name, (size, files)) in heavy.into_iter().take(5) {
        let (size, unit) = if size >= 1_000_000_000 { (size as f64 / 1e9, "GB") } else { (size as f64 / 1e6, "MB") };
        rows.push(format!("  {least}{size:.1} {unit}  {files} file(s)  {}", show::line(&name)));
    }
    projects.truncate(8);
    rows.push(if projects.is_empty() {
        "Give the folder of one project with --dir, or start oo code from it.".into()
    } else {
        format!("Projects in it: {}. Give one with --dir, or start oo code from it.", projects.join(", "))
    });
    rows.join("\n")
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
