//! What a task changed, and what its check saw of it: the script both programs run in the workspace, and its reading.

use crate::session::quoted;
use crate::show;

const SCRIPT: &str = include_str!("../../../opti_oignon/cli/contract.sh");
const ROW: &str = "oo-contract\t";
const END: &str = "oo-contract-ended";
/// The seconds the trials may take together.
const TIME: u32 = 80;
const NAMED: usize = 6;

/// A word and a name, a row each.
pub type Found = Vec<(String, String)>;

/// The script, with what it reads set before it.
pub fn command(values: &[(&str, &str)]) -> String {
    let named: Vec<String> = values.iter().map(|(name, value)| format!("{name}={}", quoted(value))).collect();
    format!("{}\nLIMIT={TIME}\n{SCRIPT}", named.join("\n"))
}

/// What the script found; None when it compared nothing.
pub fn found(output: &str) -> Option<Found> {
    let found: Found = output.split('\n').filter_map(|row| row.strip_prefix(ROW))
        .map(|row| row.split_once('\t').unwrap_or((row, "")))
        .map(|(word, name)| (word.to_string(), name.to_string())).collect();
    let ended = output.split('\n').any(|row| row == END);
    (ended && !found.iter().any(|(word, _)| word == "nothing_kept")).then_some(found)
}

/// What each word means to a person. A row under "Held" is a fact the trials saw, never a judgement of the work.
const SAID: &[(&str, &str)] = &[
    ("seen", "Held: the check fails without this change, and passes with it."),
    ("own_holds", "Held: the check also passes with its own files as they were before this task: {}"),
    ("own_only", "Not observed: only the check's own files that this task wrote see its work: {}"),
    ("own_fails", "Not observed: the check passes only with its own files as this task changed them: {}"),
    ("only_own", "Not observed: this task changed only files that say what the check does: {}"),
    ("unseen", "Not observed: the check passes without this change too, so it does not show the work."),
    ("anywhere", "Not observed: the check passes in an empty folder too, so it does not look at the copy it runs in."),
    ("named", "Not observed: whether this file is the work or what judges it, for the check names it: {}"),
    ("blind", "Not observed: the check passes without the change to: {}"),
    ("untried", "Not observed: the check was not tried without the change to: {}"),
    ("late", "Not observed: the check takes too long to be run again without the change."),
    ("unsteady", "Not observed: the check does not say the same thing twice, so nothing can be told from it."),
    ("elsewhere", "Not observed: the check does not pass in a second copy, so it was not tried without the change."),
    ("no_room", "Not observed: there was no room for a second copy, to try the check without the change."),
    ("nothing_kept", "Not observed: the copy as it was could not be read, so nothing was compared."),
];

/// The names found under `word`, the first ones, and how many more there are.
pub fn names(found: &[(String, String)], word: &str, most: usize) -> String {
    let names: Vec<String> =
        found.iter().filter(|(one, _)| one == word).map(|(_, name)| show::line(name)).collect();
    let uncounted: usize = found.iter().filter(|(one, _)| one.strip_prefix("more:") == Some(word))
        .filter_map(|(_, count)| count.parse::<usize>().ok()).sum();
    let more = names.len().saturating_sub(most) + uncounted;
    let shown = names[..names.len().min(most)].join(", ");
    if more > 0 { format!("{shown} and {more} more") } else { shown }
}

/// The contract of a task whose check passed, as rows: what held, and what nothing here observed.
pub fn rows(found: Option<Found>) -> Vec<String> {
    let found = found.unwrap_or_else(|| vec![("nothing_kept".into(), String::new())]);
    if found.is_empty() {
        return vec!["Not observed: this task changed no file.".into()];
    }
    SAID.iter().filter(|(word, _)| found.iter().any(|(one, _)| one == word))
        .map(|(word, said)| said.replace("{}", &names(&found, word, NAMED))).collect()
}
