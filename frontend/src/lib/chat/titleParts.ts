/**
 * A title in two voices: its start, and the last words set as an aside, with
 * the small word that leads them. The
 * two joined are the title, character for character. A title of one word, or
 * too long to be set large, has no aside.
 */
const LONGEST = 60;

export function titleParts(title: string): [string, string] {
	const words = title.trim().split(/\s+/);
	if (words.length < 2 || title.length > LONGEST) return [title, ''];
	let aside = words.length >= 4 ? 2 : 1;
	// "de l'interface", "the word red": a small word goes with what it leads.
	if (words.length > aside + 1 && words[words.length - aside - 1].length <= 3) aside += 1;
	const found = title.match(new RegExp(`(?:\\S+\\s+){${aside - 1}}\\S+\\s*$`));
	const at = found?.index ?? title.length;
	return [title.slice(0, at), title.slice(at)];
}
