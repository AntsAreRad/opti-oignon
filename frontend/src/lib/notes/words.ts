/** What the Notes page says of a note: its name, its first words, its tags. Pure. */
import type { NotePatch, NoteText } from './saver';

export function noteName(title: string | null | undefined): string {
	return title?.trim() || 'Untitled note';
}

/** The first line of the body that holds words, without its markdown marks, for the list. */
export function firstWords(body: string, most = 120): string {
	for (const line of body.split('\n')) {
		const words = line.replace(/^[\s#>*+-]+(?:\[[ xX]\]\s*)?/, '').replace(/[*_`]/g, '').trim();
		if (words) return words.length > most ? `${words.slice(0, most).trimEnd()}...` : words;
	}
	return '';
}

/** A chat's reply as a note: named by its first words, its text whole, and who wrote it said under it. */
export function asNote(reply: string, model: string | null | undefined): { title: string; body: string } {
	const by = model?.trim();
	return {
		title: firstWords(reply, 80) || 'A reply',
		body: `${reply.trim()}\n\n---\n\n${by ? `From a reply of ${by}.` : 'From a reply in a chat.'}\n`
	};
}

/** Where the passage an action was asked about stands now: at `near` when it is still there, else the one place it is
 *  found; null when it is gone, or stands in several. */
export function placeOf(body: string, asked: string, near: number): number | null {
	if (!asked) return null;
	if (body.startsWith(asked, near)) return near;
	const at = body.indexOf(asked);
	return at >= 0 && at === body.lastIndexOf(asked) ? at : null;
}

/** Tags as typed, separated by commas: trimmed, each once, none empty. */
export function tagsOf(raw: string): string[] {
	return [...new Set(raw.split(',').map((tag) => tag.trim()).filter(Boolean))];
}

/** Whether a field typed in was also changed elsewhere, to something else: one of the two would be lost. `tried` holds
 *  what was sent from here without an answer: it may have arrived, and is no change of another's. */
export function clash(base: NoteText, patch: NotePatch, now: NoteText, tried: NotePatch[] = []): boolean {
	const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
	return (Object.keys(patch) as (keyof NoteText)[]).some((field) => {
		const kept = (from: NotePatch) => (field === 'title' && from.title !== undefined ? noteName(from.title) : from[field]);
		return ![base, patch, ...tried].some((from) => same(now[field], kept(from)));
	});
}

const TASK = /^(\s*(?:>\s*)*(?:[-*+]|\d+[.)])\s+\[)([ xX])(\]\s)/;

/** The body with its `at`th task ticked, or no longer; null when the body does not hold `of` tasks as the page counts
 *  them (one inside a code block is text): what to change would then be a guess. */
export function tick(body: string, at: number, of: number): string | null {
	const lines = body.split('\n');
	const tasks: number[] = [];
	let fence = '';
	lines.forEach((line, index) => {
		const mark = line.match(/^\s*(`{3,}|~{3,})/)?.[1];
		if (mark && !fence) fence = mark;
		else if (fence) {
			if (mark && mark[0] === fence[0] && mark.length >= fence.length && line.trim() === mark) fence = '';
		} else if (TASK.test(line)) tasks.push(index);
	});
	if (tasks.length !== of || !(at in tasks)) return null;
	lines[tasks[at]] = lines[tasks[at]].replace(TASK, (_all, before, held, after) => `${before}${held === ' ' ? 'x' : ' '}${after}`);
	return lines.join('\n');
}
