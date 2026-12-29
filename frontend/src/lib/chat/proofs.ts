/**
 * The proofs of an answer in its margin: which sentence of the page each one bears out, and how they are laid beside
 * it. The server says where the statement stands in the answer's text (`at`); here that place is found again in the
 * words on the page, letter by letter, and a statement that is not there has no proof beside it: it stays in the list
 * under the answer. Pure.
 */
import type { QuotationRow } from './quotations';

export interface Proof extends QuotationRow {
	/** Its place among the rows of the answer. */
	index: number;
	/** The statement's first character in the page's text, and the one past its last. */
	from: number;
	to: number;
}

/** What two spellings of one text share, its letters and digits, and where each of them stands. */
function letters(text: string): { said: string; at: number[] } {
	let said = '';
	const at: number[] = [];
	for (const one of text.matchAll(/[\p{L}\p{N}]/gu)) {
		said += one[0];
		for (let unit = 0; unit < one[0].length; unit += 1) at.push(one.index);
	}
	return { said, at };
}

/** An answer's markdown without what the page does not show of it: where its links lead, the numbers of its lists. */
const shown = (source: string) =>
	source.replace(/\]\([^()\s]*(?:\s+"[^"\n]*")?\)/g, ']').replace(/^[ \t]*\d+[.)][ \t]+/gm, '');

/** How many times `one` stands in `text`. */
function times(text: string, one: string): number {
	let count = 0;
	for (let at = text.indexOf(one); at !== -1; at = text.indexOf(one, at + one.length)) count += 1;
	return count;
}

/** The rows whose statement is on the page; `answer` is the text the server read, `page` the words shown of it. */
export function proofsOf(rows: readonly QuotationRow[], answer: string, page: string): Proof[] {
	const units = Array.from(answer);
	const there = letters(page);
	const out: Proof[] = [];
	rows.forEach((row, index) => {
		if (!row.at || !row.said || row.state === 'unquoted') return;
		const [start, end] = row.at;
		if (end > units.length) return;
		const wanted = letters(shown(units.slice(start, end).join(''))).said;
		if (!wanted) return;
		// The same words may stand several times: it is the one after as many others as in the answer.
		const nth = times(letters(shown(units.slice(0, start).join(''))).said, wanted);
		let found = -1;
		for (let n = 0; n <= nth; n += 1) {
			found = there.said.indexOf(wanted, found === -1 ? 0 : found + wanted.length);
			if (found === -1) return;
		}
		const last = there.at[found + wanted.length - 1];
		const wide = page.codePointAt(last)! > 0xffff ? 2 : 1;
		out.push({ ...row, index, from: there.at[found], to: last + wide });
	});
	return out;
}

/** The tops of notes laid one under the other, each level with its line or as near under it as the one before allows. */
export function stacked(lines: readonly number[], heights: readonly number[], gap: number): number[] {
	const order = lines.map((_, index) => index).sort((a, b) => lines[a] - lines[b] || a - b);
	const tops: number[] = new Array(lines.length).fill(0);
	let free = 0;
	for (const index of order) {
		tops[index] = Math.max(lines[index], free);
		free = tops[index] + (heights[index] ?? 0) + gap;
	}
	return tops;
}
