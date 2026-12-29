/**
 * What an answer quotes of its project's files, as the server found it again in the passages the turn was given
 * (`quotations`): rules said it, no model did. Pure; anything outside that shape is left out, and never throws.
 */
import type { Quotation } from '$lib/types';

export interface QuotationRow {
	state: Quotation['state'];
	/** The sentence as the file has it; for one found nowhere, the answer's own words. */
	said: string;
	/** Where it stands: the file, the page, the lines. */
	place: string;
	/** What is to be known of it; '' for a complete sentence cited where it stands. */
	note: string;
	/** What the answer states and this sentence does not, or the reverse, each side in its own words. */
	differs: string[];
	/** The answer's statement, when something differs. */
	stated: string;
	/** The place in the answer of what it bears out; null when the server gave none. */
	at: [number, number] | null;
}

const NOTES: Record<Quotation['state'], string> = {
	whole: '',
	cut: 'The answer quoted only a part of this sentence.',
	absent: 'These words are not in the passages of this file.',
	unquoted: 'Cited without quoting a sentence.',
};
const MOVED = 'The answer cited another place.';
const ASKED = 'The answer did not quote it: found by asking the model once more.';

/** One difference in words: what each side says, never which is right. */
function differenceOf(one: { kind?: unknown; statement?: unknown; sentence?: unknown } | null): string {
	const answer = typeof one?.statement === 'string' ? one.statement : '';
	const source = typeof one?.sentence === 'string' ? one.sentence : '';
	if (answer && source) return `The answer says "${answer}", this sentence "${source}".`;
	if (answer) return `The answer says "${answer}", this sentence does not.`;
	return source ? `This sentence says "${source}", the answer does not.` : '';
}

function placeOf(entry: Partial<Quotation>): string {
	const parts = [entry.name ?? ''];
	if (entry.page) parts.push(entry.page);
	if (entry.first && entry.last) {
		parts.push(entry.first === entry.last ? `line ${entry.first}` : `lines ${entry.first}-${entry.last}`);
	}
	return parts.filter(Boolean).join(', ');
}

function atOf(at: unknown): [number, number] | null {
	if (!Array.isArray(at) || at.length !== 2 || !at.every(Number.isInteger) || at[0] < 0 || at[1] <= at[0]) return null;
	return [at[0], at[1]];
}

export function quotationRows(value: unknown): QuotationRow[] {
	if (!Array.isArray(value)) return [];
	const rows: QuotationRow[] = [];
	for (const entry of value as (Partial<Quotation> | null)[]) {
		if (!entry || typeof entry.name !== 'string' || !entry.name || typeof entry.said !== 'string') continue;
		const state = entry.state;
		if (!state || !Object.hasOwn(NOTES, state)) continue;
		const note = [NOTES[state], entry.asked === true ? ASKED : '', entry.moved === true ? MOVED : ''].filter(Boolean).join(' ');
		const differs = (Array.isArray(entry.differs) ? entry.differs : []).map(differenceOf).filter(Boolean);
		const stated = differs.length && typeof entry.stated === 'string' ? entry.stated : '';
		rows.push({ state, said: entry.said, place: placeOf(entry), note, differs, stated, at: atOf(entry.at) });
	}
	return rows;
}

/** The one line shown first; '' when there is nothing to say. `beside` are the rows shown beside the answer already. */
export function quotationSummary(value: unknown, beside: readonly number[] = []): string {
	if (!Array.isArray(value) || value.length === 0) return '';
	const all = quotationRows(value);
	if (all.length === 0) return 'No sentence of the project files is quoted';
	const rows = all.filter((_, index) => !beside.includes(index));
	if (rows.length === 0) return '';
	const whole = rows.filter((row) => row.state === 'whole').length;
	const rest = rows.filter((row) => row.state !== 'whole' || row.differs.length > 0).length;
	const said = whole === 1 ? '1 source sentence found' : `${whole} source sentences found`;
	return rest === 0 ? said : `${said}, ${rest} to check`;
}
