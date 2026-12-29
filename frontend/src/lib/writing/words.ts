/** The words the long writing page says, and what it works out of a document; nothing here asks the server. */
import type { Clash, LongDocument, Operation, SectionReport, SentenceState, SourceSentence, SourcesFound } from '$lib/api/writing';

/** The sections in reading order, each with its depth from 1. */
export function reading(held: LongDocument['document']): { name: string; depth: number }[] {
	const out: { name: string; depth: number }[] = [];
	const walk = (names: string[], depth: number) => {
		for (const name of names) {
			out.push({ name, depth });
			walk(held.sections[name].children, depth + 1);
		}
	};
	walk(held.roots, 1);
	return out;
}

/** The section a text joins: the last in reading order that has none inside; null for a document without a section. */
export function lastSection(held: LongDocument['document']): string | null {
	return reading(held).at(-1)?.name ?? null;
}

/** A reply's words without the marks of its markdown, for a text that has none: a code block's lines stay as they are. */
export function plainWords(reply: string): string {
	let fence = '';
	const out: string[] = [];
	for (const line of reply.trim().split('\n')) {
		const mark = line.match(/^\s*(`{3,}|~{3,})/)?.[1];
		if (mark && (!fence || (mark[0] === fence[0] && mark.length >= fence.length))) {
			fence = fence ? '' : mark;
			continue;
		}
		out.push(
			fence
				? line
				: line
						.replace(/^\s{0,3}#{1,6}\s+/, '')
						.replace(/^\s{0,3}>\s?/, '')
						.replace(/(\*\*|__)(?=\S)(.+?)(?<=\S)\1/g, '$2')
						.replace(/`([^`]+)`/g, '$1')
		);
	}
	return out.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

/** Where a section stands: the one it is in, null at the top, and those beside it. */
export function among(held: LongDocument['document'], name: string): { inside: string | null; names: string[] } {
	const inside = Object.keys(held.sections).find((one) => held.sections[one].children.includes(name)) ?? null;
	return { inside, names: inside ? held.sections[inside].children : held.roots };
}

/** The section that holds a paragraph; '' when none does. */
export const homeOf = (held: LongDocument['document'], block: string): string =>
	Object.keys(held.sections).find((one) => held.sections[one].blocks.includes(block)) ?? '';

/** The pairs of sentences that do not agree, each side with its words as they are now, the earlier first; a pair one
 *  side of which went meanwhile is left out. */
export const pairsOf = (held: LongDocument, clashes: Clash[]) =>
	clashes
		.map((one) => ({
			differs: one.differs,
			sides: [one.there, one.here].map(([block, at]) => ({
				block,
				at,
				home: homeOf(held.document, block),
				text: held.document.blocks[block]?.sentences[at]?.text ?? ''
			}))
		}))
		.filter((one) => one.sides.every((side) => side.text && side.home));

/** The pairs whose two sentences are still, in `held`, what they were when they were compared. */
export const still = (held: LongDocument, pairs: ReturnType<typeof pairsOf>) =>
	pairs.filter((one) =>
		one.sides.every((side) => held.document.blocks[side.block]?.sentences[side.at]?.text === side.text && homeOf(held.document, side.block))
	);

/** The operation that moves a section one place up or down among those beside it; null at the end. */
export function moved(held: LongDocument['document'], name: string, by: -1 | 1): Operation | null {
	const { inside, names } = among(held, name);
	const at = names.indexOf(name);
	if (at + by < 0 || at + by >= names.length) return null;
	const after = by === 1 ? names[at + 1] : at >= 2 ? names[at - 2] : null;
	return { op: 'move_section', id: name, in: inside, after };
}

/** The plan a model proposed, as lines to read: a section written in another is one level deeper. */
export function proposed(operations: Operation[]): { title: string; goal: string; points: string[]; depth: number }[] {
	const depths: number[] = [];
	return operations.map((one) => {
		const above = typeof one.in === 'string' && one.in.startsWith('@') ? depths[Number(one.in.slice(1)) - 1] : 0;
		depths.push((above ?? 0) + 1);
		return {
			title: String(one.title ?? ''),
			goal: String(one.goal ?? ''),
			points: Array.isArray(one.points) ? one.points.map(String) : [],
			depth: depths[depths.length - 1]
		};
	});
}

/** The short mark after a sentence, and what it means. */
export const MARK: Record<SentenceState, { mark: string; means: string }> = {
	sourced: { mark: 'source', means: 'Rests on a sentence of a file' },
	differs: { mark: 'to check', means: 'The source says something else' },
	lost: { mark: 'source changed', means: 'The sentence it rests on is no longer in the file' },
	bare: { mark: 'no source', means: 'Rests on nothing yet' },
	link: { mark: "model's words", means: 'The model says it states no fact: nothing checks it' },
	own: { mark: 'own words', means: 'You said it needs no source' }
};

const KIND: Record<string, string> = {
	number: 'A number is not the same',
	negation: 'One says not, the other does not',
	direction: 'One goes up, the other down',
	cause: 'The text says a cause, the source does not',
	hedged: 'The source is less sure'
};
export const kindOf = (kind: string) => KIND[kind] ?? 'They do not say the same';

/** Where a source sentence stands. */
export function placeOf(source: SourceSentence): string {
	const lines = source.first
		? source.first === source.last
			? `line ${source.first}`
			: `lines ${source.first}-${source.last}`
		: '';
	return [source.file, source.page, lines].filter(Boolean).join(', ');
}

/** The files of the project the search does not read; '' when it reads them all. */
export function unreadFiles(unread: number | undefined): string {
	return unread ? `${many(unread, 'file')} of the project not indexed yet, so not read.` : '';
}

/** What became of the questions of a section that have no paragraph. */
const unheard = (report: SectionReport) =>
	[
		report.silent?.length && `Nothing in the project's files was found to answer: ${report.silent.join('; ')}.`,
		report.silent?.length && report.absent?.length && `Found in no file: ${report.absent.join(', ')}.`,
		report.again?.length && `Already answered in another paragraph: ${report.again.join('; ')}.`,
		report.blank?.length && `No complete sentence could be read in what was found for: ${report.blank.join('; ')}.`
	]
		.filter(Boolean)
		.join(' ');

/** Why a section, or a part of it, was not written; '' when it was. */
export function whyNot(report: SectionReport | undefined): string {
	switch (report?.said) {
		case 'no_passage':
			return "Not written: nothing in the project's files was found for this section.";
		case 'nothing':
			return 'Not written: the model gave no text in the form asked.';
		case 'no_answer':
			return `Not written. ${unheard(report)}`;
		case 'mute':
			return 'Not written: the model gave no readable answer about the sentences found. Another model may.';
		case 'changed':
			return 'Not replaced: you changed this section while it was being written, and your words were kept.';
		default:
			if (report?.cut) return 'The model reached the limit of one answer: the end of this section may be missing.';
			return report ? unheard(report) : '';
	}
}

type Held = LongDocument['document'];

/** A section with all it holds, as one text to compare. */
function whole(held: Held, name: string): string {
	const one = held.sections[name];
	return one ? JSON.stringify([one, one.blocks.map((block) => held.blocks[block]), one.children.map((child) => whole(held, child))]) : '';
}

/** Whether what `operations` name is still, in `now`, what the person saw in `before`: only then may they be done over
 *  a document that moved. */
export function untouched(before: Held, now: Held, operations: Operation[]): boolean {
	return operations.every((one) => {
		if (one.op === 'edit_document') return before.title === now.title && before.brief === now.brief;
		const name = typeof one.id === 'string' ? one.id : '';
		if (name && whole(before, name) !== whole(now, name)) return false;
		return [one.id, one.in, one.after].every(
			(at) => typeof at !== 'string' || at.startsWith('@') || at in now.sections || at in now.blocks
		);
	});
}

/** The fields a form changed since it was opened, and whether one of them was changed elsewhere meanwhile. */
export function typed<T extends Record<string, unknown>>(opened: T, now: T, form: T): { fields: Partial<T>; clash: boolean } {
	const fields: Partial<T> = {};
	let clash = false;
	const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
	for (const key of Object.keys(form) as (keyof T)[]) {
		if (same(form[key], opened[key])) continue;
		fields[key] = form[key];
		if (!same(now[key], opened[key]) && !same(now[key], form[key])) clash = true;
	}
	return { fields, clash };
}

const many = (count: number, one: string, more = `${one}s`) => `${count} ${count === 1 ? one : more}`;

/** The document's sentences by what they stand on, the empty kinds left out. */
export function standing(counts: Record<SentenceState, number>): string {
	return [
		counts.sourced && `${counts.sourced} with a source`,
		counts.differs && `${counts.differs} to check`,
		counts.lost && `${many(counts.lost, 'source')} changed`,
		counts.bare && `${counts.bare} without a source`,
		counts.link && `${counts.link} in the model's words`,
		counts.own && `${counts.own} you said need none`
	]
		.filter(Boolean)
		.join(', ');
}

/** What a look at the files found. */
export function foundSaid(found: SourcesFound): string {
	const parts = [
		found.checked === 0
			? 'No source could be checked.'
			: found.gone
				? `${many(found.checked, 'source sentence')} checked, ${found.gone} no longer in the files` +
					`${found.lost === found.gone ? '.' : found.lost ? `, ${found.lost} of them since the last look.` : ', as at the last look.'}`
				: `${many(found.checked, 'source sentence')} checked, all still in the files.`
	];
	if (found.found) parts.push(`${many(found.found, 'sentence')} found again.`);
	if (found.moved) parts.push(`${many(found.moved, 'sentence')} moved to other lines.`);
	if (found.absent.length) parts.push(`No longer in the project: ${found.absent.join(', ')}.`);
	if (found.unread.length) parts.push(`Not read: ${found.unread.join(', ')}.`);
	return parts.join(' ');
}
