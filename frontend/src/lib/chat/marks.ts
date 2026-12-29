/**
 * Words marked on the page without a change to it: ranges over the text a reply shows, underlined through the
 * browser's highlights. A browser without them shows the same page, unmarked. The browser's side of the proofs.
 */
export interface PageText {
	text: string;
	/** The range of the characters `from`..`to` of the text. */
	range: (from: number, to: number) => Range | null;
}

/** The words an element shows, as one text. */
export function pageText(host: HTMLElement): PageText {
	const nodes: { node: Text; at: number }[] = [];
	const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
	let text = '';
	while (walker.nextNode()) {
		const node = walker.currentNode as Text;
		nodes.push({ node, at: text.length });
		text += node.data;
	}
	const spot = (index: number) => nodes.findLast((one) => one.at <= index);
	return {
		text,
		range(from, to) {
			const start = spot(from);
			const end = spot(to - 1);
			if (!start || !end) return null;
			const range = document.createRange();
			range.setStart(start.node, from - start.at);
			range.setEnd(end.node, to - end.at);
			return range;
		}
	};
}

/** `oo-proof`: a sentence with its proof beside it. `oo-proof-differs`: one its source says otherwise. `oo-proof-on`: the
 * one whose proof is pointed at. */
export type Mark = 'oo-proof' | 'oo-proof-differs' | 'oo-proof-on';

/** Marks ranges, and gives what takes the marks off. */
export function markRanges(mark: Mark, ranges: readonly Range[]): () => void {
	if (typeof CSS === 'undefined' || !('highlights' in CSS) || ranges.length === 0) return () => {};
	const all = CSS.highlights.get(mark) ?? new Highlight();
	CSS.highlights.set(mark, all);
	ranges.forEach((range) => all.add(range));
	return () => ranges.forEach((range) => all.delete(range));
}
