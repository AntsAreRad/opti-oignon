/**
 * How an artifact is shown: as a page or a drawing in the closed frame, as a
 * text, as a table, or as its source alone.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

export type ArtifactView = 'page' | 'drawing' | 'text' | 'table';

const VIEWS: Record<string, ArtifactView> = { html: 'page', svg: 'drawing', markdown: 'text', csv: 'table' };

/** What an artifact of this type is shown as, or null when its source says it all. */
export function shownAs(type: string): ArtifactView | null {
	return Object.hasOwn(VIEWS, type) ? VIEWS[type] : null;
}

/** Where the closed frame reads it; its scripts run only when the reader let them. */
export function frameOf(id: string, conversation: string, scripts = false): string {
	const asked = new URLSearchParams({ conv_id: conversation, ...(scripts ? { scripts: '1' } : {}) });
	return `/api/artifacts/${encodeURIComponent(id)}/show?${asked}`;
}

/** Whether a page has something to run: a script, or an action written on an element. */
export function hasScripts(content: string): boolean {
	return /<script[\s>]/i.test(content) || /\son[a-z]{3,20}\s?=/i.test(content);
}

export interface Table {
	head: string[];
	rows: string[][];
	/** The lines left out, past what a panel can show. */
	more: number;
}

const ROWS_SHOWN = 200;

/** The separator of a table: the one its first line holds most. */
function separatorOf(line: string): string {
	return [',', ';', '\t', '|'].map((sign) => ({ sign, times: line.split(sign).length })).sort((a, b) => b.times - a.times)[0].sign;
}

/** A CSV read into its cells; a quoted cell may hold separators, line breaks and doubled quotes. */
export function tableOf(content: string): Table {
	const text = content.replace(/\r\n?/g, '\n').trim();
	const separator = separatorOf(text.split('\n', 1)[0]);
	const lines: string[][] = [];
	let line: string[] = [];
	let cell = '';
	let quoted = false;
	for (let at = 0; at < text.length; at += 1) {
		const sign = text[at];
		if (quoted) {
			if (sign !== '"') cell += sign;
			else if (text[at + 1] === '"') {
				cell += '"';
				at += 1;
			} else quoted = false;
		} else if (sign === '"' && cell.trim() === '') {
			cell = '';
			quoted = true;
		} else if (sign === separator) {
			line.push(cell.trim());
			cell = '';
		} else if (sign === '\n') {
			lines.push([...line, cell.trim()]);
			line = [];
			cell = '';
		} else cell += sign;
	}
	if (text) lines.push([...line, cell.trim()]);
	const [head = [], ...rest] = lines.filter((cells) => cells.some((one) => one !== ''));
	return { head, rows: rest.slice(0, ROWS_SHOWN), more: Math.max(0, rest.length - ROWS_SHOWN) };
}
