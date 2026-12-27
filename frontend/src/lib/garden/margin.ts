/**
 * The squares a page leaves beside or under what it holds: every one drawn
 * and numbered, and over some of them the season's drawings, in order, each
 * where it first fits. What does not fit is left out.
 *
 * Pure, with no import but types.
 */
import type { Box, Extra } from './homeSheet';
import type { Season } from './specimens';

export interface Margin {
	squares: Box[];
	drawn: (Box & { extra: Extra })[];
}

/** The large drawings beside a project: over three squares by two. */
export const BESIDE: Record<Season, Extra[]> = {
	winter: [
		{ sprite: 'robin', label: 'Robin, all year', cols: 3, rows: 2, scale: 2 },
		{ sprite: 'hazel', label: 'Hazel, catkins still shut', cols: 3, rows: 2, scale: 2 }
	],
	spring: [
		{ sprite: 'robin', label: 'Robin, all year', cols: 3, rows: 2, scale: 2 },
		{ sprite: 'daisy', label: 'Daisy', cols: 3, rows: 2, scale: 2 }
	],
	summer: [
		{ sprite: 'redclover', label: 'Red clover', cols: 3, rows: 2, scale: 2 },
		{ sprite: 'robin', label: 'Robin, all year', cols: 3, rows: 2, scale: 2 }
	],
	autumn: [
		{ sprite: 'apple', label: 'Apple', cols: 3, rows: 2, scale: 2 },
		{ sprite: 'robin', label: 'Robin, all year', cols: 3, rows: 2, scale: 2 }
	]
};

/** The one drawing at the foot of a panel: the season's widest that lies in one row. */
export function atFoot(extras: readonly Extra[]): Extra[] {
	const low = extras.filter((one) => one.rows === 1).sort((a, b) => b.cols - a.cols);
	return low.slice(0, 1);
}

/**
 * `across` is how many squares the whole page has in a row, so the numbers
 * run on from the page's own; `skip` leaves that many rows empty at the top.
 */
export function margin(cols: number, rows: number, across: number, skip: number, extras: readonly Extra[]): Margin {
	const taken = new Set<string>();
	const box = (col: number, row: number, wide: number, high: number): Box => ({
		col,
		row,
		cols: wide,
		rows: high,
		number: (row - 1) * across + (across - cols) + col
	});
	const squares: Box[] = [];
	for (let row = 1; row <= rows; row += 1) for (let col = 1; col <= cols; col += 1) squares.push(box(col, row, 1, 1));
	const drawn: Margin['drawn'] = [];
	for (const extra of extras) {
		const place = squares.find((one) => {
			if (one.row <= skip || one.col + extra.cols - 1 > cols || one.row + extra.rows - 1 > rows) return false;
			for (let r = 0; r < extra.rows; r += 1)
				for (let c = 0; c < extra.cols; c += 1) if (taken.has(`${one.col + c},${one.row + r}`)) return false;
			return true;
		});
		if (!place) continue;
		for (let r = 0; r < extra.rows; r += 1)
			for (let c = 0; c < extra.cols; c += 1) taken.add(`${place.col + c},${place.row + r}`);
		drawn.push({ ...box(place.col, place.row, extra.cols, extra.rows), extra });
	}
	// Under a drawing only its first square keeps its number.
	const firsts = new Set(drawn.map((one) => `${one.col},${one.row}`));
	for (const one of squares) if (taken.has(`${one.col},${one.row}`) && !firsts.has(`${one.col},${one.row}`)) one.number = null;
	return { squares, drawn };
}

/** A thing's number among the others: the order they were made in, from one. */
export function numberOf(id: string, things: readonly { id: string; created_at?: string | null }[]): number | null {
	const mine = things.find((one) => one.id === id);
	if (!mine) return null;
	const at = mine.created_at ?? '';
	return 1 + things.filter((one) => (one.created_at ?? '') < at || ((one.created_at ?? '') === at && one.id < id)).length;
}
