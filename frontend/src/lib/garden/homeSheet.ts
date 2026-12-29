/**
 * Home as a numbered sheet: which squares its parts take. The title, the
 * composer and the componion hold the first three rows; what the reader can
 * go back to takes four squares each; the garden's own drawings fill in
 * behind, and every square left is drawn empty with its number.
 *
 * Pure, with no import but types.
 */
import type { Season } from './specimens';
import type { SpriteName } from './sprites';

export interface Box {
	col: number;
	row: number;
	cols: number;
	rows: number;
	/** The number of its first square, counted along the rows; null in the rows that carry none. */
	number: number | null;
}

export interface Extra {
	sprite: SpriteName;
	label: string;
	cols: number;
	rows: number;
	/** Drawn pixels to screen pixels: a whole number. */
	scale: 1 | 2;
}

export interface Plot {
	sprite: SpriteName;
	names: { said: string; right: number; top: number }[];
}

export interface HomeSheet {
	rows: number;
	head: Box;
	ask: Box;
	/** The ground under the composer's choices. */
	plain: Box;
	/** Absent where the sheet is too narrow for it. */
	stage: Box | null;
	/** The ground around the componion, drawn behind the head: absent where it would run under the words. */
	plot: Box | null;
	tiles: Box[];
	extras: (Box & { extra: Extra })[];
	free: Box[];
}

const HEAD_ROWS = 3;

/** What the garden shows in each season, and the line that tells of one of them. */
export const GARDEN: Record<Season, { extras: Extra[]; about: SpriteName; line: string }> = {
	winter: {
		extras: [
			{ sprite: 'leafbud', label: 'Apple, at rest', cols: 1, rows: 2, scale: 2 },
			{ sprite: 's_ring', label: '', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'ladybird', label: 'Ladybird', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'seeds', label: 'Onion seed', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'worm', label: 'Earthworm', cols: 2, rows: 1, scale: 2 },
			{ sprite: 's_apple', label: '', cols: 1, rows: 1, scale: 2 }
		],
		about: 'ladybird',
		line: 'A ladybird is wintering under the bark.'
	},
	spring: {
		extras: [
			{ sprite: 'daisy', label: 'Daisy', cols: 1, rows: 2, scale: 2 },
			{ sprite: 'sprout', label: 'A seedling', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'bumblebee', label: '', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'ladybird', label: 'Ladybird', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'worm', label: 'Earthworm', cols: 2, rows: 1, scale: 2 }
		],
		about: 'bumblebee',
		line: 'A bumblebee queen is looking for a nest.'
	},
	summer: {
		extras: [
			{ sprite: 'cornflower', label: 'Cornflower', cols: 1, rows: 2, scale: 2 },
			{ sprite: 's_clover', label: '', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'ladybird', label: 'Ladybird', cols: 1, rows: 1, scale: 2 },
			{ sprite: 's_daisy', label: '', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'ants', label: 'Ants', cols: 1, rows: 1, scale: 2 }
		],
		about: 'cornflower',
		line: 'The cornflowers are open at the edge.'
	},
	autumn: {
		extras: [
			{ sprite: 'knapweed', label: 'Knapweed', cols: 1, rows: 2, scale: 2 },
			{ sprite: 'mushroom', label: '', cols: 1, rows: 1, scale: 1 },
			{ sprite: 's_apple', label: '', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'seeds', label: 'Onion seed', cols: 1, rows: 1, scale: 2 },
			{ sprite: 'worm', label: 'Earthworm', cols: 2, rows: 1, scale: 2 }
		],
		about: 'mushroom',
		line: 'A mushroom has come up near the hazel.'
	}
};

/** What is drawn around the componion, the season it is drawn for, and what the drawing shows, each with its place in
 *  drawn pixels from the right edge and from the top. A season without one keeps the componion alone on its squares. */
export const PLOTS: Partial<Record<Season, Plot>> = {
	winter: {
		sprite: 'plot',
		names: [
			{ said: 'Apple, at rest', right: 166, top: 62 },
			{ said: 'Leaf pile', right: 254, top: 211 },
			{ said: 'Knapweed, gone to seed', right: 150, top: 211 }
		]
	}
};

/** The season's drawings, less those a tile already shows: one earthworm on the sheet is enough. */
export function besides(extras: readonly Extra[], shown: readonly { small: SpriteName; large: SpriteName }[]): Extra[] {
	const drawn = new Set(shown.flatMap((one) => [one.small, one.large]));
	return extras.filter((extra) => !drawn.has(extra.sprite));
}

/** How many squares a sheet this wide has across. */
export function columnsFor(width: number): number {
	if (width >= 1400) return 10;
	if (width >= 900) return 8;
	return width >= 640 ? 6 : 4;
}

export function homeSheet(cols: number, least: number, tiles: number, extras: readonly Extra[]): HomeSheet {
	const taken = new Set<string>();
	const box = (col: number, row: number, wide: number, high: number): Box => ({
		col,
		row,
		cols: wide,
		rows: high,
		number: row > HEAD_ROWS ? (row - 1) * cols + col : null
	});
	const fits = (one: Box) => {
		for (let r = one.row; r < one.row + one.rows; r += 1)
			for (let c = one.col; c < one.col + one.cols; c += 1) if (c > cols || taken.has(`${c},${r}`)) return false;
		return true;
	};
	const take = (one: Box) => {
		for (let r = one.row; r < one.row + one.rows; r += 1)
			for (let c = one.col; c < one.col + one.cols; c += 1) taken.add(`${c},${r}`);
		return one;
	};
	/** The first place under the head where a box of this size stands. */
	const settle = (wide: number, high: number): Box => {
		for (let row = HEAD_ROWS + 1; ; row += 1)
			for (let col = 1; col <= cols; col += 1) {
				const one = box(col, row, wide, high);
				if (fits(one)) return take(one);
			}
	};

	const side = cols >= 8 ? 3 : 2;
	const askCols = cols >= 6 ? cols - side : cols;
	const head = take(box(1, 1, Math.min(cols, Math.max(4, askCols - 1)), 1));
	const ask = box(1, 2, askCols, 2);
	const plain = take(box(1, 3, askCols, 1));
	const stage = cols >= 6 ? box(cols - side + 1, 1, side, 3) : null;
	const plot = cols >= 8 ? box(1, 1, cols, HEAD_ROWS) : null;
	const resumed = Array.from({ length: tiles }, () => settle(2, 2));
	const drawn = extras.map((extra) => ({ ...settle(extra.cols, extra.rows), extra }));
	const last = [...resumed, ...drawn].reduce((most, one) => Math.max(most, one.row + one.rows - 1), HEAD_ROWS);
	const rows = Math.max(least, last);
	const free: Box[] = [];
	for (let row = 1; row <= rows; row += 1)
		for (let col = 1; col <= cols; col += 1) if (!taken.has(`${col},${row}`)) free.push(box(col, row, 1, 1));
	return { rows, head, ask, plain, stage, plot, tiles: resumed, extras: drawn, free };
}
