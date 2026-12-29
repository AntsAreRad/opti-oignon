/**
 * The garden's moving drawings (static/strips/<day|night>/<sheet>.png): a
 * sheet is a table of cells, a row of it is one strip and a cell one frame.
 * One pixel in the file is one drawn pixel, as for the still drawings.
 *
 * A strip loops at its own pace. The onion's `grow` row is its whole growth,
 * from the seed to the bulb, so the drawing between two stages is a stretch
 * of that row, played once before the stage's own loop.
 *
 * Only data and pure functions: no clock, no timer, no DOM.
 */
import type { LoaderState, Stage, StepState } from '$lib/chat/progress';

export interface Sheet {
	w: number;
	h: number;
	cols: number;
	/** Each strip: its row, its number of frames, and how long a frame shows. */
	rows: Readonly<Record<string, readonly [row: number, frames: number, ms: number]>>;
}

export const SHEETS = {
	onion: {
		w: 44,
		h: 64,
		cols: 25,
		rows: {
			grow: [0, 25, 70],
			crook: [1, 8, 200],
			flag: [2, 8, 200],
			leaf: [3, 8, 220],
			bulb: [4, 8, 260],
			failed: [5, 5, 0],
			stopped: [6, 5, 0],
			unknown: [7, 5, 0]
		}
	},
	pepin: {
		w: 56,
		h: 56,
		cols: 12,
		rows: {
			stand: [0, 12, 200],
			think: [1, 12, 240],
			walk: [2, 8, 90],
			water: [3, 8, 130],
			write: [4, 8, 120],
			sleep: [5, 8, 420],
			cheer: [6, 8, 90]
		}
	},
	/** The componion at Home's size (scripts/allium_author_specimen.py): its first frame is `pepin`, or `pepin_asleep`. */
	gnome: {
		w: 90,
		h: 144,
		cols: 12,
		rows: {
			stand: [0, 12, 230],
			sleep: [1, 12, 420]
		}
	},
	beetle: {
		w: 32,
		h: 19,
		cols: 12,
		rows: {
			roll: [0, 12, 130]
		}
	}
} as const satisfies Record<string, Sheet>;

export type SheetName = keyof typeof SHEETS;

/** One strip, played: an optional lead once, then the loop; `loop` 1 holds its first frame. */
export interface Played {
	sheet: SheetName;
	row: number;
	/** The first frame of the loop. */
	from: number;
	loop: number;
	ms: number;
	lead: { row: number; from: number; to: number; ms: number } | null;
}

export function strip(sheet: SheetName, name: string): Played {
	const [row, frames, ms] = (SHEETS[sheet].rows as Sheet['rows'])[name];
	return { sheet, row, from: 0, loop: frames, ms, lead: null };
}

const STAGES: readonly Stage[] = ['seed', 'crook', 'flag', 'leaf', 'bulb'];
/** Frames of the growth between two stages. */
export const GROWTH_FRAMES = 6;

const GROW = SHEETS.onion.rows.grow;

/**
 * What a step's plant plays for a look (`state:stage`), after the look it
 * had. It grows only forward, over the frames between the two stages; an end
 * other than done keeps the drawing of the stage it reached, in its own
 * colours. Null is bare ground.
 */
export function plant(look: string, before: string | null = null): Played | null {
	const [state, stage] = look.split(':') as [StepState, Stage];
	const at = STAGES.indexOf(stage);
	if (at < 0) return null;
	const held = (row: string, from: number): Played => ({ ...strip('onion', row), from, loop: 1, ms: 0 });
	if (state === 'failed' || state === 'unknown') return held(state, at);
	if (state === 'cancelled') return held('stopped', at);
	if (at === 0) return held('grow', 0);
	const was = before === null ? 0 : Math.max(0, STAGES.indexOf(before.split(':')[1] as Stage));
	const played = strip('onion', stage);
	if (was < at) {
		played.lead = { row: GROW[0], from: was * GROWTH_FRAMES, to: at * GROWTH_FRAMES, ms: GROW[2] };
	}
	return played;
}

/** Whether a run of several steps is shown for the reply. */
export function stepped(loader: LoaderState): boolean {
	return loader.runs.some((run) => run.parent === null && run.steps.length > 0);
}

/** Whether the beetle rolls its ball: the words of a plain reply are coming. */
export function rolling(loader: LoaderState | null): boolean {
	return loader !== null && loader.end === null && loader.writing && !stepped(loader);
}

/** The least width of a step's place, and the room the componion needs before the first one. */
export const SQUARE_MIN = 92;
export const SQUARE_MAX = 142;
export const BED_MARGIN = 60;

export interface Bed {
	first: number;
	count: number;
	square: number;
	earlier: number;
	later: number;
}

/** The squares of a run that fit a column: all of them, else a window that holds the current one. */
export function bedOf(steps: number, at: number, column: number): Bed {
	const room = Math.max(1, Math.floor((column - BED_MARGIN) / SQUARE_MIN));
	const count = Math.min(steps, room);
	const first = Math.max(0, Math.min(steps - count, at - count + 2));
	const square = Math.min(SQUARE_MAX, Math.floor((column - BED_MARGIN) / Math.max(1, count)));
	return { first, count, square, earlier: first, later: steps - first - count };
}
