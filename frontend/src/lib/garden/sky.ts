/**
 * The night's sky of the garden's page, in dots: its blue goes into the page's ground by a few tones, each thinning out into
 * the next, along a soft arc that is higher over the garden than at the sides, and never quite even.
 *
 * Pure, with no import.
 */

export interface Sky {
	/** Red, green and blue. */
	ink: readonly [number, number, number];
	/** How strong each tone is, of 255, from the top down. */
	tones: readonly number[];
	/** Where the last dot is over the garden and at the far side, and how long the sky takes to go, in screen pixels. */
	crown: number;
	side: number;
	fade: number;
	/** How uneven its end is, in shares of that. */
	drift: number;
}

export const NIGHT: Sky = { ink: [34, 39, 54], tones: [200, 130, 65], crown: 430, side: 540, fade: 400, drift: 0.3 };

/** Where the arc is highest, across the page: clear of the words at its left. */
const MIDDLE = 0.6;

// The order in which the dots of a square of eight go.
const ORDER = [0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30, 54, 22, 3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25, 15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21];

/** The same number between 0 and 1 for the same place, each time. */
function chance(x: number, y: number): number {
	let held = Math.imul(x + 1, 374761393) ^ Math.imul(y + 1, 668265263);
	held = Math.imul(held ^ (held >>> 13), 1274126177);
	return ((held ^ (held >>> 16)) >>> 0) / 4294967296;
}

/** Chance made smooth over `size` dots: where the sky holds a little longer, and where it goes a little sooner. */
function drift(x: number, y: number, size: number): number {
	const [left, top] = [Math.floor(x / size), Math.floor(y / size)];
	const soft = (at: number) => at * at * (3 - 2 * at);
	const [along, down] = [soft(x / size - left), soft(y / size - top)];
	const row = (line: number) => chance(left, line) * (1 - along) + chance(left + 1, line) * along;
	return row(top) * (1 - down) + row(top + 1) * down;
}

/** How strong each dot is, row by row, for a sheet `wide` by `tall` dots of `scale` screen pixels. */
export function skyDots(sky: Sky, wide: number, tall: number, scale: number): Uint8Array {
	const out = new Uint8Array(wide * tall);
	const tones = [...sky.tones, 0];
	const middle = wide * MIDDLE;
	for (let x = 0; x < wide; x++) {
		const away = (x - middle) / middle;
		const end = (sky.crown + (sky.side - sky.crown) * Math.min(1, away * away)) / scale;
		const fade = sky.fade / scale;
		for (let y = 0; y < tall; y++) {
			const uneven = ((drift(x, y * 2, 70) - 0.5) + (drift(x + 500, y * 2, 23) - 0.5) * 0.4) * sky.drift;
			const gone = (y - (end - fade)) / fade;
			const at = Math.max(0, Math.min(1, gone + uneven * Math.min(1, Math.max(0, gone * 4)))) * (tones.length - 1);
			const tone = Math.min(tones.length - 2, Math.floor(at));
			const turn = 0.7 * ((ORDER[(y % 8) * 8 + (x % 8)] + 0.5) / 64) + 0.3 * chance(x, y);
			out[y * wide + x] = tones[tone + (at - tone > turn ? 1 : 0)];
		}
	}
	return out;
}
