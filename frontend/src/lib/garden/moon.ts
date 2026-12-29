/**
 * The moon over the garden by night: the disc of the night sky's drawing, lit as the true moon is on that date and on the
 * side it is lit seen from the north. The plot has it in its own air, clear of every wood; the other views' sky was drawn
 * with a moon, and this one is laid on it, dot for dot.
 *
 * Pure, with no import.
 */

/** Its left, top and width in the sky's drawing, whose own width is 571. */
export const MOON = { left: 185, top: 73, wide: 23, sky: 571 } as const;

/** Its left and top in the plot's drawing, where one of its dots is half of one of the drawing's. */
export const PLOT_MOON = { left: 44, top: 98 } as const;

// How far each line of the disc reaches from its middle, from the middle line up.
const REACH = [11, 10, 10, 10, 10, 9, 9, 8, 7, 6, 4, 0];
// The seas, by their place from the middle: seen where they are lit.
const SEAS = [
	[-4, -4, 3], [-5, -3, 5], [-5, -2, 5], [-5, -1, 5], [-4, 0, 3], [-6, 2, 3], [1, 2, 1], [-6, 3, 3], [0, 3, 3], [-6, 4, 3], [0, 4, 5], [0, 5, 3], [1, 6, 1]
] as const;
const [LIT, SEA, DARK] = ['e2e2d4', '969a9c', '36393f'];

/** Each dot of the moon, its colour with it; `lit` in hundredths. */
export function moonOn(phase: string, lit: number): [number, number, string][] {
	const share = phase === 'new' ? 0 : phase === 'full' ? 1 : Math.min(1, Math.max(0, lit / 100));
	const waning = phase.startsWith('waning') || phase === 'last quarter';
	const dots: [number, number, string][] = [];
	for (let down = -11; down <= 11; down++) {
		const reach = REACH[Math.abs(down)];
		const wide = 2 * reach + 1;
		const bright = Math.round(wide * share);
		for (let along = -reach; along <= reach; along++) {
			// Counted from the side the light comes from: the right while it grows, the left while it wanes.
			const from = waning ? along + reach : reach - along;
			const sea = SEAS.some(([left, line, many]) => line === down && along >= left && along < left + many);
			dots.push([along + 11, down + 11, from < bright ? (sea ? SEA : LIT) : DARK]);
		}
	}
	return dots;
}
