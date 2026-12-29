/**
 * The garden's page: its four views, what is drawn in each and where. They are drawings: the garden does not live
 * yet, so a place is said, never something that happened.
 *
 * Pure, with no import.
 */

export type ViewId = 'plot' | 'window' | 'below' | 'branch';
export type Sky = 'sky_crescent' | 'sky_full';

export interface Thing {
	name: string;
	/** Where it is in the drawing. */
	where: string;
	/** Its left, top, right and bottom, in drawn pixels. */
	box: readonly [number, number, number, number];
}

export interface View {
	id: ViewId;
	label: string;
	/** The drawing's width and height, in its own pixels. */
	size: readonly [number, number];
	/** Screen pixels for a drawn one where there is room. */
	scale: number;
	/** What the drawing shows, in one line. */
	said: string;
	sky: Sky | null;
	day: readonly Thing[];
	night: readonly Thing[];
}

const ONION: Thing = { name: 'The onion', where: 'in its square', box: [192, 207, 233, 283] };
const BELOW: readonly Thing[] = [
	ONION,
	{ name: 'Apple tree', where: 'by the hedge', box: [0, 88, 190, 256] },
	{ name: 'Hazel', where: 'at the far end', box: [333, 155, 413, 226] },
	{ name: 'Knapweed', where: 'gone to seed', box: [272, 202, 322, 238] }
];
const UNDER: readonly Thing[] = [
	{ name: 'Black garden ants', where: 'four chambers', box: [108, 257, 184, 362] },
	{ name: 'Hedgehog', where: 'under the leaves', box: [334, 238, 372, 258] },
	{ name: 'Earthworm', where: 'in its burrow', box: [254, 327, 298, 350] }
];
const SILL: readonly Thing[] = [
	{ name: 'The onion', where: 'at its door', box: [51, 78, 69, 104] },
	{ name: 'Lavender', where: 'in its pot', box: [95, 73, 111, 110] },
	{ name: 'Pothos', where: 'over the edge', box: [145, 92, 171, 132] },
	{ name: 'Apple tree', where: 'beyond the glass', box: [115, 47, 156, 96] }
];
const PLOT: readonly Thing[] = [
	{ name: 'The onion', where: 'at the corner', box: [125, 136, 142, 169] },
	{ name: 'Apple tree', where: 'by the wood', box: [116, 94, 140, 122] },
	{ name: 'Oaks', where: 'beyond the hedge', box: [94, 0, 199, 95] },
	{ name: 'Molehills', where: 'on the lawn', box: [62, 111, 94, 131] }
];

export const VIEWS: readonly View[] = [
	{
		id: 'plot',
		label: 'The plot',
		size: [200, 190],
		scale: 4,
		said: 'The whole plot in summer, with the wood behind it.',
		sky: 'sky_crescent',
		day: [
			...PLOT,
			{ name: 'Song thrush', where: 'at its stone', box: [76, 107, 88, 119] },
			{ name: 'Oxeye daisies', where: 'under the apple tree', box: [103, 111, 115, 122] },
			{ name: 'Dung beetle', where: 'on the path', box: [104, 149, 119, 159] }
		],
		night: [
			...PLOT,
			{ name: 'Hedgehog', where: 'on the lawn', box: [106, 109, 118, 119] },
			{ name: 'Glow-worm', where: 'in the grass', box: [110, 123, 116, 128] },
			{ name: 'Dung beetle', where: 'on the path', box: [104, 149, 119, 159] }
		]
	},
	{
		id: 'window',
		label: 'The window',
		size: [200, 150],
		scale: 4,
		said: 'The same garden seen from the room, in summer.',
		sky: null,
		day: SILL,
		night: SILL
	},
	{
		id: 'below',
		label: 'Below ground',
		size: [428, 375],
		scale: 2,
		said: 'The garden in winter, cut open to show what lives under it.',
		sky: 'sky_full',
		day: [
			...BELOW,
			{ name: 'Robin', where: 'on the low branch', box: [100, 142, 129, 165] },
			{ name: 'Crow', where: 'on the fence', box: [141, 196, 161, 212] },
			{ name: 'Blackbird', where: 'by the leaf pile', box: [310, 239, 325, 255] },
			...UNDER
		],
		night: [...BELOW, ...UNDER]
	},
	{
		id: 'branch',
		label: 'The low branch',
		size: [62, 54],
		scale: 8,
		said: 'One branch of the apple tree will tell how this PC is doing. The rest of the garden never will.',
		sky: 'sky_full',
		day: [],
		night: []
	}
];

/** What the low branch will say, each with the drawing that says it. */
export const SIGNS = [
	{ drawing: 'branch_lower', name: 'It hangs lower', means: 'Something failed today. It lifts in the night.' },
	{ drawing: 'branch_bare', name: 'It has lost leaves', means: 'The engine failed on several days this week.' },
	{ drawing: 'branch_fleece', name: 'A white fleece', means: 'Everything was stopped, by you.' }
] as const;

/** The view an address names; the plot when it names none. */
export const viewOf = (named: string | null): View => VIEWS.find((one) => one.id === named) ?? VIEWS[0];

export const thingsOf = (view: View, night: boolean): readonly Thing[] => (night ? view.night : view.day);

/** A drawing's file: the night has its own. */
export const drawingSource = (drawing: string, night: boolean): string =>
	`/garden/views/${night ? 'night' : 'day'}/${drawing}.png`;

/** What a page keeps beside the drawing, up and down: the words under it, and a window's title over it. */
const WORDS = 84;
const TITLE = 166;

/**
 * Screen pixels for a drawn one in `room`, never more than the view asks, or a quarter more on a page so `tall` that it
 * holds all the drawing: whole on the screen's own dots, so no drawn pixel is wider than its neighbour, and never under
 * one. A drawing wider than its room is cut on both sides.
 */
export function scaleIn(view: View, room: number, dots = 1, tall = 0): number {
	const dense = dots > 0 ? dots : 1;
	const free = tall - WORDS - (view.id === 'window' ? TITLE : 0);
	const larger = Math.min(view.scale * 1.25, free / view.size[1]);
	const most = Math.floor(Math.max(view.scale, larger) * dense + 1e-9);
	return Math.max(1, Math.min(most, Math.floor((room * dense) / view.size[0])) / dense);
}

/** What stands at a drawn pixel: the smallest, since a tree is behind the bird on it. */
export function thingAt(things: readonly Thing[], x: number, y: number): Thing | null {
	const size = ({ box }: Thing) => (box[2] - box[0]) * (box[3] - box[1]);
	const there = things.filter(({ box }) => x >= box[0] && x < box[2] && y >= box[1] && y < box[3]);
	return there.length ? there.reduce((least, one) => (size(one) < size(least) ? one : least)) : null;
}
