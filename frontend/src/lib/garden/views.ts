/**
 * The garden's page: its four views, what is drawn in each and where. The engine draws each as it is now; what is here
 * besides is the still drawings shown until it has answered, or where it cannot, and the words for what it drew. A place
 * is said, never something that happened.
 *
 * Pure, with no import.
 */

export type ViewId = 'plot' | 'window' | 'below' | 'branch';
export type Sky = 'sky_stars' | 'sky_full';

export interface Thing {
	name: string;
	/** Where it is in the drawing. */
	where: string;
	/** Its left, top, right and bottom, in drawn pixels. */
	box: readonly [number, number, number, number];
	/** It stands before all else: what is on the sill hides the garden behind it. */
	near?: true;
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
/** Its door is empty while the onion is out in its bed. */
const HOUSE: Thing = { name: 'Its little house', where: 'on the sill', box: [42, 64, 77, 110] };
const PLOT: readonly Thing[] = [
	{ name: 'The onion', where: 'at the corner', box: [126, 164, 143, 186] },
	{ name: 'Apple tree', where: 'by the wood', box: [115, 124, 143, 152] },
	{ name: 'Elder', where: 'in the hedge', box: [137, 142, 164, 165] },
	{ name: 'Hazel', where: 'in the hedge', box: [145, 131, 178, 162] },
	{ name: 'Hawthorn', where: 'in the hedge', box: [104, 120, 151, 157] },
	{ name: 'Molehills', where: 'on the lawn', box: [102, 162, 109, 166] },
	{ name: 'Log pile', where: 'left to rot', box: [83, 125, 99, 139] },
	{ name: 'Dung beetle', where: 'on the path', box: [104, 179, 118, 185] }
];

/** Who says the line of the day, when it is asked. */
export const SPEAKS = 'Dung beetle';

export const VIEWS: readonly View[] = [
	{
		id: 'plot',
		label: 'The plot',
		size: [208, 218],
		scale: 4,
		said: 'The whole plot in summer, with the wood behind it.',
		sky: 'sky_stars',
		day: [...PLOT, { name: 'Song thrush', where: 'at its stone', box: [85, 140, 95, 149] }],
		night: [
			...PLOT,
			{ name: 'Hedgehog', where: 'on the lawn', box: [106, 139, 117, 146] },
			{ name: 'Glow-worms', where: 'in the grass', box: [54, 141, 139, 167] }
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

/** What the engine can draw in the plot, in the order it is listed: its name there, on the page, and where it stands. */
const DRAWN: readonly (readonly [string, string, string])[] = [
	['onion', 'The onion', 'at the corner'],
	['Apple tree', 'Apple tree', 'by the wood'],
	['Ginkgo', 'Ginkgo', 'nobody planted it'],
	['Elder', 'Elder', 'in the hedge'],
	['Hazel', 'Hazel', 'in the hedge'],
	['Hawthorn', 'Hawthorn', 'in the hedge'],
	['Blackthorn', 'Blackthorn', 'in the hedge'],
	['Holly', 'Holly', 'in the hedge'],
	['Molehills', 'Molehills', 'on the lawn'],
	['Log pile', 'Log pile', 'left to rot'],
	['Song thrush', 'Song thrush', 'at its stone'],
	['Beetle', 'Dung beetle', 'on the path'],
	['Beetle waits', 'Dung beetle', 'waiting on the path'],
	['Beetle on its ball', 'Dung beetle', 'on its ball, under the stars'],
	['Beetle below', 'Dung beetle', 'under its heap of earth'],
	['Hedgehog', 'Hedgehog', 'on the lawn'],
	['Glow-worm', 'Glow-worms', 'in the grass'],
	['Mushrooms', 'Mushrooms', 'come up with the rain'],
	['Seedling', 'Young tree', 'nobody planted it'],
	['Mining bees', 'Mining bees', 'their holes in the lawn'],
	['Snowdrops', 'Snowdrops', 'under the hedge'],
	['Primroses', 'Primroses', 'under the hedge'],
	['Daisies', 'Daisies', 'in the lawn'],
	['Dandelions', 'Dandelions', 'in the lawn'],
	['White deadnettle', 'White deadnettle', 'under the hedge'],
	["Viper's bugloss", "Viper's bugloss", 'at the edge of the lawn'],
	['Oxeye daisies', 'Oxeye daisies', 'in the long grass'],
	['Clover', 'Clover', 'in the lawn'],
	['Selfheal', 'Selfheal', 'in the lawn'],
	['Knapweed', 'Knapweed', 'in the long grass'],
	['Foxglove', 'Foxgloves', 'in the half shade']
];

/** The same for the garden cut open; several names there say where, too. */
const CUT: readonly (readonly [string, string, string])[] = [
	['onion', 'The onion', 'in its square'],
	['Apple tree', 'Apple tree', 'by the hedge'],
	['Hazel', 'Hazel', 'at the far end'],
	['Knapweed', 'Knapweed', 'by the fence'],
	['Earthworm', 'Earthworm', 'in its burrow'],
	['Earthworm deep', 'Earthworm', 'at the bottom'],
	['Earthworm out', 'Earthworm', 'at the surface'],
	['Black garden ants', 'Black garden ants', 'in their rooms'],
	['Ants deep', 'Black garden ants', 'in the deep rooms'],
	['Young queen', 'Young queen ant', 'shut in alone'],
	['Mining bees', 'Mining bees', 'in their cells'],
	['Beetle below', 'Dung beetle', 'shut in with its ball'],
	['Hedgehog in winter', 'Hedgehog', 'in its winter sleep'],
	['Hedgehog out', 'Hedgehog', 'on the lawn'],
	['Blackbird on the lawn', 'Blackbird', 'by the leaf pile'],
	['Blackbird in the hedge', 'Blackbird', 'in the hedge'],
	['Crow on the lawn', 'Crow', 'on the lawn'],
	['Crow on the fence', 'Crow', 'on the fence'],
	['Song thrush', 'Song thrush', 'at its stone'],
	['Mushrooms', 'Mushrooms', 'by the leaf pile'],
	['Windfalls', 'Apples', 'in the grass'],
	['Snowdrops', 'Snowdrops', 'under the tree'],
	['Primroses', 'Primroses', 'under the tree'],
	['Daisies', 'Daisies', 'in the lawn'],
	['Dandelions', 'Dandelions', 'in the lawn'],
	['Clover', 'Clover', 'in the lawn']
];

/** Through the window everything is far: a name, and where it is. */
const GLASS: readonly (readonly [string, string, string])[] = [
	['onion', 'The onion', 'in its bed'],
	['Apple tree', 'Apple tree', 'by the wood'],
	['Ginkgo', 'Ginkgo', 'nobody planted it'],
	...['Elder', 'Hazel', 'Hawthorn', 'Blackthorn', 'Holly'].map((name) => [name, name, 'in the hedge'] as const),
	['Blackbird', 'Blackbird', 'on the lawn'],
	['Crow', 'Crow', 'on the lawn'],
	['Hedgehog', 'Hedgehog', 'on the lawn'],
	['Glow-worms', 'Glow-worms', 'in the grass'],
	...['Snowdrops', 'Primroses', 'Daisies', 'Dandelions', 'White deadnettle', "Viper's bugloss", 'Oxeye daisies', 'Clover', 'Selfheal', 'Knapweed', 'Foxglove'].map(
		(name) => [name, name, 'in flower'] as const
	)
];

/** The apple tree alone, as the engine draws it: larger than the still one, and shown in smaller dots. */
export const TREE: Pick<View, 'size' | 'scale'> = { size: [228, 190], scale: 3 };

/** What stands in a view as it is drawn now: only what the engine says it drew, and in the room what is on the sill. */
export const thingsDrawn = (boxes: Readonly<Record<string, readonly [number, number, number, number]>>, id: ViewId = 'plot'): Thing[] => [
	...(id === 'window' ? [HOUSE, ...SILL.slice(1, 3)].map((one) => ({ ...one, near: true as const })) : []),
	...(id === 'below' ? CUT : id === 'window' ? GLASS : DRAWN).flatMap(([key, name, where]) => (boxes[key] ? [{ name, where, box: boxes[key] }] : []))
];

/** A drawing's file: the night has its own. */
export const drawingSource = (drawing: string, night: boolean): string =>
	`/garden/views/${night ? 'night' : 'day'}/${drawing}.png`;

/** What a page keeps beside the drawing, up and down: air under it, the beetle's words under the plot, a window's title over it. */
const WORDS = 84;
const VOICE = 48;
const TITLE = 166;

/**
 * Screen pixels for a drawn one in `room`, never more than the view asks, or a quarter more on a page so `tall` that it
 * holds all the drawing: whole on the screen's own dots, so no drawn pixel is wider than its neighbour, and never under
 * one. A drawing wider than its room is cut on both sides. The plot is seen whole: where the page is low it is smaller, and
 * the tops of its trees stay in the window.
 */
export function scaleIn(view: View, room: number, dots = 1, tall = 0): number {
	const dense = dots > 0 ? dots : 1;
	const free = tall - WORDS - (view.id === 'window' ? TITLE : 0);
	const larger = Math.min(view.scale * 1.25, free / view.size[1]);
	const whole = view.id === 'plot' && tall > 0 ? Math.max(2, (tall - VOICE) / view.size[1]) : Infinity;
	const most = Math.floor(Math.min(Math.max(view.scale, larger), whole) * dense + 1e-9);
	return Math.max(1, Math.min(most, Math.floor((room * dense) / view.size[0])) / dense);
}

/** The least the one who speaks is across for a pointer, in drawn pixels: the beetle is six high. */
const LEAST = 12;

/** What stands at a drawn pixel: the smallest, since a tree is behind the bird on it. */
export function thingAt(things: readonly Thing[], x: number, y: number): Thing | null {
	const size = ({ box }: Thing) => (box[2] - box[0]) * (box[3] - box[1]);
	const within = (name: string, at: number, from: number, to: number) => {
		const more = name === SPEAKS ? Math.max(0, (LEAST - (to - from)) / 2) : 0;
		return at >= from - more && at < to + more;
	};
	const there = things.filter(({ name, box }) => within(name, x, box[0], box[2]) && within(name, y, box[1], box[3]));
	return there.length ? there.reduce((least, one) => (!least.near && (one.near || size(one) < size(least)) ? one : least)) : null;
}
