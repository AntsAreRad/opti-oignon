/**
 * The living ground of the plot's drawing: which of its pixels are grass, gravel or bare earth, what the garden's state
 * makes of their colours, and where a bird stands. The drawing itself is never redrawn: a pixel is changed only where the
 * ground lies open, so a tree, a stone or the onion is always as it was drawn.
 *
 * Pure, with no import.
 */

/** The garden now, as `/api/garden/life` gives it: one number a square, 32 across from the west, 24 deep from the front. */
export interface GardenLife {
	/** Each nest with workers: its square, how many, how many are out, how many of those on the trail to the elder. */
	ants: readonly (readonly [number, number, number, number])[];
	aphids: number;
	ladybirds: number;
	elder: number;
	/** Apples in the tree, apples in the grass. */
	apples: readonly [number, number];
	/** Beakfuls of the elder's berries. */
	berries: number;
	/** How open the apple's blossom is, in hundredths, and whether bees are at it now. */
	blossom: number;
	bees: boolean;
	/** Each ginkgo that came: its square, its age in days, its height in centimetres, its leaf in hundredths. */
	ginkgos: readonly (readonly [number, number, number, number])[];
	/** The share of their full leaf the elder, the hazel and the apple tree have, in hundredths. */
	leaves: readonly [number, number, number];
	/** The squares where a queen is digging. */
	queens: readonly number[];
	birds: readonly (readonly [number, number, number, number, number])[];
	/** Each patch of a flower that sows itself: how much of it is open, how much of its place it fills, in hundredths. */
	flowers: readonly { name: string; square: number; open: number; size: number }[];
	/** Who is at a patch now: honeybees, bumblebees, mining bees, hoverflies. */
	visitors: readonly { name: string; square: number; by: readonly number[] }[];
	/** The bumblebees' nest: its square and its workers; the mining bees' bank: its square and how many dig there. */
	nest: readonly [number, number, number, number];
	/** Each troop of mushrooms: its square, 0 on the logs or 1 in the leaves, how many caps, how grown in hundredths. */
	mushrooms: readonly (readonly [number, number, number, number])[];
	/** The hedgehog's square or -1, how many young are behind her, and whether she sleeps the winter. */
	hedgehog: readonly [number, number, number];
	/** Whether the song thrush is at its stone. */
	thrush: boolean;
	/** How many glow-worms are lit. */
	glowing: number;
	/** The onion: at rest, in leaf, filling, drying or asleep, from 0; its whole leaves, its bulb in hundredths; no flowers, a stem, or open. */
	onion: readonly [number, number, number, number];
	/** The young trees nobody planted: what each is, its height in millimetres. */
	saplings: readonly { name: string; square: number; tall: number }[];
	events: readonly GardenEvent[];
	green: readonly number[];
	moss: readonly number[];
	pond: readonly number[];
	snow: readonly number[];
	wet: readonly number[];
	plot: { wide: number; beds: readonly number[]; onion: number };
	picture: GardenPicture;
	below: GardenBelow;
	/** What the room's window shows, without its frame; the apple tree alone. */
	window: GardenDrawing;
	tree: GardenDrawing;
}
/** An image, and a box for each thing in it by name. */
export interface GardenDrawing {
	image: string;
	things: Readonly<Record<string, readonly [number, number, number, number]>>;
}
/** The garden cut open as it is now, and what the earth is like. */
export interface GardenBelow extends GardenDrawing {
	/** Tenths of a degree at 2, 10 and 30 centimetres. */
	warm: readonly [number, number, number];
	/** The water of each layer, to 10, 40 and 100 centimetres: 0 dry to a plant, 100 when it has drained. */
	wet: readonly [number, number, number];
	/** Earthworms to a square metre. */
	worms: number;
	/** The largest nest of ants: its workers and its young; empty when there is none. */
	nest: readonly number[];
}
/** The plot as the engine draws it now: the image, its open ground as `3t2.`, a box for each thing by name, and whether it is
 * seen from its other corner, its east at the left. */
export interface GardenPicture {
	image: string;
	open: string;
	things: Readonly<Record<string, readonly [number, number, number, number]>>;
	turned: boolean;
}
export interface GardenEvent {
	minute: number;
	who: string;
	bird: number | null;
	deed: string;
	square: number;
}

export const WIDE = 208;
export const HIGH = 218;
/** The row of the plot's front left corner; the crowns of the wood have the rows above. */
const CORNER = 156;

// Every pixel of the drawing, from its top left: t grass, p gravel, b the onion's earth, a dot for all else; a number says how many.
const OPEN = [
	'.27332t2.204t4.15t3.186t2.17t4.185t.8t.9t5.184t.18t11.170t10.3t.12t12.t.t.164t16.8t.2t14.t2.162t19.3t.4t.t14.t.161t24.',
	'7t16.161t20.3t.7t17.156t23.5t20.t4.2t.150t23.8t20.t.t.t.2t2.2t.142t26.8t20.2t.2t10.137t28.9t17.t.2t.4t6.t2.136t29.8t11',
	'.t3.t2.t.6t.t.t.t3.134t32.7t10.t.t.t.9t.2t.2t4.3t2.125t3.2t31.5t13.3t.7t.2t.2t.2t.t2.3t3.122t4.2t31.6t12.16t.5t3.3t3.t',
	'.118t7.2t11.t17.8t4.t6.14t.7t3.3t4.119pt6.t11.3t12.t4.6t4.2t8.4t2.t.7t.3t.2t.3t4.115p6.t4.t5.t.t.t42.t2.t.11t.t.8t2.11',
	'3p7.2p2t2.2t4.6t.t14.2t26.13t.t.4t.2t.t.115p6.2p3t6.5t.2t17.2t23.5t.t.3t.8t.t3.111t.6p3.2p6t4.5t2.2t26.5t9.21t.t.t.119',
	'p3.p8t8.2t.t5.t18.7t9.5t2.15t2.109t.11p.2p10t7.5t3.2t16.9t8.5t2.3t3.8t.t.2t.t.2t.5t.106t.4p.p9t5.3t.2t.2t17.9t10.2t2.5',
	't2.11t.t2.t.3t.5t.t.t.t.99t.6p10t3.5t3.2t17.7t11.2t9.13t2.2t.t.t.6t2.t.t.t.96t.7p11t.5t2.2t20.4t12.2t10.3t2.9t.t.t.t.7',
	't.t2.2t.95t.8p.p11t7.2t18.6t11.2t9.5t.5t.t.4t3.t.3t.t.t4.96t3.10p.p8.2t5.t35.4t16.t.t.8t2.t.4t.t5.4t2.91t.7t.3p.p6.3p2',
	't3.t8.t3.t14.3t24.t.11t3.2t.3t14.93t.10p6.3p3.2t6.t.5t13.5t23.12t2.t.6t6.t.t7.91t.11p.p.4p6t6.3t.4t11.7t22.5t.3t.t2.3t',
	'.5t.t5.t.t.t6.100t.3p.3p8t4.7t6.t6.t.2t.t27.5t.t2.t2.4t.4t2.2t.t.t5.t.100t.6p10t2.5t.2t5.2t36.9t2.7t.5t2.t2.2t4.t.2t.9',
	'4t.10p2.p9t6.2t4.2t36.10t.t.t.t.8t.2t.3t2.t.113p11t3.2t3.t2.2t34.5t6.t.2t.6t.4t4.4t3.100t.12p12t2.2t.2t.2t34.6t6.17t3.',
	'2t.109t.8p.2p3.2p5t2.3t2.2t32.6t7.18t.112t2.7t.3p3.2p5.5t2.t32.7t11.10t2.t4.124p.3p.p.2p.p.2t2.t32.8t9.9t3.3t.118t.6t.',
	'7p2.p2.2p.2t31.9t14.5t2.122t.7t.5p2.p2.3p3t30.11t15.t4.136p.p.2p.p6t27.13t13.3t.128t.12p5.2p5t25.13t13.143tp6.2p7t23.1',
	'3t8.t4.142t4p4.2p9t14.2t5.13t7.3t.145t5p2.2p11t3.4t5.t6.13t7.149t7.2p13.7t3.t6.13t7.148t3.t.t2.2p2.p.p4.2p2.8t2.t7.11t',
	'6.153t.t3.2t.p.p.p2.4p.9t.t6b.11t4.158t2.3t.3p.p.4p.9t.t4b4.9t3.160t2.8p.p.2p3.p.p2.p.t4b7.7t2.173t.2p13tb10.5b.175t.2',
	'p15tb9.176t.6t2p15tb6.b.183t3p15tb3.186t5p15t.187t3.t3p12.188t3.t.t4p8.193t.2t6p4.199t7.200t6.204t2.4668'
].join('');

/** The open ground, a letter a pixel: of the picture drawn now, or of the page's own drawing. */
export function openGround(runs?: string): string {
	if (runs) return runs.replace(/(\d+)([.tpb])/g, (_, count: string, kind: string) => kind.repeat(Number(count)));
	return OPEN.replace(/([.tpb])(\d+)/g, (_, kind: string, count: string) => kind.repeat(Number(count)));
}

/** The plot's square under a pixel: ten pixels to the metre, seen from the front corner. */
export function squareAt(x: number, y: number, back = false): number | null {
	const across = ((back ? WIDE - 1 - x : x) + 0.5 - 35) / 10;
	const down = (y + 0.5 - CORNER) / 5;
	const [east, deep] = [Math.floor((across + down) * 2), Math.floor((across - down) * 2)];
	return east < 0 || deep < 0 || east >= 32 || deep >= 24 ? null : deep * 32 + (back ? 31 - east : east);
}

/** The pixel at the middle of a square. */
export function pixelOf(square: number, back = false): [number, number] {
	const east = ((back ? 31 - (square % 32) : square % 32) + 0.5) / 4;
	const deep = (Math.floor(square / 32) + 0.5) / 4;
	const x = Math.floor(35 + 10 * (east + deep));
	return [back ? WIDE - 1 - x : x, Math.floor(CORNER + 5 * (east - deep))];
}

// Each colour of the open ground, by day and by night, and what it turns to.
const ASLEEP: Record<string, string> = {
	'465e45': '6d5c42', '5c704a': '8a7650', '7b8e55': 'ab985e', a9a862: 'c6b479',
	'142626': '221f20', '2b4642': '3a3a34', '3e5e52': '524e40'
};
const WET: Record<string, string> = {
	b2a386: '968871', '8a7c66': '6f6353', ddd0a8: 'b9ad8c', '553d2f': '3d2a24', '6f5641': '553d2f', a57a52: '7d5a40',
	'6a787e': '525f66', '36485a': '2c3a49', '8b979b': '76838a', '2a1c22': '1d1318', '34283a': '241b28', '56443c': '423330'
};
const MOSS: Record<string, string> = { '7b8e55': '6c8748', '2b4642': '274a3c' };
const POND = ['9fb0ad', '4a5d6b'];
const SNOW = ['f4efe2', '8b979b'];

/** A pixel's own number, 0 to 99: the same at every look, so a lawn browns by patches and never flickers. */
export const grain = (x: number, y: number): number => ((Math.imul(x + 7, 73856093) ^ Math.imul(y + 3, 19349663)) >>> 7) % 100;

/** What the garden makes of one open pixel, `colour` being the drawing's; the same colour when it changes nothing. */
export function turned(kind: string, colour: string, square: number, chance: number, life: GardenLife, night: boolean): string {
	const cell = kind === 'b' ? life.plot.beds[life.plot.onion] : square;
	const at = night ? 1 : 0;
	// A tenth of a millimetre is one: snow shows from two centimetres' worth of it, whole at five times that.
	if (life.snow[cell] * 2 > chance + 14) return SNOW[at];
	if (life.pond[cell] > 14 + chance) return POND[at];
	if (kind !== 't') return life.wet[cell] - 55 > chance * 0.45 ? (WET[colour] ?? colour) : colour;
	if (life.moss[cell] * 0.7 > chance) return MOSS[colour] ?? colour;
	return 95 - life.green[cell] * 1.05 > chance ? (ASLEEP[colour] ?? colour) : colour;
}

// Birds as the drawings have them, looking left: k black, h its light, b bill, w a light eye, l legs.
const BLACKBIRD = ['.kk.....', 'bkkk....', '..kkkkkk', '..kkkkk.', '...l.l..'];
const HEN = ['.mm.....', 'nmmm....', '..mmmmmm', '..nmmmm.', '...l.l..'];
const CROW = ['..kkk......', 'kkkhkk.....', '...kkkkkk..', '...khhkkkkk', '...kkkkkkkk', '....kkkk...', '.....l.l...'];
const INK: Record<string, readonly [string, string]> = {
	k: ['2b2530', '05090b'], h: ['5a5468', '36485a'], b: ['d99a3c', '6f5641'], m: ['5f4636', '2a1c22'], n: ['8c6f55', '56443c'], l: ['6f5641', '2a1c22']
};

/** One bird's pixels, standing on a square, turned to the right on every other quarter of an hour. */
export function birdOn(who: number, square: number, right: boolean, night: boolean, back = false): [number, number, string][] {
	const rows = who >= 2 ? CROW : who === 1 ? HEN : BLACKBIRD;
	const [x, y] = pixelOf(square, back);
	const wide = rows[0].length;
	const out: [number, number, string][] = [];
	rows.forEach((row, down) =>
		[...row].forEach((ink, along) => {
			if (ink !== '.') out.push([x - (wide >> 1) + (right ? wide - 1 - along : along), y - rows.length + 1 + down, INK[ink][night ? 1 : 0]]);
		})
	);
	return out;
}

const ANT = ['2b2530', '05090b'];
const EARTH = [['8a7c66', '6f6353'], ['36485a', '2c3a49']];

/**
 * The ants' pixels: a small heap of earth where an old nest is, a row of ants from it to the elder while they keep a trail,
 * and a queen wherever one digs. A young nest shows nothing yet.
 */
export function antsOn(life: GardenLife, night: boolean): [number, number, string][] {
	const at = night ? 1 : 0;
	const back = life.picture?.turned ?? false;
	const out: [number, number, string][] = [];
	for (const [square, workers, , trail] of life.ants) {
		const [x, y] = pixelOf(square, back);
		if (workers >= 300) {
			for (const [across, down, ink] of [[-1, 0, 1], [0, 0, 1], [1, 0, 1], [0, -1, 0]]) out.push([x + across, y + down, EARTH[at][ink]]);
		}
		if (trail < 20) continue;
		const [toX, toY] = pixelOf(life.elder, back);
		const steps = Math.max(Math.abs(toX - x), Math.abs(toY - y));
		// One pixel in five on a thin trail, one in two on a full one.
		const every = trail > 200 ? 2 : trail > 80 ? 3 : 5;
		for (let step = 3; step < steps; step += every) {
			out.push([Math.round(x + ((toX - x) * step) / steps), Math.round(y + ((toY - y) * step) / steps), ANT[at]]);
		}
	}
	for (const square of life.queens) {
		const [x, y] = pixelOf(square, back);
		out.push([x, y, ANT[at]], [x + 1, y, ANT[at]]);
	}
	return out;
}

const clock = (minute: number) => `${String(Math.floor(minute / 60)).padStart(2, '0')}:${String(minute % 60).padStart(2, '0')}`;
const SMALL: Record<string, string> = {
	landed: 'A queen ant came down and began to dig.',
	'killed a queen': 'A queen ant dug too near an old nest, and its workers killed her.',
	'gave up': 'A queen ant stopped digging and went.',
	'closed her chamber': 'A queen ant closed her chamber over her.',
	'died out': 'A nest of ants has died out.',
	fell: 'Hardly an aphid is left on the elder.',
	mowed: 'The lawn was cut.',
	scythed: 'The long grass was cut.',
	'lost blossom to the frost': 'The night was cold enough to take some of the apple blossom.',
	'set its apples': 'The last petals are down, and the apple tree has set its fruit.',
	'came up': 'A seedling nobody planted has come up: a ginkgo.',
	nested: 'A bumblebee queen has found a hole for her nest.',
	'sprang up': 'Mushrooms have come up in the night.',
	'went to sleep': 'The hedgehog has gone to sleep for the winter.',
	woke: 'The hedgehog is awake: its winter is over.',
	'set hardly an apple': 'The last petals are down, and hardly an apple has set.'
};
/** The same deeds of the onion's. */
const ONIONS: Record<string, string> = {
	woke: 'The onion is awake, and grows again.',
	'went to sleep': 'The onion has gone to sleep for the winter.',
	'put up a stem': 'The onion is putting up a stem: it will flower this year.',
	opened: 'The onion is in flower.',
	'laid down its leaves': 'The onion has laid down its leaves.'
};
/** What opens in the plot and its hedge, the day it does; the other plants of the year are beyond the fence, and unsaid. */
const OPENED: Record<string, string> = {
	'hazel flower': 'The hazel has let down its catkins.',
	'elder leaf': 'The elder has opened its first leaves.',
	'hazel leaf': 'The hazel is coming into leaf.',
	'apple leaf': 'The buds of the apple tree are breaking.',
	'blackthorn flower': 'The blackthorn is in flower, before its leaves.',
	'apple flower': 'The apple tree has opened its first flowers.',
	'hawthorn flower': 'The hawthorn is in flower.',
	'elder flower': 'The elder is in flower.',
	'elder ripe': 'The first berries of the elder are ripe.',
	snowdrops: 'The first snowdrops are open.',
	primroses: 'The first primroses are open.',
	daisies: 'The daisies are opening in the lawn.',
	dandelions: 'The first dandelions are open.',
	'white deadnettle': 'The white deadnettle is in flower.',
	"viper's bugloss": "The viper's bugloss is in flower.",
	'oxeye daisies': 'The oxeye daisies are in flower.',
	clover: 'The clover is in flower.',
	selfheal: 'The selfheal is in flower.',
	knapweed: 'The knapweed is in flower.',
	foxgloves: 'The foxgloves are in flower.'
};
const NAMES: Record<string, string> = {
	blackbird: 'A blackbird',
	crow: 'A crow',
	hedgehog: 'The hedgehog',
	'hedgehog and young': 'The hedgehog and her young',
	'song thrush': 'The song thrush'
};

/** The day so far, the latest first: what happened in it, and nothing that did not. */
export function told(events: readonly GardenEvent[], most = 5): string[] {
	const lines: string[] = [];
	for (let at = events.length - 1; at >= 0 && lines.length < most; at--) {
		const { minute, who, deed, bird } = events[at];
		if (deed === 'flew') {
			// Every nest flies at the same hour.
			while (at > 0 && events[at - 1].deed === deed) at--;
			lines.push(`${clock(minute)} The winged ants flew.`);
			continue;
		}
		if (deed === 'opened' && who !== 'onion' && !OPENED[who]) continue;
		const small = who === 'onion' ? ONIONS[deed] : deed === 'opened' ? OPENED[who] : who === 'seedling' ? 'A young tree nobody planted has come up.' : SMALL[deed];
		if (small) {
			// Those on the logs and those in the leaves come up in one night.
			while (deed === 'sprang up' && at > 0 && events[at - 1].deed === deed) at--;
			lines.push(minute === 0 ? small : `${clock(minute)} ${small}`);
			continue;
		}
		const name = NAMES[who];
		if (!name) continue;
		if (deed === 'pecked an apple' || deed === 'ate berries') {
			// It comes back to them: one line for the lot.
			while (at > 0 && events[at - 1].deed === deed && events[at - 1].bird === bird) at--;
			lines.push(`${clock(events[at].minute)} ${name} ${deed === 'ate berries' ? "ate of the elder's berries" : 'pecked at a fallen apple'}.`);
		} else if (deed === 'took a worm') {
			// A run of worms by the same bird is one line.
			let worms = 1;
			while (at > 0 && events[at - 1].deed === deed && events[at - 1].who === who && events[at - 1].bird === bird) {
				at--;
				worms++;
			}
			lines.push(`${clock(events[at].minute)} ${name} took ${worms === 1 ? 'a worm' : `${worms} worms`}.`);
		} else if (deed === 'broke a snail') {
			let snails = 1;
			while (at > 0 && events[at - 1].deed === deed) {
				at--;
				snails++;
			}
			lines.push(`${clock(events[at].minute)} ${name} broke ${snails === 1 ? 'a snail' : `${snails} snails`} on its stone.`);
		} else if (deed === 'took a queen') lines.push(`${clock(minute)} ${name} took a queen ant.`);
		else if (deed === 'came') lines.push(`${clock(minute)} ${name} ${bird === null ? (who === 'song thrush' ? 'came to its stone' : 'came through the hedge') : 'came down'}.`);
		else if (deed === 'sheltered') lines.push(`${clock(minute)} ${name} went into the hedge, out of the rain.`);
		else if (deed === 'fled') lines.push(`${clock(minute)} ${name} flew into the hedge: a crow was near.`);
		else if (deed === 'took the place') lines.push(`A new ${who} has taken the place of the old one.`);
		else if (deed === 'died') lines.push(`One of the ${who}s did not live through the night.`);
	}
	return lines;
}

/** Where the birds are now, in words; nothing when they are all away. */
export function birdsNow(life: GardenLife): string[] {
	const out: string[] = [];
	life.birds.forEach(([, place], who) => {
		if (place >= 0) out.push(`A ${who >= 2 ? 'crow' : 'blackbird'} is on the lawn.`);
		else if (place === -1) out.push(`A ${who >= 2 ? 'crow' : 'blackbird'} is in the hedge.`);
	});
	return [...new Set(out)];
}

/** What the trees bear now, in words; nothing in the months they bear nothing. */
export function treesNow(life: GardenLife): string[] {
	const out: string[] = [];
	if (life.blossom > 0) out.push(life.bees ? 'The apple tree is in flower, and bees are at it.' : 'The apple tree is in flower.');
	const [up, down] = life.apples;
	if (down > 0) out.push(up > 0 ? 'Apples are coming down into the long grass.' : 'The last apples lie in the long grass.');
	if (life.berries > 0) out.push('There are berries on the elder.');
	return out;
}

/** What the onion is at now; it has as many leaves as it says, and never dies. */
export function onionNow(life: GardenLife): string {
	const [phase, leaves, , flowers] = life.onion;
	if (phase === 0) return 'The onion is at rest, its leaves gone.';
	if (phase === 3) return "The onion's leaves are down and drying.";
	if (phase === 4) return 'The onion is asleep for the winter.';
	if (flowers === 2) return 'The onion is in flower.';
	if (flowers === 1) return 'The onion has a stem up, and a bud on it.';
	if (phase === 2) return 'The onion is filling its bulb.';
	return leaves < 1 ? 'The onion is putting out its first leaf.' : `The onion has ${leaves === 1 ? 'one leaf' : `${['two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][leaves - 2]} leaves`}.`;
}

/** What the small ones are at now; a number is the garden's own, rounded. */
export function smallNow(life: GardenLife): string[] {
	const out: string[] = [];
	const [above, trail] = [life.ants.reduce((held, nest) => held + nest[2], 0), life.ants.reduce((held, nest) => held + nest[3], 0)];
	if (life.ants.length) out.push(above === 0 ? 'The ants are in their nests.' : trail >= 20 ? 'The ants have a trail to the elder.' : 'The ants are out.');
	if (life.aphids >= 50) out.push(`About ${life.aphids >= 1000 ? Math.round(life.aphids / 1000) * 1000 : Math.round(life.aphids / 50) * 50} aphids are on the elder.`);
	if (life.aphids >= 50 && life.ladybirds > 0) out.push(life.ladybirds === 1 ? 'A ladybird is after them.' : `${life.ladybirds} ladybirds are after them.`);
	return out;
}

const LAYERS: Record<string, string> = {
	'0': 'on top',
	'1': 'further down',
	'2': 'at the bottom',
	'01': 'down to forty centimetres',
	'12': 'below ten centimetres',
	'012': 'all the way down'
};

/** What the earth is like now, and who is in it; a number is the garden's own, rounded. */
export function belowNow({ warm, wet, worms, nest }: GardenBelow): string[] {
	const how = wet.map((water) => (water < 15 ? 'dry' : water < 50 ? 'half dry' : water <= 112 ? 'moist' : 'soaked'));
	const runs: { word: string; at: string }[] = [];
	how.forEach((word, n) => (runs.length && runs[runs.length - 1].word === word ? (runs[runs.length - 1].at += n) : runs.push({ word, at: `${n}` })));
	const degrees = Math.round(warm[1] / 10);
	const out = [
		`The earth is ${listed(runs.map(({ word, at }) => `${word} ${LAYERS[at]}`))}.`,
		`It is ${degrees < 0 ? '\u2212' : ''}${Math.abs(degrees)}\u00b0 at ten centimetres.`
	];
	const frost = warm.filter((tenths) => tenths < 0).length;
	if (warm[0] < 0) out.push(`The frost goes ${['down to two', 'down to ten', 'below thirty'][frost - 1]} centimetres.`);
	if (worms > 0) out.push(worms === 1 ? 'An earthworm lives under each square metre.' : `${worms} earthworms live under each square metre.`);
	const [ants, young] = nest.map((many) => (many >= 200 ? Math.round(many / 100) * 100 : many));
	if (ants > 0) out.push(`The largest nest has ${ants === 1 ? 'one ant' : `about ${ants} ants`}${young > 0 ? ` and ${young} young` : ''}.`);
	return out;
}

const COUNTED = ['no', 'one', 'two', 'three', 'four', 'five'];
const listed = (names: readonly string[]): string => (names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);
const capital = (words: string) => words.charAt(0).toUpperCase() + words.slice(1);

/** What is in flower among the plants that sow themselves, the most first, and who is at it. */
export function flowersNow(life: GardenLife): string[] {
	const out: string[] = [];
	const much = new Map<string, number>();
	for (const { name, open } of life.flowers) if (open >= 15) much.set(name, (much.get(name) ?? 0) + open);
	const names = [...much].sort((a, b) => b[1] - a[1]).map(([name]) => name);
	if (names.length) out.push(`In flower: ${listed(names)}.`);
	const who = [['a honeybee', 'honeybees'], ['a bumblebee', 'bumblebees'], ['a mining bee', 'mining bees'], ['a hoverfly', 'hoverflies']].flatMap(([one, many], n) => {
		// Where most of a kind are, and how many are there.
		const at = new Map<string, number>();
		for (const { name, by } of life.visitors) if (by[n] > 0) at.set(name, (at.get(name) ?? 0) + by[n]);
		const most = [...at].sort((a, b) => b[1] - a[1])[0];
		return most ? [`${most[1] === 1 ? one : many} at the ${most[0]}`] : [];
	});
	if (who.length) out.push(`${capital(listed(who))}.`);
	return out;
}

/** The mushrooms, the hedgehog, the thrush, the glow-worms and the young trees, when they are there. */
export function wildNow(life: GardenLife): string[] {
	const out: string[] = [];
	const [square, young, asleep] = life.hedgehog;
	if (square >= 0) out.push(young > 0 ? `The hedgehog is out, her ${COUNTED[young]} young behind her.` : 'The hedgehog is out in the grass.');
	else if (asleep) out.push('The hedgehog is asleep for the winter.');
	if (life.thrush) out.push('The song thrush is at its stone.');
	if (life.glowing > 0) out.push(life.glowing === 1 ? 'A glow-worm is lit in the grass.' : `${capital(COUNTED[life.glowing])} glow-worms are lit in the grass.`);
	const where = [...new Set(life.mushrooms.map(([, leaves]) => (leaves ? 'in the leaves' : 'on the logs')))].sort().reverse();
	if (where.length) out.push(`Mushrooms are up ${listed(where)}.`);
	const trees = [...new Set(life.saplings.map(({ name }) => name))].sort();
	if (trees.length) out.push(`${life.saplings.length === 1 ? 'A young tree' : 'Young trees'} nobody planted: ${listed(trees)}.`);
	return out;
}
