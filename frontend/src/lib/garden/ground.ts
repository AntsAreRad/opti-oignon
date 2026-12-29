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
	/** The squares where a queen is digging. */
	queens: readonly number[];
	birds: readonly (readonly [number, number, number, number, number])[];
	events: readonly GardenEvent[];
	green: readonly number[];
	moss: readonly number[];
	pond: readonly number[];
	snow: readonly number[];
	wet: readonly number[];
	plot: { wide: number; beds: readonly number[]; onion: number };
}
export interface GardenEvent {
	minute: number;
	who: string;
	bird: number | null;
	deed: string;
	square: number;
}

export const WIDE = 200;
export const HIGH = 190;

// Every pixel of the drawing, from its top left: t grass, p gravel, b the onion's earth, a dot for all else; a number says how many.
const OPEN = [
	'.20098t2.188t.593t.18t5.174t.t2.17t5.176t.8t.9t7.193t9.164t5.3t2.3t.12t11.161t6.5t5.8t.2t12.159t6.8t5.3t.4t.t1',
	'3.156t9.8t7.7t14.2t2.151t9.9t6.8t14.t.t4.t.147t8.8t8.3t17.t.t5.2t.146t8.7t7.5t17.3t5.137t.11t7.5t8.7t9.2t.t.2t',
	'.3t5.134t2.12t.t4.6t9.5t7.t.6t.2t.t8.3t.128t.t12.t4.8t4.t3.5t6.8t.3t.t8.3t2.125t6.t10.t4.6t.t2.2t5.2t8.t2.13t5',
	'.3t6.117t3.2t4.t33.2t8.t2.7t.6t4.3t7.114t4.3t.t15.2t19.2t9.t.4t.5t2.t5.3t7.t.110t6.6t.t2.t12.2t16.2t9.t.t.3t.5',
	't.t3.7t6.111t6.6t.t2.2t17.3t8.4t.t7.137p6.t3.6t3.2t17.5t19.7t.4t.123p7.2p2t2.2t3.t3.2t6.t8.7t25.13t.t.2t.2t.10',
	'8p7.2p2t9.2t6.3t8.t.2t.t24.17t2.t.114p2.2p4t3.t5.2t.t.t40.20t2.t.114p2.p6t7.7t.t16.3t19.t6.15t.t3.2t.95t.14p10',
	't3.7t.2t14.5t24.6t2.9t2.t.2t.4t.93t.12p.p9.10t7.t6.7t23.7t.10t2.t.3t.2t.10t.97p11t6.2t7.2t6.t.2t.t7.5t10.2t7.1',
	'4t.12t4.t3.95p12t5.2t5.2t19.7t10.t7.7t.7t2.t.3t.2t.t3.t4.96p.p2.p8t3.t7.2t17.9t18.6t.9t.6t.t3.3t4.85t2.7t.4p9.',
	'p.2t.t4.2t9.t8.9t16.19t2.2t.t.t3.4t3.87t.11p.p6.2p3t6.2t8.3t8.7t18.t3.11t4.2t.3t5.t6.102p5.2p2t7.2t5.3t12.4t23',
	'.7t.t.t4.6t4.3t6.3t2.84t.14p.2p7t3.t4.t.4t10.6t.t27.t.2t2.t2.7t.4t.t7.t.t.97p2.p9.2t.t2.6t45.20t.t.t.t.t.t3.2t',
	'.84t.6t.6p10t5.6t45.7t.2t.9t4.2t.2t4.t.2t.93t.4p9t4.6t45.4t3.t.4t.t.4t2.t.2t.2t.2t.98t.6p11t4.t3.t39.8t2.14t.9',
	't3.106p11t2.5t6.t31.5t2.t3.18t.3t.113p3.2p4t3.3t6.2t8.t21.5t6.19t.103t.12p3.2p5.5t5.2t4.t3.3t19.6t12.14t.117p.',
	'2p.p.2p.p.2t6.2t.t.3t22.7t11.13t.125p2.p2.2t6.t2.3t.2t20.9t11.8t.114t.6t.6p2.p2.3pt5.t2.6t19.11t14.t4.128p.p.2',
	'p.p.p4.2t.7t17.15t11.3t.120t.12p3.4p5t24.17t10.135tp2.2p2.2p6t22.19t4.t4.134t2.2p4.2p7tpt14.2t3.19t3.3t.138t4p',
	'2.2p10t4.4t5.t4.19t3.142t6.2p13.7t3.t5.17t4.140t.t.t.t2.2p3.p5.2p2.8t2.t6.15t3.145t.t3.2t2.p.p.p.4p.9t.t6.14t2',
	'.151t.2t3.3p2.4p.9t.2t3.b2.11t2.152t2.3t.t.t.2p.2p3.p.p2.p.t4b5.171t.4t.p.p12tb7.169t.9p.p13tb4.b2.178tp13tptb',
	'5.179t2p13tptb2.181t3p15t.180t2.t3p12.180t3.t.t4p8.185t.2t6p4.192t6.192t6.196t2.4484'
].join('');

export function openGround(): string {
	return OPEN.replace(/([.tpb])(\d+)/g, (_, kind: string, count: string) => kind.repeat(Number(count)));
}

/** The plot's square under a pixel: ten pixels to the metre, seen from the front corner. */
export function squareAt(x: number, y: number): number | null {
	const across = (x + 0.5 - 35) / 10;
	const down = (y + 0.5 - 128) / 5;
	const [east, deep] = [Math.floor((across + down) * 2), Math.floor((across - down) * 2)];
	return east < 0 || deep < 0 || east >= 32 || deep >= 24 ? null : deep * 32 + east;
}

/** The pixel at the middle of a square. */
export function pixelOf(square: number): [number, number] {
	const east = ((square % 32) + 0.5) / 4;
	const deep = (Math.floor(square / 32) + 0.5) / 4;
	return [Math.floor(35 + 10 * (east + deep)), Math.floor(128 + 5 * (east - deep))];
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
export function birdOn(who: number, square: number, right: boolean, night: boolean): [number, number, string][] {
	const rows = who >= 2 ? CROW : who === 1 ? HEN : BLACKBIRD;
	const [x, y] = pixelOf(square);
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
	const out: [number, number, string][] = [];
	for (const [square, workers, , trail] of life.ants) {
		const [x, y] = pixelOf(square);
		if (workers >= 300) {
			for (const [across, down, ink] of [[-1, 0, 1], [0, 0, 1], [1, 0, 1], [0, -1, 0]]) out.push([x + across, y + down, EARTH[at][ink]]);
		}
		if (trail < 20) continue;
		const [toX, toY] = pixelOf(life.elder);
		const steps = Math.max(Math.abs(toX - x), Math.abs(toY - y));
		// One pixel in five on a thin trail, one in two on a full one.
		const every = trail > 200 ? 2 : trail > 80 ? 3 : 5;
		for (let step = 3; step < steps; step += every) {
			out.push([Math.round(x + ((toX - x) * step) / steps), Math.round(y + ((toY - y) * step) / steps), ANT[at]]);
		}
	}
	for (const square of life.queens) {
		const [x, y] = pixelOf(square);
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
	scythed: 'The long grass was cut.'
};
const NAMES: Record<string, string> = { blackbird: 'blackbird', crow: 'crow' };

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
		const small = SMALL[deed];
		if (small) {
			lines.push(minute === 0 ? small : `${clock(minute)} ${small}`);
			continue;
		}
		const name = NAMES[who];
		if (deed === 'took a worm') {
			// A run of worms by the same bird is one line.
			let worms = 1;
			while (at > 0 && events[at - 1].deed === deed && events[at - 1].bird === bird) {
				at--;
				worms++;
			}
			lines.push(`${clock(events[at].minute)} A ${name} took ${worms === 1 ? 'a worm' : `${worms} worms`}.`);
		} else if (deed === 'took a queen') lines.push(`${clock(minute)} A ${name} took a queen ant.`);
		else if (deed === 'came') lines.push(`${clock(minute)} A ${name} came down.`);
		else if (deed === 'sheltered') lines.push(`${clock(minute)} A ${name} went into the hedge, out of the rain.`);
		else if (deed === 'fled') lines.push(`${clock(minute)} A ${name} flew into the hedge: a crow was near.`);
		else if (deed === 'took the place') lines.push(`A new ${name} has taken the place of the old one.`);
		else if (deed === 'died') lines.push(`One of the ${name}s did not live through the night.`);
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

/** What the small ones are at now; a number is the garden's own, rounded. */
export function smallNow(life: GardenLife): string[] {
	const out: string[] = [];
	const [above, trail] = [life.ants.reduce((held, nest) => held + nest[2], 0), life.ants.reduce((held, nest) => held + nest[3], 0)];
	if (life.ants.length) out.push(above === 0 ? 'The ants are in their nests.' : trail >= 20 ? 'The ants have a trail to the elder.' : 'The ants are out.');
	if (life.aphids >= 50) out.push(`About ${life.aphids >= 1000 ? Math.round(life.aphids / 1000) * 1000 : Math.round(life.aphids / 50) * 50} aphids are on the elder.`);
	if (life.aphids >= 50 && life.ladybirds > 0) out.push(life.ladybirds === 1 ? 'A ladybird is after them.' : `${life.ladybirds} ladybirds are after them.`);
	return out;
}
