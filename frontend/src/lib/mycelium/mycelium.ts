/**
 * How the mycelium grows: a file is a knot, its folder a cord, and each
 * arrival grows from the nearest living thread of its folder, away from the
 * others. What has grown never moves. A thread thickens with what hangs from
 * it, and a file taken out draws its thread back.
 *
 * The same files in the same order always give the same drawing: every choice
 * is a throw of dice seeded by a name. Counted in the drawing's own dots; the
 * inks come from the caller, who reads them from the page's own palette.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

export type Spot = [number, number];

/** A file of the index, or a folder of it when there are too many files to draw. */
export interface Arrival {
	path: string;
	passages: number;
	/** The files a folder stands for; a file has none. */
	files?: number;
}

export interface Thread {
	points: Spot[];
	parent: Thread | null;
	/** Where on its parent it starts. */
	at: number;
	folder: Folder | null;
	/** The living knots that hang from it, itself counted. */
	flow: number;
	forks: Thread[];
	/** The dots of it that are there; fewer than its points once it has drawn back. */
	length: number;
}

export interface Folder {
	name: string;
	knot: Spot;
	count: number;
	cord: Thread;
}

export interface Knot<File extends Arrival = Arrival> {
	file: File;
	folder: Folder;
	thread: Thread;
	spot: Spot;
	hairs: Spot[][];
	size: number;
	gone: boolean;
}

/** The ground's size, in dots, and where the onion's roots touch it. */
export const WIDE = 800;
export const DEEP = 565;
export const FOOT: Spot = [400, 137];
const TOP = FOOT[1] + 18;

export const apart = (a: Spot, b: Spot): number => Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2);

export function seedOf(text: string): number {
	let hash = 2166136261;
	for (const sign of text) hash = Math.imul(hash ^ (sign.codePointAt(0) ?? 0), 16777619);
	return hash >>> 0;
}

/** Dice that always fall the same way for one seed: each throw is in [0, 1). */
export function dice(seed: number): () => number {
	let state = seed;
	return () => {
		state = (state + 0x6d2b79f5) | 0;
		let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
		mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
		return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
	};
}

/** A thread from one spot to another that wanders as it goes, dot after dot, none skipped. */
export function wander(from: Spot, to: Spot, roll: () => number, loose: number): Spot[] {
	const out: Spot[] = [[Math.round(from[0]), Math.round(from[1])]];
	const steps = Math.max(2, Math.round(apart(from, to)));
	const bend = (roll() - 0.5) * loose * steps * 0.55;
	const aside = [-(to[1] - from[1]) / steps, (to[0] - from[0]) / steps];
	let drift = 0;
	for (let step = 1; step <= steps; step += 1) {
		const part = step / steps;
		const bow = Math.sin(Math.PI * part) * bend;
		drift = Math.max(-1.6, Math.min(1.6, drift + (roll() - 0.5) * 1.1)) * (step > steps - 4 ? 0.4 : 1);
		const x = Math.round(from[0] + (to[0] - from[0]) * part + aside[0] * (bow + drift));
		const y = Math.round(from[1] + (to[1] - from[1]) * part + aside[1] * (bow + drift));
		let last = out[out.length - 1];
		while (last[0] !== x || last[1] !== y) {
			last = [last[0] + Math.sign(x - last[0]), last[1] + Math.sign(y - last[1])];
			out.push(last);
		}
	}
	return out;
}

const folderOf = (path: string): string => (path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '');

export class Mycelium<File extends Arrival = Arrival> {
	threads: Thread[] = [];
	knots: Knot<File>[] = [];
	folders = new Map<string, Folder>();

	private grow(points: Spot[], parent: Thread | null, at: number, folder: Folder | null): Thread {
		const thread: Thread = { points, parent, at, folder, flow: 0, forks: [], length: points.length };
		this.threads.push(thread);
		parent?.forks.push(thread);
		for (let one: Thread | null = thread; one; one = one.parent) one.flow += 1;
		return thread;
	}

	/** The nearest folder above this one that has a cord to branch from. */
	private above(name: string): Folder | null {
		for (let up = folderOf(name); up; up = folderOf(up)) {
			const held = this.folders.get(up);
			if (held) return held;
		}
		return null;
	}

	private cordOf(name: string): Folder {
		const held = this.folders.get(name);
		if (held) return held;
		const roll = dice(seedOf(name));
		const up = name ? this.above(name) : null;
		const first = this.folders.size === 0;
		const cords = [...this.folders.values()].map((folder) => folder.knot);
		const living = this.knots.filter((knot) => !knot.gone);
		let best: { spot: Spot; room: number } | null = null;
		for (let turn = 0; turn < 260; turn += 1) {
			const start = up ? up.knot : FOOT;
			const degrees = up ? 10 + roll() * 160 : first ? 90 + (roll() - 0.5) * 20 : 8 + roll() * 164;
			const reach = up ? 34 + roll() * 80 : first ? 78 + roll() * 16 : 60 + roll() * 265;
			const way = (degrees * Math.PI) / 180;
			const spot: Spot = [start[0] + Math.cos(way) * reach * (up ? 1 : 1.25), start[1] + Math.sin(way) * reach];
			if (spot[0] < 34 || spot[0] > WIDE - 34 || spot[1] < TOP + 14 || spot[1] > DEEP - 44) continue;
			let room = up ? 88 : 132;
			for (const cord of cords) room = Math.min(room, apart(cord, spot));
			for (const knot of living) room = Math.min(room, apart(knot.spot, spot) * 1.7);
			room -= reach * 0.12;
			if (!best || room > best.room) best = { spot, room };
		}
		const aim: Spot = best ? best.spot : [40 + roll() * (WIDE - 80), TOP + 14 + roll() * 160];
		const lean = Math.sign(aim[0] - FOOT[0]) * Math.min(9, Math.abs(aim[0] - FOOT[0]) / 10);
		const from: Spot = up ? up.cord.points[up.cord.points.length - 1] : [FOOT[0] + lean, FOOT[1]];
		const points = wander(from, aim, roll, 0.5);
		const cord = this.grow(points, up?.cord ?? null, up ? up.cord.points.length - 1 : 0, null);
		const folder: Folder = { name, knot: points[points.length - 1], count: 0, cord };
		cord.folder = folder;
		this.folders.set(name, folder);
		return folder;
	}

	/** A file arrives: its folder's cord first when it is the first there, then its own thread and its knot. */
	arrive(file: File, kin: Knot<File>[] = []): Knot<File> {
		const folder = this.cordOf(folderOf(file.path));
		const roll = dice(seedOf(file.path));
		const living = this.knots.filter((knot) => !knot.gone);
		folder.count += 1;
		const spread = 18 + 9.6 * Math.sqrt(folder.count);
		const others = [...this.folders.values()].filter((one) => one !== folder);
		let best: { spot: Spot; score: number } | null = null;
		for (let turn = 0; turn < 150; turn += 1) {
			const way = roll() * Math.PI * 2;
			const reach = 9 + roll() * spread;
			const spot: Spot = [folder.knot[0] + Math.cos(way) * reach * 1.15, folder.knot[1] + Math.sin(way) * reach];
			if (spot[0] < 9 || spot[0] > WIDE - 9 || spot[1] < TOP || spot[1] > DEEP - 9) continue;
			let room = 40;
			for (const knot of living) room = Math.min(room, apart(knot.spot, spot));
			for (const other of others) room = Math.min(room, apart(other.knot, spot) * 0.8);
			const pull = kin.length ? kin.reduce((sum, knot) => sum + apart(knot.spot, spot), 0) / kin.length : 0;
			const score = Math.min(room, 18) * 3 - pull * 0.05 - reach * 0.22;
			if (!best || score > best.score) best = { spot, score };
		}
		const aim: Spot = best ? best.spot : [...folder.knot];
		let from: { thread: Thread; at: number; away: number } | null = null;
		for (const thread of [folder.cord, ...living.filter((knot) => knot.folder === folder).map((knot) => knot.thread)]) {
			const own = thread === folder.cord;
			for (let at = own ? Math.floor(thread.points.length * 0.72) : 3; at < thread.length; at += 2) {
				const away = apart(thread.points[at], aim) + (own ? 0 : 2);
				if (!from || away < from.away) from = { thread, at, away };
			}
		}
		const root = from ?? { thread: folder.cord, at: folder.cord.points.length - 1 };
		const thread = this.grow(wander(root.thread.points[root.at], aim, roll, 0.7), root.thread, root.at, folder);
		const spot = thread.points[thread.points.length - 1];
		const size = file.files ? Math.min(3, 1.5 + Math.log10(file.files) * 0.6) : file.passages < 8 ? 1 : file.passages < 40 ? 1.5 : 2;
		const hairs: Spot[][] = [];
		for (let hair = 0; hair < Math.min(8, 1 + Math.round(file.passages / 6)); hair += 1) {
			const way = roll() * Math.PI * 2;
			const reach = size + 2 + roll() * 4;
			hairs.push(wander(spot, [spot[0] + Math.cos(way) * reach, spot[1] + Math.sin(way) * reach], roll, 0.4));
		}
		const knot: Knot<File> = { file, folder, thread, spot, hairs, size, gone: false };
		this.knots.push(knot);
		return knot;
	}

	/** A file is taken out: its thread draws back to the last fork that still lives, and so do those that held only it. */
	leave(knot: Knot<File>): void {
		if (knot.gone) return;
		knot.gone = true;
		knot.folder.count -= 1;
		for (let one: Thread | null = knot.thread; one; one = one.parent) one.flow -= 1;
		for (let one: Thread | null = knot.thread; one; one = one.parent) {
			if (one !== knot.thread && one.folder?.cord === one) break;
			// The thread of a file still there is whole, whatever branched from it.
			if (this.knots.some((other) => !other.gone && other.thread === one)) one.length = one.points.length;
			else one.length = one.forks.reduce((far, fork) => (fork.flow > 0 ? Math.max(far, fork.at + 1) : far), 0);
		}
	}

	/** The living knot nearest to a spot, or null when none is within reach. */
	near(x: number, y: number, reach = 9): Knot<File> | null {
		let best: { knot: Knot<File>; away: number } | null = null;
		for (const knot of this.knots) {
			const away = apart(knot.spot, [x, y]) - knot.size;
			if (!knot.gone && away < reach && (!best || away < best.away)) best = { knot, away };
		}
		return best?.knot ?? null;
	}
}

/** The inks by what they draw, each a 32-bit dot of an ImageData. */
export const INKS = ['fine', 'thin', 'cord', 'deep', 'hair', 'faint', 'names', 'named', 'route', 'tip', 'ring'] as const;
export type Inks = Record<(typeof INKS)[number], number>;
/** Each ink in the palette in use. */
export const INK_TOKENS: Record<(typeof INKS)[number], string> = {
	fine: 'var(--oo-myc-fine)',
	thin: 'var(--oo-myc-thin)',
	cord: 'var(--oo-myc-cord)',
	deep: 'var(--oo-myc-deep)',
	hair: 'var(--oo-myc-hair)',
	faint: 'var(--oo-myc-faint)',
	names: 'var(--oo-myc-names)',
	named: 'var(--oo-myc-named)',
	route: 'var(--oo-myc-route)',
	tip: 'var(--oo-myc-tip)',
	ring: 'var(--oo-myc-ring)'
};

/** One file naming another: how many of its places do. */
export interface Link<File extends Arrival = Arrival> {
	from: Knot<File>;
	to: Knot<File>;
	places: number;
}

export interface Looked<File extends Arrival = Arrival> {
	chosen?: Knot<File> | null;
	over?: Knot<File> | null;
	/** How much of a thread is there yet, from 0 to 1; one that is not named is whole. */
	growing?: Map<Thread, number>;
	/** The knots a search found. */
	lit?: Set<Knot<File>> | null;
}

const WIDTHS = ['fine', 'thin', 'cord', 'deep'] as const;

export function draw<File extends Arrival>(
	sheet: Uint32Array, myc: Mycelium<File>, links: Link<File>[], inks: Inks,
	{ chosen = null, over = null, growing = new Map(), lit = null }: Looked<File> = {}
): void {
	sheet.fill(0);
	const dot = (x: number, y: number, ink: number) => {
		if (x >= 0 && y >= 0 && x < WIDE && y < DEEP) sheet[y * WIDE + x] = ink;
	};
	const there = (thread: Thread): number => {
		const up = thread.parent ? (growing.get(thread.parent) ?? 1) : 1;
		if (thread.parent && up < 1 && thread.at > thread.parent.length * up) return 0;
		return Math.round(thread.length * (growing.get(thread) ?? 1));
	};
	const shown = (knot: Knot<File>) => !knot.gone && (growing.get(knot.thread) ?? 1) >= 1 && there(knot.thread) > 0;
	const bridge = (link: Link<File>, ink: number, every: number) => {
		const roll = dice(seedOf(`${link.from.file.path}\n${link.to.file.path}`));
		wander(link.from.spot, link.to.spot, roll, 0.6).forEach(([x, y], at) => {
			if (at % every === 0) dot(x, y, ink);
		});
	};
	const seen = links.filter((link) => shown(link.from) && shown(link.to));

	for (const knot of myc.knots) if (shown(knot)) for (const hair of knot.hairs) for (const [x, y] of hair) dot(x, y, inks.hair);
	for (const link of seen) if (link.places > 1) bridge(link, inks.faint, 2);
	for (const thread of [...myc.threads].sort((a, b) => a.flow - b.flow)) {
		const end = there(thread);
		const wide = thread.flow < 3 ? 1 : thread.flow < 9 ? 2 : thread.flow < 26 ? 3 : 4;
		const ink = inks[WIDTHS[wide - 1]];
		for (let at = 0; at < end; at += 1) {
			const [x, y] = thread.points[at];
			const across = Math.min(wide, 1 + Math.floor((thread.length - at) / 5));
			for (let step = 0; step < across; step += 1) {
				dot(x + step - (across >> 1), y, step === across - 1 && across > 2 ? inks.thin : ink);
				if (across > 1) dot(x, y + step - (across >> 1), ink);
			}
		}
		if ((growing.get(thread) ?? 1) < 1 && end > 0) {
			const [x, y] = thread.points[Math.min(end, thread.points.length) - 1];
			for (const [a, b] of [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]]) dot(x + a, y + b, inks.tip);
		}
	}
	if (chosen) {
		// The way from the chosen knot back to the onion, then its links over everything else.
		let end = chosen.thread.length;
		for (let thread: Thread | null = chosen.thread; thread; end = thread.at + 1, thread = thread.parent) {
			for (const [x, y] of thread.points.slice(0, Math.min(end, there(thread)))) {
				dot(x, y, inks.route);
				dot(x + 1, y, inks.route);
			}
		}
		for (const link of seen) {
			if (link.from === chosen) bridge(link, inks.names, 1);
			else if (link.to === chosen) bridge(link, inks.named, 1);
		}
	}
	for (const { cord, knot: [x, y] } of myc.folders.values()) {
		if (there(cord) < cord.length || cord.flow < 2) continue;
		for (let a = -2; a <= 2; a += 1) for (let b = -2; b <= 2; b += 1) if (Math.abs(a) + Math.abs(b) < 4) dot(x + a, y + b, inks.deep);
	}
	for (const knot of myc.knots) {
		if (!shown(knot)) continue;
		const [x, y] = knot.spot;
		const span = Math.ceil(knot.size) + 3;
		const ringed = chosen === knot || over === knot || lit?.has(knot) === true;
		for (let a = -span; a <= span; a += 1) {
			for (let b = -span; b <= span; b += 1) {
				const away = Math.hypot(a, b);
				if (away <= knot.size + 0.35) dot(x + a, y + b, chosen === knot ? inks.route : inks.cord);
				else if (ringed && away > knot.size + 1.5 && away <= knot.size + 2.6) dot(x + a, y + b, inks.ring);
			}
		}
	}
}
