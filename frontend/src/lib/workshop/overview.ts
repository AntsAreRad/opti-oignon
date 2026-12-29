/**
 * What the Workshop's overview says: a tile for each of its pages, the
 * machine's own figures, and what is worth a look. A figure that could not be
 * read is null, and is said so or left out; none is made up.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

export interface Figures {
	/** Models of this machine, and the ones in the graphics memory now. */
	models: number | null;
	inHand: string[] | null;
	plugins: number | null;
	skills: number | null;
	/** Skills written by the agent that wait for the reader. */
	drafts: number | null;
	mode: string | null;
	devices: number | null;
	/** What was asked of the models in a day. */
	requests: number | null;
	/** Graphics memory, memory and disk: what is used or free, of how much, in gigabytes. */
	card: { used: number; of: number } | null;
	memoryFree: number | null;
	disk: { free: number; of: number } | null;
	/** The parts of the app that answer they are not there. */
	missing: string[];
}

export interface Tile {
	page: string;
	title: string;
	said: string;
	more: string;
}

export interface Look {
	title: string;
	said: string;
	href: string;
	go: string;
}

const SMALL_NUMBERS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];
const count = (n: number, one: string) => `${n} ${one}${n === 1 ? '' : 's'}`;
const gb = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(1)} TB` : `${n < 10 ? n.toFixed(1) : Math.round(n)} GB`);
const UNREAD = 'Not read';

export function tilesOf(f: Figures): Tile[] {
	const have = [f.plugins === null ? '' : count(f.plugins, 'plugin'), f.skills === null ? '' : count(f.skills, 'skill')].filter(Boolean);
	return [
		{ page: 'models', title: 'Models', said: f.models === null ? UNREAD : `${count(f.models, 'model')} on this PC`,
			more: f.inHand === null ? '' : f.inHand.length > 0 ? `${f.inHand.join(', ')} in hand` : 'None in hand now' },
		{ page: 'extensions', title: 'Extensions', said: have.join(', ') || UNREAD, more: f.drafts ? `${f.drafts} waiting for you` : '' },
		{ page: 'security', title: 'Safety', said: f.mode === null ? UNREAD : f.mode === 'bulbe' ? 'Bulbe: nothing goes out' : 'Daily mode', more: '' },
		{ page: 'devices', title: 'Devices and copies', said: f.devices === null ? UNREAD : f.devices === 0 ? 'No other device' : `${count(f.devices, 'other device')}`, more: '' },
		{ page: 'observability', title: 'Activity', said: f.requests === null ? UNREAD : f.requests === 0 ? 'Nothing asked in a day' : `${count(f.requests, 'request')} in a day`, more: '' }
	];
}

/** The disk is nearly full under a twentieth of it, or under 20 GB: a model weighs as much. */
const nearlyFull = (disk: { free: number; of: number }) => disk.free < 20 || disk.free < disk.of / 20;

export function looksOf(f: Figures): Look[] {
	const looks: Look[] = [];
	if (f.disk && nearlyFull(f.disk)) looks.push({ title: 'The disk is nearly full', said: `${gb(f.disk.free)} left of ${gb(f.disk.of)}`, href: '/workshop/models', go: 'See the models' });
	if (f.drafts) looks.push({ title: f.drafts === 1 ? 'A skill waits for you' : `${f.drafts} skills wait for you`, said: f.drafts === 1 ? 'The agent wrote it: read it before it is used' : 'The agent wrote them: read each before it is used', href: '/workshop/extensions?g=skills', go: 'Read' });
	if (f.missing.length > 0) looks.push({ title: `${f.missing.length === 1 ? 'A part of the app is' : 'Parts of the app are'} not there`, said: f.missing.map((one) => one.replace(/_/g, ' ')).join(', '), href: '#details', go: 'See the details' });
	return looks;
}

/** "two things to see", said beside the page's name; all is well only when what would say otherwise was read. */
export function asideOf(f: Figures): string {
	const looks = looksOf(f);
	if (looks.length === 0 && (f.models === null || f.drafts === null || f.disk === null)) return 'not all could be read';
	return looks.length === 0 ? 'all is well' : `${SMALL_NUMBERS[looks.length] ?? looks.length} thing${looks.length === 1 ? '' : 's'} to see`;
}

export function rowsOf(f: Figures): [string, string][] {
	return [
		['Graphics memory', f.card ? `${gb(f.card.used)} of ${gb(f.card.of)}` : UNREAD],
		['Memory', f.memoryFree === null ? UNREAD : `${gb(f.memoryFree)} free`],
		['Disk', f.disk ? `${gb(f.disk.free)} free of ${gb(f.disk.of)}` : UNREAD]
	];
}
