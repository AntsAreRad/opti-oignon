/**
 * The specimen a chat, a note or a project carries: a plant or an animal of
 * the garden, chosen once from its id and the month it was made, so the same
 * one follows it in the sidebar, on Home, in the list and on its page. The
 * month decides which can be found then: a mushroom in autumn, a bumblebee
 * from spring to summer, in winter what keeps or shelters.
 *
 * Pure, with no import but a type.
 */
import type { SpriteName } from './sprites';

export type Season = 'winter' | 'spring' | 'summer' | 'autumn';

export type Kind =
	| 'onion' | 'beetle' | 'flower' | 'daisy' | 'mushroom' | 'apple' | 'bee' | 'seed' | 'bud' | 'ladybird' | 'worm' | 'feather';

export interface Specimen {
	kind: Kind;
	/** What it is, in words. */
	name: string;
	/** Beside a title. */
	mini: SpriteName;
	/** In one square. */
	small: SpriteName;
	/** Over several squares. */
	large: SpriteName;
}

const ALL: Record<Kind, Specimen> = {
	onion: { kind: 'onion', name: 'A slice of onion', mini: 'm_onion', small: 's_ring', large: 'ring' },
	beetle: { kind: 'beetle', name: 'A dung beetle with its ball of earth', mini: 'm_beetle', small: 's_beetle', large: 'beetle' },
	flower: { kind: 'flower', name: 'A cornflower', mini: 'm_flower', small: 's_cornflower', large: 'cornflower' },
	daisy: { kind: 'daisy', name: 'A daisy', mini: 'm_daisy', small: 's_daisy', large: 'daisy' },
	mushroom: { kind: 'mushroom', name: 'A mushroom', mini: 'm_mushroom', small: 'mushroom', large: 'mushroom' },
	apple: { kind: 'apple', name: 'An apple', mini: 'm_apple', small: 's_apple', large: 'apple' },
	bee: { kind: 'bee', name: 'A bumblebee', mini: 'm_bee', small: 'bumblebee', large: 'bumblebee' },
	seed: { kind: 'seed', name: 'Onion seeds', mini: 'm_seed', small: 'seeds', large: 'seeds' },
	bud: { kind: 'bud', name: 'An apple twig in bud', mini: 'm_bud', small: 's_bud', large: 'leafbud' },
	ladybird: { kind: 'ladybird', name: 'A ladybird', mini: 'm_ladybird', small: 'ladybird', large: 'ladybird' },
	worm: { kind: 'worm', name: 'An earthworm', mini: 'm_worm', small: 'worm', large: 'worm' },
	feather: { kind: 'feather', name: 'A feather', mini: 'm_feather', small: 'feather', large: 'feather' }
};

/** What can be found in each season. */
export const FOUND: Record<Season, Kind[]> = {
	winter: ['onion', 'seed', 'apple', 'bud', 'ladybird', 'worm', 'feather'],
	spring: ['bee', 'daisy', 'worm', 'ladybird', 'beetle', 'feather'],
	summer: ['bee', 'daisy', 'flower', 'beetle', 'ladybird', 'seed', 'onion', 'feather'],
	autumn: ['mushroom', 'apple', 'beetle', 'worm', 'onion', 'seed', 'feather']
};

/** The season of a date, by its month. */
export function seasonOf(date: Date): Season {
	const month = date.getMonth();
	if (month === 11 || month < 2) return 'winter';
	if (month < 5) return 'spring';
	return month < 8 ? 'summer' : 'autumn';
}

function hash(text: string): number {
	let value = 0x811c9dc5;
	for (let i = 0; i < text.length; i += 1) value = Math.imul(value ^ text.charCodeAt(i), 0x01000193) >>> 0;
	// The last characters of close ids weigh on the high bits only until this.
	value = Math.imul(value ^ (value >>> 15), 0x2c1b3c6d) >>> 0;
	return (value ^ (value >>> 13)) >>> 0;
}

/** The specimen of a thing, from its id and when it was made; a date that cannot be read counts as winter. */
export function specimenOf(id: string, made: string | null | undefined): Specimen {
	const date = new Date(made ?? '');
	const kinds = FOUND[Number.isNaN(date.getTime()) ? 'winter' : seasonOf(date)];
	return ALL[kinds[hash(id) % kinds.length]];
}

/** Whether the componion sleeps: from ten in the evening to six. */
export function asleepAt(now: Date): boolean {
	return now.getHours() >= 22 || now.getHours() < 6;
}
