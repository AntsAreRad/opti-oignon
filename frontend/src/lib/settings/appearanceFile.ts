/**
 * The appearance in one file: every choice of Preferences, Appearance, and the reader's own theme, to put back in this
 * browser or on another device.
 *
 * A file is read by a closed list: a key that is not one of these, or a value that is none of its own, is left out and
 * counted. The theme's colours are worked out again from its four; nothing else in a file is ever worn.
 */
import {
	ACCENTS, ACCENT_KEY, CHOICES, COMPONION_KEY, DENSITIES, DENSITY_KEY, DRAWINGS, DRAWINGS_KEY, MOTIONS, MOTION_KEY,
	NIGHT_KEY, OWN_WORN_KEY, PALETTE_KEY, STYLES, STYLE_KEY, TEXT_SIZES, TEXT_SIZE_KEY
} from '$lib/theme/apply';
import { ownFrom, type Picked } from '$lib/theme/own';

const KIND = 'opti-oignon-appearance';
/** No appearance comes near it. */
export const MOST = 64 * 1024;

/** Each choice a file holds, and what it can be. */
export const KEPT: Record<string, readonly string[]> = {
	[PALETTE_KEY]: CHOICES,
	[NIGHT_KEY]: ['charcoal', 'nord'],
	[OWN_WORN_KEY]: ['on', 'off'],
	[STYLE_KEY]: STYLES,
	[ACCENT_KEY]: ACCENTS,
	[DENSITY_KEY]: DENSITIES,
	[TEXT_SIZE_KEY]: TEXT_SIZES,
	[MOTION_KEY]: MOTIONS,
	[DRAWINGS_KEY]: DRAWINGS,
	[COMPONION_KEY]: ['on', 'off']
};

export interface Appearance {
	choices: Record<string, string>;
	theme: { name: string; picked: Picked } | null;
}

export function writeAppearance({ choices, theme }: Appearance): string {
	return JSON.stringify({ kind: KIND, version: 1, theme, choices }, null, '\t') + '\n';
}

/** What a file's text holds, and how many of its choices are not known here; or why it is not one. */
export function readAppearance(text: string): { held: Appearance; unknown: number } | { why: string } {
	let file: unknown;
	try {
		file = text.length <= MOST ? JSON.parse(text) : null;
	} catch {
		file = null;
	}
	const { kind, version, theme, choices } = (file ?? {}) as Record<string, unknown>;
	if (kind !== KIND) return { why: 'this file does not hold an appearance' };
	if (version !== 1) return { why: 'this file was written by a later version' };
	const own = ownFrom(theme);
	const out: Record<string, string> = {};
	let unknown = theme && !own ? 1 : 0;
	for (const [key, value] of Object.entries(choices && typeof choices === 'object' ? choices : {})) {
		const can = Object.prototype.hasOwnProperty.call(KEPT, key) ? KEPT[key] : [];
		if (typeof value === 'string' && can.includes(value)) out[key] = value;
		else unknown += 1;
	}
	return { held: { choices: out, theme: own }, unknown };
}
