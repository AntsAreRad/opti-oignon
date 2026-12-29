/**
 * A theme from four colours: the reader picks the ground, the accent, the titles and the heads, and every other colour
 * is worked out from them so that each word can be read, whatever was picked.
 *
 * The ground keeps its hue; one too bright for light words or too dark for dark ones is moved to where one of the two
 * can be read. A colour used for words is moved in lightness alone, and only as far as it must be. `own` says what it
 * moved. The arithmetic is done in OKLab, where an equal step looks equal.
 *
 * This module imports nothing, so it runs as it is under Node.
 */

export interface Picked {
	ground: string;
	accent: string;
	titles: string;
	heads: string;
}
export type Pick = keyof Picked;

/** The four, in display order, with what each is called. */
export const PICKS: Pick[] = ['ground', 'accent', 'titles', 'heads'];
export const PICK_LABELS: Record<Pick, string> = { ground: 'Ground', accent: 'Accent', titles: 'Titles', heads: 'Sections' };

export interface Worked {
	/** Whether light words stand on it: it is then a night, and wears the night's drawings. */
	dark: boolean;
	/** The colours, by the name of the variable each fills, without its `--oo-`. */
	colours: Record<string, string>;
	/** What each of the four became where it is read, when that is not what was picked. */
	moved: Partial<Record<Pick, string>>;
}

/** Themes to start from; the first three are the app's own. */
export const STARTS: { name: string; picked: Picked }[] = [
	{ name: 'Day', picked: { ground: '#F7F5EE', accent: '#6A4F3B', titles: '#22211E', heads: '#22211E' } },
	{ name: 'Night', picked: { ground: '#302F2D', accent: '#D6BC9F', titles: '#E9E5DD', heads: '#E9E5DD' } },
	{ name: 'Nord', picked: { ground: '#2E3440', accent: '#88C0D0', titles: '#ECEFF4', heads: '#ECEFF4' } },
	{ name: 'Undergrowth', picked: { ground: '#1F2A24', accent: '#C9A66B', titles: '#E8D9A8', heads: '#9CC08A' } },
	{ name: 'Plum', picked: { ground: '#2B2230', accent: '#D58FB0', titles: '#F0C987', heads: '#B7A6E0' } },
	{ name: 'Blue linen', picked: { ground: '#EEF1F4', accent: '#35608F', titles: '#8A5A1E', heads: '#3F6B3C' } }
];

const HEX = /^#[0-9a-f]{6}$/i;
export const isColour = (value: unknown): value is string => typeof value === 'string' && HEX.test(value);

type Three = [number, number, number];
const between = (x: number, low = 0, high = 1) => Math.min(high, Math.max(low, x));
const linear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const gamma = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const parts = (hex: string) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255) as Three;
const written = (rgb: number[]) =>
	'#' + rgb.map((c) => Math.round(between(c) * 255).toString(16).padStart(2, '0')).join('').toUpperCase();

/** Lightness, chroma and hue in OKLab. */
function toLch(hex: string): Three {
	const [r, g, b] = parts(hex).map(linear);
	const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
	const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
	const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
	const x = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
	const y = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
	return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, Math.hypot(x, y), Math.atan2(y, x)];
}

function fromLab(L: number, C: number, h: number): Three {
	const x = C * Math.cos(h);
	const y = C * Math.sin(h);
	const l = (L + 0.3963377774 * x + 0.2158037573 * y) ** 3;
	const m = (L - 0.1055613458 * x - 0.0638541728 * y) ** 3;
	const s = (L - 0.0894841775 * x - 1.291485548 * y) ** 3;
	return [
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s
	];
}

/** The colour a screen can show: its chroma is lowered until it fits, its hue and its lightness kept. */
function fromLch([lightness, chroma, hue]: Three): string {
	const L = between(lightness);
	let C = chroma;
	for (let i = 0; i < 40 && fromLab(L, C, hue).some((c) => c < -0.0005 || c > 1.0005); i += 1) C *= 0.93;
	return written(fromLab(L, C, hue).map((c) => gamma(between(c))));
}

function luminance(hex: string): number {
	const [r, g, b] = parts(hex).map(linear);
	return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function contrast(one: string, other: string): number {
	const [low, high] = [luminance(one), luminance(other)].sort((a, b) => a - b);
	return (high + 0.05) / (low + 0.05);
}

function mix(one: string, other: string, part: number): string {
	const [a, b] = [parts(one), parts(other)];
	return written(a.map((c, i) => c * (1 - part) + b[i] * part));
}

/** The colour moved away from the grounds, in lightness alone, until it is read on every one of them. */
function readOn(hex: string, grounds: string[], need: number, dark: boolean): string {
	const [L, C, h] = toLch(hex);
	const least = (at: string) => Math.min(...grounds.map((ground) => contrast(at, ground)));
	if (least(hex) >= need) return hex.toUpperCase();
	for (let step = 1; step <= 100; step += 1) {
		const at = fromLch([L + (dark ? step : -step) * 0.01, C, h]);
		if (least(at) >= need) return at;
	}
	return written(dark ? [1, 1, 1] : [0, 0, 0]);
}

export function own(picked: Picked): Worked {
	const [L0, C0, h] = toLch(picked.ground);
	const dark = L0 < 0.62;
	const C = Math.min(C0, dark ? 0.09 : 0.06);
	const L = dark ? Math.min(L0, 0.38) : Math.max(L0, 0.86);
	const bg = C === C0 && L === L0 ? picked.ground.toUpperCase() : fromLch([L, C, h]);
	const surface = fromLch([L + (dark ? 0.055 : 0.03), dark ? C : C * 0.8, h]);
	const second = fromLch([L + (dark ? 0.09 : -0.035), C, h]);
	const sunken = fromLch([L - 0.03, C, h]);
	const tints = [
		mix(bg, picked.accent, dark ? 0.2 : 0.16),
		mix(bg, picked.titles, dark ? 0.1 : 0.1),
		mix(bg, picked.heads, dark ? 0.12 : 0.12)
	];
	const grounds = [bg, surface, second, sunken, ...tints];
	const ink = (hex: string, need = 4.8) => readOn(hex, grounds, need, dark);
	const mark = (hex: string) => readOn(hex, [bg, surface, second, sunken], 3.1, dark);
	const quiet = Math.min(C, 0.02);
	const text = ink(fromLch([dark ? 0.94 : 0.26, quiet, h]), 7);
	const muted = ink(fromLch([dark ? 0.84 : 0.44, quiet, h]), 5.2);

	// The fill keeps what was picked when one of two words can be read on it, at rest and under the pointer.
	const words = [written([1, 1, 1]), fromLch([0.2, quiet, h])];
	const [onFill] = words.sort((a, b) => contrast(b, picked.accent) - contrast(a, picked.accent));
	const toward = luminance(onFill) < 0.2;
	let primary = readOn(picked.accent, [onFill], 4.8, toward);
	for (let step = 1; step <= 100 && contrast(onFill, mix(primary, dark ? text : surface, 0.2)) < 4.6; step += 1) {
		const [fillL, fillC, fillH] = toLch(picked.accent);
		primary = fromLch([fillL + (toward ? step : -step) * 0.01, fillC, fillH]);
	}

	// Where the reader is: the accent, let into the ground as far as the words on it need.
	let here = picked.accent.toUpperCase();
	for (let part = 0.95; part > 0 && contrast(text, here) < 4.8; part -= 0.05) here = mix(bg, picked.accent, part);

	const accentInk = ink(picked.accent, 5.4);
	const titles = ink(picked.titles);
	const heads = ink(picked.heads);
	const colours: Record<string, string> = {
		'role-bg': bg,
		'role-surface': surface,
		'role-surface-2': second,
		'role-sunken': sunken,
		'role-tint-1': tints[0],
		'role-tint-2': tints[1],
		'role-tint-3': tints[2],
		'role-text': text,
		'role-text-muted': muted,
		'role-primary': primary,
		'role-on-primary': onFill,
		'role-primary-ink': accentInk,
		'role-secondary-ink': heads,
		'role-rule': mark(mix(bg, text, 0.5)),
		'role-rule-soft': mix(bg, text, dark ? 0.17 : 0.15),
		'role-code-bg': sunken,
		'role-syn-keyword': accentInk,
		'role-syn-name': heads,
		'role-stop-ink': ink('#C4524A', 5.4),
		'role-status-ok': mark('#6E9A55'),
		'role-warn-ink': ink('#C9A04A', 5.4),
		'role-warn-tone': '#C9A04A',
		'role-success-ink': ink('#7FA567', 5.4),
		'role-machine': ink('#8E98A6'),
		'role-dried': mark('#C3AE7C'),
		'role-part-1': mark(dark ? '#2F8A5F' : '#4A7F35'),
		'role-part-2': mark(dark ? '#C5922C' : '#D99A2B'),
		'role-part-3': mark(dark ? '#5B8BD6' : '#3F6FB5'),
		'role-part-4': mark(dark ? '#C9628C' : '#8A2F55'),
		'own-titles': titles,
		'own-heads': heads,
		'own-here': here
	};
	const read: Record<Pick, string> = { ground: bg, accent: accentInk, titles, heads };
	const moved: Partial<Record<Pick, string>> = {};
	for (const pick of PICKS) if (read[pick] !== picked[pick].toUpperCase()) moved[pick] = read[pick];
	return { dark, colours, moved };
}

/** What a preview of a theme sets on itself. */
export const variablesOf = (made: Worked | null): Record<string, string> =>
	Object.fromEntries(Object.entries(made?.colours ?? {}).map(([name, colour]) => [`--oo-${name}`, colour]));

/** Hue (0 to 360), strength and brightness (0 to 1): what a wheel and a slider pick. */
export function toWheel(hex: string): Three {
	const [r, g, b] = parts(hex);
	const high = Math.max(r, g, b);
	const span = high - Math.min(r, g, b);
	let hue = 0;
	if (span) hue = high === r ? ((g - b) / span + 6) % 6 : high === g ? (b - r) / span + 2 : (r - g) / span + 4;
	return [hue * 60, high ? span / high : 0, high];
}

export function fromWheel([hue, strength, brightness]: Three): string {
	return written(
		[5, 3, 1].map((n) => {
			const k = (n + hue / 60) % 6;
			return brightness - brightness * strength * Math.max(0, Math.min(k, 4 - k, 1));
		})
	);
}

export const OWN_NAME = 'My own';

/** A theme's name as it is kept: one line of forty characters at most, never empty. */
export function ownName(typed: unknown): string {
	const text = typeof typed === 'string' ? typed : '';
	return [...text.replace(/[\p{C}\p{Z}\s]+/gu, ' ').trim()].slice(0, 40).join('').trim() || OWN_NAME;
}

/** The theme a stored text or a file holds, or null when one of its four colours is not one. */
export function ownFrom(value: unknown): { name: string; picked: Picked } | null {
	if (typeof value !== 'object' || value === null) return null;
	const { name, picked } = value as { name?: unknown; picked?: unknown };
	if (typeof picked !== 'object' || picked === null) return null;
	const held = picked as Record<string, unknown>;
	const out: Partial<Picked> = {};
	for (const pick of PICKS) {
		const colour = Object.prototype.hasOwnProperty.call(held, pick) ? held[pick] : null;
		if (!isColour(colour)) return null;
		out[pick] = colour.toUpperCase();
	}
	return { name: ownName(name), picked: out as Picked };
}
