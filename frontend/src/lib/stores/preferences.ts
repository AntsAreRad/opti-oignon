/**
 * Preferences store -- the appearance choices.
 *
 * The palette choice ("Match system", day, night or high contrast), the
 * reader's own theme, the
 * density, the text size, the motion choice, the style, the accent, where
 * the garden's drawings show and whether the componion does are stored here when the
 * user makes them, and nowhere else. What the root element carries is
 * decided and written by the theme path, lib/theme/apply.ts: every change
 * here resolves the stored choices again and applies the result, and the
 * Svelte stores below follow what was applied. Under "Match system" the
 * theme path also follows the system's colour scheme and contrast.
 *
 * A choice the browser cannot store (blocked storage) still applies for the
 * rest of the visit: it is kept in memory and read before storage.
 */

import { derived, writable, get } from 'svelte/store';
import { darkMode, prefersReducedMotion } from './ui';
import {
	ACCENTS,
	ACCENT_KEY,
	ACCENT_LABELS,
	NIGHT_KEY,
	OWN_KEY,
	OWN_WORN_KEY,
	CHOICES,
	CHOICE_LABELS,
	DENSITIES,
	TEXT_SIZES,
	MOTIONS,
	PALETTE_KEY,
	DENSITY_KEY,
	TEXT_SIZE_KEY,
	MOTION_KEY,
	COMPONION_KEY,
	DRAWINGS,
	DRAWINGS_KEY,
	STYLES,
	STYLE_KEY,
	STYLE_LABELS,
	applyTo,
	browserEnvironment,
	browserStorage,
	followSystem,
	resolve,
	retireLegacyTheme,
	type Accent,
	type Choice,
	type Density,
	type Drawings,
	type Motion,
	type Night,
	type Palette,
	type Resolved,
	type StorageReader,
	type Style,
	type TextSize
} from '$lib/theme/apply';
import type { Appearance } from '$lib/settings/appearanceFile';
import { STARTS, own as workOut, ownFrom, OWN_NAME, type Picked } from '$lib/theme/own';

export { ACCENTS, ACCENT_LABELS, CHOICES, CHOICE_LABELS, DENSITIES, DRAWINGS, STYLES, STYLE_LABELS };
export type { Accent, Choice, Density, Drawings, Night, Palette, Style };
/** The text size: the root font size every rem follows. */
export type TypeScale = TextSize;
/** Motion preference: follow the system, force reduced, or force full motion. */
export type MotionPref = Motion;

/** Density labels. */
export const DENSITY_LABELS: Record<Density, string> = {
	compact: 'Compact',
	comfortable: 'Comfortable',
	spacious: 'Spacious'
};

/** All text sizes, in display order. */
export const TYPE_SCALES: TypeScale[] = TEXT_SIZES;

/** Text size labels. */
export const TYPE_SCALE_LABELS: Record<TypeScale, string> = {
	small: 'Small',
	default: 'Default',
	large: 'Large',
	'x-large': 'Extra large'
};

/** All motion preferences, in display order. */
export const MOTION_PREFS: MotionPref[] = MOTIONS;

/** Motion preference labels. */
export const MOTION_LABELS: Record<MotionPref, string> = {
	system: 'Match system',
	reduced: 'Reduce motion',
	full: 'Full motion'
};

/** Labels of where the drawings show. */
export const DRAWINGS_LABELS: Record<Drawings, string> = {
	all: 'Everywhere',
	home: 'Home only',
	none: 'None'
};

/** The retired status footer's choice, removed from the browser at startup. */
const RETIRED_FOOTER_KEY = 'oo-status-footer';

/** Choices made in this visit, read before the browser's storage. */
const chosen = new Map<string, string>();

const stored: StorageReader = {
	getItem(key: string): string | null {
		const made = chosen.get(key);
		if (made !== undefined) return made;
		const storage = browserStorage();
		try {
			return storage ? storage.getItem(key) : null;
		} catch {
			return null;
		}
	}
};

const initial = resolve(stored, browserEnvironment());

/** The palette choice. */
export const palette = writable<Choice>(initial.choice);
/** The palette on screen: the choice, or what "Match system" resolved to. */
export const shownPalette = writable<Palette>(initial.theme);
/** Currently selected density. */
export const density = writable<Density>(initial.density);
/** Currently selected text size. */
export const typeScale = writable<TypeScale>(initial.size);
/** Currently selected motion preference. */
export const motionPref = writable<MotionPref>(initial.motion);
/** The look of the interface. */
export const style = writable<Style>(initial.style);
/** The accent worn over day and night. */
export const accent = writable<Accent>(initial.accent);
/** Whether the reader chose it: until then it is one by day and another by night. */
export const accentChosen = writable<boolean>(initial.accentChosen);
/** The colours of the night. */
export const night = writable<Night>(initial.night);
/** The reader's own theme: its name and the four colours it is made from. */
export interface OwnTheme {
	name: string;
	picked: Picked;
}
/** The theme the reader made, or null before they did. */
export const ownTheme = writable<OwnTheme | null>(keptOwn());
/** Whether it is what shows. */
export const ownShown = writable<boolean>(initial.own !== null);
/** What a reader picks: a palette choice, the night in Nord's colours, or their own theme. */
export type Look = Choice | 'nord' | 'own';
/** The looks, in display order. */
export const LOOKS: Look[] = ['system', 'day', 'night', 'nord', 'own', 'high-contrast'];
/** What each look is called; the reader's own by the name they gave it. */
export const lookLabels = derived(ownTheme, ($own): Record<Look, string> => ({
	...CHOICE_LABELS,
	nord: 'Nord',
	own: $own?.name ?? OWN_NAME
}));
/** The look picked. */
export const look = derived([palette, night, ownShown], ([$palette, $night, $ownShown]): Look => {
	if ($palette === 'system' || $palette === 'high-contrast') return $palette;
	if ($ownShown) return 'own';
	return $palette === 'night' && $night === 'nord' ? 'nord' : $palette;
});
/** Where the garden's drawings show. */
export const drawings = writable<Drawings>(initial.drawings);
/** Whether the componion is shown. */
export const componionShown = writable<boolean>(initial.componion);

/** The stores follow what the theme path applied. */
function follow(resolved: Resolved): void {
	palette.set(resolved.choice);
	shownPalette.set(resolved.theme);
	density.set(resolved.density);
	typeScale.set(resolved.size);
	motionPref.set(resolved.motion);
	darkMode.set(resolved.dark);
	style.set(resolved.style);
	accent.set(resolved.accent);
	accentChosen.set(resolved.accentChosen);
	night.set(resolved.night);
	ownTheme.set(keptOwn());
	ownShown.set(resolved.own !== null);
	drawings.set(resolved.drawings);
	componionShown.set(resolved.componion);
	if (resolved.motion === 'reduced') prefersReducedMotion.set(true);
	else if (resolved.motion === 'full') prefersReducedMotion.set(false);
	else if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
		prefersReducedMotion.set(window.matchMedia('(prefers-reduced-motion: reduce)').matches);
	}
}

/** Resolves every stored choice again and applies it, with a short colour
 * transition when asked and motion is allowed. */
function applyNow(animate = false): void {
	const resolved = resolve(stored, browserEnvironment());
	if (typeof document !== 'undefined') {
		const root = document.documentElement;
		const transition = animate && !get(prefersReducedMotion);
		if (transition) root.classList.add('theme-transitioning');
		applyTo(root, resolved);
		if (transition) setTimeout(() => root.classList.remove('theme-transitioning'), 350);
	}
	follow(resolved);
}

/** Choose a palette: kept, stored, and applied. */
export function setPalette(choice: Choice, animate = true): void {
	chosen.set(PALETTE_KEY, choice);
	try {
		localStorage.setItem(PALETTE_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow(animate);
}

/** Switch between the day and the night palettes: from day to night, and
 * from night or high contrast to day. */
export function toggleDayNight(): void {
	setPalette(get(shownPalette) === 'day' ? 'night' : 'day');
}

/** Keeps the colours of the night: for the visit, and in the browser where it stores. */
function keepNight(colours: Night): void {
	chosen.set(NIGHT_KEY, colours);
	try {
		localStorage.setItem(NIGHT_KEY, colours);
	} catch {
		// Kept for this visit only.
	}
}

/** Keeps whether the reader's own theme is worn. */
function keepWorn(worn: boolean): void {
	chosen.set(OWN_WORN_KEY, worn ? 'on' : 'off');
	try {
		localStorage.setItem(OWN_WORN_KEY, worn ? 'on' : 'off');
	} catch {
		// Kept for this visit only.
	}
}

/** The theme the reader made, as kept, or null. */
function keptOwn(): OwnTheme | null {
	try {
		return ownFrom(JSON.parse(stored.getItem(OWN_KEY) ?? 'null'));
	} catch {
		return null;
	}
}

/** Keeps the reader's own theme with the colours worked out from it, which the first paint wears as they are. */
function keepOwn(theme: OwnTheme): boolean {
	const { dark, colours } = workOut(theme.picked);
	const text = JSON.stringify({ ...theme, dark, colours });
	chosen.set(OWN_KEY, text);
	try {
		localStorage.setItem(OWN_KEY, text);
	} catch {
		// Kept for this visit only.
	}
	return dark;
}

/** Wear the reader's own theme as it now is: kept, stored, and applied at once. */
export function setOwnTheme(theme: OwnTheme, animate = false): void {
	const dark = keepOwn(theme);
	keepWorn(true);
	setPalette(dark ? 'night' : 'day', animate);
}

/** Choose a look. Match system keeps the day and the night picked last; the reader's own theme starts as what shows. */
export function setLook(choice: Look): void {
	if (choice === 'own') {
		const start = get(shownPalette) === 'day' ? 'Day' : get(night) === 'nord' ? 'Nord' : 'Night';
		const from = STARTS.find((one) => one.name === start) ?? STARTS[0];
		return setOwnTheme(get(ownTheme) ?? { name: OWN_NAME, picked: { ...from.picked } }, true);
	}
	const made = get(ownTheme);
	const asked = choice === 'nord' ? 'night' : choice;
	// A day or a night picked by its name takes the place of the reader's own of the same kind.
	if (made && asked === (workOut(made.picked).dark ? 'night' : 'day')) keepWorn(false);
	if (asked === 'night') keepNight(choice === 'nord' ? 'nord' : 'charcoal');
	setPalette(asked);
}

/** The look of a new browser. The reader's own theme is kept, not worn. */
export function resetLook(): void {
	keepWorn(false);
	keepNight('charcoal');
	setPalette('system');
}

/** What is worn now, as a file keeps it. */
export function appearanceNow(): Appearance {
	return {
		choices: {
			[PALETTE_KEY]: get(palette),
			[NIGHT_KEY]: get(night),
			[OWN_WORN_KEY]: stored.getItem(OWN_WORN_KEY) === 'on' ? 'on' : 'off',
			[STYLE_KEY]: get(style),
			...(get(accentChosen) ? { [ACCENT_KEY]: get(accent) } : {}),
			[DENSITY_KEY]: get(density),
			[TEXT_SIZE_KEY]: get(typeScale),
			[MOTION_KEY]: get(motionPref),
			[DRAWINGS_KEY]: get(drawings),
			[COMPONION_KEY]: get(componionShown) ? 'on' : 'off'
		},
		theme: get(ownTheme)
	};
}

/** Wear what a file held (its values are of the closed lists of appearanceFile.ts): its choices, and its theme in the
 * place of the reader's own when it has one. An appearance with no accent was worn with those of the day and the night. */
export function wearAppearance({ choices, theme }: Appearance): void {
	if (theme) keepOwn(theme);
	const wear: Record<string, (value: string) => void> = {
		[NIGHT_KEY]: (value) => keepNight(value as Night),
		[OWN_WORN_KEY]: (value) => keepWorn(value === 'on'),
		[STYLE_KEY]: (value) => setStyle(value as Style),
		[ACCENT_KEY]: (value) => setAccent(value as Accent),
		[DENSITY_KEY]: (value) => setDensity(value as Density),
		[TEXT_SIZE_KEY]: (value) => setTypeScale(value as TypeScale),
		[MOTION_KEY]: (value) => setMotionPref(value as MotionPref),
		[DRAWINGS_KEY]: (value) => setDrawings(value as Drawings),
		[COMPONION_KEY]: (value) => setComponionShown(value === 'on'),
		[PALETTE_KEY]: (value) => setPalette(value as Choice)
	};
	if (!choices[ACCENT_KEY]) resetAccent();
	for (const [key, value] of Object.entries(choices)) wear[key](value);
	applyNow(true);
}

/** Choose a density: kept, stored, and applied. */
export function setDensity(choice: Density): void {
	chosen.set(DENSITY_KEY, choice);
	try {
		localStorage.setItem(DENSITY_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow();
}

/** Choose a text size: kept, stored, and applied. */
export function setTypeScale(choice: TypeScale): void {
	chosen.set(TEXT_SIZE_KEY, choice);
	try {
		localStorage.setItem(TEXT_SIZE_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow();
}

/** Choose a motion preference: kept, stored, and applied. */
export function setMotionPref(choice: MotionPref): void {
	chosen.set(MOTION_KEY, choice);
	try {
		localStorage.setItem(MOTION_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow();
}

/** Choose a style: kept, stored, and applied. */
export function setStyle(choice: Style): void {
	chosen.set(STYLE_KEY, choice);
	try {
		localStorage.setItem(STYLE_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow(true);
}

/** Choose an accent: kept, stored, and applied. */
export function setAccent(choice: Accent): void {
	chosen.set(ACCENT_KEY, choice);
	try {
		localStorage.setItem(ACCENT_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow(true);
}

/** Back to the accents of the day and of the night: the choice is forgotten. */
export function resetAccent(): void {
	chosen.set(ACCENT_KEY, '');
	try {
		localStorage.removeItem(ACCENT_KEY);
	} catch {
		// Forgotten for this visit only.
	}
	applyNow(true);
}

/** Choose where the garden's drawings show: kept, stored, and applied. */
export function setDrawings(choice: Drawings): void {
	chosen.set(DRAWINGS_KEY, choice);
	try {
		localStorage.setItem(DRAWINGS_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow();
}

/** Show or hide the componion: kept, stored, and applied. */
export function setComponionShown(shown: boolean): void {
	const choice = shown ? 'on' : 'off';
	chosen.set(COMPONION_KEY, choice);
	try {
		localStorage.setItem(COMPONION_KEY, choice);
	} catch {
		// Kept for this visit only.
	}
	applyNow();
}

/**
 * Applies the stored choices at startup, without the transition, and
 * follows the system from then on. Returns the function that stops
 * following. Call once from the root layout.
 *
 * First the older binary theme is retired where it decides nothing; where
 * it is still a pin (unlike the system), the choice it means is held for
 * the visit, so a change of the system does not move the choice shown, and
 * choosing Match system stores it.
 */
export function initPreferences(): () => void {
	try {
		browserStorage()?.removeItem(RETIRED_FOOTER_KEY);
	} catch {
		// Storage refused: nothing reads the key anyway.
	}
	const pinned = retireLegacyTheme(browserStorage(), browserEnvironment());
	if (pinned !== null && !chosen.has(PALETTE_KEY)) chosen.set(PALETTE_KEY, pinned);
	// Worked out again, for a version that works them out better or needs one more colour.
	const made = keptOwn();
	if (made) keepOwn(made);
	applyNow();
	if (typeof document === 'undefined') return () => {};
	return followSystem(stored, browserEnvironment(), document.documentElement, follow);
}
