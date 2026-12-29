/**
 * The garden's weather as the page says it: one plain sentence for the sky, one for the moon at night. The words come
 * from the garden's own sky (`/api/garden/sky`); nothing here is told of the weather outside the window.
 *
 * Pure, with no import.
 */

export interface GardenSky {
	/** The local day, as 2026-12-29. */
	day: string;
	part: 'night' | 'morning' | 'afternoon';
	/** The air now, and the day's lowest and highest, in tenths of a degree Celsius. */
	tenths: number;
	low: number;
	high: number;
	sky: string;
	falling: string | null;
	wind: string;
	ground: string | null;
	/** When the light comes and goes. */
	light: [string, string];
	moon: string;
	/** The lit part of the moon, in hundredths. */
	lit: number;
	/** What the beetle says, or nothing. */
	line: string | null;
}

/** Whole degrees, with the true minus sign, and no minus on a zero. */
export const degrees = (tenths: number): string => {
	const whole = Math.round(tenths / 10);
	return `${whole < 0 ? '\u2212' : ''}${Math.abs(whole)}\u00b0`;
};

const capital = (words: string) => words.charAt(0).toUpperCase() + words.slice(1);

/** The day in words: 29 December. */
export function dayOf(day: string): string {
	const [year, month, date] = day.split('-').map(Number);
	return new Date(Date.UTC(year, month - 1, date)).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', timeZone: 'UTC' });
}

export function skySaid(now: GardenSky): string {
	const parts = [now.falling ?? now.sky, degrees(now.tenths), now.wind === 'still' ? 'no wind' : now.wind];
	if (now.ground) parts.push(now.ground === 'snow' ? 'snow on the ground' : `${now.ground} on the grass`);
	return `${capital(parts.join(', '))}.`;
}

/** The moon by night, the length of the light by day. */
export function lightSaid(now: GardenSky): string {
	if (now.part !== 'night') return `Light from ${now.light[0]} to ${now.light[1]}.`;
	if (now.moon === 'new' || now.moon === 'full') return `${capital(now.moon)} moon.`;
	return now.moon.endsWith('quarter') ? `The moon is at its ${now.moon}.` : `A ${now.moon} moon, ${now.lit}% lit.`;
}
