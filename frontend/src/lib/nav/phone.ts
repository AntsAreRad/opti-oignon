/**
 * How the shell frames a page on a phone: which header it wears, and the tabs of the bar at its foot.
 *
 * Home names the app, the machine and the space; a conversation names itself and keeps no tab bar, so the composer
 * has the foot of the screen to itself; every other page has its title and the drawer's opener. The tabs are the Use
 * pages of the destination table, without the settings pages, which the space sheet leads to; Workshop pages, one
 * list among ten, are reached from the drawer.
 *
 * A pure function: the shell hands in the space and the destinations it shows.
 */

import type { Destination, Space } from './destinations';

export type PhoneHeaderVariant = 'home' | 'chat' | 'page';

export interface PhoneFrame {
	header: PhoneHeaderVariant;
	/** Empty where the page has no bar. */
	tabs: Destination[];
}

/** What a 320 px screen holds with 44 px targets and their names. */
export const MAX_TABS = 5;

export function phoneFrame(pathname: string, space: Space, shown: readonly Destination[]): PhoneFrame {
	const path = pathname.replace(/\/+$/, '') || '/';
	if (/^\/chat\/[^/]/.test(path)) return { header: 'chat', tabs: [] };
	const tabs = space === 'use' ? shown.filter((d) => d.space === 'use' && !d.settings).slice(0, MAX_TABS) : [];
	return { header: path === '/' ? 'home' : 'page', tabs };
}
