/**
 * The server-wide switches, one row each: the name, what it does, and how
 * long a change lasts. The words on screen come from this table alone, so a
 * switch the server forgets on restart never reads as saved.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

export interface SwitchRow {
	label: string;
	effect: string;
	/** Whether the server writes the change to its configuration. */
	saved: boolean;
	/** Said when the server cannot run it. */
	missing: string;
}

export const SWITCH_ROWS = {
	cache: {
		label: 'Semantic cache',
		effect: 'Answers a repeated single question from the cache, outside conversations.',
		saved: false,
		missing: 'Not available on this server.'
	},
	cascading: {
		label: 'Cascading',
		effect: 'Tries a small model first and moves to a larger one when needed.',
		saved: true,
		missing: 'Not available on this server.'
	},
	humanizer: {
		label: 'Output humanizer',
		effect: 'Rewrites answers in a less mechanical style.',
		saved: false,
		missing: 'Not available on this server.'
	},
	sandbox: {
		label: 'Sandbox by default',
		effect: 'New messages start with Sandbox on; the composer can turn it off.',
		saved: false,
		missing: 'Needs bubblewrap, which is not installed.'
	},
	coding: {
		label: 'Coding agent by default',
		effect: 'New messages start with Code on; the composer can turn it off.',
		saved: false,
		missing: 'Needs bubblewrap, which is not installed.'
	}
} satisfies Record<string, SwitchRow>;

/** The text under a switch; `unknown` while its state could not be read. */
export function switchNote(row: SwitchRow, available: boolean, unknown: boolean): string {
	if (!available) return row.missing;
	const lasts = row.saved ? 'Saved.' : 'Lasts until the server restarts.';
	return unknown ? `${row.effect} ${lasts} State not known yet.` : `${row.effect} ${lasts}`;
}
