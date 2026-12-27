/**
 * What the composer's Sandbox and Code pills show and send.
 *
 * Each starts from the server's default and follows it until the user
 * presses the pill; from then on the user's choice holds for the messages
 * sent from this tab. Both are sent explicitly, on or off, because the
 * server reads a missing field as its own default. While the default is not
 * known and nothing was pressed, nothing is sent.
 *
 * The two exclude each other: a message runs in the quick sandbox or
 * through the coding agent, never both, so turning one on turns the other
 * off.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

export type RunMode = 'sandbox' | 'coding';

export interface ModeState {
	/** Whether the server can run it; null while that is not known. */
	available: boolean | null;
	/** The server's default; null while it is not known. */
	fallback: boolean | null;
	/** The user's choice; null until the pill is pressed. */
	choice: boolean | null;
}

export type RunModes = Record<RunMode, ModeState>;

export const UNKNOWN_MODES: RunModes = {
	sandbox: { available: null, fallback: null, choice: null },
	coding: { available: null, fallback: null, choice: null }
};

/** What the next message sends for a mode: on, off, or nothing (null). */
export function sent(mode: ModeState): boolean | null {
	if (mode.available === false) return null;
	return mode.choice ?? mode.fallback;
}

/** Whether the pill shows as pressed. */
export function isOn(mode: ModeState): boolean {
	return sent(mode) === true;
}

/** The modes after one pill is pressed. */
export function press(modes: RunModes, which: RunMode): RunModes {
	if (modes[which].available === false) return modes;
	const other: RunMode = which === 'sandbox' ? 'coding' : 'sandbox';
	const next = !isOn(modes[which]);
	return {
		...modes,
		[which]: { ...modes[which], choice: next },
		[other]: next ? { ...modes[other], choice: false } : modes[other]
	} as RunModes;
}
