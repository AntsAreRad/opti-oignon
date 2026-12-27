/**
 * The branch being prepared, kept while the Inspector is closed: on a phone
 * the message is picked in the thread, under the sheet that asked for it.
 */

import { writable } from 'svelte/store';

/** The message a new branch would start from, picked in the thread. */
export const forkPoint = writable<number | null>(null);

/** The branch the Branches tab is on; null for the main one. */
export const activeBranch = writable<string | null>(null);

/** The name typed for the new branch. */
export const forkName = writable<string>('');

/** Another conversation: nothing of the last one's branch is kept. */
export function resetFork(): void {
	forkPoint.set(null);
	activeBranch.set(null);
	forkName.set('');
}
