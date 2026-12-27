/**
 * How full the open conversation's context is, as the server counts it.
 *
 * The one place that asks: the composer's gauge and the Inspector's Context
 * tab both read this store. The chat frame asks again when the conversation
 * or the model changes and when a reply ends.
 */

import { writable, type Readable } from 'svelte/store';
import { getContextHealth } from '$lib/api/context';
import type { ContextHealthResponse } from '$lib/types';

export interface ContextHealth {
	data: ContextHealthResponse | null;
	loading: boolean;
	error: string | null;
}

const EMPTY: ContextHealth = { data: null, loading: false, error: null };
const state = writable<ContextHealth>(EMPTY);

export const contextHealth: Readable<ContextHealth> = { subscribe: state.subscribe };

// The conversation the data is about, and the last request: an answer that a
// later request overtook is dropped.
let shownFor: string | null = null;
let asked = 0;

/** Asks for the conversation's context; none clears it. */
export async function refreshContextHealth(conversationId: string | null, model: string | null): Promise<void> {
	const mine = ++asked;
	if (!conversationId) {
		shownFor = null;
		state.set(EMPTY);
		return;
	}
	// Another conversation's figures never stand in for this one's.
	const keep = shownFor === conversationId;
	shownFor = conversationId;
	state.update((now) => ({ data: keep ? now.data : null, loading: true, error: null }));
	try {
		const data = await getContextHealth(conversationId, model ?? undefined);
		if (mine === asked) state.set({ data, loading: false, error: null });
	} catch (error) {
		if (mine !== asked) return;
		const failure = error as { detail?: unknown; message?: unknown };
		const reason = [failure?.detail, failure?.message].find((text) => typeof text === 'string' && text);
		state.set({ data: null, loading: false, error: (reason as string) ?? 'The context could not be read.' });
	}
}
