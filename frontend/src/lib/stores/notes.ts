/**
 * Svelte stores for notes state management (N.2).
 *
 * Reactive stores and action functions over the per-user /api/notes surface,
 * mirroring stores/conversations.ts: writable stores, derived views, and async
 * actions that call $lib/api/notes and update state. The note body is opaque on
 * the wire; this store carries it as the base64 field and leaves text encoding
 * to the editor (via encodeNoteBody / decodeNoteBody in the client).
 */

import { get, writable, derived } from 'svelte/store';
import { ApiError } from '$lib/api/client';
import * as api from '$lib/api/notes';
import type { NoteState } from '$lib/notes/saver';
import { beforeSignOut } from '$lib/stores/signOut';

// -- Stores --

/** All loaded notes (most-recently-updated first, as the API returns them). */
export const notes = writable<api.NoteRecord[]>([]);

/** True while the list is loading. */
export const loading = writable<boolean>(false);

/** True once the list has been read: before that, an empty list says nothing. */
export const listed = writable<boolean>(false);

/** Why the list could not be read, or null. */
export const error = writable<string | null>(null);

/** Where each note typed in stands (lib/stores/noteSaver.ts). A note that is not `saved` holds words of its own. */
export const noteStates = writable<Record<string, NoteState>>({});

/** What came of asking for one note the list does not hold: it is not there, or why it could not be read. */
export const noteMisses = writable<Record<string, { missing: boolean; reason: string }>>({});

/** The current search query (matched against title and tags). */
export const search = writable<string>('');

// -- Derived --

/** The visible notes: non-deleted, matching the search query, pinned first. */
export const filteredNotes = derived([notes, search], ([$notes, $search]) => {
	const query = $search.trim().toLowerCase();
	const visible = $notes.filter((n) => {
		if (n.deleted) return false;
		if (!query) return true;
		const inTitle = n.title.toLowerCase().includes(query);
		const inTags = n.tags.some((t) => t.toLowerCase().includes(query));
		return inTitle || inTags;
	});
	// Stable pinned-first ordering; the API's updated-desc order is preserved
	// within each group.
	return visible
		.map((n, i) => ({ n, i }))
		.sort((a, b) => {
			if (a.n.pinned !== b.n.pinned) return a.n.pinned ? -1 : 1;
			return a.i - b.i;
		})
		.map((x) => x.n);
});

// -- Actions --

// An answer asked for before a change made here may not know of it: the change stands, and the next reading settles.
let clock = 0;
let readings = 0;
const changed = new Map<string, number>();
const newest = (a: api.NoteRecord, b: api.NoteRecord) => (a.updated_at < b.updated_at ? 1 : -1);

let reader = 0;
/** `act`, for the reader of now: an answer that comes once they signed out does nothing. */
export function forReader<T extends unknown[]>(act: (...given: T) => void): (...given: T) => void {
	const asking = reader;
	return (...given) => {
		if (asking === reader) act(...given);
	};
}

/** Puts a note as the server answered it, unless a later answer is already here. A write accepted over the version
 *  listed (`over`) follows it, whatever the clocks say: another device's may run ahead. */
export function keepNote(note: api.NoteRecord, over?: string): void {
	changed.set(note.id, ++clock);
	notes.update((list) => {
		const at = list.findIndex((one) => one.id === note.id);
		if (at < 0) return [note, ...list];
		const listed = list[at].updated_at;
		return listed > note.updated_at && listed !== over ? list : list.map((one, i) => (i === at ? note : one));
	});
}

export function dropNote(id: string): void {
	changed.set(id, ++clock);
	notes.update((list) => list.filter((one) => one.id !== id));
}

/** Another reader signs in: nothing of this one's stays. */
export function forgetNotes(): void {
	reader += 1;
	readings += 1;
	changed.clear();
	notes.set([]);
	noteStates.set({});
	noteMisses.set({});
	listed.set(false);
}

beforeSignOut({ settle: async () => true, drop: forgetNotes });

/** Load the user's notes (tombstoned notes excluded). A note changed here meanwhile, or holding words, is left as is. */
export async function loadNotes(): Promise<void> {
	const asked = clock;
	const reading = ++readings;
	loading.set(true);
	error.set(null);
	try {
		const list = await api.listNotes({ include_deleted: false });
		if (reading !== readings) return;
		const states = get(noteStates);
		const ours = (id: string) => (changed.get(id) ?? 0) > asked || (states[id] ?? 'saved') !== 'saved';
		notes.update((local) =>
			[...local.filter((one) => ours(one.id)), ...list.filter((one) => !ours(one.id))].sort(newest)
		);
		listed.set(true);
	} catch (err: unknown) {
		if (reading === readings) error.set(err instanceof Error ? err.message : 'Failed to load notes');
	} finally {
		if (reading === readings) loading.set(false);
	}
}

/** Reads one note the list does not hold: the list stops at a number, and may not have come. */
export async function readNote(id: string): Promise<void> {
	noteMisses.update(({ [id]: _, ...others }) => others);
	const keep = forReader(keepNote);
	const miss = forReader((why: { missing: boolean; reason: string }) => noteMisses.update((all) => ({ ...all, [id]: why })));
	try {
		keep(await api.getNote(id));
	} catch (err: unknown) {
		const missing = err instanceof ApiError && err.status === 404;
		const reason = err instanceof Error ? err.message : 'no reason was given';
		miss({ missing, reason });
	}
}

/** Create a note and put it in the list. Return the new id. The caller says a failure. */
export async function createNote(input: api.NoteCreate): Promise<string> {
	const keep = forReader(keepNote);
	const note = await api.createNote(input);
	keep(note);
	return note.id;
}

/**
 * Toggle a note's phone-sync opt-in (mobile_allowed). CONFIRMED posture by
 * construction: the row is replaced from the PATCH response, so the
 * rendered flag is only ever the server's truth -- never an optimistic local
 * flip. The flag rides the existing PATCH leg; the backend writes it through
 * its dedicated setter only (N9-D3). Return the updated note.
 */
export async function toggleMobileAllowed(
	note: api.NoteRecord
): Promise<api.NoteRecord> {
	const keep = forReader(keepNote);
	const updated = await api.updateNote(note.id, { mobile_allowed: !note.mobile_allowed });
	keep(updated, note.updated_at);
	return updated;
}

/** Soft-delete a note (tombstone) and remove it from the list; one already deleted is so. The caller says a failure. */
export async function removeNote(id: string): Promise<void> {
	try {
		await api.deleteNote(id);
	} catch (err: unknown) {
		if (!(err instanceof ApiError && err.status === 404)) throw err;
	}
	dropNote(id);
}
