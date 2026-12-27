/**
 * The one saver of the notes being typed (lib/notes/saver.ts), over the notes' API, and what becomes of words the
 * server did not take. It outlives the editor and the Notes page: what is held is sent, tried again and asked about
 * on closing the tab, whatever page is open, and a failure no editor shows is said once.
 */
import { get } from 'svelte/store';
import { ApiError } from '$lib/api/client';
import { decodeNoteBody, encodeNoteBody, getNote, updateNote, type NoteRecord, type NoteUpdate } from '$lib/api/notes';
import { noteSaver, rest, type NotePatch, type NoteText, type Sent } from '$lib/notes/saver';
import { clash, noteName } from '$lib/notes/words';
import { createNote, dropNote, forReader, keepNote, noteStates, notes } from '$lib/stores/notes';
import { toastError } from '$lib/stores/notifications';
import { beforeSignOut } from '$lib/stores/signOut';

export const textOf = (note: NoteRecord): NoteText => ({
	title: note.title,
	body: decodeNoteBody(note.body_crdt_b64),
	tags: note.tags,
	pinned: note.pinned
});

function wire(patch: NotePatch): NoteUpdate {
	const { title, body, tags, pinned } = patch;
	return {
		...(title === undefined ? {} : { title: noteName(title) }),
		...(body === undefined ? {} : { body_crdt_b64: encodeNoteBody(body) }),
		...(tags === undefined ? {} : { tags }),
		...(pinned === undefined ? {} : { pinned })
	};
}

const answered = (error: unknown, status: number) => error instanceof ApiError && error.status === status;

/** What was sent of a note without an answer: the server may have it. */
const tried = new Map<string, NotePatch[]>();

/** Sends the fields typed in. A note changed elsewhere in other fields takes them; in the same one, nothing is sent. */
async function send(id: string, patch: NotePatch, base: NoteRecord): Promise<Sent<NoteRecord>> {
	let over = base;
	const keep = forReader(keepNote);
	for (;;) {
		try {
			const kept = await updateNote(id, { ...wire(patch), base_updated_at: over.updated_at });
			tried.delete(id);
			keep(kept, over.updated_at);
			return { base: kept };
		} catch (error) {
			if (answered(error, 404)) return { base, stuck: 'gone' };
			if (!answered(error, 409)) {
				tried.set(id, [...(tried.get(id) ?? []), patch].slice(-20));
				throw error;
			}
		}
		try {
			over = await getNote(id);
		} catch (error) {
			if (answered(error, 404)) return { base, stuck: 'gone' };
			throw error;
		}
		if (clash(textOf(base), patch, textOf(over), tried.get(id))) return { base: over, stuck: 'changed' };
	}
}

/** The editors on screen: each says itself where its note stands. */
export const shownNotes = new Set<string>();
const warned = new Set<string>();

export const saver = noteSaver<NoteRecord>(
	send,
	(id, state) => {
		noteStates.update((all) => ({ ...all, [id]: state }));
		if (state === 'saved') warned.delete(id);
		else if (state !== 'waiting' && state !== 'saving' && !shownNotes.has(id) && !warned.has(id)) {
			warned.add(id);
			toastError('What you typed in a note is not saved yet. It is kept while this tab stays open: see Notes.');
		}
	},
	(act, ms) => setTimeout(act, ms),
	(timer) => clearTimeout(timer as ReturnType<typeof setTimeout>),
	(base, patch, now) => clash(textOf(base), patch, textOf(now))
);

/** Puts the words held for a note in a new one, and lets the old one be what the server says. The new note's id. */
export async function keepAsNew(note: NoteRecord): Promise<string> {
	const words = saver.held(note.id) ?? {};
	const { title, body_crdt_b64, tags, pinned } = { ...note, ...wire(words) };
	const id = await createNote({ title, body_crdt_b64, tags, pinned });
	// What was typed while it was made goes to it too.
	const since = rest(saver.held(note.id) ?? {}, words);
	const made = get(notes).find((one) => one.id === id);
	if (made && Object.keys(since).length > 0) saver.edit(id, since, made);
	await letGo(note.id);
	return id;
}

/** Lets go of the words held for a note: it is then what the server holds, or no more. */
export async function letGo(id: string): Promise<void> {
	const server = saver.base(id);
	const gone = get(noteStates)[id] === 'gone';
	tried.delete(id);
	await saver.forget(id);
	if (gone) dropNote(id);
	else if (server) keepNote(server);
}

beforeSignOut({
	settle: () => saver.flush(),
	drop: () => {
		tried.clear();
		void saver.forget();
	}
});

if (typeof window !== 'undefined') {
	window.addEventListener('beforeunload', (event) => {
		if (!saver.unsaved()) return;
		void saver.flush();
		event.preventDefault();
	});
	window.addEventListener('online', () => void saver.flush());
	document.addEventListener('visibilitychange', () => void saver.flush());
}
