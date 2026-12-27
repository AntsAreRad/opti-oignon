/** A note as a document a message can carry: its title as the file's name, its words as they stand. */
import { decodeNoteBody, type NoteRecord } from '$lib/api/notes';
import { noteName } from '$lib/notes/words';
import type { AttachedFile } from '$lib/types';

/** The note as a document; `typed` is what its editor holds and has not sent yet. */
export function noteDocument(note: NoteRecord, typed: { title?: string; body?: string } | null = null): AttachedFile {
	const content = typed?.body ?? decodeNoteBody(note.body_crdt_b64);
	const name = noteName(typed?.title ?? note.title).replace(/[\\/:*?"<>|]+/g, ' ').trim().slice(0, 80);
	return { filename: `${name}.md`, content, size_bytes: new TextEncoder().encode(content).length, extension: '.md' };
}
