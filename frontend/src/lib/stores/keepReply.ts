/**
 * Where a finished reply can be kept: a new note, or a long document of the
 * project the open chat belongs to. The documents are asked for once for a
 * chat, not once for a reply, and only while a reply is on the screen.
 */
import { derived, type Readable } from 'svelte/store';
import { goto } from '$app/navigation';
import { encodeNoteBody } from '$lib/api/notes';
import { addParagraph, listLongDocuments, readLongDocument, type LongDocumentLine } from '$lib/api/writing';
import { asNote } from '$lib/notes/words';
import { lastSection, plainWords } from '$lib/writing/words';
import { createNote } from '$lib/stores/notes';
import { addToast } from '$lib/stores/notifications';
import { conversationProjectId } from '$lib/stores/projects';

/** The long documents of the open chat's project; none until they are known. */
export const documentsNear: Readable<LongDocumentLine[]> = derived(
	conversationProjectId,
	(project, set) => {
		let left = false;
		set([]);
		if (project) listLongDocuments(project).then((held) => { if (!left) set(held); }, () => {});
		return () => (left = true);
	},
	[] as LongDocumentLine[]
);

const said = (message: string, href: string) =>
	addToast(message, 'success', 6000, { action: { label: 'Open', run: async () => goto(href) } });

/** Keeps the reply as a new note. */
export async function keepAsNote(reply: string, model: string | null | undefined): Promise<void> {
	const { title, body } = asNote(reply, model);
	const id = await createNote({ title, body_crdt_b64: encodeNoteBody(body) });
	said('Kept as a note.', `/notes/${encodeURIComponent(id)}`);
}

/** Puts the reply's words at the end of a long document. They come with no source, as the document says of them. */
export async function keepInDocument(reply: string, line: LongDocumentLine): Promise<void> {
	const held = await readLongDocument(line.project_id, line.id);
	const section = lastSection(held.document);
	if (section === null) throw new Error('This document has no section yet: give it a plan first.');
	await addParagraph(line.project_id, line.id, held.revision, section, plainWords(reply));
	said(`Added at the end of "${held.document.sections[section].title}".`,
		`/projects/${encodeURIComponent(line.project_id)}/write/${encodeURIComponent(line.id)}`);
}
