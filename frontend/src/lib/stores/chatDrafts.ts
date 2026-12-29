/**
 * The drafts of the chats, of Home and of the projects' pages (lib/chat/drafts.ts).
 *
 * A chat's draft is kept by the server with the chat, encrypted as its messages are, and goes with it: nothing typed
 * is written in the browser's own storage. Home and a project's page have no chat to keep it with: what is typed there
 * is held while the tab stays open, and so are the files put beside a message, and a command for a plugin, which may
 * carry a password. In Bulbe the server keeps none.
 */
import { ApiError } from '$lib/api/client';
import { getDraft, putDraft } from '$lib/api/conversations';
import { draftKeeper } from '$lib/chat/drafts';
import { looksLikeCommand } from '$lib/plugins/words';
import { beforeSignOut } from '$lib/stores/signOut';
import type { AttachedFile, AttachedImage } from '$lib/types';

/** The place of a composer that starts a chat: Home's, or a project's page. */
const STARTS = 'start:';
export const startsAt = (page: string) => `${STARTS}${page}`;

export const drafts = draftKeeper(
	(place, draft) => !place.startsWith(STARTS) && !looksLikeCommand(draft.text),
	async (place, draft) => {
		try {
			await putDraft(place, draft);
		} catch (error) {
			// The chat is gone, or the words are more than a draft may hold: asking again changes nothing.
			if (!(error instanceof ApiError && (error.status === 404 || error.status === 422))) throw error;
		}
	},
	(place) => getDraft(place),
	(act, ms) => setTimeout(act, ms),
	(timer) => clearTimeout(timer as ReturnType<typeof setTimeout>)
);

interface Files {
	images: AttachedImage[];
	files: AttachedFile[];
}

const files = new Map<string, Files>();

/** Sets aside the files put beside a message that is not on screen any more. */
export function setAside(place: string, held: Files): void {
	letFilesGo(place);
	if (held.images.length + held.files.length > 0) files.set(place, held);
}

/** Gives back the files set aside for a place; they are then the composer's again. */
export function takeBack(place: string): Files {
	const held = files.get(place) ?? { images: [], files: [] };
	files.delete(place);
	return held;
}

/** Lets go of the files set aside for a place: their message was sent. */
export function letFilesGo(place: string): void {
	for (const image of files.get(place)?.images ?? []) if (image.preview_url) URL.revokeObjectURL(image.preview_url);
	files.delete(place);
}

beforeSignOut({
	settle: () => drafts.flush(),
	drop: () => {
		drafts.forget();
		[...files.keys()].forEach(letFilesGo);
	}
});

if (typeof window !== 'undefined') {
	window.addEventListener('beforeunload', () => void drafts.flush());
	document.addEventListener('visibilitychange', () => void drafts.flush());
}
