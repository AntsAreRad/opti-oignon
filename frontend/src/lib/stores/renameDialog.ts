/**
 * The dialog that renames a chat: one, mounted by the shell, opened from the
 * sidebar, the chat's own header and the chats index alike through
 * `openRenameDialog(id, title)`.
 */

import { writable } from 'svelte/store';
import type { ConversationSummary } from '$lib/types';

/** The chat being renamed, with the title it has; null while the dialog is closed. */
export const renameDialog = writable<{ id: string; title: string } | null>(null);

/** The last chat renamed, as the server answered: a list that keeps rows of its own follows it. */
export const lastRenamed = writable<ConversationSummary | null>(null);

/** Opens the dialog on conversation `id`; an empty id opens nothing. */
export function openRenameDialog(id: string, title: string | null | undefined): void {
	if (id) renameDialog.set({ id, title: title ?? '' });
}

/** Closes the dialog. */
export function closeRenameDialog(): void {
	renameDialog.set(null);
}
