/**
 * Svelte stores for conversation state management.
 *
 * Provides reactive stores and action functions for conversation CRUD.
 */

import { writable, derived, get } from 'svelte/store';
import type { ConversationSummary, ConversationDetail, MessageItem } from '$lib/types';
import { ApiError } from '$lib/api/client';
import * as api from '$lib/api/conversations';
import { getConversationBinding, handOver } from '$lib/api/sandbox';
import { drafts } from '$lib/stores/chatDrafts';
import { beforeSignOut } from '$lib/stores/signOut';

// -- Stores --

/** Liste des conversations (sidebar). */
export const conversations = writable<ConversationSummary[]>([]);

/** Active conversation ID. */
export const activeConversationId = writable<string | null>(null);

/** Messages of the active conversation. */
export const messages = writable<MessageItem[]>([]);

/** Chargement en cours. */
export const loading = writable<boolean>(false);

/** Chargement des messages en cours. */
export const messagesLoading = writable<boolean>(false);

/** Erreur courante. */
export const error = writable<string | null>(null);

/** Conversation active derivee. */
export const activeConversation = derived(
	[conversations, activeConversationId],
	([$conversations, $activeId]) => {
		if (!$activeId) return null;
		return $conversations.find((c) => c.id === $activeId) ?? null;
	}
);

// -- Turns the server does not hold --

interface Unsaved {
	turns: MessageItem[];
	/** How many times the first of them, a question, had been asked in the same words before it. */
	same: number;
}

/** What a chat shows and the server does not hold: the question being answered, a reply that was cut short. */
const unsaved = new Map<string, Unsaved>();

/** Holds a chat's unsaved turns in place of those before, or lets go of them. */
export function holdUnsaved(id: string, turns: MessageItem[]): void {
	const before = unsaved.get(id);
	if (turns.length === 0) unsaved.delete(id);
	else if (before && asks(before.turns[0], turns[0])) unsaved.set(id, { turns, same: before.same });
	else {
		// Read when a question is asked, its chat on screen.
		const gone = before?.turns ?? [];
		unsaved.set(id, { turns, same: get(messages).filter((one) =>
			asks(one, turns[0]) && !turns.includes(one) && !gone.includes(one)).length });
	}
}

/** Whether `one` asks `question`, word for word. */
function asks(one: MessageItem, question: MessageItem): boolean {
	return one.role === 'user' && one.content === question.content;
}

/** The turns of a chat the server does not hold. */
export function heldUnsaved(id: string): MessageItem[] {
	return unsaved.get(id)?.turns ?? [];
}

/** Whether the server's messages hold the unsaved question after all. */
function savedAfterAll(held: Unsaved, saved: MessageItem[]): boolean {
	const [first] = held.turns;
	return first.role === 'user' && saved.filter((one) => asks(one, first)).length > held.same;
}

/** Whether the question of a chat's unsaved turns is saved, read from the server now. */
export async function questionSaved(id: string): Promise<boolean> {
	const held = unsaved.get(id);
	if (held?.turns[0].role !== 'user') return true;
	return savedAfterAll(held, await api.getMessages(id));
}

/** The server's messages, then the turns it does not hold. */
function withUnsaved(id: string, saved: MessageItem[]): MessageItem[] {
	const held = unsaved.get(id);
	if (!held) return saved;
	return savedAfterAll(held, saved) ? saved : [...saved, ...held.turns];
}

/** Changes a chat's messages on screen: another chat's stay as they are. */
export function changeMessages(id: string, change: (list: MessageItem[]) => MessageItem[]): void {
	if (get(activeConversationId) === id) messages.update(change);
}

/** Another reader signs in: nothing of this one's stays. */
beforeSignOut({
	settle: async () => true,
	drop: () => {
		unsaved.clear();
		conversations.set([]);
		activeConversationId.set(null);
		messages.set([]);
	}
});

// -- Actions --

/** Charge la liste des conversations depuis l'API. */
export async function loadConversations(): Promise<void> {
	loading.set(true);
	error.set(null);
	try {
		const list = await api.listConversations({ limit: 100 });
		conversations.set(list);
		// A title the local model is refining: watched until the server says it is done.
		for (const c of list) if (c.title_pending) watchTitle(c.id);
	} catch (err: unknown) {
		const msg = err instanceof Error ? err.message : 'Failed to load conversations';
		error.set(msg);
		conversations.set([]);
	} finally {
		loading.set(false);
	}
}

/** The conversations whose title is being watched while the local model refines it. */
const watched = new Set<string>();

/**
 * Watch a conversation's title while the local model refines it: ask the server again only when it says to
 * (`retry_after_ms`, never a delay of the client's own), and put the title it answers in the list once nothing is
 * pending. Stops when the server says nothing is pending, when the conversation is no longer in the list, or when a
 * request fails; one watcher per conversation.
 */
export function watchTitle(id: string): void {
	if (watched.has(id)) return;
	watched.add(id);
	const ask = async (): Promise<void> => {
		let again: number | null = null;
		try {
			const answer = await api.getConversationTitle(id);
			const listed = get(conversations).some((c) => c.id === id);
			if (listed && answer.title_pending && typeof answer.retry_after_ms === 'number') {
				again = answer.retry_after_ms;
			} else if (listed) {
				conversations.update((list) =>
					list.map((c) =>
						c.id === id
							? { ...c, title: answer.title, title_source: answer.title_source, title_pending: false }
							: c
					)
				);
			}
		} catch {
			again = null;
		}
		if (again === null) {
			watched.delete(id);
			return;
		}
		setTimeout(ask, again);
	};
	void ask();
}

/** The title of a conversation the list does not hold, asked of the server; null when it is not there any more,
 * undefined when it could not be read. */
export async function titleElsewhere(id: string): Promise<string | null | undefined> {
	try {
		return (await api.getConversationTitle(id)).title;
	} catch (err: unknown) {
		return err instanceof ApiError && err.status === 404 ? null : undefined;
	}
}

/** Select a conversation and load its messages. */
export async function selectConversation(id: string): Promise<void> {
	activeConversationId.set(id);
	error.set(null);
	messagesLoading.set(true);
	try {
		const msgs = withUnsaved(id, await api.getMessages(id));
		// Another chat was opened, or started, meanwhile: these are not its messages.
		if (get(activeConversationId) !== id) return;
		messages.set(msgs);
	} catch (err: unknown) {
		if (get(activeConversationId) !== id) return;
		const msg = err instanceof Error ? err.message : 'Failed to load messages';
		error.set(msg);
		messages.set([]);
	} finally {
		if (get(activeConversationId) === id) messagesLoading.set(false);
	}
}

/** Create a new conversation and select it. Return the ID. */
export async function createNewConversation(data?: {
	title?: string;
	model?: string;
	preset?: string;
}): Promise<string> {
	error.set(null);
	try {
		const conv = await api.createConversation(data);
		conversations.update((list) => [conv, ...list]);
		activeConversationId.set(conv.id);
		messages.set([]);
		messagesLoading.set(false);
		return conv.id;
	} catch (err: unknown) {
		const msg = err instanceof Error ? err.message : 'Failed to create conversation';
		error.set(msg);
		throw err;
	}
}

/** A new conversation that has its place before it is used. One that cannot be put there is not kept. */
export async function createConversationIn(place: (id: string) => Promise<unknown>): Promise<string> {
	const id = await createNewConversation();
	try {
		await place(id);
	} catch (err: unknown) {
		await deleteConv(id).catch(() => {});
		throw err;
	}
	return id;
}

/** A new conversation that holds the workspace of this one, and what its last agent run left there. */
export async function createConversationAfter(from: string): Promise<string> {
	return createConversationIn(async (id) => {
		try {
			await handOver(from, id);
		} catch (failure) {
			// An answer that was lost is no refusal: where the workspace is says which.
			if (!(await getConversationBinding(id)).session_id) throw failure;
		}
	});
}

/** Renomme une conversation. */
export async function renameConv(id: string, title: string): Promise<ConversationSummary> {
	error.set(null);
	try {
		// The title the server kept, folded to one line, not the one typed.
		const summary = await api.renameConversation(id, title);
		conversations.update((list) =>
			list.map((c) =>
				c.id === id ? { ...c, title: summary.title, title_source: summary.title_source } : c
			)
		);
		return summary;
	} catch (err: unknown) {
		const msg = err instanceof Error ? err.message : 'Failed to rename conversation';
		error.set(msg);
		throw err;
	}
}

/** Give a conversation's title back to the server's rule; the summary it answers replaces the entry. */
export async function automaticTitleConv(id: string): Promise<ConversationSummary> {
	error.set(null);
	try {
		const summary = await api.automaticTitle(id);
		conversations.update((list) =>
			list.map((c) =>
				c.id === id ? { ...c, title: summary.title, title_source: summary.title_source } : c
			)
		);
		return summary;
	} catch (err: unknown) {
		const msg = err instanceof Error ? err.message : 'Failed to restore the automatic title';
		error.set(msg);
		throw err;
	}
}

/** Delete a conversation. */
export async function deleteConv(id: string): Promise<void> {
	error.set(null);
	try {
		await api.deleteConversation(id);
		drafts.drop(id);
		conversations.update((list) => list.filter((c) => c.id !== id));

		// Si la conversation active est supprimee, deselectionner
		const currentId = get(activeConversationId);
		if (currentId === id) {
			activeConversationId.set(null);
			messages.set([]);
		}
	} catch (err: unknown) {
		const msg = err instanceof Error ? err.message : 'Failed to delete conversation';
		error.set(msg);
		throw err;
	}
}
