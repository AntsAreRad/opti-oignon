/**
 * Typed API functions for conversation endpoints.
 */

import { apiGet, apiPost, apiPut, apiDelete, apiPatch } from './client';
import type { Draft } from '$lib/chat/drafts';
import type {
	ConversationSummary,
	ConversationDetail,
	ConversationCreate,
	ConversationPlaces,
	ConversationTitle,
	MessageItem
} from '$lib/types';

/**
 * The conversations, newest first. With `q`, the server searches titles and
 * messages and returns at most `limit` matches (it takes no offset then);
 * without, it lists them a page at a time from `offset`. Aborting `signal`
 * stops the request.
 */
export async function listConversations(params?: {
	q?: string;
	limit?: number;
	offset?: number;
	signal?: AbortSignal;
}): Promise<ConversationSummary[]> {
	const queryParams: Record<string, string> = {};
	if (params?.q) queryParams.q = params.q;
	if (params?.limit) queryParams.limit = String(params.limit);
	if (params?.offset !== undefined && !params?.q) queryParams.offset = String(params.offset);
	return apiGet('/api/conversations', queryParams, params?.signal);
}

export async function getConversation(id: string): Promise<ConversationDetail> {
	return apiGet<ConversationDetail>(`/api/conversations/${id}`);
}

export async function createConversation(
	data?: ConversationCreate
): Promise<ConversationSummary> {
	return apiPost<ConversationSummary>('/api/conversations', data ?? {});
}

/** Rename: the server folds the title to one line and answers the summary it kept. */
export async function renameConversation(id: string, title: string): Promise<ConversationSummary> {
	return apiPatch<ConversationSummary>(`/api/conversations/${id}`, { title });
}

/** Give the title back to the server's rule: derived from the words typed in the first turns. */
export async function automaticTitle(id: string): Promise<ConversationSummary> {
	return apiPost<ConversationSummary>(`/api/conversations/${id}/title/auto`, {});
}

/** The title as it stands and whether the local model is refining it; while it is, `retry_after_ms` says when to ask again. */
export async function getConversationTitle(id: string): Promise<ConversationTitle> {
	return apiGet<ConversationTitle>(`/api/conversations/${id}/title`);
}

/** What was typed for the conversation and not sent; an empty text when there is nothing. */
export async function getDraft(id: string): Promise<Draft> {
	return apiGet<Draft>(`/api/conversations/${id}/draft`);
}

/** Keeps what is typed for the conversation; an empty text lets go of it. In Bulbe the server keeps nothing. */
export async function putDraft(id: string, draft: Draft): Promise<void> {
	await apiPut<{ kept: boolean }>(`/api/conversations/${id}/draft`, draft);
}

/** The pinned chats, and the project each chat is in. */
export async function getPlaces(): Promise<ConversationPlaces> {
	return apiGet<ConversationPlaces>('/api/conversations/places');
}

/** Keeps a chat before the others in their list, or no longer. */
export async function pinConversation(id: string, pinned: boolean): Promise<void> {
	await apiPut<{ pinned: boolean }>(`/api/conversations/${id}/pin`, { pinned });
}

export async function deleteConversation(id: string): Promise<void> {
	await apiDelete<void>(`/api/conversations/${id}`);
}

export async function getMessages(id: string): Promise<MessageItem[]> {
	return apiGet<MessageItem[]>(`/api/conversations/${id}/messages`);
}
