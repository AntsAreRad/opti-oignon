/**
 * Svelte stores for project state management.
 *
 * Provides reactive stores and action functions for project CRUD,
 * file management, conversation linking, and context operations.
 * Follows the same pattern as conversations.ts.
 */

import { writable, derived, get } from 'svelte/store';
import type {
	ProjectInfo,
	ProjectDetailInfo,
	ProjectFileInfo,
	ProjectOutputInfo,
	ProjectContextPreview,
	ProjectFileSummary,
} from '$lib/types';
import { ApiError } from '$lib/api/client';
import * as api from '$lib/api/projects';
import { activeConversationId } from '$lib/stores/conversations';
import { beforeSignOut } from '$lib/stores/signOut';

// =========================================================================
// STORES
// =========================================================================

/** List of all projects. */
export const projects = writable<ProjectInfo[]>([]);

/** Currently selected project ID. */
export const activeProjectId = writable<string | null>(null);

/** Full detail of the active project (loaded on demand). */
export const activeProjectDetail = writable<ProjectDetailInfo | null>(null);

/** Loading state for project list. */
export const projectsLoading = writable<boolean>(false);

/** True once the list has been read: before that, an empty list says nothing. */
export const projectsRead = writable<boolean>(false);

/** Why the active project could not be read: not there any more, or a reason. */
export const detailFailure = writable<{ missing: boolean; reason: string } | null>(null);

/** Loading state for project detail. */
export const detailLoading = writable<boolean>(false);

/** Why the list could not be read, or null. An action's failure is its caller's to say. */
export const projectError = writable<string | null>(null);

/** Project linked to the current conversation (set externally). */
export const conversationProjectId = writable<string | null>(null);

// The last time the conversation's project was asked for or changed: an
// answer that something later overtook is dropped.
let projectAsked = 0;

/** Finds the project a conversation is linked to; none is shown meanwhile. */
export async function loadConversationProject(conversationId: string | null): Promise<void> {
	const mine = ++projectAsked;
	conversationProjectId.set(null);
	if (!conversationId) return;
	try {
		if (get(projects).length === 0) await loadProjects();
		const linked = await Promise.all(
			get(projects).map(async (project) => {
				const conversations = await api.listProjectConversations(project.id);
				const link = conversations.find((c) => c.conversation_id === conversationId);
				return link ? { id: project.id, at: link.linked_at } : null;
			})
		);
		// Of several, the one linked last, as the server reads it.
		const last = linked.filter((link) => link !== null).sort((a, b) => b.at.localeCompare(a.at))[0];
		if (mine === projectAsked) conversationProjectId.set(last?.id ?? null);
	} catch {
		// Not known: no project is named.
	}
}

/** Derived: active project summary from the list. */
export const activeProject = derived(
	[projects, activeProjectId],
	([$projects, $activeId]) => {
		if (!$activeId) return null;
		return $projects.find((p) => p.id === $activeId) ?? null;
	}
);

/** Derived: project linked to the current conversation. */
export const conversationProject = derived(
	[projects, conversationProjectId],
	([$projects, $projId]) => {
		if (!$projId) return null;
		return $projects.find((p) => p.id === $projId) ?? null;
	}
);

// =========================================================================
// PROJECT CRUD ACTIONS
// =========================================================================

// Who reads: a list that comes back after a sign-out is another reader's.
let reader = 0;

/** Load the list of all projects from the API. */
export async function loadProjects(): Promise<void> {
	projectsLoading.set(true);
	projectError.set(null);
	try {
		const mine = reader;
		const list = await api.listProjects();
		if (mine !== reader) return;
		projects.set(list);
		projectsRead.set(true);
	} catch (err: unknown) {
		const msg = err instanceof Error ? err.message : 'Failed to load projects';
		projectError.set(msg);
	} finally {
		projectsLoading.set(false);
	}
}

/**
 * Read a project whole and make it the active one. One already on screen stays while it is read again; an answer that
 * comes after another project was asked for is let go.
 */
export async function selectProject(projectId: string): Promise<void> {
	if (get(activeProjectDetail)?.id !== projectId) activeProjectDetail.set(null);
	activeProjectId.set(projectId);
	detailLoading.set(true);
	detailFailure.set(null);
	try {
		const detail = await api.getProject(projectId);
		if (get(activeProjectId) === projectId) activeProjectDetail.set(detail);
	} catch (err: unknown) {
		if (get(activeProjectId) !== projectId) return;
		const missing = err instanceof ApiError && err.status === 404;
		if (missing) activeProjectDetail.set(null);
		detailFailure.set({ missing, reason: err instanceof Error ? err.message : 'no reason was given' });
	} finally {
		if (get(activeProjectId) === projectId) detailLoading.set(false);
	}
}

/** Create a new project. Returns the created project. */
export async function createProject(data: {
	name: string;
	description?: string;
	system_instructions?: string;
	settings?: Record<string, unknown>;
}): Promise<ProjectInfo> {
	const project = await api.createProject(data);
	projects.update((list) => [project, ...list]);
	return project;
}

/** Update an existing project. */
export async function updateProject(
	projectId: string,
	data: {
		name?: string;
		description?: string;
		system_instructions?: string;
		settings?: Record<string, unknown>;
	}
): Promise<void> {
	const updated = await api.updateProject(projectId, data);
	// Update in list
	projects.update((list) =>
		list.map((p) => (p.id === projectId ? { ...p, ...updated } : p))
	);
	// Update detail if viewing
	const detail = get(activeProjectDetail);
	if (detail && detail.id === projectId) {
		activeProjectDetail.update((d) =>
			d ? { ...d, ...updated } : d
		);
	}
}

/** Delete a project; what could not be removed now is answered, named. */
export async function deleteProject(projectId: string): Promise<string[]> {
	const answer = await api.deleteProject(projectId);
	projects.update((list) => list.filter((p) => p.id !== projectId));
	// Clear active if it was the deleted one
	const currentId = get(activeProjectId);
	if (currentId === projectId) {
		activeProjectId.set(null);
		activeProjectDetail.set(null);
	}
	return answer.not_forgotten ?? [];
}

// =========================================================================
// FILE ACTIONS
// =========================================================================

/** Upload a file to the active project. Returns the file info. */
export async function uploadFile(projectId: string, file: File): Promise<ProjectFileInfo> {
	const pf = await api.uploadProjectFile(projectId, file);
	// Update detail if viewing this project
	const detail = get(activeProjectDetail);
	if (detail && detail.id === projectId) {
		activeProjectDetail.update((d) =>
			d ? { ...d, files: [...d.files, pf] } : d
		);
	}
	return pf;
}

/** Delete a file from a project; what could not be removed now is answered, named. */
export async function deleteFile(projectId: string, fileId: string): Promise<string[]> {
	const answer = await api.deleteProjectFile(projectId, fileId);
	const detail = get(activeProjectDetail);
	if (detail && detail.id === projectId) {
		activeProjectDetail.update((d) =>
			d ? { ...d, files: d.files.filter((f) => f.id !== fileId) } : d
		);
	}
	return answer.not_forgotten ?? [];
}

/**
 * Index a single file. Updates its indexed status and chunk count in the
 * store; its summary and key terms stay as they were until the project is
 * read again (the answer counts them, it does not carry them).
 */
export async function indexFile(
	projectId: string,
	fileId: string
): Promise<{ chunks: number; mycelium: string[] }> {
	const result = await api.indexProjectFile(projectId, fileId);
	// Update file in detail
	const detail = get(activeProjectDetail);
	if (detail && detail.id === projectId) {
		activeProjectDetail.update((d) =>
			d
				? {
						...d,
						files: d.files.map((f) =>
							f.id === fileId ? { ...f, indexed: true, chunk_count: result.chunk_count } : f
						),
					}
				: d
		);
	}
	return { chunks: result.chunk_count, mycelium: result.mycelium ?? [] };
}

/** Reindex all files in a project. */
export async function reindexAll(
	projectId: string
): Promise<{ indexed: number; failed: number; mycelium: string[] }> {
	const result = await api.reindexProject(projectId);
	// Reload full detail to get updated index status
	await selectProject(projectId);
	return { indexed: result.indexed, failed: result.failed, mycelium: result.mycelium ?? [] };
}

/** Get file summary and key terms. */
export async function getFileSummary(
	projectId: string,
	fileId: string
): Promise<ProjectFileSummary> {
	return api.getFileSummary(projectId, fileId);
}

// =========================================================================
// CONVERSATION LINKING ACTIONS
// =========================================================================

/** Put a conversation in a project; the one it was in lets it go. */
export async function linkConversation(
	projectId: string,
	conversationId: string
): Promise<void> {
	const before = get(activeConversationId) === conversationId ? get(conversationProjectId) : null;
	await api.linkConversation(projectId, conversationId);
	// The one linked last is the conversation's, whether or not the other link could be taken off.
	if (before && before !== projectId) await api.unlinkConversation(before, conversationId).catch(() => {});
	if (get(activeConversationId) === conversationId) {
		projectAsked += 1;
		conversationProjectId.set(projectId);
	}
	// Update detail if viewing
	const detail = get(activeProjectDetail);
	if (detail && detail.id === projectId) {
		activeProjectDetail.update((d) =>
			d
				? {
						...d,
						conversations: [
							...d.conversations,
							{ conversation_id: conversationId, linked_at: new Date().toISOString() },
						],
					}
				: d
		);
	}
}

/** Unlink a conversation from a project. */
export async function unlinkConversation(
	projectId: string,
	conversationId: string
): Promise<void> {
	await api.unlinkConversation(projectId, conversationId);
	if (get(activeConversationId) === conversationId) {
		projectAsked += 1;
		conversationProjectId.set(null);
	}
	// Update detail if viewing
	const detail = get(activeProjectDetail);
	if (detail && detail.id === projectId) {
		activeProjectDetail.update((d) =>
			d
				? {
						...d,
						conversations: d.conversations.filter(
							(c) => c.conversation_id !== conversationId
						),
					}
				: d
		);
	}
}

// =========================================================================
// CONTEXT PREVIEW
// =========================================================================

/** Get context injection preview for a query. */
export async function getContextPreview(
	projectId: string,
	query: string
): Promise<ProjectContextPreview> {
	return api.getContextPreview(projectId, query);
}

// =========================================================================
// HELPERS
// =========================================================================

/** Clear the active project selection. */
export function clearActiveProject(): void {
	activeProjectId.set(null);
	activeProjectDetail.set(null);
}

beforeSignOut({
	settle: async () => true,
	drop: () => {
		reader += 1;
		projectAsked += 1;
		projects.set([]);
		projectsRead.set(false);
		conversationProjectId.set(null);
		clearActiveProject();
	}
});

/** Format file size to a human-readable string. */
export function formatFileSize(bytes: number): string {
	if (bytes < 1024) return `${bytes} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
	return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
