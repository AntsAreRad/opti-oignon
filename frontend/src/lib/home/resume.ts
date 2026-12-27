/**
 * Home's resume tiles: what the reader can go back to, from fields the server serves and nothing else. A tile with
 * nothing to show is not made. Pure: `when` says a date as the chats index does (`whenOf`).
 */
import type { ConversationSummary, ProjectInfo } from '$lib/types';
import type { NoteRecord } from '$lib/api/notes';

export interface ResumeLink {
	id: string;
	label: string;
	href: string;
	/** When it last changed, as the chats index says it; empty when the server gave no date. */
	when: string;
}

export interface ResumeTile {
	id: 'chat' | 'project' | 'notes';
	heading: string;
	links: ResumeLink[];
}

const PINNED_SHOWN = 3;

function newest<T extends { updated_at?: string | null }>(list: readonly T[]): T | null {
	const time = (item: T) => Date.parse(item.updated_at ?? '') || 0;
	return list.reduce<T | null>((best, item) => (best === null || time(item) > time(best) ? item : best), null);
}

export function resumeTiles(
	chats: readonly ConversationSummary[],
	projects: readonly ProjectInfo[],
	notes: readonly NoteRecord[],
	when: (item: { updated_at?: string | null }) => string
): ResumeTile[] {
	const tiles: ResumeTile[] = [];
	const chat = newest(chats.filter((item) => item.message_count !== 0));
	if (chat) {
		tiles.push({
			id: 'chat',
			heading: 'Last chat',
			links: [{ id: chat.id, label: chat.title?.trim() || 'Untitled chat', href: `/chat/${encodeURIComponent(chat.id)}`, when: when(chat) }]
		});
	}
	const project = newest(projects);
	if (project) {
		tiles.push({
			id: 'project',
			heading: 'Recent project',
			links: [{ id: project.id, label: project.name?.trim() || 'Untitled project', href: `/projects/${encodeURIComponent(project.id)}`, when: when(project) }]
		});
	}
	const pinned = notes.filter((note) => note.pinned).slice(0, PINNED_SHOWN);
	if (pinned.length > 0) {
		tiles.push({
			id: 'notes',
			heading: 'Pinned notes',
			links: pinned.map((note) => ({ id: note.id, label: note.title?.trim() || 'Untitled note', href: `/notes/${encodeURIComponent(note.id)}`, when: '' }))
		});
	}
	return tiles;
}

const RECENT_SHOWN = 5;

/** The latest chats that hold a message, newest first, without the one the "Last chat" tile already shows. */
export function recentChats(chats: readonly ConversationSummary[]): ConversationSummary[] {
	const time = (item: ConversationSummary) => Date.parse(item.updated_at ?? '') || 0;
	const said = chats.filter((item) => item.message_count !== 0);
	const last = newest(said);
	return said.filter((item) => item !== last).sort((a, b) => time(b) - time(a)).slice(0, RECENT_SHOWN);
}

/** The date line above "Today": the weekday, the day and the month, in the interface's language. */
export function dateLine(now: Date): string {
	return now.toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long' });
}
