/** What the page says of the sandbox and its workspaces. */
import type { SandboxSavedInfo, SandboxSessionInfo, SandboxStatusResponse } from '$lib/types';

const UNITS = ['B', 'KB', 'MB', 'GB'];

export function size(bytes: number): string {
	let value = Math.max(0, bytes);
	let unit = 0;
	while (value >= 1024 && unit < UNITS.length - 1) {
		value /= 1024;
		unit += 1;
	}
	return `${unit === 0 || value >= 10 ? Math.round(value) : value.toFixed(1)} ${UNITS[unit]}`;
}

export function ago(seconds: number): string {
	if (seconds < 60) return 'just now';
	if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
	if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
	return `${Math.floor(seconds / 86400)} d ago`;
}

/** Whether a chat made this workspace itself: its id is then the chat's own, and it goes with the chat's turns. */
export function madeByChat(session: SandboxSessionInfo): boolean {
	return session.bound_conversation_id !== null && session.session_id === session.bound_conversation_id;
}

/** The name a reader knows a workspace by: its label, else the chat that made it, else a short id. */
export function workspaceName(session: SandboxSessionInfo, titles: ReadonlyMap<string, string>): string {
	if (session.label) return session.label;
	if (madeByChat(session)) return titles.get(session.session_id) || 'A chat';
	return `Workspace ${session.session_id.replace(/^ws-/, '').slice(0, 6)}`;
}

/** One line under the name: whose it is, what it holds, when it last worked. */
export function workspaceLine(
	session: SandboxSessionInfo,
	activeConversationId: string | null,
	titles: ReadonlyMap<string, string>,
	now: number
): string {
	const parts: string[] = [];
	const chat = session.bound_conversation_id;
	if (chat !== null) {
		// A chat with a workspace attached works in that one, no longer in the one it made.
		if (chat === activeConversationId) parts.push(madeByChat(session) ? 'Made by this chat' : 'Used by this chat');
		else if (!madeByChat(session)) parts.push(`Used by ${titles.get(chat) || 'another chat'}`);
	}
	parts.push(session.disk_use_bytes > 0 ? size(session.disk_use_bytes) : 'Empty');
	if (session.network_enabled) parts.push('Network on');
	parts.push(session.last_activity ? ago(now - session.last_activity) : 'Never used');
	return parts.join(' \u00b7 ');
}

/** How well commands are held apart from the machine, and how many workspaces there are. */
export function sandboxState(status: SandboxStatusResponse): { said: string; safe: boolean } {
	const count = `${status.active_sessions} of ${status.max_sessions} workspaces`;
	if (!status.enabled) return { said: 'The sandbox is turned off on this server.', safe: false };
	if (status.bwrap_available && !status.degraded_mode) return { said: `Commands run isolated from your files. ${count}.`, safe: true };
	const then = status.degraded_confirmed ? 'commands are not isolated from your files' : 'commands are refused';
	return {
		said: `Bubblewrap does not work on this machine: ${then}. ${count}.`,
		safe: false
	};
}

/** The name of a workspace that was put away. */
export function savedName(saved: SandboxSavedInfo, titles: ReadonlyMap<string, string>): string {
	if (!saved.readable) return 'A workspace that cannot be read';
	if (saved.label) return saved.label;
	if (saved.by_chat) return titles.get(saved.session_id) || 'A chat';
	return `Workspace ${saved.session_id.replace(/^ws-/, '').slice(0, 6)}`;
}

/** One line under it: what it takes and when it last worked, or why it cannot be opened. */
export function savedLine(saved: SandboxSavedInfo, now: number): string {
	if (!saved.readable) return `${saved.why}. ${size(saved.size)}`;
	return [size(saved.size), ago(now - saved.last_activity)].join(' \u00b7 ');
}

/** What becomes of the files of a workspace nobody works in any more. */
export function keptState(status: SandboxStatusResponse): string {
	if (status.vault_refusal) return `Workspaces are not kept: ${status.vault_refusal}. Their files go once they are idle.`;
	const used = `${size(status.vault_used_bytes ?? 0)} of ${size(status.vault_limit_bytes ?? 0)} used`;
	const guard = status.vault_passphrase
		? ''
		: ' Their key has no passphrase: someone who takes this disk can open them.';
	return `Workspaces are kept encrypted on your disk, ${used}.${guard}`;
}
