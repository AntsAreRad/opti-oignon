/**
 * API client for the sandboxed agent loop (Theme 3 / Odysseus Core).
 *
 * Mirrors the backend AgentEvent contract emitted by opti_oignon/agent/loop.py
 * (round_start / model_output / tool_result / done / error / aborted /
 * verifier_output)
 * and exposes a live event-stream subscription plus run-control endpoints. The
 * tool-call approval surface is reused verbatim from the existing
 * /api/security/tool-approval/* API (toolCallApproval.ts): the agent panel
 * polls and resolves approvals through it -- every call that acts outside the
 * run in Bulbe, a network call carrying words the user did not type in Daily
 * -- rather than a duplicate route.
 *
 * The live event-stream endpoint and the run-control endpoints are wired to the
 * backend during the end-to-end integration; this client defines the
 * contract the agent panel consumes.
 */

import { apiGet, apiPost, ReconnectingWebSocket, wsUrl } from './client';

// Re-export the existing approval surface so the agent panel has a single
// import for both the event stream and the Bulbe approval prompts.
export {
	getPendingApprovals,
	approveToolCall,
	denyToolCall,
	getApprovalAudit
} from './toolCallApproval';
export type { PendingApproval, PendingResponse, ApprovalResult } from './toolCallApproval';

/** The event kinds the loop emits, mirroring loop.AgentEvent.kind. */
export type AgentEventKind =
	| 'round_start'
	| 'model_output'
	| 'tool_result'
	| 'done'
	| 'error'
	| 'aborted'
	| 'verifier_output'
	| 'teacher_guidance'
	| 'teacher_draft'
	| 'thought_ended'
	| 'notebook'
	| 'compaction'
	| 'asked_again'
	| 'call_unreadable'
	| 'tool_started'
	| 'context'
	| 'todo_updated';

/** The full set of event kinds, in loop order. */
export const AGENT_EVENT_KINDS: AgentEventKind[] = [
	'round_start',
	'model_output',
	'tool_result',
	'done',
	'error',
	'aborted',
	'verifier_output',
	'teacher_guidance',
	'teacher_draft',
	'thought_ended',
	'notebook',
	'compaction',
	'asked_again',
	'call_unreadable',
	'tool_started',
	'context',
	'todo_updated'
];

/** A normalised tool result, mirroring dispatch.DispatchResult.to_dict(). */
export interface AgentToolResult {
	tool_name: string;
	executed: boolean;
	reason: string;
	observation: string;
	source: string;
	mode: string;
}

/** One observable step from the loop, mirroring loop.AgentEvent. */
export interface AgentEvent {
	kind: AgentEventKind;
	round: number;
	data: Record<string, unknown>;
}

/** Snapshot of the current agent run. */
export interface AgentRunStatus {
	running: boolean;
	rounds: number;
	stop_reason: string;
}

/** Parse a raw stream payload into an AgentEvent, or null when malformed. */
export function parseAgentEvent(raw: string): AgentEvent | null {
	try {
		const obj = JSON.parse(raw) as Partial<AgentEvent>;
		if (!obj || typeof obj.kind !== 'string') return null;
		return {
			kind: obj.kind as AgentEventKind,
			round: typeof obj.round === 'number' ? obj.round : 0,
			data: (obj.data as Record<string, unknown>) ?? {}
		};
	} catch {
		return null;
	}
}

/**
 * Subscribe to the live agent event stream over a reconnecting WebSocket.
 *
 * Each well-formed message is parsed into an AgentEvent and passed to onEvent;
 * malformed frames are ignored. Returns the socket so the caller can close it.
 */
export function connectAgentStream(
	onEvent: (event: AgentEvent) => void,
	onError?: (error: Event) => void,
	onClose?: () => void
): ReconnectingWebSocket {
	const socket = new ReconnectingWebSocket(wsUrl('/api/agent/stream'));
	socket.onmessage = (msg: MessageEvent) => {
		const event = parseAgentEvent(typeof msg.data === 'string' ? msg.data : '');
		if (event) onEvent(event);
	};
	if (onError) socket.onerror = onError;
	if (onClose) socket.onclose = onClose;
	return socket;
}

/** Get the current agent run status. */
export async function getAgentStatus(): Promise<AgentRunStatus> {
	return apiGet('/api/agent/status');
}

/** What a run is asked: the task, and how it works. */
export interface AgentRunRequest {
	task: string;
	model?: string;
	/** 'bulbe' for the strictest rules; left out, the machine's own mode. A run is never given a looser one. */
	mode?: 'bulbe';
	conversation_id?: string;
	/** A second pass checks the result. */
	verify?: boolean;
	/** The published skills that fit the task are read first. */
	consult?: boolean;
	/** How long the model may think before each reply (`agentRun.THINKING`). */
	think?: string;
	/** The method for code it follows, by name. */
	skill?: string;
	/** The run reads and proposes; it writes nothing. */
	plan?: boolean;
	/** It goes on from what this chat's last run left. */
	resume?: boolean;
	/** What the task comes with, handed to the model as data. */
	documents?: { name: string; kind: 'file' | 'retrieved' | 'tool'; content: string }[];
}

/** Start a run; one runs at a time. */
export async function runAgent(request: AgentRunRequest): Promise<{ started: boolean }> {
	return apiPost('/api/agent/run', request);
}

/** What a run that stopped before its end left: the task as it was typed, why it stopped, and what it had done. */
export interface AgentHandover {
	task: string;
	why: string;
	account: string;
	words: string;
	notes: string;
	files: string[];
}

/** What the last run of this chat left to go on from; the server keeps it while it runs. */
export async function getAgentHandover(conversationId: string): Promise<{ handover: AgentHandover | null }> {
	return apiGet(`/api/sandbox/handover?conversation_id=${encodeURIComponent(conversationId)}`);
}

/** The plan the last run of this chat made, with the task it was made for; the server keeps it. */
export async function getAgentPlan(conversationId: string): Promise<{ plan: { task: string; plan: string } | null }> {
	return apiGet(`/api/agent/plan?conversation_id=${encodeURIComponent(conversationId)}`);
}

/** The methods for code that come with the program, and when each is the right one. */
export async function getCodingSkills(): Promise<{ skills: { name: string; when: string }[] }> {
	return apiGet('/api/agent/coding-skills');
}

/** Cancel the current agent run. */
export async function cancelAgentRun(): Promise<{ cancelled: boolean }> {
	return apiPost('/api/agent/cancel');
}
