/**
 * Svelte stores pour l'etat du streaming de chat.
 *
 * Gere l'etat de streaming, le contenu en cours, et les actions
 * d'envoi, retry et annulation.
 *
 * One reset puts every live store of a reply back at rest; sending,
 * retrying, done, an error and a Stop all call it. The loader's state is
 * not emptied there: the reducer ends it itself (done, an error, a lost
 * stream), so the status region can still say how the reply ended and a run
 * cut short stays drawn; the next reply's start replaces it. A reply that
 * ends keeps what was written: a Stop marks it `stopped`, adding nothing to
 * its text, and an error keeps the partial reply beside the error. A reply
 * whose `done` carries the steps' record keeps it, for its summary line.
 */

import { writable, get } from 'svelte/store';
import { streamChat, retryChat, cancelGeneration } from '$lib/api/chat';
import type { ChatConnection } from '$lib/api/chat';
import {
	activeConversationId,
	changeMessages,
	conversations,
	heldUnsaved,
	holdUnsaved,
	loadConversations,
	messages,
	messagesLoading,
	questionSaved,
	selectConversation,
} from '$lib/stores/conversations';
import { selectedModel } from '$lib/stores/chatOptions';
import { toastError, toastInfo } from '$lib/stores/notifications';
import { beforeSignOut } from '$lib/stores/signOut';
import { getMessages } from '$lib/api/conversations';
import type {
	ChatResponse,
	ChatStreamCallbacks,
	ChatToken,
	MessageItem,
	ReasoningMetaInfo,
	ReasoningStepInfo,
	ToolCallInfo,
	VerificationInfo,
} from '$lib/types';
import { chatRequest, type ChatOptions } from '$lib/chat/requestFields';
import { userTurnText } from '$lib/chat/userTurn';
import {
	lose,
	observe,
	reconnecting,
	start,
	stop as stopLoader,
	type LoaderState,
} from '$lib/chat/progress';
import { statusLine } from '$lib/chat/loaderWords';
import { askAfter } from '$lib/chat/toolAsk';
import type { PendingApproval } from '$lib/api/toolCallApproval';

// -- Stores de streaming --

/** True pendant qu'une generation est en cours. */
export const isStreaming = writable<boolean>(false);

/** Contenu accumule du streaming en cours. */
export const streamingContent = writable<string>('');

/** What the model is writing, when its answer comes whole once it called no tool: shown until the answer is there. */
export const streamingDraft = writable<string>('');

/** Contenu thinking accumule du streaming en cours. */
export const streamingThinking = writable<string>('');

/** Modele utilise pour la generation en cours. */
export const streamingModel = writable<string | null>(null);

/** Erreur du dernier streaming. */
export const streamingError = writable<string | null>(null);

/** Vision delegation state during streaming. */
export const streamingVisionDelegation = writable<Record<string, unknown> | null>(null);

/** Intermediate status message during streaming (e.g. "Searching...", "Thinking..."). */
export const streamingStatus = writable<string | null>(null);

/** Sandbox metadata from the last done message (session_id, files). */
export const lastSandboxMeta = writable<{
	sandbox_active: boolean;
	sandbox_session_id: string;
	sandbox_files: unknown[];
	sandbox_files_created: string[];
} | null>(null);

/** Coding agent metadata from the last done message. */
export const lastCodingMeta = writable<{
	chat_coding: boolean;
	coding_result: Record<string, unknown>;
	sandbox_session_id: string;
	sandbox_files: unknown[];
	sandbox_files_created: string[];
	turn_count: number;
} | null>(null);

/** Live coding agent events accumulated during streaming. */
export interface CodingEventEntry {
	eventType: string;
	content: string;
	data: Record<string, unknown>;
	timestamp: number;
}
export const streamingCodingEvents = writable<CodingEventEntry[]>([]);

/** Whether the current streaming is a coding agent turn. */
export const isCodingStream = writable<boolean>(false);

/** The loader's state for the reply being streamed (lib/chat/progress.ts). */
export const streamingLoader = writable<LoaderState | null>(null);

/** The conversation the reply being streamed (or the last one) belongs to. */
export const streamingConversation = writable<string | null>(null);

/** The tool call the reply waits on, to be allowed or refused; null when it waits on none. */
export const streamingAsk = writable<PendingApproval | null>(null);

/** What the stream reported about the reply, attached to it when it is done. */
export const streamingVerifications = writable<VerificationInfo[]>([]);
export const streamingToolCalls = writable<ToolCallInfo[]>([]);
export const streamingReasoningSteps = writable<ReasoningStepInfo[]>([]);
export const streamingReasoningMeta = writable<ReasoningMetaInfo | null>(null);

// -- Etat interne --

let activeConnection: ChatConnection | null = null;

/** The question being answered when it is not saved yet, and the answer asked again, back when no new one comes. */
let asking: { question: MessageItem | null; earlier: MessageItem | null } = { question: null, earlier: null };

/** What each chat sent last and the server did not store: asked again, it is sent again. */
const unsent = new Map<string, { message: string; options: ChatOptions }>();

/** Another reader signs in: the reply being written ends here, and nothing of it stays. */
beforeSignOut({
	settle: async () => true,
	drop: () => {
		activeConnection?.cancel();
		activeConnection = null;
		asking = { question: null, earlier: null };
		unsent.clear();
		resetStreaming();
	}
});

/** Says that the answer being written has no sandbox, though one was asked for: its tools refuse. */
function saySandbox(metadata: Record<string, unknown>): void {
	if (typeof metadata.sandbox_refused !== 'string') return;
	toastError(`No sandbox for this answer, so it cannot use files or run code: ${metadata.sandbox_refused}. Delete a workspace under Automate, Sandbox.`);
}

/** The reply ended: said when its chat is not the page on screen. */
function sayReady(id: string): void {
	if (typeof window === 'undefined' || window.location.pathname === `/chat/${id}`) return;
	const title = get(conversations).find((one) => one.id === id)?.title;
	toastInfo(title ? `The answer in "${title}" is ready` : 'An answer is ready in another chat');
}

/** Every live store of a reply back at rest: the one reset every path calls. */
function resetStreaming(): void {
	isStreaming.set(false);
	streamingContent.set('');
	streamingDraft.set('');
	streamingThinking.set('');
	streamingModel.set(null);
	streamingVisionDelegation.set(null);
	streamingStatus.set(null);
	streamingCodingEvents.set([]);
	isCodingStream.set(false);
	streamingVerifications.set([]);
	streamingToolCalls.set([]);
	streamingReasoningSteps.set([]);
	streamingReasoningMeta.set(null);
	streamingAsk.set(null);
	activeConnection = null;
}

/** A new reply: every live store at rest, the last reply's error gone, the loader started. */
function beginStream(conversationId: string): void {
	resetStreaming();
	streamingError.set(null);
	streamingConversation.set(conversationId);
	streamingLoader.set(start(Date.now()));
	isStreaming.set(true);
}

/** Whether the reader asked for a Stop of the reply being streamed. */
function stopAsked(): boolean {
	return get(streamingLoader)?.stopRequested === true;
}

/** How the reply ended, as its own fields: stopped, and the steps' record `done` carried. */
function endOf(response: ChatResponse): Partial<MessageItem> {
	const end: Partial<MessageItem> = {};
	if (response.cancelled === true || stopAsked()) end.stopped = true;
	if (Array.isArray(response.steps) && response.steps.length > 0) {
		end.steps = response.steps;
		end.duration_ms = response.duration_ms;
	}
	// A stopped reply is not saved: its facts and its pages belong to no answer (a retry's
	// reload would lay them under the answer before it).
	if (response.project_context && !end.stopped) end.project_context = response.project_context;
	if (response.web_sources && !end.stopped) end.web_sources = response.web_sources;
	if (response.quotations && !end.stopped) end.quotations = response.quotations;
	if (response.plugin_text && !end.stopped) end.plugin_text = response.plugin_text;
	if (response.pipeline_run && !end.stopped) end.pipeline_run = response.pipeline_run;
	return end;
}

/** A reply's text; one stopped before its answer came whole keeps the words shown. */
function said(response: ChatResponse): string {
	return response.content || (response.cancelled === true || stopAsked() ? get(streamingDraft) : '');
}

/** An error ended the reply: what was written stays, beside the error. */
function keepPartialReply(conversationId: string): void {
	const { question, earlier } = asking;
	const partial = get(streamingContent) || get(streamingDraft);
	if (!partial) {
		holdUnsaved(conversationId, question ? [question, ...(earlier ? [earlier] : [])] : []);
		if (earlier) changeMessages(conversationId, (msgs) => [...msgs, earlier]);
		return;
	}
	const kept: MessageItem = {
		id: null,
		role: 'assistant',
		content: partial,
		timestamp: new Date().toISOString(),
		model: get(streamingModel),
		token_estimate: 0,
		thinking: get(streamingThinking) || undefined,
		...streamReports(),
	};
	if (stopAsked()) kept.stopped = true;
	holdUnsaved(conversationId, question ? [question, kept] : [kept]);
	changeMessages(conversationId, (msgs) => [...msgs, ...(earlier && !question ? [earlier] : []), kept]);
}

function feedLoader(frame: ChatToken): void {
	streamingAsk.update((asked) => askAfter(asked, frame));
	streamingLoader.update((state) => state && observe(state, frame, Date.now(), statusLine));
}

function reconnectLoader(attempt: number, max: number): void {
	streamingLoader.update((state) => state && reconnecting(state, attempt, max, Date.now()));
}

function loseLoader(): void {
	streamingLoader.update((state) => state && lose(state, Date.now()));
}

function keepVerification(info: VerificationInfo): void {
	streamingVerifications.update((list) => [...list, info]);
}

function keepDraft(text: string, start: boolean): void {
	streamingDraft.update((prev) => (start ? text : prev + text));
}

function keepToolCall(info: ToolCallInfo): void {
	// The words before a call were no answer.
	streamingDraft.set('');
	streamingToolCalls.update((list) => [...list, info]);
}

function keepReasoningStep(info: ReasoningStepInfo): void {
	streamingReasoningSteps.update((list) => [...list, info]);
}

function keepReasoningMeta(info: ReasoningMetaInfo): void {
	streamingReasoningMeta.set(info);
}

function keepCodingEvent(eventType: string, data: Record<string, unknown>): void {
	streamingCodingEvents.update((events) => [
		...events,
		{
			eventType,
			content: (data.event_content as string) || '',
			data,
			timestamp: Date.now(),
		},
	]);
}

/** What the stream reported, as the finished reply's own fields. */
function streamReports(): Partial<MessageItem> {
	const reports: Partial<MessageItem> = {};
	const verifications = get(streamingVerifications);
	const toolCalls = get(streamingToolCalls);
	const reasoningSteps = get(streamingReasoningSteps);
	const reasoningMeta = get(streamingReasoningMeta);
	if (verifications.length > 0) reports.verification = verifications;
	if (toolCalls.length > 0) reports.tool_calls = toolCalls;
	if (reasoningSteps.length > 0) reports.reasoning_steps = reasoningSteps;
	if (reasoningMeta) reports.reasoning_meta = reasoningMeta;
	return reports;
}

/**
 * Envoie un message et streame la reponse.
 *
 * Ajoute immediatement le message user au store, puis accumule
 * les tokens de l'assistant au fur et a mesure. `again` sends once more a
 * question the server did not store, in place of the one on screen.
 */
export async function sendMessage(
	conversationId: string,
	message: string,
	options: ChatOptions = {},
	again = false
): Promise<void> {
	if (get(isStreaming)) return;

	// A new reply, and a new session: the last one's sandbox and coding records go.
	lastSandboxMeta.set(null);
	lastCodingMeta.set(null);
	beginStream(conversationId);

	// Ajouter le message user localement
	// As the server will save the turn: the words, then each attached file
	// under a line naming it.
	const userMsg: MessageItem = {
		id: null,
		role: 'user',
		content: userTurnText(message, options.documents ?? []),
		timestamp: new Date().toISOString(),
		model: null,
		token_estimate: 0,
	};
	const before = again ? heldUnsaved(conversationId) : [];
	const earlier = before.findLast((one) => one.role === 'assistant') ?? null;
	if (again) changeMessages(conversationId, (msgs) => msgs.filter((one) => !before.includes(one)));
	asking = { question: userMsg, earlier };
	unsent.set(conversationId, { message, options });
	holdUnsaved(conversationId, [userMsg]);
	changeMessages(conversationId, (msgs) => [...msgs, userMsg]);

	// The request: the conversation, the message, and every option that is a
	// ChatRequest field (the builder drops any other key).
	const request = chatRequest(conversationId, message, options);

	const callbacks: ChatStreamCallbacks = {
		onToken: (content: string) => {
			streamingContent.update((prev) => prev + content);
		},
		onThinking: (content: string) => {
			// Accumuler le contenu de reflexion separement
			streamingThinking.update((prev) => prev + content);
		},
		onDone: (response) => {
			// Ajouter le message assistant final au store
			// Inclure le thinking content si present
			const thinkingText = get(streamingThinking);
			// Include vision delegation info if present
			const visionDel = get(streamingVisionDelegation);
			const assistantMsg: Record<string, unknown> = {
				id: response.message_id,
				role: 'assistant',
				content: said(response),
				timestamp: new Date().toISOString(),
				model: response.model,
				token_estimate: response.tokens,
				thinking: thinkingText || (response as Record<string, unknown>).thinking as string || undefined,
				...streamReports(),
				...endOf(response),
			};
			if (visionDel?.vision_model) {
				assistantMsg.vision_delegation = visionDel;
			}
			// Attach sandbox metadata to the message if sandbox was used
			const resp = response as Record<string, unknown>;
			if (resp.sandbox_active) {
				const sMeta = {
					sandbox_active: true,
					sandbox_session_id: String(resp.sandbox_session_id || ''),
					sandbox_files: (resp.sandbox_files as unknown[]) || [],
					sandbox_files_created: (resp.sandbox_files_created as string[]) || [],
				};
				assistantMsg.sandbox_meta = sMeta;
				lastSandboxMeta.set(sMeta);
			}
			// Attach coding agent metadata if coding agent was used
			if (resp.chat_coding) {
				const cMeta = {
					chat_coding: true,
					coding_result: (resp.coding_result as Record<string, unknown>) || {},
					sandbox_session_id: String(resp.sandbox_session_id || ''),
					sandbox_files: (resp.sandbox_files as unknown[]) || [],
					sandbox_files_created: (resp.sandbox_files_created as string[]) || [],
					turn_count: Number(resp.turn_count || 0),
				};
				assistantMsg.coding_meta = cMeta;
				lastCodingMeta.set(cMeta);
				// Also set sandbox meta (coding agent uses sandbox)
				if (resp.sandbox_active) {
					lastSandboxMeta.set({
						sandbox_active: true,
						sandbox_session_id: String(resp.sandbox_session_id || ''),
						sandbox_files: (resp.sandbox_files as unknown[]) || [],
						sandbox_files_created: (resp.sandbox_files_created as string[]) || [],
					});
				}
			}
			const ended = assistantMsg as unknown as MessageItem;
			const reply = ended.stopped && !ended.content && earlier ? earlier : ended;
			if (!ended.stopped) unsent.delete(conversationId);
			holdUnsaved(conversationId, ended.stopped ? [userMsg, reply] : []);
			// The chat was opened again meanwhile: its messages, read or on their way, may hold this turn or not.
			const reopened = get(messagesLoading) || !get(messages).includes(userMsg);
			if (get(activeConversationId) === conversationId && reopened) void selectConversation(conversationId);
			else changeMessages(conversationId, (msgs) => [...msgs, reply]);
			if (!ended.stopped) sayReady(conversationId);

			resetStreaming();

			// Rafraichir la liste (pour mettre a jour le titre et message_count)
			loadConversations();
		},
		onError: (error: string) => {
			keepPartialReply(conversationId);
			streamingError.set(error);
			resetStreaming();
		},
		onMetadata: (metadata) => {
			if (metadata.model) {
				streamingModel.set(metadata.model as string);
			}
			saySandbox(metadata);
			// Capture vision delegation from done metadata
			if (metadata.vision_delegation) {
				streamingVisionDelegation.set(metadata.vision_delegation as Record<string, unknown>);
			}
			// Detect coding agent mode from initial metadata
			if (metadata.chat_coding) {
				isCodingStream.set(true);
			}
		},
		// Vision delegation status updates
		onVisionDelegation: (info) => {
			streamingVisionDelegation.set(info);
		},
		// A server status as sent; the loader says it in the table's words, through onFrame
		onStatus: (message) => {
			streamingStatus.set(message || null);
		},
		// Live coding agent events during streaming
		onCodingEvent: keepCodingEvent,
		onVerification: keepVerification,
		onDraft: keepDraft,
		onToolCall: keepToolCall,
		onReasoningStep: keepReasoningStep,
		onReasoningDone: keepReasoningMeta,
		onFrame: feedLoader,
		onReconnecting: reconnectLoader,
		onLost: loseLoader,
	};

	activeConnection = streamChat(request, callbacks);
}

/**
 * Regenerate the last assistant response.
 *
 * The model chosen in the composer answers, or the one that answered before; an answer a pipeline wrote is asked of
 * that pipeline again. No other option of the first request is sent again. The answer before comes back when no new one does. A question the server did not store -- its
 * reply was stopped, or failed -- is sent again as it was: the last exchange the server holds is not it.
 */
export async function retryLastMessage(conversationId: string): Promise<void> {
	if (get(isStreaming)) return;
	const sent = unsent.get(conversationId);
	if (sent) {
		try {
			if (!(await questionSaved(conversationId))) {
				const model = get(selectedModel);
				return await sendMessage(conversationId, sent.message, { ...sent.options, ...(model ? { model } : {}) }, true);
			}
			// Stored after all: the server's own messages are shown, then asked again.
			unsent.delete(conversationId);
			holdUnsaved(conversationId, []);
			await selectConversation(conversationId);
		} catch {
			streamingError.set('The server did not answer: nothing was asked again.');
			return;
		}
		// Pressed twice, it is asked once.
		if (get(isStreaming) || get(activeConversationId) !== conversationId) return;
	}

	// The sandbox and coding records stay: a retry answers in the same session.
	beginStream(conversationId);

	// The last answer leaves the screen while it is asked again. The server keeps the exchange until a new answer is
	// stored, and shows neither meanwhile: the question is held here.
	const shown = get(messages);
	const last = shown.at(-1);
	const earlier = last?.role === 'assistant' ? last : null;
	const question = shown.findLast((one) => one.role === 'user');
	asking = { question: null, earlier };
	holdUnsaved(conversationId, question ? [question] : []);
	if (earlier) changeMessages(conversationId, (msgs) => msgs.filter((one) => one !== earlier));

	const callbacks: ChatStreamCallbacks = {
		onToken: (content: string) => {
			streamingContent.update((prev) => prev + content);
		},
		onThinking: (content: string) => {
			streamingThinking.update((prev) => prev + content);
		},
		onDone: async (response) => {
			// How it ended, kept before the reset; the saved message does not carry it.
			const end = endOf(response);
			const reports = streamReports();
			const thinkingText = get(streamingThinking);
			// A stopped reply is not saved: the server gives the earlier one back, and this one is kept here after it.
			// Stopped once it was saved, it is the server's own.
			const text = response.replaced ? '' : said(response);
			const cut: MessageItem | null = end.stopped && text
				? { id: null, role: 'assistant', content: text, timestamp: new Date().toISOString(), model: response.model,
					token_estimate: response.tokens, thinking: thinkingText || undefined, ...reports, ...end }
				: null;
			holdUnsaved(conversationId, cut ? [cut] : []);
			if (!end.stopped) sayReady(conversationId);
			resetStreaming();
			if (get(activeConversationId) !== conversationId) return;
			// Recharger les messages depuis l'API (le backend gere l'etat)
			try {
				const freshMessages = await getMessages(conversationId);
				if (get(activeConversationId) !== conversationId) return;
				if (end.stopped) {
					messages.set(cut ? [...freshMessages, cut] : freshMessages);
					return;
				}
				let last = -1;
				freshMessages.forEach((msg, i) => {
					if (msg.role === 'assistant') last = i;
				});
				messages.set(
					last < 0 ? freshMessages : freshMessages.map((msg, i) => (i === last ? { ...msg, ...end } : msg))
				);
			} catch {
				// Fallback: ajouter le message assistant localement
				const assistantMsg = {
					id: response.message_id,
					role: 'assistant',
					content: response.content,
					timestamp: new Date().toISOString(),
					model: response.model,
					token_estimate: response.tokens,
					thinking: thinkingText || undefined,
					...reports,
					...end,
				};
				changeMessages(conversationId, (msgs) => [...msgs, ...(end.stopped && earlier ? [earlier] : []), assistantMsg]);
			}
		},
		onError: (error: string) => {
			keepPartialReply(conversationId);
			streamingError.set(error);
			resetStreaming();
		},
		onMetadata: (metadata) => {
			if (metadata.model) {
				streamingModel.set(metadata.model as string);
			}
			saySandbox(metadata);
		},
		onVisionDelegation: (info) => {
			streamingVisionDelegation.set(info);
		},
		// A server status as sent; the loader says it in the table's words, through onFrame
		onStatus: (message) => {
			streamingStatus.set(message || null);
		},
		onCodingEvent: keepCodingEvent,
		onVerification: keepVerification,
		onDraft: keepDraft,
		onToolCall: keepToolCall,
		onReasoningStep: keepReasoningStep,
		onReasoningDone: keepReasoningMeta,
		onFrame: feedLoader,
		onReconnecting: reconnectLoader,
		onLost: loseLoader,
	};

	activeConnection = retryChat(conversationId, callbacks, get(selectedModel));
}

/**
 * Stops the reply being streamed.
 *
 * The cancel goes first (POST /api/chat/cancel) and the socket keeps being
 * read: the server closes its open steps and sends done, which finishes the
 * reply through the stream's own callbacks. Only a stream that ends without
 * an answer leaves the partial reply to be kept here. One reply is written at
 * a time: it is the one stopped, whatever chat is open.
 */
export async function cancelCurrentGeneration(conversationId: string): Promise<void> {
	if (!get(isStreaming)) return;

	streamingLoader.update((state) => state && stopLoader(state, Date.now()));
	const connection = activeConnection;
	const written = get(streamingConversation) ?? conversationId;
	const request = () => cancelGeneration(written);
	if (connection) {
		const ended = await connection.stop(request);
		if (ended === 'done' || ended === 'error') return;
	} else {
		try {
			await request();
		} catch {
			/* the reply may be over already */
		}
	}
	// A second Stop waited on the same end: the first one kept the reply.
	if (!get(isStreaming)) return;

	// Nobody answered the Stop: the text written so far is the reply, marked stopped.
	keepPartialReply(written);
	resetStreaming();
}
