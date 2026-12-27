/**
 * The first message of a chat, between the page it was written on and the chat it starts.
 *
 * Home creates the conversation when the message is sent, then opens it; the conversation's page takes the message and
 * sends it. It is held for one conversation, taken once, and dropped after `PENDING_MS`: opened again later, a chat
 * sends nothing by itself. A mirror in the tab's session storage carries it over a reload and is removed as it is
 * taken; a message too large for it (images) is held in memory alone.
 *
 * Pure: the storage and the clock are handed in.
 */
import type { ChatOptions } from './requestFields';

/** What Home's composer sent: the words, and every option the request carries. */
export interface PendingMessage {
	conversationId: string;
	text: string;
	options: ChatOptions;
	at: number;
}

export type PendingStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;

export const PENDING_KEY = 'oo-pending-message';
export const PENDING_MS = 10 * 60 * 1000;

function parsed(text: string | null): PendingMessage | null {
	if (!text) return null;
	try {
		const value = JSON.parse(text) as Partial<PendingMessage> | null;
		if (!value || typeof value.conversationId !== 'string' || typeof value.text !== 'string') return null;
		if (typeof value.at !== 'number' || !value.options || typeof value.options !== 'object') return null;
		return value as PendingMessage;
	} catch {
		return null;
	}
}

export interface PendingSlot {
	hold: (conversationId: string, text: string, options: ChatOptions) => void;
	/** The message held for this conversation, once; null when there is none, or it is too old. */
	take: (conversationId: string) => PendingMessage | null;
	/** Drops the message held, or only one that is too old. */
	drop: (onlyOld?: boolean) => void;
}

export function pendingSlot(storage: () => PendingStorage | null, now: () => number): PendingSlot {
	let held: PendingMessage | null = null;

	// A browser may refuse its storage, by throwing: the message is then held in memory alone.
	function withStorage<T>(act: (store: PendingStorage) => T): T | null {
		try {
			const store = storage();
			return store ? act(store) : null;
		} catch {
			return null;
		}
	}
	const forget = () => withStorage((store) => store.removeItem(PENDING_KEY));

	return {
		hold(conversationId, text, options) {
			held = { conversationId, text, options, at: now() };
			forget();
			withStorage((store) => store.setItem(PENDING_KEY, JSON.stringify(held)));
		},
		take(conversationId) {
			const message = held ?? parsed(withStorage((store) => store.getItem(PENDING_KEY)));
			if (!message) return null;
			const age = now() - message.at;
			const fresh = age >= 0 && age <= PENDING_MS;
			if (fresh && message.conversationId !== conversationId) return null;
			held = null;
			forget();
			return fresh ? message : null;
		},
		drop(onlyOld = false) {
			const message = held ?? parsed(withStorage((store) => store.getItem(PENDING_KEY)));
			const age = message ? now() - message.at : -1;
			if (onlyOld && age >= 0 && age <= PENDING_MS) return;
			held = null;
			forget();
		}
	};
}
