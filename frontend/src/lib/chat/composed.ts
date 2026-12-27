/** What the composer hands over when a message is sent, and how it joins the request's options. Pure. */
import type { ChatOptions } from './requestFields';

export interface ComposedMessage {
	text: string;
	images: string[];
	/** The ranges of the text the user pasted or dropped rather than typed. */
	pasted: [number, number][];
	documents: { filename: string; content: string }[];
}

/**
 * The options with what the message carries beside its words: its images,
 * what was pasted (the server saves it as a document part of the turn) and
 * the attached files (each saved as a document of its own, never inside the
 * typed words). The request leaves an empty list out.
 */
export function withAttachments(options: ChatOptions, message: ComposedMessage): ChatOptions {
	return { ...options, images: message.images, pasted: message.pasted, documents: message.documents };
}
