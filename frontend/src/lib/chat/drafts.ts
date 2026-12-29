/**
 * What is typed and not sent, one draft a chat.
 *
 * The words are held here at once, and handed to be kept a moment later: one request a chat at a time, always with
 * the words of that moment, so an older one never lands after a newer one. What could not be kept stays held, and goes
 * with the next edit or the next flush.
 *
 * Pure: the requests and the timers are handed in.
 */
import type { Range } from '../pasteRanges';

export interface Draft {
	text: string;
	/** The ranges of the text that were pasted or dropped rather than typed. */
	pasted: Range[];
}

export const KEEP_AFTER_MS = 1200;

export interface DraftKeeper {
	/** Holds the words typed in a place; an empty text lets go of them. */
	edit: (place: string, draft: Draft) => void;
	/** The words held for a place, or those kept earlier, or null. Reads nothing when words are held. */
	open: (place: string) => Promise<Draft | null>;
	/** The words held in this tab for a place, or null. */
	held: (place: string) => Draft | null;
	/** Hands over what is held and not kept yet; true once nothing is left to hand over. */
	flush: () => Promise<boolean>;
	/** Lets go of a place that is no more: nothing is said of it to anyone. */
	drop: (place: string) => void;
	/** Lets go of every word held. */
	forget: () => void;
}

export function draftKeeper(
	/** Whether a place's words may be kept beyond this tab. */
	keeps: (place: string, draft: Draft) => boolean,
	send: (place: string, draft: Draft) => Promise<void>,
	read: (place: string) => Promise<Draft | null>,
	later: (act: () => void, ms: number) => unknown,
	cancel: (timer: unknown) => void
): DraftKeeper {
	const words = new Map<string, Draft>();
	/** The places whose words changed since they were last handed over, with the timer that will do it. */
	const waiting = new Map<string, unknown>();
	const sending = new Map<string, Promise<boolean>>();
	let reader = 0;

	async function push(place: string): Promise<boolean> {
		while (sending.has(place)) await sending.get(place);
		if (!waiting.has(place)) return true;
		cancel(waiting.get(place));
		waiting.delete(place);
		const mine = reader;
		const now = words.get(place) ?? { text: '', pasted: [] };
		const going = send(place, keeps(place, now) ? now : { text: '', pasted: [] }).then(
			() => true,
			() => {
				// Not kept: it goes with the next edit or flush, unless another reader is here.
				if (mine === reader && !waiting.has(place)) waiting.set(place, null);
				return false;
			}
		);
		sending.set(place, going);
		const kept = await going;
		if (sending.get(place) === going) sending.delete(place);
		return kept;
	}

	return {
		edit(place, draft) {
			const before = words.get(place) ?? { text: '', pasted: [] };
			if (before.text === draft.text && String(before.pasted) === String(draft.pasted)) return;
			if (draft.text) words.set(place, draft);
			else words.delete(place);
			// A place of this tab alone has nobody to hand its words to.
			if (!keeps(place, { text: '', pasted: [] })) return;
			// What was sent or erased goes now; what is being typed, in a moment.
			if (!draft.text) {
				cancel(waiting.get(place));
				waiting.set(place, null);
				void push(place);
			} else if (waiting.get(place) == null) waiting.set(place, later(() => void push(place), KEEP_AFTER_MS));
		},
		async open(place) {
			const here = words.get(place);
			if (here) return here;
			if (!keeps(place, { text: '', pasted: [] })) return null;
			const mine = reader;
			if (waiting.has(place) || sending.has(place)) await push(place);
			// Erased or sent here, and the server not told: what it holds is no draft any more.
			if (waiting.has(place)) return words.get(place) ?? null;
			const kept = await read(place).catch(() => null);
			if (mine !== reader) return null;
			const since = words.get(place);
			if (since || waiting.has(place)) return since ?? null;
			if (!kept?.text) return null;
			words.set(place, kept);
			return kept;
		},
		held: (place) => words.get(place) ?? null,
		async flush() {
			const places = new Set([...waiting.keys(), ...sending.keys()]);
			return (await Promise.all([...places].map(push))).every(Boolean);
		},
		drop(place) {
			cancel(waiting.get(place));
			waiting.delete(place);
			words.delete(place);
		},
		forget() {
			reader += 1;
			for (const timer of waiting.values()) cancel(timer);
			waiting.clear();
			sending.clear();
			words.clear();
		}
	};
}
