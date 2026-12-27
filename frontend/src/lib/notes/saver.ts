/**
 * Keeps what is typed in a note without a Save button.
 *
 * An edit is held here at once and sent after a pause, or after a while of typing without one; one request a note is
 * out at a time, and an edit made meanwhile goes after it. Only the fields typed in are held and sent. What could not
 * be sent stays held, whatever note is on screen, and is tried again by itself, less and less often.
 *
 * Two answers are not failures to try again: the note is gone, or the same field was changed elsewhere. The words stay
 * held, stuck, until the reader says what becomes of them.
 *
 * Pure: the request, the timers and what is told of the state are handed in. `Base` is the note as it stood when the
 * typing began; the request says against which one the words were typed.
 */

export interface NoteText {
	title: string;
	body: string;
	tags: string[];
	pinned: boolean;
}

/** The fields typed in. */
export type NotePatch = Partial<NoteText>;

/** Why words cannot be sent as they are: the note was deleted, or the same field was changed elsewhere. */
export type Stuck = 'gone' | 'changed';

/** `saved`: the server has it. `waiting`: typed, not sent yet. `failed`: the last attempt did not go through. */
export type NoteState = 'saved' | 'waiting' | 'saving' | 'failed' | Stuck;

/** What a request comes to: the note as the server now holds it, and why the words were not taken, if they were not. */
export interface Sent<Base> {
	base: Base;
	stuck?: Stuck;
}

export const SAVE_AFTER_MS = 800;
/** Typing without a pause is sent this long after its first key. */
export const SAVE_WITHIN_MS = 8000;
export const RETRY_FIRST_MS = 4000;
export const RETRY_MOST_MS = 60000;

export interface NoteSaver<Base> {
	/** Holds the fields typed in; `base` is the note they were typed over, kept from the first of them. */
	edit: (id: string, patch: NotePatch, base: Base) => void;
	/** Sends what is held now, of one note or of all; true once nothing is left to send. */
	flush: (id?: string) => Promise<boolean>;
	/** The fields typed in a note and not saved, or null. */
	held: (id: string) => NotePatch | null;
	/** Whether any note holds something not saved. */
	unsaved: () => boolean;
	/** The note as the server holds it, for words stuck on a change made elsewhere; else the one typed over. */
	base: (id: string) => Base | null;
	/** Sends stuck words over what was changed elsewhere. */
	overwrite: (id: string) => Promise<boolean>;
	/** Lets go of what is held, of one note or of all, once any request already out has ended. */
	forget: (id?: string) => Promise<void>;
}

interface Entry<Base> {
	patch: NotePatch;
	base: Base;
	/** The timers of the pause and of the longest wait. */
	timers: unknown[];
	limited: boolean;
	sending: Promise<boolean> | null;
	stuck: Stuck | null;
	missed: number;
}

/** What is left to send of `now` once `sent` was taken. */
export function rest(now: NotePatch, sent: NotePatch): NotePatch {
	const left = Object.entries(now).filter(([field, value]) => sent[field as keyof NoteText] !== value);
	return Object.fromEntries(left) as NotePatch;
}

export function noteSaver<Base>(
	send: (id: string, patch: NotePatch, base: Base) => Promise<Sent<Base>>,
	tell: (id: string, state: NoteState) => void,
	later: (act: () => void, ms: number) => unknown,
	cancel: (timer: unknown) => void,
	/** Whether a field typed over `base` was changed elsewhere in `now`. */
	clashes: (base: Base, patch: NotePatch, now: Base) => boolean
): NoteSaver<Base> {
	const entries = new Map<string, Entry<Base>>();

	function quiet(entry: Entry<Base>) {
		entry.timers.forEach(cancel);
		entry.timers = [];
		entry.limited = false;
	}

	async function push(id: string, entry: Entry<Base>): Promise<boolean> {
		for (;;) {
			const patch = entry.patch;
			tell(id, 'saving');
			let sent: Sent<Base>;
			try {
				sent = await send(id, patch, entry.base);
			} catch {
				entry.sending = null;
				if (entries.get(id) !== entry) return false;
				quiet(entry);
				const wait = Math.min(RETRY_FIRST_MS * 2 ** entry.missed, RETRY_MOST_MS);
				entry.missed += 1;
				entry.timers.push(later(() => void flushOne(id), wait));
				tell(id, 'failed');
				return false;
			}
			if (entries.get(id) !== entry) return true;
			// Another field typed in while this went out was typed over the older note: the request looked at its own only.
			const others = Object.fromEntries(Object.entries(entry.patch).filter(([field]) => !(field in patch))) as NotePatch;
			const stuck = sent.stuck ?? (clashes(entry.base, others, sent.base) ? 'changed' : null);
			entry.base = sent.base;
			entry.missed = 0;
			if (!sent.stuck) entry.patch = rest(entry.patch, patch);
			if (stuck) {
				quiet(entry);
				entry.sending = null;
				entry.stuck = stuck;
				tell(id, stuck);
				return false;
			}
			if (Object.keys(entry.patch).length === 0) {
				quiet(entry);
				entries.delete(id);
				tell(id, 'saved');
				return true;
			}
		}
	}

	function flushOne(id: string): Promise<boolean> {
		const entry = entries.get(id);
		if (!entry) return Promise.resolve(true);
		if (entry.stuck) return Promise.resolve(false);
		quiet(entry);
		entry.sending ??= push(id, entry);
		return entry.sending;
	}

	async function forgetOne(id: string): Promise<void> {
		const entry = entries.get(id);
		if (!entry) return;
		quiet(entry);
		entries.delete(id);
		tell(id, 'saved');
		await entry.sending;
	}

	return {
		edit(id, patch, base) {
			let entry = entries.get(id);
			if (!entry) {
				entry = { patch: {}, base, timers: [], limited: false, sending: null, stuck: null, missed: 0 };
				entries.set(id, entry);
			}
			entry.patch = { ...entry.patch, ...patch };
			if (entry.stuck) return;
			if (entry.limited) cancel(entry.timers.pop());
			else {
				quiet(entry);
				entry.limited = true;
				entry.timers.push(later(() => void flushOne(id), SAVE_WITHIN_MS));
			}
			entry.timers.push(later(() => void flushOne(id), SAVE_AFTER_MS));
			if (!entry.sending) tell(id, 'waiting');
		},
		async flush(id) {
			const all = await Promise.all((id === undefined ? [...entries.keys()] : [id]).map(flushOne));
			return all.every(Boolean);
		},
		held: (id) => entries.get(id)?.patch ?? null,
		unsaved: () => entries.size > 0,
		base: (id) => entries.get(id)?.base ?? null,
		overwrite(id) {
			const entry = entries.get(id);
			if (entry) entry.stuck = null;
			return flushOne(id);
		},
		async forget(id) {
			await Promise.all((id === undefined ? [...entries.keys()] : [id]).map(forgetOne));
		}
	};
}
