/** The code in the Code panel: kept while the panel is closed, set by a reply's block that opens there. */
import { get, writable } from 'svelte/store';
import { DETECT } from '$lib/chat/runnable';
import { beforeSignOut } from '$lib/stores/signOut';

export interface CodeDraft {
	code: string;
	/** A language, or DETECT: read from the code itself. */
	language: string;
}

const EMPTY: CodeDraft = { code: '', language: DETECT };

export const codeDraft = writable<CodeDraft>({ ...EMPTY });

/** The code that stood in the panel when a reply's took its place, or null: it can be brought back. */
export const codeBefore = writable<CodeDraft | null>(null);

/** Puts a reply's code in the panel; what the reader had there is kept aside. */
export function takeCode(taken: CodeDraft): void {
	const mine = get(codeDraft);
	if (mine.code === taken.code) return;
	if (mine.code.trim()) codeBefore.set(mine);
	codeDraft.set(taken);
}

/** The code kept aside comes back; the one shown takes its place there. */
export function bringBack(): void {
	const kept = get(codeBefore);
	if (!kept) return;
	const shown = get(codeDraft);
	codeDraft.set(kept);
	codeBefore.set(shown.code.trim() ? shown : null);
}

beforeSignOut({
	settle: async () => true,
	drop: () => {
		codeDraft.set({ ...EMPTY });
		codeBefore.set(null);
	}
});
