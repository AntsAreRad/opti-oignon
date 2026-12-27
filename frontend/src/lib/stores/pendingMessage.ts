/** The one pending first message of this tab (lib/chat/pending.ts), over the browser's session storage. */
import { pendingSlot } from '$lib/chat/pending';

const slot = pendingSlot(
	() => (typeof sessionStorage === 'undefined' ? null : sessionStorage),
	() => Date.now()
);

export const holdMessage = slot.hold;
export const takeMessage = slot.take;
export const dropMessage = slot.drop;

// One left by a page that never opened its chat goes at the next start.
slot.drop(true);
