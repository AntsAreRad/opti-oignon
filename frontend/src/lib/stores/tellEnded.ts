/**
 * A notification of the computer when a long job ends: off until the reader
 * turns it on, which is when the browser is asked. It is shown only while the
 * app is not in front of the reader, and says the kind of job alone: a screen
 * shows it to whoever is near. The choice is this browser's, and holds nothing
 * private: it stays in its storage as the appearance choices do.
 */
import { get, writable } from 'svelte/store';
import { endOf, type JobKind } from '$lib/running/words';

const KEY = 'oo-tell-ended';

const allowed = () => typeof Notification !== 'undefined' && Notification.permission === 'granted';

function kept(): boolean {
	try {
		return localStorage.getItem(KEY) === 'on' && allowed();
	} catch {
		return false;
	}
}

export const tellEnded = writable<boolean>(kept());
/** The reader turned it on and the browser said no. */
export const tellRefused = writable<boolean>(false);

/** Turns it on or off; on, the browser is asked, and it stays off when it refuses. */
export async function setTellEnded(on: boolean): Promise<void> {
	let told = on;
	if (on && !allowed()) {
		told = typeof Notification !== 'undefined' && (await Notification.requestPermission().catch(() => 'denied')) === 'granted';
	}
	tellRefused.set(on && !told);
	// Set to what was pressed first: a refusal then turns the switch back.
	tellEnded.set(on);
	tellEnded.set(told);
	try {
		localStorage.setItem(KEY, told ? 'on' : 'off');
	} catch {
		// Kept for this visit only.
	}
}

/** Says a job of that kind has ended, if the reader asked for it and is looking elsewhere. */
export function tell(kind: JobKind): void {
	const said = endOf(kind);
	if (!said || !get(tellEnded) || !allowed() || (!document.hidden && document.hasFocus())) return;
	try {
		const shown = new Notification('Opti-Oignon', { body: said, tag: `oo-ended-${kind}` });
		shown.onclick = () => {
			window.focus();
			shown.close();
		};
	} catch {
		// A browser that only shows them from elsewhere: nothing is lost but the word.
	}
}
