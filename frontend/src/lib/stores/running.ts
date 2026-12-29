/**
 * What works now, read from the server's one list while something shows it and the page is visible: every few seconds
 * while there is work, every ten when there is none, one request at a time whoever asks. A reply that begins or ends in
 * this tab is known at once.
 */
import { get, writable } from 'svelte/store';
import { ApiError } from '$lib/api/client';
import { getRunning, stopRunning } from '$lib/api/running';
import { ended, long, stillKnown, type Job } from '$lib/running/words';
import { isStreaming } from '$lib/stores/chat';
import { oneAtATime } from '$lib/stores/estopState';
import { toastError } from '$lib/stores/notifications';
import { beforeSignOut } from '$lib/stores/signOut';
import { tell, tellEnded } from '$lib/stores/tellEnded';

const AT_WORK_MS = 2_500;
const IDLE_MS = 10_000;
/** While the page is hidden, and only when the reader asked to be told of a long job that is at work. */
const HIDDEN_MS = 30_000;

let timer: ReturnType<typeof setTimeout> | null = null;
let watching = false;

function quiet(): void {
	if (timer !== null) clearTimeout(timer);
	timer = null;
}

/** Whether the list is read though nobody sees it: a long job is at work, and its end is to be told. */
const awaited = () => get(tellEnded) && get(running).some(long);

export const running = writable<Job[]>([], () => {
	if (typeof document === 'undefined') return undefined;
	watching = true;
	const seen = () => (document.hidden && !awaited() ? quiet() : void refreshRunning());
	document.addEventListener('visibilitychange', seen);
	const streams = isStreaming.subscribe(() => seen());
	return () => {
		watching = false;
		document.removeEventListener('visibilitychange', seen);
		streams();
		quiet();
	};
});

/** Reads the list now, or joins the read on its way; what cannot be read leaves what was known. */
export const refreshRunning = oneAtATime(async (): Promise<void> => {
	quiet();
	try {
		const now = stillKnown(get(running), await getRunning());
		if (watching) for (const job of ended(get(running), now)) tell(job.kind);
		running.set(now);
	} catch {
		// The next read says it.
	} finally {
		quiet();
		if (watching && !document.hidden) {
			timer = setTimeout(() => void refreshRunning(), get(running).length > 0 || get(isStreaming) ? AT_WORK_MS : IDLE_MS);
		} else if (watching && awaited()) {
			timer = setTimeout(() => void refreshRunning(), HIDDEN_MS);
		}
	}
});

/** Reads the list for as long as the reader asked to be told of an end, whether or not the left column shows it. */
export function watchEnds(): () => void {
	let leave: (() => void) | null = null;
	const off = tellEnded.subscribe((on) => {
		if (on) leave ??= running.subscribe(() => {});
		else {
			leave?.();
			leave = null;
		}
	});
	return () => {
		off();
		leave?.();
	};
}

/** Asks one job to end: it says so until it has. */
export async function stopJob(job: Job): Promise<void> {
	const is = (one: Job) => one.kind === job.kind && one.id === job.id;
	running.update((all) => all.map((one) => (is(one) ? { ...one, stopping: true } : one)));
	try {
		await stopRunning(job.kind, job.id);
	} catch (error) {
		// Ended by itself meanwhile: the next read leaves it out.
		if (!(error instanceof ApiError && error.status === 404)) toastError('It could not be stopped. Try again, or use Stop all.');
	}
	await refreshRunning();
}

beforeSignOut({ settle: async () => true, drop: () => running.set([]) });
