/**
 * The downloads of models, followed while one runs, whatever page is open: a model takes minutes to come, and its end
 * is said wherever the reader is. One reader at a time asks the server, every second, and stops with the last download.
 */
import { get, writable } from 'svelte/store';
import * as api from '$lib/api/modelLifecycle';
import { calledName, isRunning } from '$lib/models/words';
import { loadOptions } from '$lib/stores/chatOptions';
import { toastError, toastSuccess } from '$lib/stores/notifications';
import type { PullJob } from '$lib/types';

const EVERY_MS = 1000;
/** Without an answer this many times in a row, the server is said to be silent; the asking goes on, slower. */
const SILENT_AFTER = 5;

export const pullJobs = writable<PullJob[]>([]);
/** The server does not say where the downloads stand. */
export const pullsSilent = writable<boolean>(false);

let timer: ReturnType<typeof setTimeout> | null = null;
let missed = 0;
let reading: Promise<void> | null = null;
/** The downloads that run, by id, with the model each brings. */
const followed = new Map<string, string>();

function tell(jobs: PullJob[]): void {
	let ready = false;
	for (const job of jobs) {
		if (isRunning(job)) followed.set(job.job_id, job.model_name);
		else if (followed.delete(job.job_id)) {
			if (job.status === 'complete') {
				ready = true;
				toastSuccess(`${calledName(job.model_name)} is ready`);
			} else if (job.status === 'failed') toastError(`${calledName(job.model_name)} was not added`);
		}
	}
	if (ready) void loadOptions();
}

async function read(): Promise<void> {
	// A download started while this is asked is not in the answer, and is not lost.
	const asked = [...followed.keys()];
	try {
		const jobs = await api.listPullJobs();
		missed = 0;
		pullsSilent.set(false);
		tell(jobs);
		const there = new Set(jobs.map((job) => job.job_id));
		for (const id of asked) {
			if (there.has(id)) continue;
			toastError(`The download of ${calledName(followed.get(id) ?? '')} stopped: the server was started again`);
			followed.delete(id);
		}
		pullJobs.set([...jobs, ...get(pullJobs).filter((job) => !there.has(job.job_id) && followed.has(job.job_id))]);
	} catch {
		missed += 1;
		if (missed >= SILENT_AFTER) pullsSilent.set(true);
	}
	timer = null;
	if (followed.size > 0) timer = setTimeout(() => {
		timer = null;
		void followPulls();
	}, missed >= SILENT_AFTER ? 10 * EVERY_MS : EVERY_MS);
}

/** Reads the downloads, and follows those that run. */
export async function followPulls(): Promise<void> {
	if (timer !== null) return;
	reading ??= read().finally(() => (reading = null));
	await reading;
}

export async function pull(name: string): Promise<void> {
	const job = await api.startModelPull(name);
	if (job.status === 'failed') throw new Error(job.error);
	followed.set(job.job_id, job.model_name);
	pullJobs.set([...get(pullJobs).filter((one) => one.job_id !== job.job_id), job]);
	await followPulls();
}

export async function stopPull(id: string): Promise<void> {
	await api.cancelPull(id);
	await followPulls();
}
