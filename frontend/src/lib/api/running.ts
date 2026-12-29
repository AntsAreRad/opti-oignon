/** What works now for the reader, and the stop of each job (`/api/running`). */
import { apiGet, apiPost } from './client';
import type { Job } from '$lib/running/words';

/** The server's answer, read by `stillKnown` ($lib/running/words). */
export async function getRunning(): Promise<unknown> {
	return apiGet<unknown>('/api/running');
}

/** Asks one job to end, and no other. */
export async function stopRunning(kind: Job['kind'], id: string): Promise<void> {
	await apiPost<{ stopping: boolean }>('/api/running/stop', { kind, id });
}
