/** The installed models: a download started, followed and stopped, and a model deleted (/api/model-lifecycle). */
import { apiDelete, apiGet, apiPost } from './client';
import type { PullJob } from '$lib/types';

const BASE = '/api/model-lifecycle';

/** Starts the download of a model, or answers the one already running for it. An installed one is brought up to date. */
export async function startModelPull(name: string): Promise<PullJob> {
	return apiPost<PullJob>(`${BASE}/pull`, { model_name: name });
}

/** The downloads running, and the last ones that ended. */
export async function listPullJobs(): Promise<PullJob[]> {
	return (await apiGet<{ jobs: PullJob[] }>(`${BASE}/pull-jobs`)).jobs;
}

export async function cancelPull(id: string): Promise<void> {
	await apiPost(`${BASE}/pull-cancel/${encodeURIComponent(id)}`);
}

export async function deleteModel(name: string): Promise<void> {
	await apiDelete(`${BASE}/models/${name.split('/').map(encodeURIComponent).join('/')}`);
}
