/** What the Installed models page says of a model and of a download. Pure. */
import type { ModelInfo, PullJob } from '$lib/types';

const RUNNING = ['pending', 'downloading', 'verifying'];
export const isRunning = (job: PullJob) => RUNNING.includes(job.status);

/** Whether what is typed is the address of a file, not a name of the library. */
export const isLink = (name: string) => /^https?:\/\//i.test(name);

/** The name as the engine's library takes it: trimmed, without the command people copy with it. A link, without the
 * question or the mark that follows the file. */
export function wantedName(typed: string): string {
	const name = typed.trim().replace(/^ollama\s+(?:pull|run)\s+/, '');
	return isLink(name) ? name.replace(/[?#].*$/, '') : name;
}

/** What a download is called: the file at the end of a link, or the name asked. */
export const calledName = (name: string) => (isLink(name) ? name.slice(name.lastIndexOf('/') + 1) : name);

export const isFile = (model: ModelInfo) => model.engine === 'llama_server';

/** Why a name cannot be asked for, or null. The server holds the same rule. */
export function nameProblem(name: string): string | null {
	if (!name) return 'Type the name of a model.';
	if (isLink(name) && !/^https:\/\/.+\.gguf$/i.test(name)) return 'A link starts with https:// and ends with .gguf.';
	return name.length <= 255 && /^[A-Za-z0-9][A-Za-z0-9._:/-]*$/.test(name)
		? null
		: 'A name holds letters, digits and . _ : / - with no space.';
}

const PLACED: Record<NonNullable<ModelInfo['placed']>, string> = {
	card: 'On the card last time',
	split: 'Partly on the card last time',
	processor: 'On the processor last time',
	too_large: 'Larger than the card'
};

/** What this machine saw of the model running, in one line; nothing when it saw nothing. */
export function seenHere(model: Pick<ModelInfo, 'placed' | 'speed'>): string | undefined {
	const speed = model.speed ? `${model.speed < 10 ? model.speed.toFixed(1) : Math.round(model.speed)} tokens/s` : '';
	return [model.placed ? PLACED[model.placed] : '', speed].filter(Boolean).join(', ') || undefined;
}

export function sized(bytes: number): string {
	const units = ['B', 'KB', 'MB', 'GB', 'TB'];
	let value = bytes;
	let unit = 0;
	while (value >= 1000 && unit < units.length - 1) {
		value /= 1000;
		unit += 1;
	}
	return `${unit < 2 || value >= 100 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

/** A model's size and make, and that it writes no answer when its engine says so. */
export function aboutModel(model: ModelInfo): string {
	const parts = [model.parameter_size, model.quantization_level, model.size].filter(Boolean);
	if (isFile(model)) parts.push('GGUF file');
	if (model.writes_text === false) parts.push('does not write answers');
	return parts.join(', ');
}

/** Where a download stands, in one line. */
export function aboutJob(job: PullJob): string {
	const { completed_bytes: done = 0, total_bytes: whole = 0 } = job.progress ?? {};
	if (job.status === 'failed') return `Not added: ${job.error || 'no reason was given'}`;
	if (job.status === 'cancelled') return isLink(job.model_name) ? 'Stopped' : 'Stopped. Asked again, it goes on from there.';
	if (job.status === 'complete') return 'Ready';
	if (job.status === 'verifying') return 'Checking what was downloaded';
	return whole > 0 ? `${sized(done)} of ${sized(whole)}` : 'Starting';
}

/** The downloads to show: those running, and the last one of each model that did not come through. */
export function shownJobs(jobs: readonly PullJob[], put: ReadonlySet<string> = new Set()): PullJob[] {
	const last = new Map<string, PullJob>();
	for (const job of [...jobs].sort((a, b) => a.started_at - b.started_at)) last.set(job.model_name, job);
	return [...last.values()].filter((job) => job.status !== 'complete' && !put.has(job.job_id));
}
