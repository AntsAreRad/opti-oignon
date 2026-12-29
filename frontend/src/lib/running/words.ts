/** What works now, in words: the server's list (`/api/running`) read for the left column. Pure. */

export type JobKind = 'reply' | 'document' | 'plan' | 'files' | 'index' | 'agent' | 'coding';

export interface Job {
	kind: JobKind;
	id: string;
	/** The reader's own name for it: a chat's title, a document's, a folder's. '' when it has none. */
	title: string;
	/** Parts done and in all; 0 of 0 when they are not counted. */
	done: number;
	total: number;
	/** The page it is seen on, or ''. */
	href: string;
	/** Its stop was asked, and it has not ended yet. */
	stopping: boolean;
	/** One of its calls waits for the reader's yes or no. */
	waiting?: boolean;
}

/** What stands for a job with no name of its own. */
const NAMES: Record<JobKind, string> = {
	reply: 'A reply',
	document: 'A long document',
	plan: 'A long document',
	files: 'Files',
	index: 'A project',
	agent: 'An agent run',
	coding: 'The coding agent'
};

export const nameOf = (job: Job): string => job.title || NAMES[job.kind];

/** Where it is, as the server counted it: never a time, which nobody knows. */
export function lineOf(job: Job): string {
	if (job.stopping) return 'Stopping';
	if (job.waiting) return 'Waits for your approval';
	switch (job.kind) {
		case 'reply':
			return 'Reply being written';
		case 'document':
			return job.total > 0 ? `Section ${job.done} of ${job.total}` : 'Being written';
		case 'plan':
			return 'Plan being made';
		case 'files':
			return job.total > 0 ? `${job.done} of ${job.total} files read` : 'Waits to be read';
		case 'index':
			if (job.total === 0 || job.done >= job.total) return 'Index being finished';
			return `${job.done} of ${job.total} files indexed`;
		case 'agent':
			return job.done > 0 ? `Agent at work, round ${job.done}` : 'Agent at work';
		default:
			return 'Steps being carried out';
	}
}

/** The server's list in its closed shape; what is not of it is left out. */
export function jobsOf(value: unknown): Job[] {
	const list = (value as { jobs?: unknown } | null)?.jobs;
	if (!Array.isArray(list)) return [];
	return (list as (Partial<Job> | null)[]).filter(
		(one): one is Job =>
			!!one && Object.hasOwn(NAMES, String(one.kind)) && typeof one.id === 'string' && typeof one.title === 'string' &&
			typeof one.href === 'string' && Number.isInteger(one.done) && Number.isInteger(one.total)
	);
}

/** The kinds the server could not read this time. */
export function unreadOf(value: unknown): string[] {
	const list = (value as { unread?: unknown } | null)?.unread;
	return Array.isArray(list) ? list.filter((one): one is string => typeof one === 'string' && Object.hasOwn(NAMES, one)) : [];
}

/** What is known after a read: what it says, and of the kinds it could not read, what was known before. */
export function stillKnown(before: readonly Job[], value: unknown): Job[] {
	const unread = unreadOf(value);
	return [...jobsOf(value), ...before.filter((job) => unread.includes(job.kind))];
}

/** The jobs to show on a page: a reply that is written there has its Stop there. */
export function elsewhere(jobs: readonly Job[], pathname: string): Job[] {
	return jobs.filter((job) => !(job.kind === 'reply' && job.href === pathname));
}

/** What is said when a long job ends: its kind alone, on a screen anyone may see; a reply is not one. */
const ENDS: Partial<Record<JobKind, string>> = {
	document: 'The writing of a long document has ended.',
	plan: 'The plan of a long document has ended.',
	files: 'The reading of your files has ended.',
	index: 'The indexing of a project has ended.',
	agent: 'An agent run has ended.',
	coding: 'The coding agent has ended.'
};

export const endOf = (kind: JobKind): string | null => ENDS[kind] ?? null;
export const long = (job: Job): boolean => endOf(job.kind) !== null;

/** The long jobs that were at work and are no more; one the reader stopped is no news. */
export function ended(before: readonly Job[], now: readonly Job[]): Job[] {
	return before.filter((job) => long(job) && !job.stopping && !now.some((one) => one.kind === job.kind && one.id === job.id));
}
