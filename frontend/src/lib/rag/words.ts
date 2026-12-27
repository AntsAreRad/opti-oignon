/**
 * What the knowledge base says of files being added: how the job ended, and why a file was left out.
 */
import type { RAGIngestJob } from '$lib/types';

type Counts = Pick<RAGIngestJob, 'status' | 'total_files' | 'completed_files'>;

/** The job's state for a reader: one that ended says how many files were added, never only that it ended. */
export function jobSaid(job: Counts): { said: string; tone: 'quiet' | 'busy' | 'good' | 'bad' } {
	const { status, total_files: total, completed_files: added } = job;
	if (status === 'running') return { said: 'Reading', tone: 'busy' };
	if (status === 'pending') return { said: 'Waiting', tone: 'quiet' };
	if (status === 'cancelled') return { said: added ? `Stopped, ${added} of ${total} added` : 'Stopped', tone: 'quiet' };
	if (added === 0) return { said: 'Nothing was added', tone: 'bad' };
	if (status === 'failed' || added < total) return { said: `${added} of ${total} added`, tone: 'bad' };
	return { said: total === 1 ? 'Added' : `${total} files added`, tone: 'good' };
}

const HELD = 'held by the resource governor: ';
const WHY: Record<string, string> = {
	background_capacity_unknown:
		'The graphics card cannot be read, so the memory left for this is unknown. Once it answers again (a restart often does it), add the file again. On a machine whose card is never readable, set total_vram_gb in resource_governor.yaml.',
	background_cost_unknown:
		'The size of the embedding model is unknown. Check that it is installed under Models and inference, then add the file again.',
	background_ctx_unknown:
		'The embedding model does not say how much text it reads at once. Check it under Models and inference, then add the file again.',
	emergency_stopped: 'Everything was stopped with Stop all. Resume, then add the file again.'
};

/** Why a file was left out, in words: a refusal of the resource governor is named by a code no reader knows. */
export function leftOut(reason: string): string {
	if (!reason.startsWith(HELD)) return reason;
	return WHY[reason.slice(HELD.length)] ?? 'There was not enough free memory beside the models in use. Add the file again later.';
}
