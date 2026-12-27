/**
 * A pipeline's run as an answer keeps it, read as the frames the stream sent,
 * so a run looks the same the moment it ends and when the chat is opened
 * again. Pure, with no import but types.
 */
import type { PipelineRunInfo, PipelineRunRecord, PipelineStepFrame } from '$lib/types';

/** The kept steps as step frames, numbered from 1 as the stream numbers them: the reader drops a lower one. */
export function framesOf(run: PipelineRunRecord | PipelineRunInfo): PipelineStepFrame[] {
	return run.steps.map((step, place) => ({
		v: 1,
		seq: place + 1,
		run: 'kept',
		kind: 'exec_pipeline',
		name: run.name,
		pipeline_id: run.id || null,
		parent: null,
		index: step.index,
		total: run.steps.length,
		label: step.label,
		step_type: step.step_type || null,
		state: step.state,
		progress: null,
		reason: step.reason,
		ran_as: null,
		duration_ms: step.duration_ms
	}));
}

/** How long the kept steps took together, or null when none was measured. */
export function spentBy(run: PipelineRunRecord | PipelineRunInfo): number | null {
	const known = run.steps.map((step) => step.duration_ms).filter((ms): ms is number => ms !== null);
	return known.length > 0 ? known.reduce((sum, ms) => sum + ms, 0) : null;
}
