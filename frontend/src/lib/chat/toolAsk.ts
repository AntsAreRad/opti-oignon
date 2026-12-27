/** The tool call a reply waits on, as its frames tell it: what the question under the thread shows. Pure. */
import type { PendingApproval } from '$lib/api/toolCallApproval';
import type { ChatToken } from '$lib/types';

/** The question after `frame`: asked by a pending call, gone once that call is answered or the reply has ended. */
export function askAfter(asked: PendingApproval | null, frame: ChatToken): PendingApproval | null {
	const meta = (frame.metadata ?? {}) as Partial<PendingApproval>;
	if (frame.type === 'tool_call_pending') {
		return typeof meta.approval_id === 'string' && meta.approval_id && typeof meta.tool_name === 'string'
			? (meta as PendingApproval)
			: asked;
	}
	if (frame.type === 'tool_call_resolved') return asked?.approval_id === meta.approval_id ? null : asked;
	return frame.type === 'done' || frame.type === 'error' ? null : asked;
}

const TOOLS: Record<string, string> = {
	web_search: 'search the web',
	fetch_url: 'read a web page',
	execute_code: 'run code'
};

/** What the model asks to do, in words for a tool that has some, else by the tool's name. */
export function askWords(tool: string): string {
	return Object.prototype.hasOwnProperty.call(TOOLS, tool) ? `The model asks to ${TOOLS[tool]}` : `The model asks to use ${tool}`;
}
