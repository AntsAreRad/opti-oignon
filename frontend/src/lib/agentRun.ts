/**
 * What the agent page offers a run and says of its steps: how long the model may think before each reply, the
 * methods for code that come with the program, the steps of its own list, and a plan handed back to be done.
 *
 * It holds no state and imports nothing; `agentStop.ts` says how a run ends.
 */

/** A loop event as the page receives it. */
export interface StepEvent {
	kind: string;
	data?: Record<string, unknown>;
}

/** What the model may think before each reply; the server knows how much each one is. */
export const THINKING = [
	{ value: 'off', label: 'None: it answers straight away' },
	{ value: 'low', label: 'Short' },
	{ value: 'medium', label: 'Medium' },
	{ value: 'high', label: 'Long: slower, for hard steps' }
];
export const THINKING_DEFAULT = 'medium';

/** A method for code that comes with the program: its name, and when it is the right one. */
export interface CodingSkill {
	name: string;
	when: string;
}

const METHODS: Record<string, string> = {
	'fix-bug': 'Fix a bug',
	'large-project': 'Build a large project',
	'new-feature': 'Add something new',
	'prove-tests': 'Prove that the tests guard',
	refactor: 'Rearrange, change nothing',
	review: 'Judge a change'
};

/** The choices of method, the first being none. */
export function methodOptions(skills: CodingSkill[]): { value: string; label: string }[] {
	return [
		{ value: '', label: 'None' },
		...skills.map((one) => ({ value: one.name, label: METHODS[one.name] ?? one.name }))
	];
}

/** When the chosen method is the right one, or nothing. */
export function methodHint(skills: CodingSkill[], name: string): string | undefined {
	return skills.find((one) => one.name === name)?.when;
}

const count = (value: unknown): number => (typeof value === 'number' && Number.isFinite(value) ? value : 0);

/** What a run answered at its end, or what a step that is neither words nor a tool call was, or '' when this module does not know it. */
export function stepSentence(event: StepEvent): string {
	const data = event.data ?? {};
	if (event.kind === 'thought_ended') {
		return `It thought for about ${count(data.tokens)} tokens, its limit, and was asked to act on that.`
			+ (data.cut === true ? ' The thought was ended in the middle of a line.' : '');
	}
	if (event.kind === 'compaction') {
		return count(data.window) > 0
			? `The model holds ${count(data.after)} of ${count(data.window)} tokens. Older rounds gave way to a short record of them.`
			: 'Older results were shortened to make room.';
	}
	if (event.kind === 'notebook') return `It was handed the ${count(data.lines)} line(s) it noted in the earlier tasks here.`;
	if (event.kind === 'done') {
		return String(data.final_text ?? '').trim() ? String(data.final_text) : 'It ended without a word. Ask it again, or try another model.';
	}
	if (event.kind === 'forecast') {
		return data.held === true ? `As it expected: ${String(data.expected ?? '')}`
			: `It expected "${String(data.expected ?? '')}", and the command ended with: ${String(data.ended ?? '')}. It was asked to find out why.`;
	}
	if (event.kind === 'context_full') return 'The thread is nearly full. It was asked to finish this step and say what comes next.';
	if (event.kind === 'reply_cut') return 'Its reply was cut for want of room. It was asked to say it in fewer words.';
	if (event.kind === 'call_unreadable') return "The model's call could not be read: asked to write it again.";
	if (event.kind === 'asked_again' && data.for === 'answer') return 'Asked once more for the answer.';
	if (event.kind === 'asked_again') return 'Asked once more for the sentences it cites.';
	return '';
}

/** A task with what the person adds to it before it goes on: both are their own words. */
export function taskWith(task: string, added: string): string {
	return added.trim() ? `${task}\n\n${added.trim()}` : task;
}

/** What a stopped run left, as one text to read before going on. */
export function handoverText(left: { account: string; words: string; notes: string }): string {
	return [
		left.words && `Its last words:\n${left.words}`,
		left.account,
		left.notes && `What it had decided, and what is open:\n${left.notes}`
	].filter(Boolean).join('\n\n');
}

export interface AgentStep {
	content: string;
	status: string;
}

/** The run's own list of steps as this event leaves it, or null when the event is not about it. */
export function agentSteps(event: StepEvent): AgentStep[] | null {
	if (event.kind !== 'todo_updated' || !Array.isArray(event.data?.todos)) return null;
	return (event.data.todos as Record<string, unknown>[]).map((one) => ({
		content: String(one.content ?? ''),
		status: String(one.status ?? 'pending')
	}));
}

/** The characters of a plan handed back: the server takes 40000 for one document. */
const PLAN_MOST = 39000;

/** What a task planned before is given with: the plan, as data and not as the user's words. */
export function planDocuments(plan: string): { name: string; kind: 'retrieved'; content: string }[] {
	return [{ name: 'The plan made for this task, which the user has read', kind: 'retrieved', content: plan.slice(0, PLAN_MOST) }];
}
