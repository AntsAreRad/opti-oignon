/** What each kind of pipeline step does, in the interface's words, in the order a list offers them. */
export const STEP_KINDS: Record<string, { name: string; does: string }> = {
	direct: { name: 'Write', does: 'The model answers from what it is given.' },
	think: { name: 'Think, then write', does: 'The model reasons before it answers. Slower, better on hard questions.' },
	web_search: { name: 'Search the web', does: 'Looks pages up and answers from them, with their addresses.' },
	tools: { name: 'Use tools', does: 'The model may run its tools: files, commands, searches.' },
	think_tools: { name: 'Think and use tools', does: 'Reasons between its tool calls.' },
	code_verify: { name: 'Write and run code', does: 'Writes code, runs it in the sandbox and repairs it.' },
	reasoning: { name: 'Break it down', does: 'Splits the question into parts and answers each one.' },
	consensus: { name: 'Ask several models', does: 'Several models answer; their answers become one.' },
	self_correct: { name: 'Reread and correct', does: 'The model rereads its answer and corrects it.' }
};

export function kindName(type: string): string {
	return STEP_KINDS[type]?.name ?? type.replace(/_/g, ' ');
}

/** An id for a pipeline of this name that none of `taken` has: `my-review`, `my-review-2`. */
export function idFor(name: string, taken: readonly string[]): string {
	const base =
		name
			.normalize('NFD')
			.replace(/\p{M}/gu, '')
			.toLowerCase()
			.replace(/[^a-z0-9]+/g, '-')
			.replace(/^-+|-+$/g, '')
			.slice(0, 60) || 'pipeline';
	if (!taken.includes(base)) return base;
	for (let n = 2; ; n += 1) if (!taken.includes(`${base}-${n}`)) return `${base}-${n}`;
}
