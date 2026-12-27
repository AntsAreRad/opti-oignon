/**
 * Which blocks of code can be run here, and what a run says of itself.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

const NAMES: Record<string, string> = {
	python: 'python', python3: 'python', py: 'python',
	r: 'r', rscript: 'r',
	bash: 'bash', sh: 'bash', shell: 'bash'
};

/** The language a block is run as, or null when none here runs it. */
export function runsAs(label: string | null | undefined): string | null {
	const name = (label ?? '').trim().toLowerCase();
	return Object.hasOwn(NAMES, name) ? NAMES[name] : null;
}

/** How long a run took, from the server's seconds. */
export function took(seconds: number): string {
	return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(1)} s`;
}
