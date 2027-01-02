/**
 * Which backend answers now: the active one, or, while it is away, another of
 * this machine that is up and has models -- the application's own engine runs
 * GGUF files with Ollama stopped. Pure, with no dependency.
 */

export interface Answering {
	name: string;
	healthy: boolean;
	active: boolean;
	model_count: number | null;
}

export function answering<B extends Answering>(backends: B[], chosen: string | null): B | null {
	const active = backends.find((one) => one.name === chosen) ?? backends.find((one) => one.active) ?? null;
	if (active?.healthy) return active;
	return backends.find((one) => one.healthy && (one.model_count ?? 0) > 0) ?? active;
}
