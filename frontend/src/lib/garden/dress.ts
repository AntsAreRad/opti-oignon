/** Svelte action: gives an element the sizes and offsets a drawing works out, kept in step as they change. */
export function dress(node: HTMLElement, looks: Record<string, string>) {
	const update = (next: Record<string, string>) => {
		for (const [name, value] of Object.entries(next)) node.style.setProperty(name, value);
	};
	update(looks);
	return { update };
}
