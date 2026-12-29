/** Where a thing of a drawing stands: measured lengths, set on the element as they change (`use:placed`). */
export function placed(node: HTMLElement | SVGElement, at: Record<string, string>) {
	let held: string[] = [];
	const set = (next: Record<string, string>) => {
		for (const name of held) if (!(name in next)) node.style.removeProperty(name);
		for (const [name, value] of Object.entries(next)) node.style.setProperty(name, value);
		held = Object.keys(next);
	};
	set(at);
	return { update: set };
}

/** Does `again` after every `every` milliseconds while the page is seen, each time once the last has ended. */
export function whileSeen(again: () => unknown, every: number): () => void {
	let waits: ReturnType<typeof setTimeout>;
	let over = false;
	const next = async () => {
		if (document.visibilityState === 'visible') await again();
		if (!over) waits = setTimeout(next, every);
	};
	waits = setTimeout(next, every);
	return () => {
		over = true;
		clearTimeout(waits);
	};
}
