/** A Svelte action: puts an element on its squares of the sheet, and off them when given none. */
import type { Box } from './homeSheet';

export function place(node: HTMLElement, box: Box | null | undefined) {
	const update = (one: Box | null | undefined) => {
		node.style.gridColumn = one ? `${one.col} / span ${one.cols}` : '';
		node.style.gridRow = one ? `${one.row} / span ${one.rows}` : '';
	};
	update(box);
	return { update };
}
