<!--
  Margin.svelte -- the numbered squares a page or a panel leaves empty, in
  the Sheet style, with the season's drawings over some of them. It fills the
  room it is given and draws only the squares that show there. The squares
  are decorative; a drawing leads where it stands for (DrawnSquare).
-->
<script lang="ts">
	import DrawnSquare from './DrawnSquare.svelte';
	import { GARDEN, type Extra } from '$lib/garden/homeSheet';
	import { margin } from '$lib/garden/margin';
	import { place } from '$lib/garden/place';
	import { seasonOf } from '$lib/garden/specimens';
	import { drawings, style } from '$lib/stores/preferences';

	export let cols = 1;
	/** The squares the whole page has across, for the numbers. */
	export let across = cols;
	/** Rows left empty at the top. */
	export let skip = 0;
	export let extras: readonly Extra[] = GARDEN[seasonOf(new Date())].extras;

	const SQUARE = 150;
	let height = 0;
	$: rows = Math.ceil(height / SQUARE);
	// A drawing cut by the edge is not drawn: it needs whole squares.
	$: whole = Math.floor(height / SQUARE + 0.02);
	$: drawn = $drawings === 'all' ? margin(cols, whole, across, skip, extras).drawn : [];
	$: sheet = margin(cols, rows, across, skip, drawn.map((one) => one.extra));
	/** The first square of each drawing: the drawing says its number. */
	$: led = new Set(drawn.map((box) => `${box.col},${box.row}`));
</script>

{#if $style === 'sheet'}
	<div class="oo-margin" data-cols={cols} bind:clientHeight={height}>
		<div class="oo-margin-in">
			{#each sheet.squares as box (`${box.col},${box.row}`)}
				<span class="oo-margin-square" aria-hidden="true" use:place={box}>{led.has(`${box.col},${box.row}`) ? '' : (box.number ?? '')}</span>
			{/each}
			{#each drawn as box (box.extra.sprite)}
				<span class="oo-margin-drawn" use:place={box}>
					<DrawnSquare extra={box.extra} number={box.number} />
				</span>
			{/each}
		</div>
	</div>
{/if}

<style>
	.oo-margin {
		min-width: 0;
		min-height: 0;
		overflow: hidden;
	}
	.oo-margin-in {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		grid-auto-rows: var(--oo-square);
	}
	.oo-margin[data-cols='3'] .oo-margin-in {
		grid-template-columns: repeat(3, minmax(0, 1fr));
	}
	.oo-margin-square {
		box-sizing: border-box;
		padding: 7px 9px;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-2xs);
		line-height: 1.2;
	}
	.oo-margin-drawn {
		position: relative;
	}
</style>
