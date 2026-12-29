<!--
  HomeGarden.svelte -- what stands on Home's sheet besides the page's own
  parts: the empty numbered squares, the drawings of the season, each the way
  to the place it stands for, the componion, which opens the search, and, in
  a season that has one, the ground drawn around it with its plants' names.
-->
<script lang="ts">
	import DrawnSquare from './DrawnSquare.svelte';
	import PictureButton from '$lib/ds/PictureButton.svelte';
	import Sprite from './Sprite.svelte';
	import Strip from './Strip.svelte';
	import type { HomeSheet, Plot } from '$lib/garden/homeSheet';
	import { place } from '$lib/garden/place';
	import { asleepAt } from '$lib/garden/specimens';
	import { strip } from '$lib/garden/strips';
	import { openPalette } from '$lib/stores/palette';
	import { componionShown } from '$lib/stores/preferences';

	export let sheet: HomeSheet;
	/** The ground of the season; none leaves the componion alone on its squares. */
	export let plot: Plot | null = null;

	const asleep = asleepAt(new Date());

	/** Two screen pixels for a drawn one, as the drawing itself. */
	function at(node: HTMLElement, spot: { right: number; top: number }) {
		node.style.right = `${2 * spot.right}px`;
		node.style.top = `${2 * spot.top}px`;
	}
</script>

{#each sheet.free as box (`${box.col},${box.row}`)}
	<span class="oo-square" aria-hidden="true" use:place={box}>{box.number ?? ''}</span>
{/each}
<span class="oo-square" aria-hidden="true" use:place={sheet.plain}></span>
{#if plot}
	<div class="oo-home-plot" use:place={sheet.plot}>
		<Sprite name={plot.sprite} />
		{#each plot.names as { said, right, top } (said)}
			<span use:at={{ right, top }}>{said}</span>
		{/each}
	</div>
{/if}
{#each sheet.extras as box (box.extra.sprite)}
	<span class="oo-square" use:place={box}><DrawnSquare extra={box.extra} number={box.number} /></span>
{/each}
{#if sheet.stage && $componionShown}
	<div class="oo-home-stage" data-grounded={plot ? 'true' : undefined} use:place={sheet.stage}>
		<PictureButton label="Search" popup="dialog" on:click={() => openPalette()}>
			<Strip played={strip('gnome', asleep ? 'sleep' : 'stand')} />
		</PictureButton>
	</div>
{/if}

<style>
	.oo-square {
		position: relative;
		box-sizing: border-box;
		min-width: 0;
		padding: 7px 9px;
		box-shadow: inset -1px -1px 0 var(--oo-fg-decorative);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-2xs);
		line-height: 1.2;
	}
	/* Behind the title and the composer, which stand on the same squares; never in the way of a click. */
	.oo-home-plot {
		position: relative;
		z-index: 0;
		overflow: hidden;
		pointer-events: none;
	}
	.oo-home-plot > :global(img) {
		position: absolute;
		top: 0;
		right: 0;
	}
	.oo-home-plot > span {
		position: absolute;
		color: var(--oo-fg-muted);
		font-family: var(--oo-font-aside);
		font-size: var(--oo-text-sm);
		font-style: italic;
		line-height: 1.2;
	}
	.oo-home-stage {
		z-index: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		pointer-events: none;
	}
	/* The componion on its ground, at the drawing's own measures: 74 and 63 drawn pixels from the top and the right. */
	.oo-home-stage[data-grounded] {
		align-items: flex-start;
		justify-content: flex-end;
		padding: 148px 126px 0 0;
	}
	@media (prefers-reduced-motion: no-preference) {
		.oo-home-stage :global(button .oo-strip) {
			transition: transform 160ms ease;
		}
		:global(html:not(.oo-reduce-motion)) .oo-home-stage :global(button:hover .oo-strip) {
			transform: translateY(-4px);
		}
	}
</style>
