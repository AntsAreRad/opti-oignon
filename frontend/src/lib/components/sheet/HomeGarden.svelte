<!--
  HomeGarden.svelte -- what stands on Home's sheet besides the page's own
  parts: the empty numbered squares, the drawings of the season, each the way
  to the place it stands for, and the componion, which opens the search.
-->
<script lang="ts">
	import DrawnSquare from './DrawnSquare.svelte';
	import PictureButton from '$lib/ds/PictureButton.svelte';
	import Sprite from './Sprite.svelte';
	import type { HomeSheet } from '$lib/garden/homeSheet';
	import { place } from '$lib/garden/place';
	import { asleepAt } from '$lib/garden/specimens';
	import { openPalette } from '$lib/stores/palette';
	import { componionShown } from '$lib/stores/preferences';

	export let sheet: HomeSheet;

	const asleep = asleepAt(new Date());
</script>

{#each sheet.free as box (`${box.col},${box.row}`)}
	<span class="oo-square" aria-hidden="true" use:place={box}>{box.number ?? ''}</span>
{/each}
<span class="oo-square" aria-hidden="true" use:place={sheet.plain}></span>
{#each sheet.extras as box (box.extra.sprite)}
	<span class="oo-square" use:place={box}><DrawnSquare extra={box.extra} number={box.number} /></span>
{/each}
{#if sheet.stage && $componionShown}
	<div class="oo-home-stage" use:place={sheet.stage}>
		<PictureButton label="Search" popup="dialog" on:click={() => openPalette()}>
			<Sprite name={asleep ? 'pepin_asleep' : 'pepin'} />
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
	.oo-home-stage {
		z-index: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		pointer-events: none;
	}
	@media (prefers-reduced-motion: no-preference) {
		.oo-home-stage :global(button img) {
			transition: transform 160ms ease;
		}
		:global(html:not(.oo-reduce-motion)) .oo-home-stage :global(button:hover img) {
			transform: translateY(-4px);
		}
	}
</style>
