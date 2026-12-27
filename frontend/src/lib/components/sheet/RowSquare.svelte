<!--
  RowSquare.svelte -- the numbered square a row starts with, in the Sheet
  style: a drawing named by the page, or the specimen that follows the row's
  thing. Decorative: the row's words say what it is.
-->
<script lang="ts">
	import SpecimenMark from './SpecimenMark.svelte';
	import Sprite from './Sprite.svelte';
	import type { SpriteName } from '$lib/garden/sprites';
	import { drawings, style } from '$lib/stores/preferences';
	import { isPhone } from '$lib/stores/ui';

	export let number: number | null = null;
	/** The drawing that says what kind of thing the row is. */
	export let sprite: SpriteName | null = null;
	/** Whose specimen to draw, when no drawing is named. */
	export let id = '';
	export let made: string | null | undefined = null;
	/** Half a square high, for a long list. */
	export let half = false;
	$: small = half || $isPhone;
</script>

{#if $style === 'sheet' && !($isPhone && $drawings !== 'all')}
	<span class="oo-row-square" data-half={half ? 'true' : undefined} aria-hidden="true">
		{#if number !== null && !$isPhone}<span class="oo-row-number">{number}</span>{/if}
		{#if sprite}
			{#if $drawings === 'all'}<Sprite name={sprite} scale={small ? 1 : 2} />{/if}
		{:else if id}
			<SpecimenMark {id} {made} size={small ? 'mini' : 'small'} />
		{/if}
	</span>
{/if}

<style>
	.oo-row-square {
		position: relative;
		display: flex;
		flex: none;
		align-items: center;
		justify-content: center;
		overflow: hidden;
	}
	.oo-row-number {
		position: absolute;
		top: 7px;
		left: 9px;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-2xs);
		line-height: 1.2;
	}
</style>
