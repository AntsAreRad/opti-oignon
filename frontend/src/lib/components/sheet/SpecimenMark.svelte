<!--
  SpecimenMark.svelte -- the specimen that follows a chat, a note or a
  project, beside its title: only in the Sheet style, and only where the
  reader lets the garden's drawings show. Decorative: the title names it.
-->
<script lang="ts">
	import Sprite from './Sprite.svelte';
	import { specimenOf } from '$lib/garden/specimens';
	import { SPRITES } from '$lib/garden/sprites';
	import { drawings, style } from '$lib/stores/preferences';

	export let id: string;
	/** When the thing was made. */
	export let made: string | null | undefined = null;
	export let size: 'mini' | 'small' = 'mini';

	$: sprite = specimenOf(id, made)[size];
	// A square is 150 px: a drawing that would overflow it is drawn at one for one.
	$: scale = SPRITES[sprite][0] <= 67 && SPRITES[sprite][1] <= 60 ? (2 as const) : (1 as const);
</script>

{#if $style === 'sheet' && $drawings === 'all'}
	<span class="oo-specimen" data-size={size} aria-hidden="true"><Sprite name={sprite} {scale} /></span>
{/if}

<style>
	.oo-specimen {
		display: flex;
		flex: none;
		align-items: center;
		justify-content: center;
	}
	.oo-specimen[data-size='mini'] {
		width: 30px;
	}
</style>
