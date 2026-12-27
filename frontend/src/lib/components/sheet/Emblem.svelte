<!--
  Emblem.svelte -- the app's drawing on the pages that have no sheet of their
  own (the welcome, the sign-in, the first account): the componion in the
  Sheet style, the engraved onion in Linen and for whoever hides the garden.
-->
<script lang="ts">
	import Sprite from './Sprite.svelte';
	import { componionShown, drawings, style } from '$lib/stores/preferences';
</script>

{#if $style === 'sheet' && $drawings !== 'none' && $componionShown}
	<Sprite name="pepin" />
{:else}
	<img src="/bousier-oignon.png" alt="" class="oo-emblem oo-logo-adaptive" />
{/if}

<style>
	.oo-emblem {
		width: 4rem;
		height: 4rem;
		object-fit: contain;
	}
</style>
