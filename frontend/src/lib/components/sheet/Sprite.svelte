<!--
  Sprite.svelte -- one drawing of the garden, at a whole number of screen
  pixels for each drawn one. It is drawn for the palette on screen. With no
  words of its own it is decorative.
-->
<script lang="ts">
	import { SPRITES, spriteSource, type SpriteName } from '$lib/garden/sprites';
	import { darkMode } from '$lib/stores/ui';

	export let name: SpriteName;
	export let scale: 1 | 2 = 2;
	export let alt = '';

	$: [width, height] = SPRITES[name];
</script>

<img class="oo-sprite" src={spriteSource(name, $darkMode)} width={width * scale} height={height * scale} {alt} draggable="false" />

<style>
	.oo-sprite {
		display: block;
		flex: none;
		max-width: none;
		image-rendering: pixelated;
	}
</style>
