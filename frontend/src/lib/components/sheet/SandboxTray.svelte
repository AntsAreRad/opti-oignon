<!--
  SandboxTray.svelte -- the places a sandbox has, as a seed tray: a sprout in
  each one that is taken. Decorative: the line under it says the count.
-->
<script lang="ts">
	import Sprite from './Sprite.svelte';
	import { drawings } from '$lib/stores/preferences';

	export let open = 0;
	export let places = 0;
</script>

<div class="oo-tray" aria-hidden="true">
	{#each Array.from({ length: Math.min(places, 10) }) as _, at}
		<span data-taken={at < open ? 'true' : undefined}>{#if at < open && $drawings === 'all'}<Sprite name="sprout" scale={1} />{/if}</span>
	{/each}
</div>

<style>
	.oo-tray {
		display: flex;
		border: 1px solid var(--oo-fg-decorative);
	}
	span {
		display: flex;
		flex: 1;
		align-items: center;
		justify-content: center;
		height: 58px;
		border: 1px solid transparent;
		background-color: var(--oo-bg-surface);
	}
	span + span {
		border-left-color: var(--oo-fg-decorative);
	}
	span[data-taken]:empty {
		background-color: var(--oo-bg-tint-1);
	}
</style>
