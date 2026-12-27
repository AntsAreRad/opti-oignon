<!--
  PluginTextLine.svelte -- under an answer the plugins changed: which ones, and the way to the model's own words and
  back.
-->
<script lang="ts">
	import TextButton from '$lib/ds/TextButton.svelte';

	export let by: string[] = [];
	/** Whether the model's own words are the ones shown. */
	export let original = false;
</script>

<p class="oo-plugin-line">
	<span>{original ? 'The model\'s own words' : `Changed by ${by.join(', ')}`}</span>
	<TextButton on:click={() => (original = !original)}>{original ? 'Show the changed text' : "Show the model's words"}</TextButton>
</p>

<style>
	.oo-plugin-line {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		column-gap: var(--oo-space-3);
		margin: var(--oo-space-2) 0 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
</style>
