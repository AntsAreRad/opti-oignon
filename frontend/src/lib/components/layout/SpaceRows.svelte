<!--
  SpaceRows.svelte -- what every phone sheet offers of the app around the page: the switch between the two spaces,
  Preferences, and Search, which opens the command palette once the sheet is shut (`leave`), since a dialog under
  another takes no focus.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import SpaceSwitch from './SpaceSwitch.svelte';
	import { DESTINATIONS } from '$lib/nav/destinations';
	import { openPalette } from '$lib/stores/palette';

	/** Shuts the sheet these rows are in. */
	export let leave: () => Promise<void>;

	const preferences = DESTINATIONS.find((d) => d.id === 'preferences' && d.ready);

	async function search() {
		await leave();
		openPalette();
	}
</script>

<div class="oo-sheet-rows">
	<SpaceSwitch large />
	{#if preferences}
		<Button variant="ghost" size="lg" block iconLeft="sliders" href={preferences.href}>{preferences.label}</Button>
	{/if}
	<Button variant="ghost" size="lg" block iconLeft="search" haspopup="dialog" on:click={search}>Search</Button>
</div>

<style>
	.oo-sheet-rows {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-1);
	}
	.oo-sheet-rows > :global(.oo-btn) {
		justify-content: flex-start;
	}
</style>
