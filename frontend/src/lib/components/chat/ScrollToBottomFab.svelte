<!--
  ScrollToBottomFab.svelte -- back to the latest message, once the reader has scrolled away from it.

  It stands on the composer's top edge, in the conversation's column, so it never covers the composer and stays in
  the column whatever is open beside it. Out of sight, it is not in the page.
-->
<script lang="ts">
	import IconButton from '$lib/ds/IconButton.svelte';

	export let visible = false;
	export let onClick: () => void = () => {};
</script>

{#if visible}
	<div class="oo-to-latest">
		<IconButton icon="chevron-down" size="lg" label="Scroll to the latest message" on:click={onClick} />
	</div>
{/if}

<style>
	.oo-to-latest {
		position: absolute;
		right: var(--oo-space-4);
		bottom: 100%;
		z-index: var(--oo-z-elevated);
		border: 1px solid var(--oo-edge);
		border-radius: var(--oo-radius-full);
		background-color: var(--oo-bg-surface);
		box-shadow: var(--oo-shadow-md);
	}
</style>
