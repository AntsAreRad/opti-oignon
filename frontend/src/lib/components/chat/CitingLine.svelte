<!--
  CitingLine.svelte (components/chat) -- one line under a reply that is whole
  while its model is asked for the sentences it cites. The status region
  (StreamingStatus) says the same words once; this one is only seen.
-->
<script lang="ts">
	import { WORDS } from '$lib/chat/loaderWords';
	import type { LoaderState } from '$lib/chat/progress';

	/** The reply being written in this chat, or null. */
	export let loader: LoaderState | null = null;
</script>

{#if loader?.citing && loader.end === null && !loader.stopRequested}
	<p class="oo-citing" aria-hidden="true">{WORDS.citing}</p>
{/if}

<style>
	.oo-citing {
		margin: var(--oo-space-2) 0 0;
		font-size: var(--oo-text-sm);
		line-height: 1.4;
		color: var(--oo-fg-muted);
	}
</style>
