<!--
  InHand.svelte -- what the model has before it, in one line above the message
  field, before anything is sent: the chat, its project's files that can be
  looked in, and whether the chat has grown past what the model reads. The
  server counts it (stores/contextHealth.ts); nothing is drawn until it has.
-->
<script lang="ts">
	import { inHand } from '$lib/chat/inHand';
	import { contextHealth } from '$lib/stores/contextHealth';

	$: line = inHand($contextHealth.data?.in_hand);
</script>

{#if line}
	<p class="oo-in-hand"><span>In hand</span> {line}</p>
{/if}

<style>
	.oo-in-hand {
		flex: 1;
		min-width: 0;
		margin: 0;
		padding: 0 var(--oo-space-4) var(--oo-space-2);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
	.oo-in-hand span {
		margin-inline-end: var(--oo-space-1);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: var(--oo-text-base);
		font-style: var(--oo-font-slant, italic);
	}
</style>
