<!--
  CommandReply.svelte -- above the composer, what a plugin answered to a command. It is no part of the conversation: no
  model reads it, and it goes when it is closed.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import { IconButton } from '$lib/ds';
	import Markdown from '$lib/components/chat/markdown/Markdown.svelte';

	export let command: string;
	export let plugin: string;
	export let text: string;

	const dispatch = createEventDispatcher<{ close: void }>();
</script>

<section class="oo-command-reply" aria-label="Reply from {plugin}">
	<header>
		<p><strong>{plugin}</strong> <span>{command}</span></p>
		<IconButton icon="x" label="Close the reply" on:click={() => dispatch('close')} />
	</header>
	<div class="oo-command-reply-text" role="status"><Markdown source={text} /></div>
	<p class="oo-command-reply-note">Not part of the conversation: no model reads it.</p>
</section>

<style>
	.oo-command-reply {
		margin-bottom: var(--oo-space-2);
		padding: var(--oo-space-3) var(--oo-space-4);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
	}
	header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-2);
	}
	header p {
		min-width: 0;
		margin: 0;
		overflow-wrap: anywhere;
		font-size: var(--oo-text-sm);
	}
	header span,
	.oo-command-reply-note {
		color: var(--oo-fg-secondary);
	}
	.oo-command-reply-text {
		max-height: 40vh;
		overflow-y: auto;
	}
	.oo-command-reply-note {
		margin: var(--oo-space-2) 0 0;
		font-size: var(--oo-text-sm);
	}
</style>
