<!--
  ReplyActions.svelte -- what can be done with a finished reply, always in
  sight: copy it, ask again (the last reply only), say whether it helped.
  Drawn only once the reply is finished; its parent decides that. A message
  of the user's carries the copy alone.
-->
<script lang="ts">
	import { onDestroy } from 'svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import { toastError } from '$lib/stores/notifications';

	/** Writes the text to the clipboard; null when there is none to copy. */
	export let write: (() => Promise<void>) | null;
	/** What the text is, for the button's name. */
	export let what: 'reply' | 'message' = 'reply';
	/** Asks for the reply again; null when it cannot be. */
	export let retry: (() => void) | null = null;

	let copied = false;
	let timer: ReturnType<typeof setTimeout> | undefined;

	async function copy() {
		if (!write) return;
		try {
			await write();
		} catch {
			toastError(`The ${what} could not be copied.`);
			return;
		}
		copied = true;
		clearTimeout(timer);
		timer = setTimeout(() => (copied = false), 1500);
	}

	onDestroy(() => clearTimeout(timer));
</script>

<div class="oo-reply-actions" role="group" aria-label={what === 'reply' ? 'Reply actions' : 'Message actions'}>
	{#if write}
		<IconButton icon={copied ? 'check' : 'copy'} label={copied ? 'Copied' : `Copy the ${what}`} on:click={copy} />
	{/if}
	{#if retry}
		<IconButton icon="retry" label="Ask again" on:click={retry} />
	{/if}
	<slot />
</div>

<style>
	.oo-reply-actions {
		display: flex;
		align-items: center;
		gap: var(--oo-space-1);
		margin-inline-start: calc(-1 * var(--oo-space-3));
	}
	@media (max-width: 767.98px) {
		.oo-reply-actions :global(button) {
			min-width: 44px;
			min-height: 44px;
		}
	}
</style>
