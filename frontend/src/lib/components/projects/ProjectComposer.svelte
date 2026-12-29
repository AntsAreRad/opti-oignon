<!--
  ProjectComposer.svelte -- a chat started from the project's own page: created by its first message, put in the
  project before that message is sent. One that cannot be put there is not kept, and the message stays in the field.
-->
<script lang="ts">
	import { goto } from '$app/navigation';
	import { onMount } from 'svelte';
	import ChatInput from '$lib/components/chat/ChatInput.svelte';
	import { withAttachments, type ComposedMessage } from '$lib/chat/composed';
	import { isStreaming } from '$lib/stores/chat';
	import { getChatOptions, loadComposerDefaults, loadOptions } from '$lib/stores/chatOptions';
	import { createConversationIn } from '$lib/stores/conversations';
	import { toastError } from '$lib/stores/notifications';
	import { holdMessage } from '$lib/stores/pendingMessage';
	import { linkConversation } from '$lib/stores/projects';

	export let projectId: string;

	async function start(message: ComposedMessage): Promise<boolean> {
		const options = withAttachments(getChatOptions(), message);
		try {
			const id = await createConversationIn((made) => linkConversation(projectId, made));
			holdMessage(id, message.text, options);
			await goto(`/chat/${encodeURIComponent(id)}`);
			return true;
		} catch {
			toastError('The chat could not be started in the project. Your message is still here.');
			return false;
		}
	}

	onMount(() => {
		void loadOptions();
		void loadComposerDefaults();
	});
</script>

<div class="oo-project-ask">
	<ChatInput home from={projectId} submit={start} waiting={$isStreaming} prompt="Start a chat in this project" />
	{#if $isStreaming}<p role="status">A reply is being written in another chat. You can send when it ends.</p>{/if}
</div>

<style>
	p {
		margin: var(--oo-space-2) 0 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
</style>
