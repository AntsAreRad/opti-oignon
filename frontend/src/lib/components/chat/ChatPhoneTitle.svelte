<!--
  ChatPhoneTitle.svelte -- the conversation in a phone's header: the way back to the chats, its title, and under it
  the model and the preset the next message runs with. The title opens the conversation's details.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import { automaticModel } from '$lib/projects/words';
	import { conversationProject } from '$lib/stores/projects';
	import { activeConversation } from '$lib/stores/conversations';
	import { availableModels, availablePresets, effectiveModel, selectedModel, selectedPreset, usePresets } from '$lib/stores/chatOptions';

	/** Whether the details are open. */
	export let open = false;
	export let onOpen: () => void;

	$: model = $selectedModel ?? (automaticModel($conversationProject, $selectedPreset, $availableModels, $effectiveModel) || 'Automatic');
	$: preset = $selectedPreset
		? ($availablePresets.find((one) => one.id === $selectedPreset)?.name ?? $selectedPreset)
		: $usePresets
			? ''
			: 'no preset';
</script>

<a class="oo-chat-back" href="/chat" aria-label="Back to chats"><Icon name="chevron-left" size="md" /></a>
<h1>
	<Button variant="ghost" size="lg" block haspopup="dialog" expanded={open} on:click={onOpen}>
		<span class="oo-chat-title">{$activeConversation ? $activeConversation.title?.trim() || 'Untitled chat' : 'Chat'}</span>
		<span class="oo-chat-runs"><span class="oo-sr-only">, model </span>{model}{preset ? `, ${preset}` : ''}</span>
	</Button>
</h1>

<style>
	.oo-chat-back {
		display: flex;
		flex: none;
		align-items: center;
		justify-content: center;
		width: 44px;
		height: 44px;
		border-radius: var(--oo-radius-full);
		color: var(--oo-fg-primary);
	}
	h1 {
		flex: 1;
		min-width: 0;
		margin: 0;
	}
	/* Over the button's own size and ink, which its attributes give it. */
	h1 > :global(.oo-btn.oo-btn[data-size='lg'][data-variant='ghost']) {
		justify-content: flex-start;
		padding: 0 var(--oo-space-1);
		color: var(--oo-fg-primary);
		text-align: start;
	}
	h1 > :global(.oo-btn) > :global(.oo-btn-label) {
		min-width: 0;
	}
	.oo-chat-title,
	.oo-chat-runs {
		display: block;
		overflow: hidden;
		max-width: 100%;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-chat-title {
		font-family: var(--oo-font-serif);
		font-size: 17px;
		font-weight: 600;
		line-height: 23px;
	}
	.oo-chat-runs {
		color: var(--oo-fg-secondary);
		font-family: var(--oo-font-sans);
		font-size: 13px;
		font-weight: 400;
		line-height: 18px;
	}
</style>
