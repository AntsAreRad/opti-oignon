<!--
  The chat frame: the conversation's header, the conversation, and the panel
  open beside it (ChatPanels). The shell around it (the sidebar, Stop all, the
  approvals drawer, the export dialog) belongs to both spaces.

  All of it frames a conversation: the chats index (/chat itself) is drawn
  alone, with its own heading, and no conversation's bars around it. On a
  phone the shell's header is the conversation's (PhoneHeader).

  The frame also keeps what the conversation's parts share: the context
  store, asked again when the conversation or the model changes and when a
  reply ends; the sandbox workspace bound to the conversation; and the
  composer's defaults, read again when the configuration changes.
-->
<script lang="ts">
	import { page } from '$app/stores';
	import { onDestroy, onMount } from 'svelte';
	import ChatHeader from '$lib/components/chat/ChatHeader.svelte';
	import ChatPanels from '$lib/components/chat/ChatPanels.svelte';
	import { getConversationBinding } from '$lib/api/sandbox';
	import { isStreaming } from '$lib/stores/chat';
	import { loadComposerDefaults, loadOptions, selectedModel } from '$lib/stores/chatOptions';
	import { configEpoch } from '$lib/stores/configRefresh';
	import { refreshContextHealth } from '$lib/stores/contextHealth';
	import { activeConversationId, loadConversations, selectConversation } from '$lib/stores/conversations';
	import { resetFork } from '$lib/stores/forkPoint';
	import { loadConversationProject } from '$lib/stores/projects';
	import { dispatchPanel, panels } from '$lib/stores/panels';
	import { isPhone } from '$lib/stores/ui';
	import { workspaceBinding } from '$lib/stores/workspaceBinding';

	// The route names the conversation; the store follows it.
	$: routeId = $page.params?.id ?? null;
	$: if (routeId && routeId !== $activeConversationId) {
		selectConversation(routeId);
	}
	$: if (!routeId) dispatchPanel({ type: 'leave' });

	// Not while a reply streams, unless it is another conversation's.
	let healthFor: string | null = null;
	$: if (mounted && (!$isStreaming || routeId !== healthFor)) {
		healthFor = routeId;
		void refreshContextHealth(routeId, $selectedModel);
	}

	// The branch being prepared and the project shown are the conversation's.
	let sharedFor: string | null = null;
	$: if (mounted && routeId !== sharedFor) {
		sharedFor = routeId;
		resetFork();
		void loadConversationProject(routeId);
	}

	// The binding is the conversation's: switching clears it at once, and a
	// late answer about a conversation the user left is dropped.
	$: if (mounted) void workspaceBinding.refreshFor(routeId, getConversationBinding);

	// Escape closes the panel beside the page; a phone's sheet closes itself.
	function closeOnEscape(event: KeyboardEvent) {
		// A dialog over the page takes its own Escape.
		if (document.querySelector('dialog[open]')) return;
		if (event.key === 'Escape' && !event.defaultPrevented && !$isPhone && $panels.open) {
			dispatchPanel({ type: 'close' });
		}
	}

	let mounted = false;
	let epochSeen = $configEpoch;
	$: if (mounted && $configEpoch !== epochSeen) {
		epochSeen = $configEpoch;
		void loadComposerDefaults();
	}

	onMount(() => {
		mounted = true;
		loadConversations();
		loadOptions();
		void loadComposerDefaults();
	});

	onDestroy(() => dispatchPanel({ type: 'leave' }));
</script>

<svelte:window on:keydown={closeOnEscape} />

<div class="oo-chat-frame" data-chat={routeId && !$isPhone ? 'true' : undefined}>
	{#if routeId && !$isPhone}
		<ChatHeader />
	{/if}
	<div class="oo-chat-split">
		<div class="oo-chat-page">
			<slot />
		</div>
		{#if routeId}
			<ChatPanels />
		{/if}
	</div>
</div>

<style>
	.oo-chat-frame {
		position: relative;
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
	}

	.oo-chat-split {
		display: flex;
		flex: 1;
		min-height: 0;
		overflow: hidden;
	}
	.oo-chat-page {
		position: relative;
		flex: 1;
		min-width: 0;
		overflow: hidden;
	}
</style>
