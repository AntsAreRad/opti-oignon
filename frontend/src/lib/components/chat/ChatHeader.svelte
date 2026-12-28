<!--
  ChatHeader.svelte -- the conversation's title and what it runs with.

  The model and the preset are each shown once, here, as chips. Inspector
  looks at the conversation and Automate acts beside it; each button says
  whether its panel is open. The rest is in the More menu. A linked project
  is named under the title. In the Sheet style the chat's specimen stands beside
  its title. The pencil at the title's end renames the chat.
-->
<script lang="ts">
	import { tick } from 'svelte';
	import Button from '$lib/ds/Button.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import ChatMoreMenu from './ChatMoreMenu.svelte';
	import ModelSelector from './ModelSelector.svelte';
	import PresetSelector from './PresetSelector.svelte';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import { titleParts } from '$lib/chat/titleParts';
	import { numberOf } from '$lib/garden/margin';
	import { activeConversation, conversations } from '$lib/stores/conversations';
	import { conversationProject } from '$lib/stores/projects';
	import { dispatchPanel, panels } from '$lib/stores/panels';
	import { openRenameDialog } from '$lib/stores/renameDialog';
	import { isPhone } from '$lib/stores/ui';
	import type { PanelName } from '$lib/chat/panelState';
	import type { IconName } from '$lib/ds/types';

	$: [start, aside] = titleParts($activeConversation?.title ?? 'Chats');

	let tools: HTMLElement;
	let lastOpen: PanelName | null = null;

	// A panel closed from inside takes the focus with it: back to its button.
	$: if ($panels.open !== lastOpen) {
		const closed = $panels.open === null ? lastOpen : null;
		lastOpen = $panels.open;
		if (closed) {
			void tick().then(() => {
				if (document.activeElement && document.activeElement !== document.body) return;
				tools?.querySelectorAll('button')[PANELS.findIndex(({ panel }) => panel === closed)]?.focus();
			});
		}
	}

	const PANELS: { panel: PanelName; label: string; icon: IconName }[] = [
		{ panel: 'inspector', label: 'Inspector', icon: 'search' },
		{ panel: 'automate', label: 'Automate', icon: 'sliders' }
	];
</script>

<header class="oo-chat-header">
	{#if $activeConversation}
		<RowSquare id={$activeConversation.id} made={$activeConversation.created_at} number={numberOf($activeConversation.id, $conversations)} />
	{/if}
	<div class="oo-chat-heading">
		<div class="oo-chat-name">
			<h1>{start}{#if aside}<span class="oo-title-aside">{aside}</span>{/if}</h1>
			{#if $activeConversation && !$isPhone}
				<IconButton icon="pencil" label="Rename this chat" on:click={() => openRenameDialog($activeConversation?.id ?? '', $activeConversation?.title)} />
			{/if}
		</div>
		{#if $conversationProject}
			<a href={'/projects/' + encodeURIComponent($conversationProject.id)}>In {$conversationProject.name}</a>
		{/if}
	</div>
	<div class="oo-chat-chips">
		<ModelSelector project={$conversationProject} />
		<PresetSelector />
	</div>
	<div class="oo-chat-tools" bind:this={tools}>
		{#each PANELS as { panel, label, icon } (panel)}
			{#if $isPhone}
				<IconButton {icon} {label} size="lg" expanded={$panels.open === panel} on:click={() => dispatchPanel({ type: 'toggle', panel })} />
			{:else}
				<Button
					variant={$panels.open === panel ? 'secondary' : 'ghost'}
					iconLeft={icon}
					expanded={$panels.open === panel}
					on:click={() => dispatchPanel({ type: 'toggle', panel })}>{label}</Button
				>
			{/if}
		{/each}
		<ChatMoreMenu />
	</div>
</header>

<style>
	.oo-chat-header {
		display: flex;
		flex: none;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-2) var(--oo-space-4);
		min-height: 68px;
		padding: var(--oo-space-3) var(--oo-space-6);
	}
	.oo-chat-heading {
		flex: 1 1 12rem;
		min-width: 0;
	}
	.oo-chat-name {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
	}
	.oo-chat-heading h1 {
		overflow: hidden;
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: 20px;
		font-weight: 600;
		line-height: 28px;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-chat-heading a {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-chat-chips,
	.oo-chat-tools {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		min-width: 0;
	}
	@media (max-width: 767.98px) {
		.oo-chat-header {
			padding: var(--oo-space-2) var(--oo-space-4);
		}
		/* The title and the buttons on one line, the chips under them. */
		.oo-chat-heading {
			flex-basis: 0;
		}
		.oo-chat-tools {
			gap: 0;
		}
		.oo-chat-chips {
			order: 1;
			flex-basis: 100%;
		}
	}
</style>
