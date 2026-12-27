<!--
  ChatMoreSheet.svelte -- everything about a conversation that a phone's header has no room for: its title in full,
  the model and the preset it runs with, its project, the two panels, its rarer actions, and the app around it.

  The panels are sheets of their own: this one shuts first. It holds Stop all in its head, since it makes the page
  inert.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import Modal from '$lib/ds/Modal.svelte';
	import SpaceRows from '$lib/components/layout/SpaceRows.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import ChatMoreMenu from './ChatMoreMenu.svelte';
	import ModelSelector from './ModelSelector.svelte';
	import PresetSelector from './PresetSelector.svelte';
	import { activeConversation } from '$lib/stores/conversations';
	import { conversationProject } from '$lib/stores/projects';
	import { dispatchPanel } from '$lib/stores/panels';
	import type { PanelName } from '$lib/chat/panelState';

	export let open = false;
	/** Shuts the sheet; settles once it is shut. */
	export let onClose: () => Promise<void>;

	async function show(panel: PanelName) {
		await onClose();
		dispatchPanel({ type: 'toggle', panel });
	}
</script>

<Modal {open} variant="drawer-bottom" title="Chat details" {onClose}>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large />
	</svelte:fragment>
	<div class="oo-more">
		<div class="oo-more-about">
			<p>{$activeConversation ? $activeConversation.title?.trim() || 'Untitled chat' : 'Chat'}</p>
			{#if $conversationProject}
				<a href={'/projects/' + encodeURIComponent($conversationProject.id)}>In {$conversationProject.name}</a>
			{/if}
		</div>
		<div class="oo-more-chips">
			<ModelSelector project={$conversationProject} />
			<PresetSelector />
		</div>
		<div class="oo-more-rows">
			<Button variant="ghost" size="lg" block iconLeft="info" haspopup="dialog" on:click={() => show('inspector')}>Inspector</Button>
			<Button variant="ghost" size="lg" block iconLeft="activity" haspopup="dialog" on:click={() => show('automate')}>Automate</Button>
			<ChatMoreMenu rows leave={onClose} />
		</div>
		<SpaceRows leave={onClose} />
	</div>
</Modal>

<style>
	.oo-more {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
	}
	.oo-more-about p {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-lg);
		overflow-wrap: anywhere;
	}
	.oo-more-about a {
		display: inline-flex;
		align-items: center;
		min-height: 44px;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-more-chips {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
	.oo-more-rows {
		display: flex;
		flex-direction: column;
	}
	.oo-more-rows > :global(.oo-btn) {
		justify-content: flex-start;
	}
</style>
