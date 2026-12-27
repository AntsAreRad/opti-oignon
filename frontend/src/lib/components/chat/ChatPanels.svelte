<!--
  ChatPanels.svelte -- where Inspector and Automate stand.

  On a desktop, in one side panel beside the conversation, which stays in
  reach: an agent run is watched while the next message is written. On a
  phone, in a sheet that rises from the foot of the screen; a sheet makes the
  page under it inert, so it holds Stop all in its head.
-->
<script lang="ts">
	import IconButton from '$lib/ds/IconButton.svelte';
	import Modal from '$lib/ds/Modal.svelte';
	import SidePanel from '$lib/ds/SidePanel.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import Automate from './Automate.svelte';
	import Inspector from './Inspector.svelte';
	import {
		dispatchPanel,
		panels,
		panelWidth,
		setPanelWidth,
		PANEL_MAX_WIDTH,
		PANEL_MIN_WIDTH
	} from '$lib/stores/panels';
	import { isPhone } from '$lib/stores/ui';

	$: open = $panels.open;
	$: title = open === 'automate' ? 'Automate' : 'Inspector';
	const close = () => dispatchPanel({ type: 'close' });
</script>

{#if $isPhone}
	<Modal open={open !== null} variant="drawer-bottom" {title} onClose={close}>
		<svelte:fragment slot="actions">
			<StopAllButton placement="dialog-head" large />
		</svelte:fragment>
		<div class="oo-chat-sheet">
			{#if open === 'inspector'}<Inspector />{:else if open === 'automate'}<Automate />{/if}
		</div>
	</Modal>
{:else if open}
	<SidePanel
		label={title}
		width={$panelWidth}
		min={PANEL_MIN_WIDTH}
		max={PANEL_MAX_WIDTH}
		on:resize={(event) => setPanelWidth(event.detail)}
	>
		<div class="oo-chat-panel">
			<div class="oo-chat-panel-head">
				<h2>{title}</h2>
				<IconButton icon="x" label={`Close ${title}`} on:click={close} />
			</div>
			{#if open === 'inspector'}<Inspector />{:else}<Automate />{/if}
		</div>
	</SidePanel>
{/if}

<style>
	.oo-chat-panel {
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
	}
	.oo-chat-panel-head {
		display: flex;
		flex: none;
		align-items: center;
		justify-content: space-between;
		padding: var(--oo-space-4) var(--oo-space-4) var(--oo-space-1) var(--oo-space-5);
	}
	.oo-chat-panel-head h2 {
		margin: 0;
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-lg);
		font-weight: 600;
	}
	/* The tabs fill the panel; the tab's own content scrolls. */
	.oo-chat-panel :global(.oo-tabs) {
		display: flex;
		flex: 1;
		flex-direction: column;
		min-height: 0;
	}
	.oo-chat-panel :global(.oo-tablist) {
		flex: none;
		padding-inline: var(--oo-space-3);
	}
	.oo-chat-panel :global(.oo-tabpanel) {
		flex: 1;
		min-height: 0;
		margin-top: 0;
		overflow-y: auto;
	}
	.oo-chat-sheet {
		min-height: 60vh;
	}
</style>
