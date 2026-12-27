<!--
  SandboxSavedList.svelte -- the workspaces that were put away, one row each: its name, what it takes, when it last
  worked. Open again gives it a place and its files back; Delete always asks: nothing brings them back.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import { Button, ConfirmDialog } from '$lib/ds';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { isPhone } from '$lib/stores/ui';
	import { savedLine, savedName, size } from '$lib/sandbox/words';
	import type { SandboxSavedInfo } from '$lib/types';

	export let saved: SandboxSavedInfo[] = [];
	export let busyId: string | null = null;
	/** The number of the first one's square, in the Sheet style. */
	export let first = 1;
	/** Every place is taken by an open one. */
	export let full: boolean = false;
	/** The chats' titles by their ids. */
	export let titles: ReadonlyMap<string, string> = new Map();

	const dispatch = createEventDispatcher<{ open: { vaultId: string }; remove: { vaultId: string } }>();

	/** The workspace whose deletion waits for a yes. */
	let asked: SandboxSavedInfo | null = null;

	function confirmed() {
		if (asked) dispatch('remove', { vaultId: asked.vault_id });
		asked = null;
	}
</script>

<ul class="oo-saved" aria-label="Saved workspaces">
	{#each saved as one, index (one.vault_id)}
		{@const name = savedName(one, titles)}
		{@const busy = busyId === one.vault_id}
		<li>
			<RowSquare number={first + index} sprite="seeds" />
			<p class="oo-saved-name">{name}</p>
			<p class="oo-saved-line">{savedLine(one, Date.now() / 1000)}</p>
			<div class="oo-saved-actions">
				{#if one.readable}
					<Button size="sm" variant="ghost" disabled={busy || full} ariaLabel="Open {name} again"
						on:click={() => dispatch('open', { vaultId: one.vault_id })}>Open again</Button>
				{/if}
				<Button size="sm" variant="ghost" disabled={busy} ariaLabel="Delete {name}" on:click={() => (asked = one)}>Delete</Button>
			</div>
		</li>
	{/each}
</ul>

<ConfirmDialog
	open={asked !== null}
	title={asked ? `Delete ${savedName(asked, titles)}?` : 'Delete'}
	message={asked ? `Its files (${size(asked.size)}) go for good. What you already applied to your folders stays.` : ''}
	confirmLabel="Delete"
	danger
	onConfirm={confirmed}
	onCancel={() => (asked = null)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	.oo-saved {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-saved li {
		padding: var(--oo-space-3) var(--oo-space-4);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
	}
	.oo-saved-name,
	.oo-saved-line {
		margin: 0;
		overflow-wrap: anywhere;
	}
	.oo-saved-line {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-saved-actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-1);
		margin: var(--oo-space-1) 0 0 calc(-1 * var(--oo-space-3));
	}
</style>
