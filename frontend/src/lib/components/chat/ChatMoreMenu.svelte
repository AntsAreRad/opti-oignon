<!--
  ChatMoreMenu.svelte -- the conversation's rarer actions: rename it, export
  it, or wipe it from the server's memory.

  Wiping asks first, about the conversation open when it was asked; the
  confirmation wipes that one, wherever the page is by then, and shows why it
  failed if it does. Another conversation opened meanwhile withdraws the
  question. In a phone's sheet the actions are rows (`rows`), and a
  dialog opens once the sheet is shut (`leave`).
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import Button from '$lib/ds/Button.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import type { MenuItem } from '$lib/ds/types';
	import { getHardeningStatus, wipeConversation } from '$lib/api/hardening';
	import { parseApiError } from '$lib/api/errorHandler';
	import { activeConversation, activeConversationId, titleElsewhere } from '$lib/stores/conversations';
	import { openExportDialog } from '$lib/stores/exportDialog';
	import { openRenameDialog } from '$lib/stores/renameDialog';
	import { toastError } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';

	/** Draws the actions as rows, in a phone's sheet. */
	export let rows = false;
	/** Shuts the sheet the rows are in. */
	export let leave: () => Promise<void> = async () => {};

	let wipeAvailable = false;
	let wipeOpen = false;
	let wipeBusy = false;
	let wipeError: string | null = null;
	let wipeTarget: { id: string; title: string } | null = null;

	$: items = [
		{ id: 'rename', label: 'Rename', icon: 'pencil' },
		{ id: 'export', label: 'Export the conversation', icon: 'download' },
		...(wipeAvailable ? [{ id: 'wipe', label: 'Wipe from memory', icon: 'trash', danger: true, disabled: wipeBusy }] : [])
	] as MenuItem[];

	onMount(async () => {
		try {
			wipeAvailable = (await getHardeningStatus()).conversation_wipe?.available ?? false;
		} catch {
			wipeAvailable = false;
		}
	});

	async function choose(action: string) {
		const id = $activeConversationId;
		if (!id) return;
		if (action === 'rename') {
			await leave();
			// An older chat than those of the list has its title asked for.
			openRenameDialog(id, $activeConversation?.title ?? (await titleElsewhere(id)));
		} else if (action === 'export') {
			await leave();
			openExportDialog(id, $activeConversation?.title ?? 'conversation');
		} else if (action === 'wipe') {
			wipeTarget = { id: String(id), title: $activeConversation?.title?.trim() || 'Untitled conversation' };
			wipeError = null;
			wipeOpen = true;
		}
	}

	function closeWipe() {
		wipeOpen = false;
	}

	$: if (wipeOpen && !wipeBusy && wipeTarget && String($activeConversationId ?? '') !== wipeTarget.id) closeWipe();

	async function runWipe() {
		const target = wipeTarget;
		if (!target || wipeBusy) return;
		wipeBusy = true;
		wipeError = null;
		try {
			await wipeConversation(target.id);
			wipeOpen = false;
		} catch (error) {
			wipeError = parseApiError(error, 'wiping the conversation').message;
			// Closed while it ran: the failure is said all the same.
			if (!wipeOpen) toastError(`${target.title}: ${wipeError}`);
		} finally {
			wipeBusy = false;
		}
	}
</script>

{#if rows}
	{#each items as item (item.id)}
		<Button variant="ghost" size="lg" block iconLeft={item.icon} disabled={item.disabled} on:click={() => choose(item.id)}>{item.label}</Button>
	{/each}
{:else}
	<Menu label="More actions" icon="more" size={$isPhone ? 'lg' : 'md'} {items} on:select={(event) => choose(event.detail)} />
{/if}

<ConfirmDialog
	open={wipeOpen}
	title="Wipe this conversation from memory?"
	message={wipeTarget
		? `"${wipeTarget.title}": its messages are zeroed in the server's memory, best-effort. This cannot be undone.`
		: ''}
	confirmLabel="Wipe"
	cancelLabel="Keep it"
	danger
	busy={wipeBusy}
	error={wipeError}
	onConfirm={runWipe}
	onCancel={closeWipe}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>
