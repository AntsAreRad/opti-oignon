<!--
  RenameChatDialog.svelte -- asks for a chat's new title, and shows why the
  server refused it, if it does. The rename goes through the conversations
  store, so every list that shows the chat follows.
-->
<script lang="ts">
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import Input from '$lib/ds/Input.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { renameConv } from '$lib/stores/conversations';
	import { closeRenameDialog, lastRenamed, renameDialog } from '$lib/stores/renameDialog';
	import { isPhone } from '$lib/stores/ui';

	let title = '';
	let busy = false;
	let error: string | null = null;
	let shown: string | null = null;

	// The field takes the chat's title when the dialog opens on it, and what is typed after that.
	$: if (($renameDialog?.id ?? null) !== shown) {
		shown = $renameDialog?.id ?? null;
		title = $renameDialog?.title ?? '';
		error = null;
	}

	function close() {
		if (!busy) closeRenameDialog();
	}

	async function rename() {
		const chat = $renameDialog;
		const wanted = title.trim();
		if (!chat || busy) return;
		if (!wanted) {
			error = 'A chat needs a title.';
			return;
		}
		if (wanted === chat.title) {
			close();
			return;
		}
		busy = true;
		error = null;
		try {
			lastRenamed.set(await renameConv(chat.id, wanted));
			closeRenameDialog();
		} catch (err: unknown) {
			error = err instanceof Error ? err.message : 'The chat could not be renamed';
		} finally {
			busy = false;
		}
	}
</script>

<ConfirmDialog open={$renameDialog !== null} title="Rename this chat" confirmLabel="Rename" {busy} {error} onConfirm={rename} onCancel={close}>
	<Input label="Title" bind:value={title} autofocus />
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>
