<!--
  AppearanceFile.svelte -- the appearance kept in a file, and put back from
  one. The file holds this page's choices and the reader's own theme, and
  nothing else of theirs. A theme that would take the place of another is
  asked about first.
-->
<script lang="ts">
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import Button from '$lib/ds/Button.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import FileButton from '$lib/ds/FileButton.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import { MOST, readAppearance, writeAppearance, type Appearance } from '$lib/settings/appearanceFile';
	import { toastSuccess } from '$lib/stores/notifications';
	import { appearanceNow, ownTheme, wearAppearance } from '$lib/stores/preferences';
	import { isPhone } from '$lib/stores/ui';

	let refused: string | null = null;
	let waiting: { held: Appearance; unknown: number } | null = null;

	function save() {
		const url = URL.createObjectURL(new Blob([writeAppearance(appearanceNow())], { type: 'application/json' }));
		const link = document.createElement('a');
		link.href = url;
		link.download = 'oo-appearance.json';
		link.click();
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}

	async function open(file: File) {
		refused = null;
		try {
			const read = readAppearance(file.size <= MOST ? await file.text() : '');
			if ('why' in read) refused = `Not opened: ${read.why}.`;
			else if (read.held.theme && $ownTheme && JSON.stringify(read.held.theme) !== JSON.stringify($ownTheme)) waiting = read;
			else wear(read);
		} catch {
			refused = 'Not opened: this file cannot be read.';
		}
	}

	function wear(read: { held: Appearance; unknown: number }) {
		waiting = null;
		wearAppearance(read.held);
		const left = read.unknown === 1 ? ' One choice is not known here, and was left as it was.' : ` ${read.unknown} choices are not known here, and were left as they were.`;
		toastSuccess(`Appearance opened.${read.unknown ? left : ''}`);
	}
</script>

<div class="oo-file-actions">
	<Button iconLeft="download" on:click={save}>Save to a file</Button>
	<FileButton accept=".json,application/json" on:pick={(event) => void open(event.detail)}>Open a file</FileButton>
</div>
{#if refused}<InlineError message={refused} />{/if}

{#if waiting}
	<ConfirmDialog
		open
		title={`Replace ${$ownTheme?.name ?? ''}?`}
		message={`This file holds a theme, ${waiting.held.theme?.name ?? ''}. It takes the place of yours. Save yours to a file first if you want to keep it.`}
		confirmLabel="Replace"
		onConfirm={() => waiting && wear(waiting)}
		onCancel={() => (waiting = null)}
	>
		<svelte:fragment slot="actions">
			<StopAllButton placement="dialog-head" large={$isPhone} />
		</svelte:fragment>
	</ConfirmDialog>
{/if}

<style>
	.oo-file-actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
</style>
