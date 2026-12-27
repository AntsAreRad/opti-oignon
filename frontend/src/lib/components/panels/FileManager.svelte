<!--
  FileManager.svelte -- the files of a project: added by the button or dropped anywhere on the list, each with what a
  reader needs to know (its size, whether a chat can search it) and its actions.

  A file added is made searchable at once unless the project's settings say no; one that could not be says why, and its
  menu offers it again.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import Modal from '$lib/ds/Modal.svelte';
	import type { MenuItem } from '$lib/ds/types';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { downloadProjectFile } from '$lib/api/projects';
	import { counted } from '$lib/projects/words';
	import { deleteFile, formatFileSize, getFileSummary, indexFile, uploadFile } from '$lib/stores/projects';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { toastError, toastSuccess, toastWarning } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';
	import type { ProjectFileInfo, ProjectFileSummary } from '$lib/types';

	export let projectId: string;
	export let files: ProjectFileInfo[] = [];
	/** Whether a file added is made searchable at once. */
	export let autoIndex = true;

	let picker: HTMLInputElement;
	let over = false;
	/** What the page is doing with the files being added; '' when nothing. */
	let doing = '';
	let waiting: File[] = [];
	let indexing: string | null = null;

	const why = (error: unknown) =>
		httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');

	function dropped(event: DragEvent) {
		over = false;
		void add(Array.from(event.dataTransfer?.files ?? []));
	}

	function left(event: DragEvent) {
		if (!(event.currentTarget as HTMLElement).contains(event.relatedTarget as Node | null)) over = false;
	}

	async function picked() {
		await add(Array.from(picker.files ?? []));
		picker.value = '';
	}

	async function add(chosen: File[]) {
		// Files that come while others are being added wait their turn.
		waiting.push(...chosen);
		if (doing || waiting.length === 0) return;
		let added = 0;
		for (let at = 0; at < waiting.length; at++) {
			const file = waiting[at];
			const place = waiting.length > 1 ? ` (${at + 1} of ${waiting.length})` : '';
			doing = `Adding ${file.name}${place}`;
			try {
				const kept = await uploadFile(projectId, file);
				added += 1;
				if (autoIndex) {
					doing = `Reading ${file.name}${place}`;
					await index(kept.id, kept.filename, false);
				}
			} catch (error) {
				toastError(`${file.name} was not added: ${why(error)}`);
			}
		}
		doing = '';
		waiting = [];
		if (added > 0) toastSuccess(`${counted(added, 'file')} added`);
	}

	/** What the project's Mycelium store could not be given, said after an index pass. */
	function myceliumLeft(lines: string[]): string {
		return `The project's Mycelium store could not be given everything: ${lines.join('; ')}`;
	}

	async function index(fileId: string, filename: string, say = true) {
		indexing = fileId;
		try {
			const result = await indexFile(projectId, fileId);
			if (say) toastSuccess(`${filename} can be searched`);
			if (result.mycelium.length > 0) toastWarning(myceliumLeft(result.mycelium), 12000);
		} catch (error) {
			toastError(`${filename} cannot be searched yet: ${why(error)}`);
		} finally {
			indexing = null;
		}
	}

	async function handleDownload(fileId: string, filename: string) {
		try {
			await downloadProjectFile(projectId, fileId, filename);
		} catch (error) {
			toastError(`${filename} was not downloaded: ${why(error)}`);
		}
	}

	const actionsFor = (file: ProjectFileInfo, now: string | null): MenuItem[] => [
		{ id: 'index', label: file.indexed ? 'Read it again' : 'Make it searchable', icon: 'search', disabled: now !== null },
		...(file.indexed ? [{ id: 'summary', label: 'Summary and key terms', icon: 'info' } as MenuItem] : []),
		{ id: 'delete', label: 'Delete', icon: 'trash', danger: true }
	];

	function act(action: string, file: ProjectFileInfo) {
		if (action === 'index') void index(file.id, file.filename);
		else if (action === 'summary') void summarize(file);
		else {
			failure = null;
			deleting = file;
		}
	}

	let deleting: ProjectFileInfo | null = null;
	let busy = false;
	let failure: string | null = null;

	async function remove() {
		if (!deleting) return;
		const { id, filename } = deleting;
		busy = true;
		try {
			const left = await deleteFile(projectId, id);
			if (left.length > 0) toastWarning(`Deleted "${filename}"; not all of it went: ${left.join('; ')}`);
			else toastSuccess(`${filename} deleted`);
			deleting = null;
		} catch (error) {
			failure = `The file was not deleted: ${why(error)}`;
		} finally {
			busy = false;
		}
	}

	let shown: ProjectFileInfo | null = null;
	let summary: ProjectFileSummary | null = null;
	let unread = '';

	async function summarize(file: ProjectFileInfo) {
		shown = file;
		summary = null;
		unread = '';
		try {
			const read = await getFileSummary(projectId, file.id);
			if (shown === file) summary = read;
		} catch (error) {
			if (shown === file) unread = `The summary could not be read: ${why(error)}`;
		}
	}
</script>

<div
	class="oo-files"
	data-over={over || undefined}
	role="region"
	aria-label="Files of the project"
	on:dragenter|preventDefault={() => (over = true)}
	on:dragover|preventDefault={() => (over = true)}
	on:dragleave={left}
	on:drop|preventDefault={dropped}
>
	<div class="oo-files-add">
		<Button variant="secondary" shape="pill" iconLeft="plus" loading={doing !== ''} on:click={() => picker.click()}>Add files</Button>
		<p role="status">{doing || (over ? 'Drop them here' : $isPhone ? '' : 'or drop them here')}</p>
		<input bind:this={picker} type="file" multiple hidden on:change={picked} />
	</div>

	{#if files.length === 0}
		<EmptyState icon="folder" title="No files yet" description="A chat of this project can read what you add here." />
	{:else}
		<ul class="oo-project-rows" role="list">
			{#each files as f (f.id)}
				<li>
					<div class="oo-project-row">
						<span class="oo-project-name">{f.filename}</span>
						<span class="oo-project-meta">
							{formatFileSize(f.file_size_bytes)},
							{indexing === f.id ? 'being read' : f.indexed ? 'searchable' : 'not searchable yet'}
						</span>
					</div>
					<IconButton
						icon="download"
						label={`Download ${f.filename}`}
						size={$isPhone ? 'lg' : 'md'}
						on:click={() => handleDownload(f.id, f.filename)}
					/>
					<Menu
						icon="more"
						label={`Actions for ${f.filename}`}
						size={$isPhone ? 'lg' : 'md'}
						items={actionsFor(f, indexing)}
						on:select={(event) => act(event.detail, f)}
					/>
				</li>
			{/each}
		</ul>
	{/if}
</div>

<ConfirmDialog
	open={deleting !== null}
	title="Delete this file?"
	message={`"${deleting?.filename ?? ''}" leaves the project, and its chats can no longer read it. This cannot be undone.`}
	confirmLabel="Delete"
	cancelLabel="Keep it"
	danger
	{busy}
	error={failure}
	onConfirm={remove}
	onCancel={() => (deleting = null)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<Modal open={shown !== null} title={shown?.filename ?? 'Summary'} size="md" onClose={() => (shown = null)}>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
	{#if unread}
		<p role="alert">{unread}</p>
	{:else if !summary}
		<p role="status">Reading the summary...</p>
	{:else}
		<p>{summary.summary || 'This file has no summary.'}</p>
		{#if summary.key_terms?.length}<p><strong>Key terms: </strong>{summary.key_terms.join(', ')}</p>{/if}
	{/if}
</Modal>

<style>
	.oo-files {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		border-radius: var(--oo-radius-lg);
	}
	.oo-files[data-over] {
		outline: 2px dashed var(--oo-acc-ink);
		outline-offset: 6px;
	}
	.oo-files-add {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-3);
	}
	.oo-files-add p {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
</style>
