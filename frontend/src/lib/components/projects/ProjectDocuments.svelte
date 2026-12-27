<!-- ProjectDocuments.svelte -- the long documents written from a project's files: opened, or begun by a title. -->
<script lang="ts">
	import { goto } from '$app/navigation';
	import Button from '$lib/ds/Button.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Modal from '$lib/ds/Modal.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { createLongDocument, listLongDocuments, type LongDocumentLine } from '$lib/api/writing';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { isPhone } from '$lib/stores/ui';

	export let projectId: string;

	const now = new Date();
	let documents: LongDocumentLine[] | null = null;
	let failure = '';
	let open = false;
	let title = '';
	let brief = '';
	let making = false;
	let refused = '';

	const why = (error: unknown) =>
		httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');
	const href = (id: string) => `/projects/${encodeURIComponent(projectId)}/write/${encodeURIComponent(id)}`;

	async function read(project: string) {
		failure = '';
		documents = null;
		try {
			const found = await listLongDocuments(project);
			if (project === projectId) documents = found;
		} catch (error) {
			if (project === projectId) failure = why(error);
		}
	}

	async function make() {
		if (making || !title.trim()) return;
		making = true;
		refused = '';
		try {
			const made = await createLongDocument(projectId, title, brief);
			await goto(href(made.id));
		} catch (error) {
			refused = `Not created: ${why(error)}`;
		}
		making = false;
	}

	$: void read(projectId);
</script>

{#if failure}
	<InlineError message={`The long documents could not be read: ${failure}`} onRetry={() => read(projectId)} />
{:else if documents && documents.length > 0}
	<ul class="oo-project-rows" role="list">
		{#each documents as one (one.id)}
			<li>
				<a class="oo-project-row" href={href(one.id)}>
					<span class="oo-project-name">{one.title}</span>
					<span class="oo-project-meta">{whenOf(one, now)}</span>
				</a>
			</li>
		{/each}
	</ul>
{:else if documents}
	<p>A report, an article or a review written a section at a time, each sentence tied to its source in this project's files.</p>
{/if}
<div class="oo-documents-new">
	<Button variant="secondary" shape="pill" iconLeft="plus" on:click={() => (open = true)}>New document</Button>
</div>

<Modal {open} title="New document" onClose={() => (open = false)}>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
	<form on:submit|preventDefault={make}>
		<Input label="Title" bind:value={title} required autofocus />
		<Input
			type="textarea"
			label="What it is about"
			hint="For whom, what it must answer, its length. The model reads this with every section."
			rows={5}
			bind:value={brief}
		/>
		{#if refused}<InlineError message={refused} />{/if}
		<div><Button type="submit" variant="primary" shape="pill" loading={making} disabled={!title.trim()}>Create</Button></div>
	</form>
</Modal>

<style>
	p {
		max-width: 600px;
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		line-height: 1.5;
	}
	.oo-documents-new {
		margin-top: var(--oo-space-3);
	}
	form {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
	}
</style>
