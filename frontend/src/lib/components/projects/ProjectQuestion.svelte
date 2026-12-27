<!-- ProjectQuestion.svelte -- a question tried on a project's files: what a chat of this project would read for it. -->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import Input from '$lib/ds/Input.svelte';
	import { counted } from '$lib/projects/words';
	import { getContextPreview, reindexAll } from '$lib/stores/projects';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { toastError, toastSuccess, toastWarning } from '$lib/stores/notifications';
	import type { ProjectContextPreview, ProjectDetailInfo } from '$lib/types';

	export let detail: ProjectDetailInfo;
	/** What was asked and what it found: held by the page, so a change of tab keeps them. */
	export let question = '';
	export let found: ProjectContextPreview | null = null;

	$: searchable = detail.files.filter((file) => file.indexed).length;

	const why = (error: unknown) =>
		httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');

	let reading = false;
	async function readAgain() {
		if (reading) return;
		reading = true;
		try {
			const result = await reindexAll(detail.id);
			const missed = result.failed ? `, ${result.failed} could not be read` : '';
			toastSuccess(`${counted(result.indexed, 'file')} read${missed}`);
			if (result.mycelium.length > 0) {
				toastWarning(
					`The project's Mycelium store could not be given everything: ${result.mycelium.join('; ')}`,
					12000
				);
			}
		} catch (error) {
			toastError(`The files were not read again: ${why(error)}`);
		} finally {
			reading = false;
		}
	}

	let trying = false;
	async function tryQuestion() {
		const asked = question.trim();
		if (!asked || trying) return;
		const project = detail.id;
		trying = true;
		found = null;
		try {
			const answer = await getContextPreview(project, asked);
			if (project === detail.id) found = answer;
		} catch (error) {
			toastError(`The question could not be tried: ${why(error)}`);
		} finally {
			trying = false;
		}
	}
</script>

<section aria-labelledby="oo-project-try">
	<h2 id="oo-project-try">Try a question</h2>
	<p class="oo-project-note">
		Shows what a chat of this project would read for it. {searchable} of {counted(detail.files.length, 'file')} searchable.
	</p>
	<form on:submit|preventDefault={tryQuestion}>
		<Input label="Question" hideLabel placeholder="A question about these files" bind:value={question} />
		<Button type="submit" shape="pill" loading={trying} disabled={!question.trim()}>Try</Button>
	</form>
	<div role="status">
		{#if found?.context}
			<p class="oo-project-note">
				{counted(found.context.chunks_retrieved, 'passage')} from {found.context.source_files.join(', ') || 'no file'}
			</p>
			{#if found.context.content_preview}<pre>{found.context.content_preview}</pre>{/if}
		{:else if found}
			<p class="oo-project-note">
				A chat would read nothing for it{found.trigger.reason ? `: ${found.trigger.reason}` : '.'}
			</p>
		{/if}
	</div>
	<Button variant="ghost" shape="pill" iconLeft="retry" loading={reading} on:click={readAgain}>Read all the files again</Button>
</section>

<style>
	h2 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-lg);
		font-weight: 400;
	}
	section {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: var(--oo-space-2);
		margin-top: var(--oo-space-6);
	}
	section form {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
		width: 100%;
	}
	section form > :global(:first-child) {
		flex: 1 1 220px;
	}
	section [role='status'] {
		width: 100%;
	}
	.oo-project-note {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	pre {
		max-height: 16rem;
		margin: var(--oo-space-2) 0 0;
		padding: var(--oo-space-3);
		overflow: auto;
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-subtle);
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
		white-space: pre-wrap;
	}
</style>
