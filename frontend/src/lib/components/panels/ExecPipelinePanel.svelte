<!--
  ExecPipelinePanel.svelte -- the pipelines a message can go through: which
  there are, the one in use, what each step is asked, and the reader's own to
  write. The one in use stays in use until it is dropped, here or in the
  composer.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, ConfirmDialog, EmptyState, IconButton, InlineError, Input, Menu, PanelHeader } from '$lib/ds';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import PipelineEditor from './PipelineEditor.svelte';
	import {
		createExecPipeline,
		deleteExecPipeline,
		duplicateExecPipeline,
		listExecPipelines,
		updateExecPipeline
	} from '$lib/api/execPipelines';
	import { parseApiError } from '$lib/api/errorHandler';
	import { idFor } from '$lib/chat/stepKinds';
	import { selectedExecPipeline } from '$lib/stores/chatOptions';
	import { toastSuccess } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';
	import type { ExecPipelineInfo, ExecStepInfo } from '$lib/types';

	let pipelines: ExecPipelineInfo[] = [];
	let loading = true;
	let error = '';
	/** The pipeline shown, by id; null is the list. */
	let shownId: string | null = null;
	/** The form: a new pipeline, or the shown one being edited; `kept` names the built-in one it starts from. */
	let form: { id: string | null; name: string; description: string; steps: ExecStepInfo[]; kept?: string } | null = null;
	let saving = false;
	let problem = '';
	let leaving: ExecPipelineInfo | null = null;
	let deleting = false;

	$: shown = pipelines.find((one) => one.id === shownId) ?? null;
	$: used = $selectedExecPipeline;

	async function load() {
		try {
			pipelines = await listExecPipelines();
			error = '';
		} catch (failure) {
			error = parseApiError(failure, 'reading the pipelines').message;
		} finally {
			loading = false;
		}
	}
	onMount(load);

	function use(one: ExecPipelineInfo) {
		selectedExecPipeline.set(used === one.id ? null : one.id);
	}

	function back() {
		problem = '';
		if (form) form = null;
		else shownId = null;
	}

	/** Opens the form. A built-in pipeline is never changed: it opens as one of the reader's own, made when they save. */
	function write(from: ExecPipelineInfo | null) {
		problem = '';
		if (from?.is_builtin) {
			form = { id: null, name: `${from.name}, mine`, description: from.description, steps: from.steps.map((step) => ({ ...step })), kept: from.name };
			return;
		}
		form = from
			? { id: from.id, name: from.name, description: from.description, steps: from.steps.map((step) => ({ ...step })) }
			: {
					id: null,
					name: '',
					description: '',
					steps: [
						{ step_type: 'direct', label: 'Plan', model_override: null, parameters: {}, condition: null, pass_previous_output: true, instructions: '' },
						{ step_type: 'direct', label: 'Write', model_override: null, parameters: {}, condition: null, pass_previous_output: true, instructions: '' }
					]
				};
	}

	async function save() {
		if (!form || saving) return;
		if (!form.name.trim()) {
			problem = 'Give the pipeline a name.';
			return;
		}
		saving = true;
		problem = '';
		const said = { name: form.name.trim(), description: form.description.trim(), steps: form.steps };
		try {
			const kept = form.id
				? await updateExecPipeline(form.id, said)
				: await createExecPipeline({ id: idFor(said.name, pipelines.map((one) => one.id)), ...said });
			await load();
			shownId = kept.id;
			form = null;
			toastSuccess('Pipeline saved');
		} catch (failure) {
			problem = parseApiError(failure, 'saving the pipeline').message;
		} finally {
			saving = false;
		}
	}

	async function copy(one: ExecPipelineInfo) {
		try {
			const made = await duplicateExecPipeline(one.id, idFor(`${one.name} copy`, pipelines.map((each) => each.id)));
			await load();
			shownId = made.id;
			toastSuccess('Copied. This one is yours to change.');
		} catch (failure) {
			error = parseApiError(failure, 'copying the pipeline').message;
		}
	}

	async function remove() {
		if (!leaving) return;
		deleting = true;
		const { id } = leaving;
		try {
			await deleteExecPipeline(id);
			if (used === id) selectedExecPipeline.set(null);
			if (shownId === id) shownId = null;
			leaving = null;
			await load();
			toastSuccess('Pipeline deleted');
		} catch (failure) {
			leaving = null;
			error = parseApiError(failure, 'deleting the pipeline').message;
		} finally {
			deleting = false;
		}
	}

	function choose(one: ExecPipelineInfo, what: string) {
		if (what === 'copy') void copy(one);
		else if (what === 'delete') leaving = one;
		else if (what === 'edit') {
			shownId = one.id;
			write(one);
		}
	}

	const menuOf = (one: ExecPipelineInfo) => [
		{ id: 'edit', label: 'Edit' },
		{ id: 'copy', label: 'Copy' },
		...(one.is_builtin ? [] : [{ id: 'delete', label: 'Delete', danger: true }])
	];
</script>

<div class="oo-pipes">
	{#if form}
		<PanelHeader title={form.id ? 'Edit the pipeline' : 'New pipeline'} level={3}>
			<IconButton slot="actions" icon="x" label="Leave without saving" on:click={back} />
		</PanelHeader>
		<form class="oo-pipes-form" on:submit|preventDefault={save}>
			{#if form.kept}<p class="oo-pipes-from">{form.kept} stays as it is. What you change here is saved as your own.</p>{/if}
			<Input label="Name" bind:value={form.name} placeholder="Careful letter" />
			<Input label="What it is for" bind:value={form.description} placeholder="Drafts a letter, then rereads it" />
			<div>
				<p class="oo-pipes-label">Steps, from the first to the last</p>
				<PipelineEditor steps={form.steps} on:change={(event) => form && (form.steps = event.detail.steps)} />
			</div>
			<InlineError message={problem} />
			<div class="oo-pipes-acts">
				<Button type="submit" variant="primary" loading={saving}>Save</Button>
				<Button on:click={back}>Cancel</Button>
			</div>
		</form>
	{:else if shown}
		<PanelHeader title={shown.name} level={3} description={shown.description || undefined}>
			<IconButton slot="actions" icon="x" label="Back to the pipelines" on:click={back} />
		</PanelHeader>
		<div class="oo-pipes-form">
			<div class="oo-pipes-acts">
				<Button variant={used === shown.id ? 'secondary' : 'primary'} pressed={used === shown.id} on:click={() => shown && use(shown)}
					>{used === shown.id ? 'In use' : 'Use for the next messages'}</Button
				>
				<Button on:click={() => write(shown)}>Edit</Button>
			</div>
			<PipelineEditor steps={shown.steps} readOnly />
		</div>
	{:else}
		<PanelHeader title="Pipelines" level={3} description="Your message goes through each step, and the last one writes the reply.">
			<Button slot="actions" size="sm" iconLeft="plus" on:click={() => write(null)}>New</Button>
		</PanelHeader>
		{#if loading}
			<p class="oo-pipes-note" role="status">Reading the pipelines</p>
		{:else if error}
			<div class="oo-pipes-note"><InlineError message={error} onRetry={load} /></div>
		{:else if pipelines.length === 0}
			<EmptyState title="No pipeline yet" description="New writes the first one." size="sm" />
		{/if}
		<ul class="oo-pipes-rows">
			{#each pipelines as one, at (one.id)}
				<li class="oo-pipes-row" data-used={used === one.id ? 'true' : undefined}>
					<button type="button" class="oo-pipes-open" on:click={() => (shownId = one.id)}>
						<RowSquare half number={at + 1} id={one.id} />
						<span class="oo-pipes-said">
						<span class="oo-pipes-name">{one.name}</span>
						{#if one.description}<span class="oo-pipes-does">{one.description}</span>{/if}
						<span class="oo-pipes-steps">{one.steps.map((step) => step.label).join(', then ')}</span>
						</span>
					</button>
					<span class="oo-pipes-side">
						<Button size="sm" pressed={used === one.id} ariaLabel="{used === one.id ? 'In use' : 'Use'}: {one.name}" on:click={() => use(one)}
							>{used === one.id ? 'In use' : 'Use'}</Button
						>
						<Menu icon="more" label="More for {one.name}" items={menuOf(one)} on:select={(event) => choose(one, event.detail)} />
					</span>
				</li>
			{/each}
		</ul>
	{/if}
</div>

<ConfirmDialog
	open={leaving !== null}
	title="Delete {leaving?.name ?? 'the pipeline'}?"
	message="The chats it wrote keep their replies and their steps."
	confirmLabel="Delete"
	danger
	busy={deleting}
	onConfirm={remove}
	onCancel={() => (leaving = null)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	.oo-pipes-form {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		padding: var(--oo-space-4) var(--oo-space-5) var(--oo-space-6);
	}
	.oo-pipes-from {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-pipes-label {
		margin: 0 0 var(--oo-space-2);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-pipes-note {
		margin: 0;
		padding: var(--oo-space-4) var(--oo-space-5);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-pipes-acts {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
	.oo-pipes-rows {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-pipes-row {
		display: flex;
		align-items: stretch;
		border-bottom: 1px solid var(--oo-bd-subtle);
	}
	.oo-pipes-row[data-used] {
		background-color: var(--oo-bg-tint-1);
	}
	.oo-pipes-open {
		display: flex;
		flex: 1;
		min-width: 0;
		padding: 0;
		border: 0;
		background: none;
		color: var(--oo-fg-secondary);
		font: inherit;
		font-size: var(--oo-text-sm);
		line-height: 1.45;
		text-align: left;
		cursor: pointer;
	}
	.oo-pipes-said {
		display: flex;
		flex: 1;
		flex-direction: column;
		gap: var(--oo-space-1);
		min-width: 0;
		padding: var(--oo-space-4) var(--oo-space-3) var(--oo-space-4) var(--oo-space-4);
	}
	.oo-pipes-open:hover .oo-pipes-name {
		text-decoration: underline;
		text-underline-offset: 3px;
	}
	.oo-pipes-name {
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-md);
		font-weight: 600;
	}
	.oo-pipes-steps {
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
	}
	.oo-pipes-row[data-used] .oo-pipes-steps {
		color: var(--oo-fg-secondary);
	}
	.oo-pipes-side {
		display: flex;
		flex: none;
		align-items: center;
		gap: var(--oo-space-1);
		padding-right: var(--oo-space-3);
	}
</style>
