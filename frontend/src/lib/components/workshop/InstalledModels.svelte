<!--
  InstalledModels.svelte -- the models of this machine: add one by its name, follow its download, use it in a chat,
  bring it up to date, delete it.

  A download goes on when the page is left (lib/stores/modelPulls.ts). In Bulbe the server refuses it, in its own words.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import Button from '$lib/ds/Button.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import type { MenuItem } from '$lib/ds/types';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { deleteModel } from '$lib/api/modelLifecycle';
	import { aboutJob, aboutModel, calledName, isFile, isRunning, nameProblem, shownJobs, wantedName } from '$lib/models/words';
	import { availableModels, loadOptions, optionsLoading, selectedModel } from '$lib/stores/chatOptions';
	import { followPulls, pull, pullJobs, pullsSilent, stopPull } from '$lib/stores/modelPulls';
	import { toastError, toastSuccess } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import type { ModelInfo, PullJob } from '$lib/types';

	const why = (error: unknown) => httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');

	let typed = '';
	let problem: string | undefined;
	let asking = false;
	let put = new Set<string>();
	$: jobs = shownJobs($pullJobs, put);
	// The models that answer first, each in the engine's order: the last changed before the others.
	$: models = [...$availableModels].sort((a, b) => Number(b.writes_text !== false) - Number(a.writes_text !== false));
	$: coming = new Set(jobs.filter(isRunning).map((job) => job.model_name));

	async function add(name: string): Promise<boolean> {
		asking = true;
		try {
			await pull(name);
			return true;
		} catch (error) {
			problem = `${calledName(name)} was not added: ${why(error)}`;
			return false;
		} finally {
			asking = false;
		}
	}

	async function submit() {
		const name = wantedName(typed);
		problem = nameProblem(name) ?? undefined;
		if (!problem && (await add(name))) typed = '';
	}

	async function stop(job: PullJob) {
		try {
			await stopPull(job.job_id);
		} catch (error) {
			toastError(`The download was not stopped: ${why(error)}`);
		}
	}

	function use(model: ModelInfo) {
		selectedModel.set(model.name);
		void goto('/');
	}

	const actionsFor = (model: ModelInfo, busy: Set<string>): MenuItem[] => [
		// A file has no library to be brought up to date from.
		...(isFile(model) ? [] : [{ id: 'update', label: 'Update', icon: 'download', disabled: busy.has(model.name) } as MenuItem]),
		{ id: 'delete', label: 'Delete', icon: 'trash', danger: true }
	];

	let deleting: ModelInfo | null = null;
	let busy = false;
	let failure: string | null = null;

	function act(action: string, model: ModelInfo) {
		problem = undefined;
		if (action === 'update') void add(model.name);
		else {
			failure = null;
			deleting = model;
		}
	}

	async function remove() {
		if (!deleting) return;
		const { name } = deleting;
		busy = true;
		failure = null;
		try {
			await deleteModel(name);
			toastSuccess(`${name} deleted`);
			deleting = null;
			await loadOptions();
		} catch (error) {
			failure = `The model was not deleted: ${why(error)}`;
		} finally {
			busy = false;
		}
	}

	let read = false;
	onMount(() => {
		void followPulls();
		void loadOptions().then(() => (read = true));
	});
</script>

<div class="oo-models">
	<form on:submit|preventDefault={submit}>
		<Input
			label="Add a model"
			hint="Its name in Ollama's library, such as qwen3:4b, or the link to a .gguf file, such as one of Hugging Face's. It is downloaded to this machine."
			placeholder="name:size or https://...gguf"
			autocomplete="off"
			error={problem}
			bind:value={typed}
		/>
		<Button type="submit" variant="primary" shape="pill" loading={asking}>Download</Button>
	</form>

	{#if $pullsSilent}<p role="alert">The server does not say where the downloads stand.</p>{/if}
	{#if jobs.length > 0}
		<ul class="oo-project-rows" role="list" aria-label="Downloads">
			{#each jobs as job (job.job_id)}
				<li>
					<div class="oo-project-row">
						<span class="oo-project-name">{calledName(job.model_name)}</span>
						{#if isRunning(job)}
							<!-- A bar takes no absent value in a browser: before the size is known it is another bar. -->
							{#if job.progress?.total_bytes}
								<progress aria-label={`Download of ${calledName(job.model_name)}`} max="100" value={job.progress.percent}></progress>
							{:else}
								<progress aria-label={`Download of ${calledName(job.model_name)}`} max="100"></progress>
							{/if}
						{/if}
						<span class="oo-models-said" data-failed={job.status === 'failed' || undefined}>{aboutJob(job)}</span>
					</div>
					{#if isRunning(job)}
						<Button variant="ghost" shape="pill" ariaLabel={`Stop the download of ${calledName(job.model_name)}`} on:click={() => stop(job)}>Stop</Button>
					{:else}
						<Button variant="ghost" shape="pill" ariaLabel={`Download ${calledName(job.model_name)} again`} on:click={() => add(job.model_name)}>Try again</Button>
						<Button
							variant="ghost"
							shape="pill"
							ariaLabel={`Hide the download of ${calledName(job.model_name)}`}
							on:click={() => (put = new Set([...put, job.job_id]))}>Hide</Button
						>
					{/if}
				</li>
			{/each}
		</ul>
	{/if}

	{#if $availableModels.length > 0}
		<ul class="oo-project-rows" role="list" aria-label="Installed models">
			{#each models as model (model.name)}
				<li>
					<div class="oo-project-row">
						<span class="oo-project-name">{model.name}</span>
						<span class="oo-project-meta">{aboutModel(model)}</span>
					</div>
					{#if model.writes_text !== false}
						<Button variant="ghost" shape="pill" ariaLabel={`Use ${model.name} in a chat`} on:click={() => use(model)}>Use</Button>
					{/if}
					<Menu
						icon="more"
						label={`Actions for ${model.name}`}
						size={$isPhone ? 'lg' : 'md'}
						items={actionsFor(model, coming)}
						on:select={(event) => act(event.detail, model)}
					/>
				</li>
			{/each}
		</ul>
	{:else if read && !$optionsLoading}
		<EmptyState icon="box" title="No model yet" description="Ollama has none, or it does not answer. Its state is at the foot of the sidebar." />
	{/if}
</div>

<ConfirmDialog
	open={deleting !== null}
	title="Delete this model?"
	message={deleting && isFile(deleting)
		? `The file "${deleting.name}" is deleted from the disk${deleting.size ? `, and frees ${deleting.size}` : ''}. It can be downloaded again if it came from a link.`
		: `"${deleting?.name ?? ''}"${deleting?.size ? ` frees ${deleting.size} at most` : ''}. What other programs use through Ollama goes with it. It can be downloaded again if it came from a library.`}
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

<style>
	.oo-models {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
	}
	form {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: var(--oo-space-3);
	}
	form > :global(:first-child) {
		width: 100%;
		max-width: 420px;
	}
	progress {
		width: 100%;
		max-width: 420px;
		height: 8px;
		border: 0;
		border-radius: var(--oo-radius-full);
		background-color: var(--oo-bg-tint-3);
		appearance: none;
		overflow: hidden;
	}
	/* Each engine draws the bar through its own part; a list of both would be dropped whole. */
	progress::-webkit-progress-bar {
		background-color: var(--oo-bg-tint-3);
	}
	progress::-webkit-progress-value {
		background-color: var(--oo-acc-mark);
	}
	progress::-moz-progress-bar {
		background-color: var(--oo-acc-mark);
	}
	progress:indeterminate::-moz-progress-bar {
		background-color: transparent;
	}
	p {
		margin: 0;
		color: var(--oo-error);
	}
	.oo-models-said {
		overflow-wrap: anywhere;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-models-said[data-failed] {
		color: var(--oo-error);
	}
</style>
