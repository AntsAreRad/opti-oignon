<!--
  ProjectSettings.svelte -- a project's name, its instructions, and how its chats and its files are handled.

  One form, saved together. What is typed is held by the parent's draft, so another tab of the project does not lose it.
-->
<script context="module" lang="ts">
	import type { ProjectInfo } from '$lib/types';

	export interface ProjectDraft {
		name: string;
		description: string;
		instructions: string;
		model: string;
		budget: string;
		autoIndex: boolean;
	}

	const BUDGETS = [1024, 2048, 4096, 8192, 16384];

	export function draftOf(project: ProjectInfo): ProjectDraft {
		const settings = project.settings ?? {};
		return {
			name: project.name,
			description: project.description,
			instructions: project.system_instructions,
			model: typeof settings.default_model === 'string' ? settings.default_model : '',
			budget: String(typeof settings.context_budget_tokens === 'number' ? settings.context_budget_tokens : 4096),
			autoIndex: settings.auto_index !== false
		};
	}
</script>

<script lang="ts">
	import { onDestroy, onMount, tick } from 'svelte';
	import Button from '$lib/ds/Button.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Select from '$lib/ds/Select.svelte';
	import Switch from '$lib/ds/Switch.svelte';
	import { writers } from '$lib/api/models';
	import { availableModels, loadOptions } from '$lib/stores/chatOptions';
	import { toastError, toastSuccess } from '$lib/stores/notifications';
	import { updateProject } from '$lib/stores/projects';

	export let project: ProjectInfo;
	export let draft: ProjectDraft;

	let saving = false;
	/** Off the page, the draft is another form's: an answer that comes then leaves it alone. */
	let alive = true;
	onDestroy(() => (alive = false));
	$: changed = JSON.stringify(draft) !== JSON.stringify(draftOf(project));

	$: installed = writers($availableModels).map((model) => model.name);
	$: models = [
		{ value: '', label: 'Automatic' },
		...(draft.model && !installed.includes(draft.model)
			? [{ value: draft.model, label: $availableModels.length ? `${draft.model} (not installed)` : draft.model }]
			: []),
		...installed.map((name) => ({ value: name, label: name }))
	];
	$: budgets = [...new Set([...BUDGETS, Number(draft.budget)])]
		.sort((a, b) => a - b)
		.map((size) => ({ value: String(size), label: `${size.toLocaleString('en')} tokens` }));

	async function save() {
		if (!draft.name.trim() || saving) return;
		saving = true;
		const sent = JSON.stringify(draft);
		const { id } = project;
		try {
			await updateProject(id, {
				name: draft.name.trim(),
				description: draft.description.trim(),
				system_instructions: draft.instructions.trim(),
				settings: {
					...project.settings,
					default_model: draft.model,
					context_budget_tokens: Number(draft.budget),
					auto_index: draft.autoIndex
				}
			});
			toastSuccess('Project saved');
			await tick();
			// The draft is the project again, trimmed as the server keeps it; what was typed meanwhile stays.
			if (alive && project.id === id && JSON.stringify(draft) === sent) draft = draftOf(project);
		} catch {
			toastError('The project was not saved. What you typed is still here.');
		} finally {
			saving = false;
		}
	}

	onMount(() => {
		if ($availableModels.length === 0) void loadOptions();
	});
</script>

<form class="oo-project-form" on:submit|preventDefault={save}>
	<Input label="Name" required bind:value={draft.name} />
	<Input label="Description" bind:value={draft.description} />
	<Input
		type="textarea"
		label="Instructions"
		hint="Given to the model in every chat of this project."
		rows={5}
		bind:value={draft.instructions}
	/>
	<Select
		label="Model"
		hint="Answers in this project's chats when the chat's own model and preset are automatic."
		options={models}
		bind:value={draft.model}
	/>
	<Select label="Room for the project's files" hint="The most a reply reads from them." options={budgets} bind:value={draft.budget} />
	<Switch label="Make new files searchable when they are added" bind:checked={draft.autoIndex} />
	<div class="oo-project-save">
		<Button type="submit" variant="primary" shape="pill" loading={saving} disabled={!changed || !draft.name.trim()}>Save</Button>
		{#if changed}
			<Button variant="ghost" shape="pill" disabled={saving} on:click={() => (draft = draftOf(project))}>Undo the changes</Button>
		{/if}
	</div>
</form>

<style>
	.oo-project-form {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-5);
		max-width: 560px;
	}
	.oo-project-save {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
</style>
