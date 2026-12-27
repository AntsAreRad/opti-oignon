<!--
  ProjectList.svelte -- the Projects page: every project, one row each, the starred first.

  A row is a link; its menu stars, copies, archives and deletes. Starred and archived are kept in the project's own
  settings. A new project opens as soon as it is created.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import Button from '$lib/ds/Button.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import Input from '$lib/ds/Input.svelte';
	import ListboxChip from '$lib/ds/ListboxChip.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import TextButton from '$lib/ds/TextButton.svelte';
	import type { MenuItem } from '$lib/ds/types';
	import Margin from '$lib/components/sheet/Margin.svelte';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { BESIDE, numberOf } from '$lib/garden/margin';
	import { seasonOf } from '$lib/garden/specimens';
	import { style } from '$lib/stores/preferences';
	import { isArchived, isStarred, listed, type ProjectSort } from '$lib/projects/words';
	import {
		createProject,
		deleteProject,
		loadProjects,
		projectError,
		projects,
		projectsLoading,
		projectsRead,
		updateProject
	} from '$lib/stores/projects';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { toastError, toastSuccess, toastWarning } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';
	import type { ProjectInfo } from '$lib/types';

	/** Whether the page opens on the new project's dialog (?new=1). */
	export let openCreate = false;

	const now = new Date();
	const beside = BESIDE[seasonOf(now)];
	$: sheet = $style === 'sheet' && !$isPhone;
	const why = (error: unknown) =>
		httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');

	let sort: ProjectSort = 'updated';
	const sorts = [
		{ value: 'updated', label: 'Last changed' },
		{ value: 'name', label: 'Name' },
		{ value: 'created', label: 'Newest' }
	];
	function sorted(event: CustomEvent<string>) {
		sort = event.detail as ProjectSort;
	}
	let archived = false;
	$: rows = listed($projects, sort, archived);
	$: hidden = $projects.filter(isArchived).length;

	let creating = openCreate;
	let name = '';
	let description = '';
	let busy = false;
	let failure: string | null = null;

	function begin() {
		name = '';
		description = '';
		failure = null;
		creating = true;
	}

	async function create() {
		if (!name.trim()) {
			failure = 'A project needs a name.';
			return;
		}
		busy = true;
		failure = null;
		try {
			const project = await createProject({ name: name.trim(), description: description.trim() });
			creating = false;
			await goto(`/projects/${encodeURIComponent(project.id)}`);
		} catch (error) {
			failure = `The project was not created: ${why(error)}`;
		} finally {
			busy = false;
		}
	}

	const actionsFor = (project: ProjectInfo): MenuItem[] => [
		{ id: 'star', label: isStarred(project) ? 'Remove the star' : 'Star', icon: 'pin' },
		{ id: 'copy', label: 'Copy without its files', icon: 'copy' },
		{ id: 'archive', label: isArchived(project) ? 'Take out of the archive' : 'Archive', icon: 'box' },
		{ id: 'delete', label: 'Delete', icon: 'trash', danger: true }
	];

	let deleting: ProjectInfo | null = null;

	async function act(action: string, project: ProjectInfo) {
		if (action === 'delete') {
			failure = null;
			deleting = project;
			return;
		}
		try {
			if (action === 'star') await updateProject(project.id, { settings: { starred: !isStarred(project) } });
			else if (action === 'archive') {
				await updateProject(project.id, { settings: { archived: !isArchived(project) } });
				toastSuccess(isArchived(project) ? `"${project.name}" is back in the list` : `"${project.name}" archived`);
			} else {
				await createProject({
					name: `${project.name} (copy)`,
					description: project.description,
					system_instructions: project.system_instructions,
					settings: { ...project.settings, starred: false, archived: false }
				});
				toastSuccess(`"${project.name}" copied, without its files`);
			}
		} catch (error) {
			toastError(`"${project.name}" was not changed: ${why(error)}`);
		}
	}

	async function remove() {
		if (!deleting) return;
		const project = deleting;
		busy = true;
		failure = null;
		try {
			const left = await deleteProject(project.id);
			if (left.length > 0) toastWarning(`Project "${project.name}" deleted; not all of it went: ${left.join('; ')}`);
			else toastSuccess(`"${project.name}" deleted`);
			deleting = null;
		} catch (error) {
			failure = `The project was not deleted: ${why(error)}`;
		} finally {
			busy = false;
		}
	}

	onMount(loadProjects);
</script>

<svelte:head>
	<title>Projects</title>
</svelte:head>

<div class="oo-projects-scroll" data-sheet={sheet ? 'true' : undefined}>
	<div class="oo-projects">
		<header>
			<h1>Projects</h1>
			<Button variant="primary" shape="pill" iconLeft="plus" on:click={begin}>New project</Button>
		</header>

		{#if $projectError}
			<InlineError message={`The projects could not be read: ${$projectError}`} onRetry={loadProjects} retrying={$projectsLoading} />
		{/if}
		{#if $projects.length > 0}
			<div class="oo-projects-tools">
				<ListboxChip label="Sort by" value={sort} options={sorts} on:change={sorted} />
				{#if hidden > 0}
					<TextButton on:click={() => (archived = !archived)}>
						{archived ? 'Hide the archived' : `Show the archived (${hidden})`}
					</TextButton>
				{/if}
			</div>
			<ul class="oo-project-rows" role="list">
				{#each rows as project (project.id)}
					<li>
						<a class="oo-project-row" href={`/projects/${encodeURIComponent(project.id)}`}>
							<RowSquare id={project.id} made={project.created_at} number={numberOf(project.id, $projects)} />
							<span class="oo-project-name">
								{#if isStarred(project)}<Icon name="pin" size="sm" /><span class="oo-sr-only">{'Starred: '}</span>{/if}
								{project.name}
							</span>
							{#if project.description}<span class="oo-project-meta">{project.description}</span>{/if}
							<span class="oo-project-meta">{isArchived(project) ? 'Archived, ' : ''}{whenOf(project, now)}</span>
						</a>
						<Menu
							icon="more"
							label={`Actions for ${project.name}`}
							size={$isPhone ? 'lg' : 'md'}
							items={actionsFor(project)}
							on:select={(event) => act(event.detail, project)}
						/>
					</li>
				{/each}
			</ul>
		{:else if $projectsRead && !$projectError}
			<EmptyState icon="folder" title="No projects yet" description="A project gives its files and its instructions to every chat in it." />
		{/if}
	</div>
	{#if sheet}<Margin cols={3} across={8} skip={1} extras={beside} />{/if}
</div>

<ConfirmDialog
	open={creating}
	title="New project"
	confirmLabel="Create"
	{busy}
	error={failure}
	onConfirm={create}
	onCancel={() => (creating = false)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
	<div class="oo-projects-new">
		<Input label="Name" required autofocus bind:value={name} />
		<Input label="Description" bind:value={description} />
	</div>
</ConfirmDialog>

<ConfirmDialog
	open={deleting !== null}
	title="Delete this project?"
	message={`"${deleting?.name ?? ''}", its files and its outputs. Its chats stay. This cannot be undone.`}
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
	.oo-projects-scroll {
		height: 100%;
		overflow-y: auto;
		overscroll-behavior: contain;
	}
	.oo-projects {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		box-sizing: border-box;
		width: 100%;
		max-width: 800px;
		margin: 0 auto;
		padding: var(--oo-space-6) var(--oo-space-5) var(--oo-space-8);
	}
	header,
	.oo-projects-tools {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	h1 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-2xl);
		font-weight: 400;
	}
	.oo-projects-new {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
	}
	@media (max-width: 767.98px) {
		.oo-projects {
			padding: var(--oo-space-4);
		}
	}
</style>
