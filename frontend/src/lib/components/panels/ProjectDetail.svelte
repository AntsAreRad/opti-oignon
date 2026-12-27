<!--
  ProjectDetail.svelte -- one project: its chats, its files, what its chats kept, and its settings.

  New chat goes to Home with the project named in the address: the chat is created by its first message, and linked
  before that message is sent. A project that is not there is told apart from one that could not be read.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import Modal from '$lib/ds/Modal.svelte';
	import Tabs from '$lib/ds/Tabs.svelte';
	import type { TabItem } from '$lib/ds/types';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import ProjectChats from '$lib/components/projects/ProjectChats.svelte';
	import ProjectComposer from '$lib/components/projects/ProjectComposer.svelte';
	import ProjectDocuments from '$lib/components/projects/ProjectDocuments.svelte';
	import ProjectOutputs from '$lib/components/projects/ProjectOutputs.svelte';
	import ProjectQuestion from '$lib/components/projects/ProjectQuestion.svelte';
	import ProjectSettings, { draftOf, type ProjectDraft } from '$lib/components/projects/ProjectSettings.svelte';
	import FileManager from './FileManager.svelte';
	import Margin from '$lib/components/sheet/Margin.svelte';
	import { titleParts } from '$lib/chat/titleParts';
	import { BESIDE } from '$lib/garden/margin';
	import { seasonOf } from '$lib/garden/specimens';
	import { indexesFiles } from '$lib/projects/words';
	import { activeProjectDetail, detailFailure, detailLoading, selectProject } from '$lib/stores/projects';
	import { style } from '$lib/stores/preferences';
	import { isPhone } from '$lib/stores/ui';
	import type { ProjectContextPreview, ProjectDetailInfo } from '$lib/types';

	/** The project the address names. */
	export let id: string;

	let tab = 'chats';
	/** On the sheet the page shows its parts one under the other, and its settings in a drawer. */
	$: sheet = $style === 'sheet' && !$isPhone;
	let setting = false;
	const beside = BESIDE[seasonOf(new Date())];
	$: [named, aside] = titleParts(detail?.name ?? '');

	$: detail = $activeProjectDetail?.id === id ? $activeProjectDetail : null;

	let tabs: TabItem[] = [];
	$: tabs = [
		{ id: 'chats', label: `Chats (${detail?.conversations.length ?? 0})` },
		{ id: 'files', label: `Files (${detail?.files.length ?? 0})` },
		{ id: 'documents', label: 'Long documents' },
		{ id: 'outputs', label: `Outputs (${detail?.outputs.length ?? 0})` },
		{ id: 'settings', label: 'Settings' }
	];

	// What is typed in the settings outlives a change of tab, and starts again with another project.
	let draft: ProjectDraft | null = null;
	let question = '';
	let found: ProjectContextPreview | null = null;
	let draftFor = '';
	let known: ProjectDetailInfo | null = null;
	$: if (detail && detail !== known) {
		if (detail.id !== draftFor) start(detail);
		// Read again, and nothing typed: the settings are what the server now says.
		else if (known && JSON.stringify(draft) === JSON.stringify(draftOf(known))) draft = draftOf(detail);
		known = detail;
	}

	function start(detail: ProjectDetailInfo) {
		draftFor = detail.id;
		draft = draftOf(detail);
		tab = 'chats';
		setting = false;
		question = '';
		found = null;
	}
</script>

<svelte:head>
	<title>{detail?.name ?? 'Project'}</title>
</svelte:head>

<div class="oo-project-scroll" data-sheet={sheet ? 'true' : undefined}>
	<div class="oo-project">
		<a class="oo-project-back" href="/projects">All projects</a>
		{#if detail && draft && sheet}
			<header>
				<div>
					<h1>{named}{#if aside}<span class="oo-title-aside">{aside}</span>{/if}</h1>
					{#if detail.description}<p>{detail.description}</p>{/if}
				</div>
				<Button variant="ghost" shape="pill" iconLeft="sliders" on:click={() => (setting = true)}>Settings</Button>
			</header>
			<ProjectComposer projectId={detail.id} />
			<section class="oo-project-part" aria-labelledby="oo-project-instructions">
				<h2 id="oo-project-instructions">Instructions</h2>
				{#if detail.system_instructions.trim()}
					<p class="oo-project-instructions">{detail.system_instructions}</p>
				{:else}
					<p class="oo-project-note">None yet: what is written here goes to the model in every chat of this project.</p>
					<Button variant="secondary" shape="pill" on:click={() => (setting = true)}>Write them</Button>
				{/if}
			</section>
			<section class="oo-project-chats" aria-label="Chats">
				{#if detail.conversations.length > 0}<ProjectChats projectId={detail.id} links={detail.conversations} />{/if}
				<div class="oo-project-new">
					<Button variant="secondary" shape="pill" iconLeft="plus" href={`/?project=${encodeURIComponent(detail.id)}`}>New chat</Button>
				</div>
			</section>
			<section class="oo-project-part" aria-labelledby="oo-project-files">
				<h2 id="oo-project-files">Files</h2>
				<FileManager projectId={detail.id} files={detail.files} autoIndex={indexesFiles(detail.settings)} />
			</section>
			{#if detail.files.length > 0}<div class="oo-project-part"><ProjectQuestion {detail} bind:question bind:found /></div>{/if}
			<section class="oo-project-part" aria-labelledby="oo-project-documents">
				<h2 id="oo-project-documents">Long documents</h2>
				<ProjectDocuments projectId={detail.id} />
			</section>
			{#if detail.outputs.length > 0}
				<section class="oo-project-part" aria-labelledby="oo-project-outputs">
					<h2 id="oo-project-outputs">Outputs</h2>
					<ProjectOutputs {detail} />
				</section>
			{/if}
		{:else if detail && draft}
			<header>
				<div>
					<h1>{detail.name}</h1>
					{#if detail.description}<p>{detail.description}</p>{/if}
				</div>
				<Button variant="primary" shape="pill" iconLeft="plus" href={`/?project=${encodeURIComponent(detail.id)}`}>New chat</Button>
			</header>

			<Tabs bind:value={tab} {tabs} size={$isPhone ? 'lg' : 'md'}>
				<div class="oo-project-tab">
					{#if tab === 'chats'}
						<ProjectChats projectId={detail.id} links={detail.conversations} />
					{:else if tab === 'files'}
						<FileManager projectId={detail.id} files={detail.files} autoIndex={indexesFiles(detail.settings)} />
						{#if detail.files.length > 0}
							<ProjectQuestion {detail} bind:question bind:found />
						{/if}
					{:else if tab === 'documents'}
						<ProjectDocuments projectId={detail.id} />
					{:else if tab === 'outputs'}
						<ProjectOutputs {detail} />
					{:else}
						<ProjectSettings project={detail} bind:draft />
					{/if}
				</div>
			</Tabs>
		{:else if $detailFailure}
			{#if $detailFailure.missing}
				<EmptyState icon="folder" title="This project is not here" description="It was deleted." />
			{:else}
				<InlineError
					message={`The project could not be read: ${$detailFailure.reason}`}
					onRetry={() => selectProject(id)}
					retrying={$detailLoading}
				/>
			{/if}
		{:else}
			<p class="oo-project-note" role="status">Reading the project...</p>
		{/if}
	</div>
	{#if sheet}<Margin cols={3} across={8} skip={1} extras={beside} />{/if}
</div>

<Modal open={setting && detail !== null} variant="drawer-right" size="lg" title="Project settings" onClose={() => (setting = false)}>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
	{#if setting && detail && draft}<ProjectSettings project={detail} bind:draft />{/if}
</Modal>

<style>
	.oo-project-scroll {
		height: 100%;
		overflow-y: auto;
		overscroll-behavior: contain;
	}
	.oo-project {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		box-sizing: border-box;
		width: 100%;
		max-width: 800px;
		margin: 0 auto;
		padding: var(--oo-space-5) var(--oo-space-5) var(--oo-space-8);
	}
	.oo-project-back {
		display: inline-flex;
		align-items: center;
		align-self: flex-start;
		min-height: 44px;
		color: var(--oo-acc-ink);
		font-weight: 500;
		text-decoration: none;
	}
	header {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	header > div {
		flex: 1 1 260px;
		min-width: 0;
	}
	h1 {
		margin: 0;
		overflow-wrap: anywhere;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-2xl);
		font-weight: 400;
		line-height: var(--oo-leading-tight);
	}
	header p {
		margin: var(--oo-space-1) 0 0;
		color: var(--oo-fg-secondary);
	}
	.oo-project-tab {
		padding-top: var(--oo-space-4);
	}
	.oo-project-note {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	@media (max-width: 767.98px) {
		.oo-project {
			padding: var(--oo-space-2) var(--oo-space-4) var(--oo-space-6);
		}
	}
</style>
