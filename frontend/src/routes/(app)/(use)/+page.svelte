<!--
  Home, "Today": the date, the composer, and what the reader can go back to.

  A message sent here starts a chat: the conversation is created then, never
  on a click, and the message is held for its page, which sends it
  (lib/stores/pendingMessage.ts). If the conversation cannot be created, the
  composer keeps everything it holds. The composer's defaults and the model
  lists are read here as the chat frame reads them; each list comes through
  its store, the conversations' one shared with the sidebar, which reads it;
  on a phone, where no sidebar stands, the recent chats do.

  In the Sheet style a desktop's Home is a sheet of numbered squares: what
  stands where is lib/garden/homeSheet.ts's, from the page's width and height.
-->
<script lang="ts">
	import { goto } from '$app/navigation';
	import { page } from '$app/stores';
	import { onMount } from 'svelte';
	import ChatInput from '$lib/components/chat/ChatInput.svelte';
	import { withAttachments, type ComposedMessage } from '$lib/chat/composed';
	import ModelSelector from '$lib/components/chat/ModelSelector.svelte';
	import PresetSelector from '$lib/components/chat/PresetSelector.svelte';
	import RecentChats from '$lib/components/home/RecentChats.svelte';
	import ResumeTiles from '$lib/components/home/ResumeTiles.svelte';
	import HomeGarden from '$lib/components/sheet/HomeGarden.svelte';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { noteDocument } from '$lib/notes/document';
	import { saver } from '$lib/stores/noteSaver';
	import type { AttachedFile } from '$lib/types';
	import { GARDEN, PLOTS, besides, columnsFor, homeSheet } from '$lib/garden/homeSheet';
	import { place } from '$lib/garden/place';
	import { seasonOf, specimenOf } from '$lib/garden/specimens';
	import { dateLine, resumeTiles } from '$lib/home/resume';
	import { isStreaming } from '$lib/stores/chat';
	import { getChatOptions, loadComposerDefaults, loadOptions } from '$lib/stores/chatOptions';
	import { configEpoch } from '$lib/stores/configRefresh';
	import { conversations, createNewConversation, deleteConv } from '$lib/stores/conversations';
	import { loadNotes, notes } from '$lib/stores/notes';
	import { toastError } from '$lib/stores/notifications';
	import { holdMessage } from '$lib/stores/pendingMessage';
	import { drawings, style } from '$lib/stores/preferences';
	import { linkConversation, loadProjects, projectError, projects, projectsRead } from '$lib/stores/projects';
	import TextButton from '$lib/ds/TextButton.svelte';
	import { isPhone } from '$lib/stores/ui';

	const now = new Date();
	$: tiles = resumeTiles($conversations, $projects, $notes, (item) => whenOf(item, now));

	// The sheet: the squares each part takes, and the specimen of each thing to go back to.
	const SQUARE = 150;
	const garden = GARDEN[seasonOf(now)];
	const [weekday, ...date] = dateLine(now).split(' ');
	let width = 0;
	let height = 0;
	$: cols = columnsFor(width || 1168);
	$: made = new Map([...$conversations, ...$projects, ...$notes].map((one) => [one.id, one.created_at]));
	$: squared = $style === 'sheet' && !$isPhone;
	$: specimens =
		squared && $drawings !== 'none' ? tiles.map((tile) => specimenOf(tile.links[0].id, made.get(tile.links[0].id))) : [];
	$: sheet = squared
		? homeSheet(cols, Math.ceil(height / SQUARE), tiles.length, $drawings === 'none' ? [] : besides(garden.extras, specimens))
		: null;
	$: plot = (sheet?.plot && $drawings !== 'none' && PLOTS[seasonOf(now)]) || null;
	$: told = sheet?.extras.find((one) => one.extra.sprite === garden.about) ?? null;

	// A project's New chat names it in the address: the chat that starts here goes into it.
	$: wanted = $page.url.searchParams.get('project');
	$: project = wanted ? ($projects.find((one) => one.id === wanted) ?? null) : null;

	$: where = project
		? `In ${project.name}`
		: $projectError
			? 'In a project whose name could not be read'
			: $projectsRead
				? 'This project is not here'
				: 'In a project, reading its name';

	// A note's Ask names it in the address: its words go with the first message, as a document.
	$: asked = $page.url.searchParams.get('note');
	$: note = asked ? ($notes.find((one) => one.id === asked && !one.deleted) ?? null) : null;
	let given: AttachedFile | null = null;
	$: if (note && note.id !== givenFor) {
		givenFor = note.id;
		given = noteDocument(note, saver.held(note.id));
	}
	let givenFor = '';

	/** Puts the chat in its project before its first message is sent; one that cannot be is not kept. */
	async function linked(id: string, projectId: string): Promise<boolean> {
		try {
			await linkConversation(projectId, id);
			return true;
		} catch {
			await deleteConv(id).catch(() => {});
			toastError('The chat could not be put in the project. Your message is still here.');
			return false;
		}
	}

	/** Starts the chat; false leaves the message in the composer. */
	async function start(message: ComposedMessage): Promise<boolean> {
		const options = withAttachments(getChatOptions(), message);
		try {
			const id = await createNewConversation();
			if (wanted && !(await linked(id, wanted))) return false;
			holdMessage(id, message.text, options);
			await goto(`/chat/${encodeURIComponent(id)}`);
			return true;
		} catch {
			toastError('The chat could not be started. Your message is still here.');
			return false;
		}
	}

	let mounted = false;
	let epochSeen = $configEpoch;
	$: if (mounted && $configEpoch !== epochSeen) {
		epochSeen = $configEpoch;
		void loadComposerDefaults();
	}

	onMount(() => {
		mounted = true;
		void loadOptions();
		void loadComposerDefaults();
		void loadProjects();
		void loadNotes();
	});
</script>

<svelte:head>
	<title>Today</title>
</svelte:head>

<div class="oo-home-scroll" bind:clientWidth={width} bind:clientHeight={height}>
	<div class="oo-home" data-sheet={sheet ? 'true' : undefined} data-cols={cols}>
		<header use:place={sheet?.head}>
			<p class="oo-home-date"><span class="oo-home-weekday">{weekday}{' '}</span>{date.join(' ')}</p>
			<h1>Today</h1>
		</header>
		<div class="oo-home-ask" use:place={sheet?.ask}>
			{#if wanted}
				<p class="oo-home-project">
					<span>{where}</span>
					<TextButton on:click={() => goto('/', { replaceState: true, keepFocus: true })}>Leave the project</TextButton>
				</p>
			{/if}
			<ChatInput home submit={start} waiting={$isStreaming} {given} prompt={note ? 'Ask about this note' : undefined} />
			<div class="oo-home-choices">
				<ModelSelector {project} />
				<PresetSelector />
				{#if $isStreaming}
					<p class="oo-home-note" role="status">A reply is being written in another chat. You can send when it ends.</p>
				{/if}
			</div>
			{#if told && !plot}<p class="oo-home-line"><span>Square {told.number}.</span> {garden.line}</p>{/if}
		</div>
		<ResumeTiles {tiles} boxes={sheet?.tiles ?? []} {specimens} />
		{#if sheet}<HomeGarden {sheet} {plot} />{/if}
		{#if $isPhone}<RecentChats />{/if}
	</div>
</div>

<style>
	.oo-home-scroll {
		box-sizing: border-box;
		height: 100%;
		overflow-y: auto;
		overscroll-behavior: contain;
	}
	.oo-home {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-6);
		box-sizing: border-box;
		width: 100%;
		max-width: 800px;
		margin: 0 auto;
		padding: clamp(var(--oo-space-6), 12vh, 128px) var(--oo-space-5) var(--oo-space-9);
	}
	.oo-home-date {
		margin: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
	h1 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-3xl);
		font-weight: 400;
		line-height: var(--oo-leading-tight);
	}
	.oo-home-project {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-3);
		margin: 0 0 var(--oo-space-2);
		color: var(--oo-fg-primary);
	}
	.oo-home-choices {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-2);
		margin-top: var(--oo-space-3);
	}
	@media (max-width: 767.98px) {
		.oo-home {
			gap: var(--oo-space-5);
			padding: var(--oo-space-5) var(--oo-space-4);
		}
	}
	.oo-home-note {
		margin: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
</style>
