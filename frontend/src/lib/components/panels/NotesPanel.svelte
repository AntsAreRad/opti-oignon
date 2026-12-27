<!--
  NotesPanel.svelte -- the Notes page: the list, and beside it the note the address names.

  /notes lists, /notes/<id> opens, so a note can be linked, reloaded and gone back to. On a phone one of the two is on
  screen at a time. A note whose words the server has not taken says so in the list.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import Button from '$lib/ds/Button.svelte';
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Margin from '$lib/components/sheet/Margin.svelte';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import NoteEditor from './NoteEditor.svelte';
	import PendingWritesReview from './PendingWritesReview.svelte';
	import { decodeNoteBody } from '$lib/api/notes';
	import { editedOf } from '$lib/chat/chatsIndex';
	import { numberOf } from '$lib/garden/margin';
	import { firstWords, noteName } from '$lib/notes/words';
	import {
		createNote,
		error,
		filteredNotes,
		listed,
		loadNotes,
		loading,
		noteMisses,
		noteStates,
		notes,
		readNote,
		search
	} from '$lib/stores/notes';
	import { toastError } from '$lib/stores/notifications';
	import { style } from '$lib/stores/preferences';
	import { isPhone } from '$lib/stores/ui';

	/** The note the address names, or null for the list alone. */
	export let id: string | null = null;

	const UNSAVED: (string | undefined)[] = ['failed', 'changed', 'gone'];

	const now = new Date();
	/** On the sheet: each note a row of squares, and the new one's square after them. */
	$: sheet = $style === 'sheet' && !$isPhone;
	let creating = false;
	$: note = id === null ? null : ($notes.find((one) => one.id === id && !one.deleted) ?? null);

	async function newNote() {
		if (creating) return;
		creating = true;
		try {
			await goto(`/notes/${encodeURIComponent(await createNote({ title: 'Untitled note' }))}`);
		} catch {
			toastError('The note could not be created');
		} finally {
			creating = false;
		}
	}

	// The list stops at a number, and may not come: the note the address names is then asked for by itself.
	$: miss = id === null ? undefined : $noteMisses[id];
	$: if (mounted && id !== null && !note && !miss && ($listed || $error)) void readNote(id);
	let mounted = false;

	onMount(() => {
		noteMisses.set({});
		mounted = true;
		void loadNotes();
	});
</script>

<svelte:head>
	<title>{note ? noteName(note.title) : 'Notes'}</title>
</svelte:head>

<div class="oo-notes">
	{#if !$isPhone || id === null}
		<section class="oo-notes-side" aria-labelledby="oo-notes-title">
			<header>
				<h1 id="oo-notes-title">Notes{#if sheet}, <span class="oo-title-aside">pinned first</span>{/if}</h1>
				{#if !sheet}<Button variant="primary" shape="pill" iconLeft="plus" loading={creating} on:click={newNote}>New note</Button>{/if}
			</header>
			<Input label="Search notes" hideLabel iconLeft="search" placeholder="Search titles and tags" bind:value={$search} />
			<PendingWritesReview store="notes" on:decided={loadNotes} />

			{#if $error}
				<InlineError message={$error} onRetry={loadNotes} retrying={$loading} />
			{/if}
			{#if $filteredNotes.length > 0}
				<ul role="list">
					{#each $filteredNotes as one (one.id)}
						{@const words = firstWords(decodeNoteBody(one.body_crdt_b64))}
						<li>
							<a href={`/notes/${encodeURIComponent(one.id)}`} aria-current={one.id === id ? 'page' : undefined}>
								<RowSquare id={one.id} made={one.created_at} number={numberOf(one.id, $notes)} />
								<span class="oo-notes-name">
									{#if one.pinned}<Icon name="pin" size="sm" /><span class="oo-sr-only">{'Pinned: '}</span>{/if}
									<span>{noteName(one.title)}</span>
								</span>
								{#if UNSAVED.includes($noteStates[one.id])}<span class="oo-notes-unsaved">Not saved</span>{/if}
								{#if words}<span class="oo-notes-words oo-notes-first">{words}</span>{/if}
								{#if one.tags.length}<span class="oo-notes-words">{one.tags.join(', ')}</span>{/if}
								{#if sheet}<span class="oo-notes-when">{editedOf(one, now)}</span>{/if}
							</a>
						</li>
					{/each}
				</ul>
			{:else if $listed}
				<EmptyState
					icon="note"
					title={$search ? 'No matching notes' : 'No notes yet'}
					description={$search ? 'Try other words.' : 'What you keep here, a chat can read and add to.'}
				/>
			{/if}
			{#if sheet}
				<div class="oo-notes-new">
					<RowSquare />
					<Button variant="secondary" shape="pill" iconLeft="plus" loading={creating} on:click={newNote}>New note</Button>
				</div>
				<Margin cols={3} extras={[]} />
			{/if}
		</section>
	{/if}

	{#if !$isPhone || id !== null}
		<div class="oo-notes-page">
			{#if note}
				{#key note.id}<NoteEditor {note} number={numberOf(note.id, $notes)} />{/key}
			{:else if id !== null && miss?.missing}
				<EmptyState icon="note" title="This note is not here" description="It was deleted, or it belongs to another account.">
					<Button variant="secondary" shape="pill" href="/notes">All notes</Button>
				</EmptyState>
			{:else if id !== null}
				<div class="oo-notes-alone">
					{#if miss}<InlineError message={`The note could not be read: ${miss.reason}`} onRetry={() => readNote(id ?? '')} />
					{:else}<p role="status">Reading the note</p>{/if}
					<Button variant="ghost" shape="pill" href="/notes">All notes</Button>
				</div>
			{:else if id === null && $filteredNotes.length > 0}
				<EmptyState icon="note" title="No note open" description="Open one from the list, or write a new one." />
			{/if}
		</div>
		{#if !$isPhone}<Margin across={8} skip={1} />{/if}
	{/if}
</div>

<style>
	.oo-notes {
		display: flex;
		height: 100%;
		min-height: 0;
	}
	.oo-notes-side {
		display: flex;
		flex: none;
		flex-direction: column;
		gap: var(--oo-space-3);
		box-sizing: border-box;
		width: 320px;
		padding: var(--oo-space-6) var(--oo-space-3) var(--oo-space-5) var(--oo-space-6);
		overflow-y: auto;
	}
	header {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}
	h1 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-2xl);
		font-weight: 400;
	}
	ul {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-1);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li a {
		display: flex;
		flex-direction: column;
		justify-content: center;
		min-height: 44px;
		padding: var(--oo-space-2) var(--oo-space-3);
		border: 1px solid transparent;
		border-radius: var(--oo-radius-lg);
		color: var(--oo-fg-primary);
		text-decoration: none;
	}
	li a:hover {
		background-color: var(--oo-bg-hover);
	}
	li a[aria-current] {
		border-color: var(--oo-edge);
		background-color: var(--oo-bg-tint-1);
	}
	li a[aria-current] .oo-notes-name {
		font-weight: 600;
	}
	.oo-notes-name {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
	}
	.oo-notes-name > span:last-child,
	.oo-notes-words {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-notes-words {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-notes-unsaved {
		color: var(--oo-error);
		font-size: var(--oo-text-sm);
		font-weight: 600;
	}
	.oo-notes-alone {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: var(--oo-space-3);
		padding: var(--oo-space-5) var(--oo-space-4);
	}
	.oo-notes-alone p {
		margin: 0;
	}
	.oo-notes-page {
		flex: 1;
		min-width: 0;
		overflow-y: auto;
		overscroll-behavior: contain;
	}
	@media (max-width: 767.98px) {
		.oo-notes-side {
			flex: 1;
			width: auto;
			padding: var(--oo-space-4);
		}
	}
</style>
