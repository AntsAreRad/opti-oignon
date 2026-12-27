<!--
  NoteEditor.svelte -- one note: its title, its words, its tags, and what is attached to it.

  What is typed is saved by itself (lib/stores/noteSaver.ts), and a line says where it stands; words the server did not
  take stay on screen, with what can be done of them. The parent mounts one editor a note, so nothing of one shows in another.
  The phone's permission is not part of the text: it is asked of the server and shown as the server answers.
-->
<script lang="ts">
	import { onDestroy, onMount, tick } from 'svelte';
	import { goto } from '$app/navigation';
	import Button from '$lib/ds/Button.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import TextButton from '$lib/ds/TextButton.svelte';
	import ToggleChip from '$lib/ds/ToggleChip.svelte';
	import Writing from '$lib/ds/Writing.svelte';
	import type { MenuItem } from '$lib/ds/types';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import Markdown from '$lib/components/chat/markdown/Markdown.svelte';
	import NoteActionPanel from './NoteActionPanel.svelte';
	import NotesDrawingCanvas from './NotesDrawingCanvas.svelte';
	import NotesMediaGallery from './NotesMediaGallery.svelte';
	import NotesVoiceCapture from './NotesVoiceCapture.svelte';
	import type { NoteRecord } from '$lib/api/notes';
	import type { NotePatch, NoteState } from '$lib/notes/saver';
	import { titleParts } from '$lib/chat/titleParts';
	import { editedOf } from '$lib/chat/chatsIndex';
	import { noteName, placeOf, tagsOf, tick as ticked } from '$lib/notes/words';
	import { style } from '$lib/stores/preferences';
	import { keepAsNew, letGo, saver, shownNotes, textOf } from '$lib/stores/noteSaver';
	import { noteStates, removeNote, toggleMobileAllowed } from '$lib/stores/notes';
	import { toastError, toastSuccess } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';

	export let note: NoteRecord;
	/** Its number among the notes, in the Sheet style. */
	export let number: number | null = null;

	const now = new Date();

	const SAID: Record<NoteState, string> = {
		saved: 'Saved',
		waiting: 'Saving',
		saving: 'Saving',
		failed: 'Not saved',
		changed: 'Changed elsewhere',
		gone: 'Deleted elsewhere'
	};

	let title = '';
	let body = '';
	let tags = '';
	let pinned = false;
	let area: Writing;

	/** Shows what was typed and not saved yet, else what the server holds. A field that says the same is left as it is
	 *  typed, a tag's last comma included. */
	function show(from: NoteRecord) {
		const now = { ...textOf(from), ...saver.held(from.id) };
		if (noteName(now.title) !== noteName(title)) title = now.title;
		if (now.body !== body) body = now.body;
		if (now.tags.join() !== tagsOf(tags).join()) tags = now.tags.join(', ');
		pinned = now.pinned;
	}
	// The note changed on the server (a write accepted, another device): shown, but for the fields typed in here.
	$: show(note);

	// On the sheet the title shows in two voices until it is typed in.
	$: [start, aside] = $style === 'sheet' && !$isPhone ? titleParts(title) : [title, ''];

	/** Read with its headings and its boxes, or written as text: a note with no words yet opens to be written. */
	let writing = false;
	$: if (!body.trim()) writing = true;
	let sheetOfWords: HTMLElement;

	/** A box ticks its task; anywhere else in the words opens them to be written, the caret where the pointer was. */
	async function touched(event: MouseEvent) {
		const target = event.target as Element;
		if (target.closest('a, button')) return;
		const box = target.closest('.oo-md-box');
		if (box) {
			const boxes = [...sheetOfWords.querySelectorAll('.oo-md-box')];
			const next = ticked(body, boxes.indexOf(box), boxes.length);
			if (next !== null) {
				body = next;
				writes();
				return;
			}
		}
		const chosen = window.getSelection();
		if (chosen && !chosen.isCollapsed) return;
		const words = chosen?.anchorNode?.textContent ?? '';
		const at = words ? body.indexOf(words) : -1;
		await write(at < 0 ? body.length : at + (chosen?.anchorOffset ?? 0));
	}

	async function write(at: number) {
		writing = true;
		await tick();
		await area.place(at);
	}

	const edited = (patch: NotePatch) => saver.edit(note.id, patch, note);
	const writes = () => edited({ body });

	$: state = $noteStates[note.id] ?? 'saved';
	$: said = SAID[state];

	/** What becomes of words the server will not take: a note of their own, over the other's, or dropped. */
	let settling = false;
	async function settle(act: () => Promise<unknown>) {
		settling = true;
		try {
			await act();
		} catch {
			toastError('That did not reach the server. Your words are still here.');
		} finally {
			settling = false;
		}
	}
	const asNew = () => settle(async () => goto(`/notes/${encodeURIComponent(await keepAsNew(note))}`));

	let from = 0;
	let to = 0;
	$: selection = body.slice(from, to);

	/** Puts an action's result in place of the words it was asked about. */
	async function insert(text: string, asked: string) {
		const at = placeOf(body, asked, from);
		if (at === null) {
			toastError('The passage has changed since: nothing was replaced. Add it at the end instead.');
			return;
		}
		const caret = at + text.length;
		body = body.slice(0, at) + text + body.slice(at + asked.length);
		writes();
		await area.place(caret);
	}

	function append(text: string) {
		body = body.trim() ? `${body}\n\n${text}` : text;
		writes();
	}

	let asking = false;
	let busy = false;
	let failure: string | null = null;
	$: items = [
		{ id: 'phone', label: note.mobile_allowed ? 'Stop sending to phones' : 'Allow on phones', icon: 'smartphone', disabled: busy },
		{ id: 'delete', label: 'Delete the note', icon: 'trash', danger: true }
	] as MenuItem[];

	async function choose(event: CustomEvent<string>) {
		if (event.detail === 'delete') {
			failure = null;
			asking = true;
			return;
		}
		busy = true;
		try {
			const kept = await toggleMobileAllowed(note);
			toastSuccess(kept.mobile_allowed ? 'This note goes to your phones' : 'This note stays off your phones');
		} catch {
			toastError('The phone setting was not changed');
		} finally {
			busy = false;
		}
	}

	async function remove() {
		busy = true;
		failure = null;
		const typed = saver.held(note.id);
		try {
			// Nothing typed is sent to a note that is going away, and what was already sent has landed.
			await saver.forget(note.id);
			await removeNote(note.id);
			asking = false;
			await goto('/notes', { replaceState: true });
		} catch {
			if (typed) edited(typed);
			show(note);
			failure = 'The note could not be deleted.';
		} finally {
			busy = false;
		}
	}

	onMount(() => shownNotes.add(note.id));
	onDestroy(() => {
		shownNotes.delete(note.id);
		void saver.flush(note.id);
	});
</script>

<article class="oo-note" aria-label={noteName(title)}>
	<div class="oo-note-bar">
		{#if $isPhone}<a class="oo-note-back" href="/notes">All notes</a>{/if}
		{#if $style === 'sheet' && !$isPhone}<span class="oo-note-when">{number === null ? '' : `${number}, `}{editedOf(note, now).toLowerCase()}</span>{/if}
		<span class="oo-note-state" data-state={state}>{said}</span>
		{#if state === 'failed'}
			<TextButton on:click={() => saver.flush(note.id)}>Try again</TextButton>
		{/if}
		<span class="oo-note-tools">
			{#if body.trim()}
				{#if !$isPhone}<Button variant="secondary" shape="pill" iconLeft="chat" href={`/?note=${encodeURIComponent(note.id)}`}>Ask about this note</Button>{/if}
				<Button variant="ghost" shape="pill" on:click={() => (writing ? (writing = false) : write(body.length))}>{writing ? 'Done' : 'Write'}</Button>
			{/if}
			<ToggleChip label="Pinned" icon="pin" bind:pressed={pinned} on:change={() => edited({ pinned })} />
			<Menu label="More actions on this note" icon="more" {items} on:select={choose} />
		</span>
	</div>

	<!-- Said aloud only when something is wrong: a save every pause would talk over the typing. -->
	<div role="status">
		{#if state === 'failed'}
			<p class="oo-note-trouble">What you typed did not reach the server. It is kept here and tried again.</p>
		{:else if state === 'changed'}
			<p class="oo-note-trouble">This note was changed elsewhere while you typed. Your words are kept here, not saved.</p>
		{:else if state === 'gone'}
			<p class="oo-note-trouble">This note was deleted elsewhere. Your words are kept here, not saved.</p>
		{/if}
	</div>
	{#if state === 'changed' || state === 'gone'}
		<div class="oo-note-choices">
			<Button variant="primary" shape="pill" disabled={settling} on:click={asNew}>Keep mine as a new note</Button>
			{#if state === 'changed'}
				<Button variant="secondary" shape="pill" disabled={settling} on:click={() => settle(() => saver.overwrite(note.id))}>Replace the other</Button>
			{/if}
			<Button variant="ghost" shape="pill" disabled={settling} on:click={() => settle(() => letGo(note.id))}>Drop mine</Button>
		</div>
	{/if}

	<div class="oo-note-title" data-voices={aside ? 'true' : undefined}>
		<Writing kind="title" label="Title" placeholder="Untitled note" maxlength={500} bind:value={title} on:input={() => edited({ title })} />
		{#if aside}<span class="oo-note-voices" aria-hidden="true">{start}<span class="oo-title-aside">{aside}</span></span>{/if}
	</div>
	{#if writing}
		<Writing
			label="Note"
			placeholder="Write here"
			bind:this={area}
			bind:value={body}
			on:input={writes}
			on:select={(event) => ({ from, to } = event.detail)}
		/>

		<NoteActionPanel {selection} onInsert={insert} onAppend={append} />
	{:else}
		<!-- The pointer's way in; Write, in the bar, is the keyboard's. -->
		<!-- svelte-ignore a11y-click-events-have-key-events a11y-no-static-element-interactions -->
		<div class="oo-note-words" bind:this={sheetOfWords} on:click={touched}><Markdown source={body} /></div>
	{/if}
	<Input label="Tags" hint="Separated by commas" iconLeft="tag" bind:value={tags} on:input={() => edited({ tags: tagsOf(tags) })} />

	<section class="oo-note-media" aria-label="Attached to this note">
		<NotesVoiceCapture noteId={note.id} />
		<NotesMediaGallery noteId={note.id} />
		<NotesDrawingCanvas noteId={note.id} />
	</section>
</article>

<ConfirmDialog
	open={asking}
	title="Delete this note?"
	message={`"${noteName(title)}" and what is attached to it. This cannot be undone.`}
	confirmLabel="Delete"
	cancelLabel="Keep it"
	danger
	{busy}
	error={failure}
	onConfirm={remove}
	onCancel={() => (asking = false)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	.oo-note {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		box-sizing: border-box;
		width: 100%;
		max-width: 760px;
		margin: 0 auto;
		padding: var(--oo-space-5) var(--oo-space-6) var(--oo-space-8);
	}
	.oo-note-bar {
		display: flex;
		align-items: center;
		gap: var(--oo-space-3);
		min-height: 44px;
	}
	.oo-note-back {
		display: inline-flex;
		align-items: center;
		min-height: 44px;
		color: var(--oo-acc-ink);
		font-weight: 500;
		text-decoration: none;
	}
	.oo-note-state {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-note-state:is([data-state='failed'], [data-state='changed'], [data-state='gone']) {
		color: var(--oo-error);
		font-weight: 600;
	}
	.oo-note-when {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-note-title {
		position: relative;
	}
	.oo-note-voices {
		position: absolute;
		inset: 0;
		overflow: hidden;
		color: var(--oo-fg-primary);
		text-overflow: ellipsis;
		white-space: nowrap;
		pointer-events: none;
	}
	.oo-note-title:focus-within > .oo-note-voices {
		display: none;
	}
	.oo-note-title[data-voices]:not(:focus-within) > :global(.oo-writing) {
		color: transparent;
	}
	@media (forced-colors: active) {
		.oo-note-voices {
			display: none;
		}
	}
	.oo-note-words {
		padding: var(--oo-space-1) var(--oo-space-2);
		color: var(--oo-fg-primary);
		font-size: 17px;
		cursor: text;
	}
	.oo-note-words :global(.oo-md-box) {
		cursor: pointer;
	}
	.oo-note-trouble {
		margin: 0;
		color: var(--oo-fg-primary);
	}
	.oo-note-choices {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
	.oo-note-tools {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		margin-inline-start: auto;
	}
	.oo-note-media {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
	}
	@media (max-width: 767.98px) {
		.oo-note {
			padding: var(--oo-space-2) var(--oo-space-4) var(--oo-space-6);
		}
	}
</style>
