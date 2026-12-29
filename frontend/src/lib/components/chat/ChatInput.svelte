<!--
  ChatInput.svelte -- where a message is written: one form.

  "+" takes any file: an image travels with the message as an image, any
  other file as a document of its own beside the words. Files also come by
  paste or by a drop anywhere on the window, through the same path; each is
  shown while it is read, and one that is refused says why. The four options,
  the armed pipeline and the context gauge sit under the text; Send becomes
  Stop while a reply streams.

  The textarea stays usable while a reply streams: the next message can be
  written meanwhile, and sending it waits for the reply's end (canSend).
  When the reply ends, focus comes back to the text if it was on Stop.

  Every edit is tracked through $lib/pasteRanges: what the user pasted or
  dropped, rather than typed, is sent as pasted ranges beside the text, and
  the server saves it as a document part of the turn.

  A message that starts with a command of an enabled plugin goes to that
  plugin: no model reads it, and the reply stands above the composer, out of
  the conversation. Typing "/" lists them. A command that was pasted is text.

  The message goes to `submit`, and the composer empties only once it was
  taken: nothing written is lost when a chat could not be started. On Home
  (`home`) the text is larger and no context is measured.

  What is typed and not sent stays with its chat, or with the page a chat is
  started from (lib/stores/chatDrafts.ts), and is there when the reader comes
  back; so are, while the tab stays open, the files put beside it.
-->
<script lang="ts">
	import { afterNavigate } from '$app/navigation';
	import { onDestroy, onMount, tick } from 'svelte';
	import Button from '$lib/ds/Button.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import ComposerOptions from './ComposerOptions.svelte';
	import CommandReply from '$lib/components/plugins/CommandReply.svelte';
	import ContextGauge from './ContextGauge.svelte';
	import PipelineChip from './PipelineChip.svelte';
	import {
		imageToBase64,
		isImageFile,
		uploadFile,
		validateFile,
		validateImageFile
	} from '$lib/api/files';
	import { runPluginCommand } from '$lib/api/plugins';
	import { parseApiError } from '$lib/api/errorHandler';
	import { looksLikeCommand, suggested, written, type PluginCommand } from '$lib/plugins/words';
	import { drafts, letFilesGo, setAside, startsAt, takeBack } from '$lib/stores/chatDrafts';
	import { activeConversationId } from '$lib/stores/conversations';
	import { toastError } from '$lib/stores/notifications';
	import { commandsKnown, pluginCommands, wantCommands } from '$lib/stores/plugins';
	import { isPhone } from '$lib/stores/ui';
	import type { AttachedFile, AttachedImage } from '$lib/types';
	import type { ComposedMessage } from '$lib/chat/composed';
	import { FOCUS_COMPOSER } from '$lib/nav/newChat';
	import { applyEdit, commandOf, editBetween, isTypedInput, normalize, sendable, typedCommand, type Range } from '$lib/pasteRanges';

	export let disabled: boolean = false;
	export let isStreaming: boolean = false;
	/** Home's composer, which starts a chat. */
	export let home: boolean = false;
	/** The page this composer starts a chat from, whose draft it keeps. */
	export let from: string = 'home';
	/** Takes the message; false keeps it here. */
	export let submit: (message: ComposedMessage) => Promise<boolean>;
	/** Stops the reply being written. */
	export let stop: () => void = () => {};
	/** Nothing can be sent for now; writing goes on. */
	export let waiting: boolean = false;
	/** What the empty field says, when the page has its own words for it. */
	export let prompt: string | undefined = undefined;
	/** A document the page puts in, once; it can be taken off as any other. */
	export let given: AttachedFile | null = null;
	let taken: AttachedFile | null = null;

	/** The most files one choice, paste or drop may bring. */
	const MAX_BATCH = 10;
	/** The most documents the server takes with one message. */
	const MAX_DOCUMENTS = 10;
	const MAX_HEIGHT = 208;

	let inputText = '';
	// What the user pasted or dropped in the text, the text as last tracked,
	// and the selection the next edit is made in.
	let pastedRanges: Range[] = [];
	let tracked = '';
	let selection: { start: number; end: number } | null = null;
	let textarea: HTMLTextAreaElement;
	let fileInput: HTMLInputElement;
	let actions: HTMLElement;

	let attachedImages: AttachedImage[] = [];
	let attachedFiles: AttachedFile[] = [];
	$: if (given !== taken) {
		taken = given;
		if (given) attachedFiles = [...attachedFiles, given];
	}
	/** The files being read, by name. */
	let reading: { id: number; name: string; image: boolean }[] = [];
	let nextId = 0;
	let gone = false;

	// /code starts the coding agent when typed; one the user pasted starts nothing.
	$: isCodeCommand = typedCommand(inputText, pastedRanges, '/code');
	// The plugin's command the message starts with, typed as /code is.
	$: command = commandOf(inputText, pastedRanges, $pluginCommands);
	$: choices = submitting || hasAttachments || pastedRanges.length > 0 ? [] : suggested(inputText, $pluginCommands);
	let answered: { command: string; plugin: string; text: string } | null = null;
	// A plugin's reply stays with the chat it was asked in.
	$: chat = home || !$activeConversationId ? null : String($activeConversationId);
	let answeredIn: string | null = null;
	$: if (answered && chat !== answeredIn) answered = null;

	// The place whose draft is on screen: changing it puts away what was typed there, and brings back this one's.
	$: place = home ? startsAt(from) : chat;
	let shown: string | null = null;
	let mounted = false;
	$: if (mounted && place !== shown) turnTo(place);

	function write(text: string, pasted: Range[]) {
		inputText = text;
		tracked = text;
		pastedRanges = normalize(pasted, text.length);
	}

	/** Holds what is typed as the draft of the place on screen. */
	function hold() {
		if (shown !== null) drafts.edit(shown, { text: inputText, pasted: pastedRanges });
	}

	/** Puts the files away with their place; a document the page put in comes back with the page. */
	function putAway() {
		if (shown === null) return clearAttachments();
		setAside(shown, { images: attachedImages, files: attachedFiles.filter((file) => file !== given) });
		attachedImages = [];
		attachedFiles = [];
	}

	async function turnTo(next: string | null) {
		putAway();
		reading = [];
		selection = null;
		shown = next;
		const here = next === null ? null : drafts.held(next);
		write(here?.text ?? '', here?.pasted ?? []);
		if (next !== null) {
			const back = takeBack(next);
			attachedImages = back.images;
			attachedFiles = given ? [...back.files, given] : back.files;
			const kept = here ?? (await drafts.open(next));
			// Another place is on screen, or words were typed while the server was asked: they stay.
			if (gone || shown !== next) return;
			if (kept && !inputText) write(kept.text, kept.pasted);
		}
		await tick();
		// An empty field keeps the height its style gives it.
		if (inputText) autoResize();
		else if (textarea) textarea.style.height = '';
	}

	$: hasAttachments = attachedImages.length + attachedFiles.length > 0;
	/** The message is with `submit`: neither changed nor sent twice meanwhile. */
	let submitting = false;
	$: canSend =
		(inputText.trim().length > 0 || attachedImages.length > 0) &&
		!disabled && !isStreaming && !waiting && !submitting && reading.length === 0;

	function autoResize() {
		if (!textarea) return;
		textarea.style.height = 'auto';
		textarea.style.height = `${Math.min(textarea.scrollHeight, MAX_HEIGHT)}px`;
	}

	// The selection an edit is made in, read before the edit; a change the
	// composer was not told of (the text set from elsewhere) is held pasted.
	function handleBeforeInput() {
		if (!textarea) return;
		if (textarea.value !== tracked) {
			pastedRanges = applyEdit(pastedRanges, { ...editBetween(tracked, textarea.value), pasted: true },
				textarea.value.length);
			tracked = textarea.value;
		}
		selection = { start: textarea.selectionStart, end: textarea.selectionEnd };
	}

	function trackEdit(event: Event) {
		const after = textarea ? textarea.value : inputText;
		const edit = editBetween(tracked, after, selection ?? undefined);
		pastedRanges = applyEdit(pastedRanges, { ...edit, pasted: !isTypedInput((event as InputEvent).inputType) },
			after.length);
		tracked = after;
		selection = null;
	}

	async function handleInput(event: Event) {
		trackEdit(event);
		hold();
		await tick();
		autoResize();
	}

	function handleKeydown(event: KeyboardEvent) {
		// Enter sends, with or without Ctrl or Cmd; Shift+Enter is a new line.
		// While an input method composes, Enter is its own.
		if (event.key !== 'Enter' || event.isComposing) return;
		if (event.shiftKey && !event.ctrlKey && !event.metaKey) return;
		event.preventDefault();
		handleSend();
	}

	function choose(one: PluginCommand) {
		write(written(one.usage), []);
		hold();
		textarea?.focus();
	}

	/** Gives the message to its plugin; it stays written when the plugin does not take it. */
	async function giveCommand() {
		if (!command) return;
		// In the plugin's own spelling, however it was typed.
		const text = command.command + inputText.trim().slice(command.command.length);
		const asked = chat;
		const at = shown;
		submitting = true;
		try {
			const reply = await runPluginCommand(text, asked);
			if (at !== null) drafts.edit(at, { text: '', pasted: [] });
			if (gone || at !== shown) return;
			answeredIn = asked;
			// A token given to a plugin is not shown again.
			answered = { command: text.startsWith('/gh auth ') ? '/gh auth' : text.split('\n')[0].slice(0, 80), ...reply };
			write('', []);
			await tick();
			autoResize();
		} catch (error) {
			if (!gone) toastError(parseApiError(error, 'running the command').message);
		} finally {
			submitting = false;
		}
		await tick();
		if (!gone) textarea?.focus();
	}

	async function handleSend() {
		if (!canSend) return;
		if (!command && pastedRanges.length === 0 && looksLikeCommand(inputText)) {
			submitting = true;
			const known = await commandsKnown();
			submitting = false;
			await tick();
			if (gone) return;
			if (!known) {
				toastError('The plugins\' commands could not be read. Nothing was sent: try again.');
				return;
			}
		}
		if (command && hasAttachments) {
			toastError(`${command.command} takes no file: remove it first`);
			return;
		}
		if (command) return giveCommand();
		const { text, pasted } = sendable(inputText, pastedRanges);
		const images = attachedImages.map((image) => image.base64_data);
		const documents = attachedFiles.map(({ filename, content }) => ({ filename, content }));
		const message: ComposedMessage = { text, images, pasted, documents };
		const at = shown;
		submitting = true;
		const taken = await submit(message);
		submitting = false;
		if (taken && at !== null) {
			drafts.edit(at, { text: '', pasted: [] });
			letFilesGo(at);
		}
		if (!taken || gone) return;
		if (at !== shown) return;
		inputText = '';
		tracked = '';
		pastedRanges = [];
		clearAttachments();
		if (textarea) textarea.style.height = 'auto';
	}

	// Stop leaves the page with the reply it stops: focus that was on it
	// goes to the text, not to the top of the page.
	let wasStreaming = false;
	$: if (wasStreaming !== isStreaming) {
		wasStreaming = isStreaming;
		if (!isStreaming && typeof document !== 'undefined' && actions?.contains(document.activeElement)) {
			void tick().then(() => textarea?.focus());
		}
	}

	// -- Attachments: one path for a choice, a paste and a drop. ----------------
	async function addFiles(files: File[]) {
		if (disabled || submitting || files.length === 0) return;
		if (files.length > MAX_BATCH) {
			toastError(`Too many files: ${files.length} (max ${MAX_BATCH} at once)`);
			return;
		}
		const documents =
			attachedFiles.length +
			reading.filter((entry) => !entry.image).length +
			files.filter((file) => !isImageFile(file)).length;
		if (documents > MAX_DOCUMENTS) {
			toastError(`A message carries at most ${MAX_DOCUMENTS} documents`);
			return;
		}
		await Promise.all(files.map(addFile));
	}

	async function addFile(file: File) {
		const image = isImageFile(file);
		const refusal = image ? validateImageFile(file) : validateFile(file);
		if (refusal) {
			toastError(`${file.name}: ${refusal}`);
			return;
		}
		const id = nextId++;
		reading = [...reading, { id, name: file.name, image }];
		// Taken off the list, or left with the page, while it was read: dropped.
		const wanted = () => !gone && reading.some((entry) => entry.id === id);
		try {
			if (image) {
				const base64 = await imageToBase64(file);
				if (!wanted()) return;
				attachedImages = [
					...attachedImages,
					{
						filename: file.name,
						base64_data: base64,
						mime_type: file.type || 'image/png',
						size_bytes: file.size,
						preview_url: URL.createObjectURL(file)
					}
				];
			} else {
				const { filename, content, size_bytes, extension } = await uploadFile(file);
				if (!wanted()) return;
				attachedFiles = [...attachedFiles, { filename, content, size_bytes, extension }];
			}
		} catch (error) {
			if (wanted()) toastError(`${file.name}: ${error instanceof Error ? error.message : 'it could not be read'}`);
		} finally {
			reading = reading.filter((entry) => entry.id !== id);
		}
	}

	function removeImage(index: number) {
		const url = attachedImages[index]?.preview_url;
		if (url) URL.revokeObjectURL(url);
		attachedImages = attachedImages.filter((_, i) => i !== index);
		textarea?.focus();
	}

	function removeFile(index: number) {
		attachedFiles = attachedFiles.filter((_, i) => i !== index);
		textarea?.focus();
	}

	function stopReading(id: number) {
		reading = reading.filter((entry) => entry.id !== id);
		textarea?.focus();
	}

	function clearAttachments() {
		for (const image of attachedImages) {
			if (image.preview_url) URL.revokeObjectURL(image.preview_url);
		}
		attachedImages = [];
		attachedFiles = [];
	}

	function handleChosen(event: Event) {
		const input = event.target as HTMLInputElement;
		const files = Array.from(input.files ?? []);
		// Cleared at once, so the same file can be chosen again.
		input.value = '';
		void addFiles(files);
	}

	function handlePaste(event: ClipboardEvent) {
		const data = event.clipboardData;
		if (!data) return;
		// A copy from a sheet or a document carries its text, its rich text and
		// a picture of it: the text is what is pasted. A file copied from a file
		// manager may carry its name as plain text: the file is what is pasted.
		if (data.types.includes('text/plain') && data.types.includes('text/html')) return;
		const files = Array.from(data.files);
		if (files.length === 0) return;
		event.preventDefault();
		void addFiles(files);
	}

	// A drop anywhere on the window; enters and leaves are counted, since
	// each child element crossed says one of each.
	let dragDepth = 0;
	$: dropping = dragDepth > 0;

	function carriesFiles(event: DragEvent): boolean {
		return !disabled && Array.from(event.dataTransfer?.types ?? []).includes('Files');
	}
	function handleDragEnter(event: DragEvent) {
		if (!carriesFiles(event)) return;
		event.preventDefault();
		dragDepth += 1;
	}
	function handleDragOver(event: DragEvent) {
		if (carriesFiles(event)) event.preventDefault();
	}
	function handleDragLeave(event: DragEvent) {
		if (carriesFiles(event)) dragDepth = Math.max(0, dragDepth - 1);
	}
	function handleDrop(event: DragEvent) {
		dragDepth = 0;
		// A panel that takes files of its own has already taken this one.
		if (!carriesFiles(event) || event.defaultPrevented) return;
		event.preventDefault();
		void addFiles(Array.from(event.dataTransfer?.files ?? []));
	}

	function formatSize(bytes: number): string {
		if (bytes < 1024) return `${bytes} B`;
		if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
		return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
	}

	// The send shortcut reaches the composer as a window event.
	const takeFocus = () => textarea?.focus();
	// Arriving on a page, the router gives focus back to its body: the text takes it after that.
	// On a phone, focus would open the keyboard over the conversation.
	afterNavigate(() => {
		if (!$isPhone) takeFocus();
	});
	onMount(() => {
		mounted = true;
		wantCommands();
		window.addEventListener(FOCUS_COMPOSER, takeFocus);
		window.addEventListener('opti-send-message', handleSend);
	});

	onDestroy(() => {
		gone = true;
		putAway();
		if (typeof window === 'undefined') return;
		window.removeEventListener('opti-send-message', handleSend);
		window.removeEventListener(FOCUS_COMPOSER, takeFocus);
	});
</script>

<svelte:window
	on:dragenter={handleDragEnter}
	on:dragover={handleDragOver}
	on:dragleave={handleDragLeave}
	on:drop={handleDrop}
/>

{#if dropping}
	<div class="oo-composer-drop" aria-hidden="true">
		<p>Drop files to attach them</p>
	</div>
{/if}

<input bind:this={fileInput} type="file" class="hidden" tabindex="-1" aria-hidden="true" multiple on:change={handleChosen} />

{#if answered}
	<CommandReply {...answered} on:close={() => { answered = null; textarea?.focus(); }} />
{/if}
{#if choices.length > 0}
	<ul class="oo-composer-commands" aria-label="Plugin commands">
		{#each choices as one (one.usage)}
			<li>
				<Button variant="ghost" size="sm" block on:click={() => choose(one)}><code>{one.usage}</code><span>{one.about}</span></Button>
			</li>
		{/each}
	</ul>
{/if}

<div class="oo-composer" data-home={home ? 'true' : undefined}>
	{#if hasAttachments || reading.length > 0}
		<ul class="oo-composer-attached" aria-label="Attached files">
			{#each attachedImages as image, index (image.preview_url)}
				<li class="oo-composer-image">
					<img src={image.preview_url} alt={image.filename} />
					<IconButton icon="x" size={$isPhone ? 'lg' : 'md'} label={`Remove ${image.filename}`} on:click={() => removeImage(index)} />
				</li>
			{/each}
			{#each attachedFiles as file, index}
				<li class="oo-composer-file">
					<Icon name="paperclip" size="sm" />
					<span class="oo-composer-filename">{file.filename}</span>
					<span class="oo-composer-size">{formatSize(file.size_bytes)}</span>
					<IconButton icon="x" size={$isPhone ? 'lg' : 'md'} label={`Remove ${file.filename}`} on:click={() => removeFile(index)} />
				</li>
			{/each}
			{#each reading as entry (entry.id)}
				<li class="oo-composer-file">
					<Icon name="paperclip" size="sm" />
					<span class="oo-composer-filename">{entry.name}</span>
					<span class="oo-composer-size">Reading</span>
					<IconButton icon="x" size={$isPhone ? 'lg' : 'md'} label={`Remove ${entry.name}`} on:click={() => stopReading(entry.id)} />
				</li>
			{/each}
		</ul>
	{/if}

	<PipelineChip />

	<textarea
		bind:this={textarea}
		bind:value={inputText}
		on:beforeinput={handleBeforeInput}
		on:input={handleInput}
		on:keydown={handleKeydown}
		on:paste={handlePaste}
		enterkeyhint="send"
		aria-label="Message"
		placeholder={attachedImages.length > 0 ? 'Ask about the image' : prompt ? prompt : home ? 'What would you like to do?' : 'Write a message'}
		{disabled}
		readonly={submitting}
		rows="1"
	/>

	<div class="oo-composer-row">
		<IconButton icon="plus" size={$isPhone ? 'lg' : 'md'} label="Attach files" {disabled} on:click={() => fileInput?.click()} />
		<ComposerOptions />
		<div class="oo-composer-end" bind:this={actions}>
			{#if isCodeCommand}<span class="oo-composer-command">Coding agent</span>{/if}
			{#if command && !hasAttachments}<span class="oo-composer-command">{command.plugin}</span>{/if}
			{#if !home}<ContextGauge />{/if}
			{#if isStreaming}
				<IconButton icon="stop-fill" size="lg" variant="primary" label="Stop the reply" on:click={() => stop()} />
			{:else}
				<IconButton icon="arrow-up" size="lg" variant="primary" label={home ? 'Start chat' : 'Send'} disabled={!canSend} on:click={handleSend} />
			{/if}
		</div>
	</div>
</div>

<style>
	.oo-composer-commands {
		max-height: 40vh;
		margin: 0 0 var(--oo-space-2);
		padding: var(--oo-space-1);
		overflow-y: auto;
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
		list-style: none;
	}
	.oo-composer-commands code {
		margin-inline-end: var(--oo-space-3);
	}
	.oo-composer-commands span {
		color: var(--oo-fg-secondary);
	}
	.oo-composer {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-2);
		padding: var(--oo-space-3);
		border: 1px solid var(--oo-bd-default);
		border-radius: 28px;
		background-color: var(--oo-bg-surface);
	}
	.oo-composer:focus-within {
		border-color: var(--oo-acc-mark);
	}
	.oo-composer textarea {
		width: 100%;
		max-height: 208px;
		padding: var(--oo-space-3) var(--oo-space-4) 0;
		border: 0;
		outline: none;
		resize: none;
		background-color: transparent;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-sans);
		font-size: 16px;
		line-height: 26px;
	}
	.oo-composer[data-home='true'] textarea {
		font-family: var(--oo-font-serif);
		font-size: 23px;
		line-height: 32px;
	}
	.oo-composer textarea::placeholder {
		color: var(--oo-fg-secondary);
		opacity: 1;
	}
	.oo-composer-row > :global(.oo-icon-btn) {
		align-self: center;
	}
	.oo-composer-row {
		display: flex;
		align-items: flex-end;
		gap: var(--oo-space-1);
		min-width: 0;
	}
	.oo-composer-end {
		display: flex;
		flex: none;
		align-items: center;
		gap: var(--oo-space-2);
		margin-inline-start: auto;
	}
	.oo-composer-command {
		color: var(--oo-acc-ink);
		font-size: var(--oo-text-sm);
		white-space: nowrap;
	}
	/* On a phone: what is attached, then the plus, the text and the send on one line, then the options on theirs. */
	@media (max-width: 767.98px) {
		.oo-composer {
			display: grid;
			grid-template-columns: auto minmax(0, 1fr) auto;
			align-items: end;
			gap: var(--oo-space-1) var(--oo-space-2);
			padding: var(--oo-space-2);
		}
		.oo-composer > :global(*) {
			grid-column: 1 / -1;
		}
		.oo-composer-row {
			display: contents;
		}
		.oo-composer textarea,
		.oo-composer[data-home='true'] textarea {
			grid-row: 3;
			grid-column: 2;
			padding: 9px 0;
			font-size: 17px;
			line-height: 26px;
		}
		.oo-composer textarea::placeholder {
			overflow: hidden;
			text-overflow: ellipsis;
			white-space: nowrap;
		}
		.oo-composer-row > :global(.oo-icon-btn) {
			grid-row: 3;
			grid-column: 1;
			align-self: end;
		}
		.oo-composer-end {
			grid-row: 3;
			grid-column: 3;
		}
		.oo-composer-row > :global(.oo-composer-options) {
			grid-row: 4;
			grid-column: 1 / -1;
		}
		/* The text keeps its width: the command is already read in it. */
		.oo-composer-command {
			position: absolute;
			width: 1px;
			height: 1px;
			overflow: hidden;
			clip-path: inset(50%);
		}
	}
	.oo-composer-attached {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-composer-image {
		position: relative;
	}
	.oo-composer-image img {
		width: 80px;
		height: 80px;
		object-fit: cover;
		border-radius: var(--oo-radius-lg);
	}
	.oo-composer-image :global(.oo-icon-btn) {
		position: absolute;
		top: 0;
		right: 0;
		background-color: var(--oo-bg-surface);
	}
	.oo-composer-file {
		display: inline-flex;
		align-items: center;
		gap: var(--oo-space-2);
		max-width: 100%;
		min-height: 36px;
		padding-inline: var(--oo-space-4) var(--oo-space-1);
		border: 1px solid var(--oo-edge);
		border-radius: var(--oo-radius-full);
		background-color: var(--oo-bg-elevated);
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
	}
	.oo-composer-filename {
		overflow: hidden;
		max-width: 14rem;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-composer-size {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-xs);
	}
	.oo-composer-drop {
		position: fixed;
		inset: 0;
		z-index: var(--oo-z-overlay);
		display: grid;
		place-items: center;
		background-color: color-mix(in srgb, var(--oo-bg-base) 85%, transparent);
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-lg);
		pointer-events: none;
	}
</style>
