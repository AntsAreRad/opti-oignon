<!--
  Writing.svelte (lib/ds) -- a page to write on: a title's line, or a text as tall as its words, with no frame.

  For the one thing a page is about (a note), where a boxed field would read as a form; every other field is an Input.
  The label is not drawn but always said, the focus ring is the shared one, and the text never scrolls within itself.
  `select` gives the range chosen each time it may have moved, and `place()` puts the caret somewhere and focuses it.
-->
<script lang="ts">
	import { createEventDispatcher, tick } from 'svelte';

	export let value = '';
	/** What the field is, for a screen reader. Required. */
	export let label: string;
	export let kind: 'title' | 'text' = 'text';
	export let placeholder: string | undefined = undefined;
	export let maxlength: number | undefined = undefined;

	const dispatch = createEventDispatcher<{ input: string; select: { from: number; to: number } }>();
	let area: HTMLTextAreaElement | undefined;

	$: if (typeof label !== 'string' || label.trim() === '') throw new Error('Writing needs a label');

	function moved() {
		if (area) dispatch('select', { from: area.selectionStart, to: area.selectionEnd });
	}

	export async function place(at: number) {
		await tick();
		area?.focus();
		area?.setSelectionRange(at, at);
		moved();
	}
</script>

{#if kind === 'title'}
	<input class="oo-writing" data-kind="title" aria-label={label} {placeholder} {maxlength} bind:value on:input={() => dispatch('input', value)} />
{:else}
	<!-- The same words, unseen, under the field: they give it its height, at any width and in any face. -->
	<div class="oo-writing-words" data-words={`${value}\n`}>
		<textarea
			class="oo-writing"
			data-kind="text"
			aria-label={label}
			{placeholder}
			{maxlength}
			rows="8"
			bind:this={area}
			bind:value
			on:input={() => {
				dispatch('input', value);
				moved();
			}}
			on:select={moved}
			on:keyup={moved}
			on:pointerup={moved}
		></textarea>
	</div>
{/if}

<style>
	.oo-writing {
		box-sizing: border-box;
		width: 100%;
		padding: var(--oo-space-1) var(--oo-space-2);
		border: 0;
		border-radius: var(--oo-radius-md);
		background: transparent;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
	}
	.oo-writing[data-kind='title'] {
		min-height: 44px;
		font-size: var(--oo-text-2xl);
		line-height: var(--oo-leading-tight);
	}
	.oo-writing-words {
		display: grid;
	}
	.oo-writing-words > textarea,
	.oo-writing-words::after {
		box-sizing: border-box;
		grid-area: 1 / 1;
		min-width: 0;
		min-height: 12rem;
		padding: var(--oo-space-1) var(--oo-space-2);
		overflow: hidden;
		overflow-wrap: break-word;
		font-family: var(--oo-font-serif);
		font-size: 17px;
		line-height: 27px;
		white-space: pre-wrap;
	}
	.oo-writing-words::after {
		visibility: hidden;
		content: attr(data-words);
	}
	.oo-writing-words > textarea {
		height: 100%;
		resize: none;
	}
	.oo-writing::placeholder {
		color: var(--oo-fg-secondary);
		opacity: 1;
	}
</style>
