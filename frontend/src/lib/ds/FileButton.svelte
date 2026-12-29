<!--
  FileButton.svelte (lib/ds) -- a button that asks for one file of this
  computer and hands it over (`pick`). The browser's own file field is out
  of sight and out of the Tab order; the button is what is pressed.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import Button from './Button.svelte';
	import type { ButtonVariant, IconName, Size } from './types';

	/** The kinds of file offered, as the browser's field takes them. */
	export let accept: string | undefined = undefined;
	export let variant: ButtonVariant = 'secondary';
	export let size: Size = 'md';
	export let iconLeft: IconName | undefined = undefined;

	const dispatch = createEventDispatcher<{ pick: File }>();
	let field: HTMLInputElement;

	function picked() {
		const file = field.files?.[0];
		// Emptied, so the same file can be asked for again.
		field.value = '';
		if (file) dispatch('pick', file);
	}
</script>

<input bind:this={field} type="file" {accept} hidden tabindex="-1" aria-hidden="true" on:change={picked} />
<Button {variant} {size} {iconLeft} on:click={() => field.click()}><slot /></Button>
