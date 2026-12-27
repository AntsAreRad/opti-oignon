<script lang="ts">
	/**
	 * PictureButton.svelte (lib/ds) -- a drawing that acts: the picture in the
	 * slot is the whole button, with no ground and no frame of its own. Its
	 * label says what a press does, since the picture is decorative.
	 */
	import type { PopupKind } from './types';

	export let label: string;
	/** The kind of window a press opens, for assistive technology. */
	export let popup: PopupKind | undefined = undefined;
	export let disabled = false;
</script>

<button type="button" class="oo-picture-btn" aria-label={label} aria-haspopup={popup} title={label} {disabled} on:click
	><slot /></button
>

<style>
	.oo-picture-btn {
		padding: 0;
		border: 0;
		background: none;
		cursor: pointer;
		pointer-events: auto;
	}
	.oo-picture-btn:disabled {
		cursor: default;
	}
</style>
