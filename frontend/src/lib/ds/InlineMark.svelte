<!--
  InlineMark.svelte (lib/ds) -- a short word set in a line of text that opens what stands behind the words before it.

  It keeps the line's height: on a phone its target spreads around it instead of parting the lines. Its label says
  whole, for a screen reader, what the word marks; `alert` draws it in the stop ink.
-->
<script lang="ts">
	/** What it opens, with the words it is about. Required. */
	export let label: string;
	export let title: string | undefined = undefined;
	export let expanded = false;
	export let alert = false;

	$: if (typeof label !== 'string' || label.trim() === '') throw new Error('InlineMark needs a label');
</script>

<button type="button" class="oo-inline-mark" data-alert={alert || undefined} {title} aria-expanded={expanded} aria-label={label} on:click
	><slot /></button
>

<style>
	.oo-inline-mark {
		position: relative;
		min-height: 0;
		padding: 0 4px;
		border: 0;
		border-radius: var(--oo-radius-sm);
		background: none;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-xs);
		text-decoration: underline;
		text-decoration-style: dotted;
		text-underline-offset: 3px;
		cursor: pointer;
	}
	.oo-inline-mark[data-alert] {
		color: var(--oo-fg-stop);
	}
	.oo-inline-mark::before {
		position: absolute;
		inset: -10px -2px;
		content: '';
	}
	.oo-inline-mark:hover {
		background-color: var(--oo-bg-hover);
	}
</style>
