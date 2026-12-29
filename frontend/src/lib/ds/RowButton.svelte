<!--
  RowButton.svelte (lib/ds) -- a whole row of a list that acts: its words at
  one end, its aside at the other, both in the slot, with a hairline under it
  and a check at its end while it is pressed.
  Without `line` it is a pill on hover, for a tree's rows; `indent` is how far
  in it starts, in steps. It says whether it is pressed, open or the current
  one, each left out when it is not given.
-->
<script lang="ts">
	import { placed } from '$lib/placed';
	import Icon from './Icon.svelte';

	export let pressed: boolean | undefined = undefined;
	export let expanded: boolean | undefined = undefined;
	export let current = false;
	export let line = true;
	export let indent = 0;
</script>

<button
	type="button"
	class="oo-row-btn"
	data-line={line ? 'true' : undefined}
	aria-pressed={pressed}
	aria-expanded={expanded}
	aria-current={current ? 'true' : undefined}
	use:placed={indent > 0 ? { 'padding-inline-start': `calc(${indent} * var(--oo-space-5))` } : {}}
	on:click
	on:pointerenter
	on:pointerleave
	on:focus
	on:blur><slot />{#if pressed}<span class="oo-row-check" aria-hidden="true"><Icon name="check" size="sm" /></span>{/if}</button
>

<style>
	.oo-row-btn {
		position: relative;
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		width: 100%;
		min-height: var(--oo-control-sm);
		padding: 0 var(--oo-space-2);
		border: 0;
		border-radius: var(--oo-radius-full);
		background: none;
		color: var(--oo-fg-primary);
		cursor: pointer;
		font: inherit;
		font-size: var(--oo-text-sm);
		text-align: start;
	}
	.oo-row-btn[data-line] {
		align-items: baseline;
		justify-content: space-between;
		gap: var(--oo-space-3);
		padding: var(--oo-space-1) 0;
		border-radius: 0;
	}
	.oo-row-btn[data-line]::after {
		position: absolute;
		inset: auto 0 0;
		height: 1px;
		background-color: var(--oo-fg-decorative);
		content: '';
	}
	.oo-row-btn:hover {
		background-color: var(--oo-bg-hover);
	}
	.oo-row-btn[aria-current] {
		background-color: var(--oo-bg-hover);
		font-weight: 600;
	}
	.oo-row-check {
		display: inline-flex;
		align-self: center;
		color: var(--oo-acc-ink);
	}
	.oo-row-btn[data-line]:hover {
		background: none;
		color: var(--oo-acc-ink);
	}
	@media (pointer: coarse) {
		.oo-row-btn {
			min-height: 44px;
		}
	}
</style>
