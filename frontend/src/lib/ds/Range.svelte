<!--
  Range.svelte (lib/ds) -- a slider over whole steps. The label is not drawn
  but always said, and so is what the value means (`said`).
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';

	export let value: number;
	export let min = 0;
	export let max: number;
	export let label: string;
	export let said: string | undefined = undefined;

	const dispatch = createEventDispatcher<{ input: number }>();
</script>

<input class="oo-range" type="range" {min} {max} {value} aria-label={label} aria-valuetext={said}
	on:input={(event) => dispatch('input', Number(event.currentTarget.value))} />

<style>
	.oo-range {
		flex: 1;
		min-width: 0;
		accent-color: var(--oo-acc-ink);
		cursor: pointer;
	}
	@media (pointer: coarse) {
		.oo-range {
			min-height: 44px;
		}
	}
</style>
