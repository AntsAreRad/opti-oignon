<!--
  OwnSwatch.svelte -- the reader's own theme in small: its ground, and its
  three other colours as they are read on it. Before one is made, the four
  the first would start from.
-->
<script lang="ts">
	import { placed } from '$lib/placed';
	import { ownTheme } from '$lib/stores/preferences';
	import { STARTS, own, variablesOf } from '$lib/theme/own';

	$: made = own(($ownTheme ?? STARTS[4]).picked);
	$: colours = variablesOf(made);
</script>

<span class="oo-own-swatch" data-oo-theme={made.dark ? 'night' : 'day'} use:placed={colours} aria-hidden="true"
	><span class="accent"></span><span class="titles"></span><span class="heads"></span></span
>

<style>
	.oo-own-swatch {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 5px;
		box-sizing: border-box;
		width: 90px;
		max-width: 100%;
		height: 60px;
		margin-block: auto;
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-base);
		box-shadow: inset 0 0 0 1px var(--oo-fg-decorative);
	}
	.oo-own-swatch > span {
		width: 10px;
		height: 10px;
		border-radius: var(--oo-radius-full);
	}
	.accent {
		background-color: var(--oo-acc-mark);
	}
	.titles {
		background-color: var(--oo-own-titles);
	}
	.heads {
		background-color: var(--oo-own-heads);
	}
</style>
