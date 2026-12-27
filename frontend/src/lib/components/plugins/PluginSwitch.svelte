<!--
  PluginSwitch.svelte -- turns one plugin on or off, and says why when it does not start. The switch shows what the
  server answered, never what was asked.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import { InlineError, Switch } from '$lib/ds';
	import { asksMore, whenItActs } from '$lib/plugins/words';
	import { switchPlugin } from '$lib/stores/plugins';
	import type { PluginInfo } from '$lib/types';

	export let plugin: PluginInfo;

	const dispatch = createEventDispatcher<{ changed: void }>();
	let busy = false;
	let failure: { said: string; detail: string } | null = null;
	let checked = false;

	$: checked = plugin.state === 'enabled';

	async function change() {
		busy = true;
		failure = await switchPlugin(plugin);
		busy = false;
		if (failure) checked = plugin.state === 'enabled';
		else dispatch('changed');
	}
</script>

<Switch bind:checked size="sm" label={plugin.name} description={whenItActs(plugin)} disabled={busy} on:change={change} />
{#if busy}<p class="oo-plugin-busy" role="status">{plugin.state === 'enabled' ? 'Stopping' : 'Starting'}</p>{/if}
{#if !busy && plugin.asks_more?.length}<p class="oo-plugin-busy">{asksMore(plugin.asks_more)}</p>{/if}
<InlineError message={failure?.said} />
{#if failure?.detail}
	<details class="oo-plugin-detail">
		<summary>What the machine says</summary>
		<p>{failure.detail}</p>
	</details>
{/if}

<style>
	.oo-plugin-busy,
	.oo-plugin-detail {
		margin: var(--oo-space-1) 0 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-plugin-detail summary {
		width: fit-content;
		cursor: pointer;
	}
	.oo-plugin-detail p {
		margin: var(--oo-space-1) 0 0;
		overflow-wrap: anywhere;
	}
</style>
