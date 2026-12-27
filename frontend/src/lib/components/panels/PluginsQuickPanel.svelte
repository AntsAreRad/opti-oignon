<!--
  PluginsQuickPanel.svelte -- Automate's Plugins tab: each plugin with its
  switch, and the way to the Workshop's Extensions page.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, EmptyState, InlineError } from '$lib/ds';
	import PluginSwitch from '$lib/components/plugins/PluginSwitch.svelte';
	import { listPlugins } from '$lib/api/plugins';
	import { parseApiError } from '$lib/api/errorHandler';
	import type { PluginInfo } from '$lib/types';

	let plugins: PluginInfo[] = [];
	let blocked = '';
	let loading = true;
	let error = '';

	async function load() {
		try {
			({ plugins, blocked } = await listPlugins());
			error = '';
		} catch (failure) {
			error = parseApiError(failure, 'loading the plugins').message;
		} finally {
			loading = false;
		}
	}
	onMount(load);
</script>

<div class="oo-plugins-quick">
	{#if loading}
		<p role="status">Loading the plugins</p>
	{:else if error}
		<InlineError message={error} onRetry={load} />
	{:else if plugins.length === 0}
		<EmptyState title="No plugins installed" size="sm" />
	{:else}
		{#if blocked}<p role="status">No plugin can start on this machine now: the isolation each one runs in is missing. The extensions page says more.</p>{/if}
		<ul>
			{#each plugins as plugin (plugin.name)}
				<li><PluginSwitch {plugin} on:changed={load} /></li>
			{/each}
		</ul>
	{/if}
	<Button variant="secondary" href="/workshop/extensions" block>Open the extensions page</Button>
</div>

<style>
	.oo-plugins-quick {
		padding: var(--oo-space-4) var(--oo-space-5);
	}
	p {
		margin: 0 0 var(--oo-space-3);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	ul {
		margin: 0 0 var(--oo-space-4);
		padding: 0;
		list-style: none;
	}
	li {
		padding: var(--oo-space-3) 0;
		border-bottom: 1px solid var(--oo-bd-subtle);
	}
</style>
