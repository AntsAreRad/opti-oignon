<!--
  Automate.svelte -- what acts beside the conversation: the pipelines a
  message can go through, their runs, an agent run, the sandbox and the
  plugins. One tab is mounted at a time.
-->
<script lang="ts">
	import Tabs from '$lib/ds/Tabs.svelte';
	import Margin from '$lib/components/sheet/Margin.svelte';
	import { GARDEN } from '$lib/garden/homeSheet';
	import { atFoot } from '$lib/garden/margin';
	import { seasonOf } from '$lib/garden/specimens';
	import AgentPanel from '$lib/components/panels/AgentPanel.svelte';
	import ExecPipelinePanel from '$lib/components/panels/ExecPipelinePanel.svelte';
	import PluginsQuickPanel from '$lib/components/panels/PluginsQuickPanel.svelte';
	import RunsPanel from '$lib/components/panels/RunsPanel.svelte';
	import SandboxPanel from '$lib/components/panels/SandboxPanel.svelte';
	import type { AutomateTab } from '$lib/chat/panelState';
	import { dispatchPanel, panels } from '$lib/stores/panels';
	import { isPhone } from '$lib/stores/ui';

	const foot = atFoot(GARDEN[seasonOf(new Date())].extras);
	const TABS: { id: AutomateTab; label: string }[] = [
		{ id: 'pipelines', label: 'Pipelines' },
		{ id: 'runs', label: 'Runs' },
		{ id: 'agent', label: 'Agent' },
		{ id: 'sandbox', label: 'Sandbox' },
		{ id: 'plugins', label: 'Plugins' }
	];

	$: tab = $panels.automate;
</script>

<Tabs
	tabs={TABS}
	value={tab}
	size="sm"
	on:change={(event) => dispatchPanel({ type: 'show', tab: TABS.find((entry) => entry.id === event.detail)?.id ?? tab })}
>
	{#if tab === 'pipelines'}
		<ExecPipelinePanel />
	{:else if tab === 'runs'}
		<RunsPanel />
	{:else if tab === 'agent'}
		<AgentPanel />
	{:else if tab === 'sandbox'}
		<SandboxPanel />
	{:else if tab === 'plugins'}
		<PluginsQuickPanel />
	{/if}
	{#if !$isPhone}<Margin cols={3} extras={foot} />{/if}
</Tabs>
