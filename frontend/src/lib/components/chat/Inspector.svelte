<!--
  Inspector.svelte -- the conversation, looked at: what it made (artifacts,
  code), what is remembered, its context, its branches. One tab is mounted at
  a time.
-->
<script lang="ts">
	import Tabs from '$lib/ds/Tabs.svelte';
	import Margin from '$lib/components/sheet/Margin.svelte';
	import { GARDEN } from '$lib/garden/homeSheet';
	import { atFoot } from '$lib/garden/margin';
	import { seasonOf } from '$lib/garden/specimens';
	import ArtifactPanel from '$lib/components/panels/ArtifactPanel.svelte';
	import CodePanel from '$lib/components/panels/CodePanel.svelte';
	import MemoryPanel from '$lib/components/panels/MemoryPanel.svelte';
	import BranchExplorer from './BranchExplorer.svelte';
	import ContextPanel from './ContextPanel.svelte';
	import LiveMetrics from './LiveMetrics.svelte';
	import ProjectLinker from './ProjectLinker.svelte';
	import type { InspectorTab } from '$lib/chat/panelState';
	import { activeConversationId } from '$lib/stores/conversations';
	import { forkPoint } from '$lib/stores/forkPoint';
	import { dispatchPanel, panels } from '$lib/stores/panels';
	import { isPhone } from '$lib/stores/ui';
	import { workspaceBinding } from '$lib/stores/workspaceBinding';

	const foot = atFoot(GARDEN[seasonOf(new Date())].extras);
	const TABS: { id: InspectorTab; label: string }[] = [
		{ id: 'artifacts', label: 'Artifacts' },
		{ id: 'code', label: 'Code' },
		{ id: 'memory', label: 'Memory' },
		{ id: 'context', label: 'Context' },
		{ id: 'branches', label: 'Branches' }
	];

	$: tab = $panels.inspector;
</script>

<Tabs
	tabs={TABS}
	value={tab}
	size="sm"
	on:change={(event) => dispatchPanel({ type: 'show', tab: TABS.find((entry) => entry.id === event.detail)?.id ?? tab })}
>
	{#if tab === 'artifacts'}
		<ArtifactPanel />
	{:else if tab === 'code'}
		<CodePanel />
	{:else if tab === 'memory'}
		<MemoryPanel />
	{:else if tab === 'context'}
		<ContextPanel />
		<LiveMetrics />
		<div class="oo-inspector-links">
			<ProjectLinker />
			{#if $workspaceBinding.sessionId}
				<p>Sandbox workspace: {$workspaceBinding.sessionId}</p>
			{/if}
		</div>
	{:else if tab === 'branches' && $activeConversationId}
		<div class="oo-inspector-branches">
			<p>{$forkPoint === null ? 'Select a message in the conversation to branch from it.' : 'A new branch starts from the selected message.'}</p>
			{#key $activeConversationId}
				<BranchExplorer
					conversationId={String($activeConversationId)}
					currentMessageId={$forkPoint}
					on:switchBranch={() => forkPoint.set(null)}
					on:fork={() => forkPoint.set(null)}
				/>
			{/key}
		</div>
	{/if}
	{#if !$isPhone}<Margin cols={3} extras={foot} />{/if}
</Tabs>

<style>
	.oo-inspector-links,
	.oo-inspector-branches {
		padding: var(--oo-space-4) var(--oo-space-5);
	}
	.oo-inspector-links p,
	.oo-inspector-branches p {
		margin: 0 0 var(--oo-space-4);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		overflow-wrap: anywhere;
	}
</style>
