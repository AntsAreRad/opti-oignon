<!--
  RunsPanel.svelte -- the pipelines that ran, newest first: where each reply
  is, and how each step ended. A run is kept with its reply, so deleting a
  chat takes its runs with it. The steps' texts are read in the chat.
-->
<script lang="ts">
	import { Button, EmptyState, InlineError, PanelHeader, TextButton } from '$lib/ds';
	import StepList from '$lib/components/chat/StepList.svelte';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import { listRuns } from '$lib/api/execPipelines';
	import { parseApiError } from '$lib/api/errorHandler';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { framesOf, spentBy } from '$lib/chat/keptRun';
	import { summaryText } from '$lib/chat/loaderWords';
	import { observe, start, summary } from '$lib/chat/progress';
	import { isStreaming } from '$lib/stores/chat';
	import { activeConversationId } from '$lib/stores/conversations';
	import { dispatchPanel } from '$lib/stores/panels';
	import type { PipelineRunInfo } from '$lib/types';

	let runs: PipelineRunInfo[] = [];
	let loading = true;
	let error = '';
	let open: number | null = null;

	async function load() {
		try {
			runs = await listRuns();
			error = '';
		} catch (failure) {
			error = parseApiError(failure, 'reading the runs').message;
		} finally {
			loading = false;
		}
	}

	// Read when the tab opens, and again when a reply ends.
	$: if (typeof window !== 'undefined' && !$isStreaming) void load();

	$: told = runs.map((run) => {
		const state = observe(start(0), { type: 'done', metadata: { steps: framesOf(run), duration_ms: spentBy(run) } }, 0);
		const said = summary(state);
		const words = said ? summaryText(said) : '';
		return {
			run,
			bed: state.runs[0] ?? null,
			// The name heads the row: the line under it says the rest.
			words: words.startsWith(`${run.name}, `) ? words.slice(run.name.length + 2) : words,
			when: whenOf({ updated_at: run.at }, new Date())
		};
	});
</script>

<div class="oo-runs">
	<PanelHeader title="Runs" level={3} description="Every reply a pipeline wrote, the last one first." />
	{#if loading}
		<p class="oo-runs-note" role="status">Reading the runs</p>
	{:else if error}
		<div class="oo-runs-note"><InlineError message={error} onRetry={load} /></div>
	{:else if runs.length === 0}
		<EmptyState title="No run yet" description="Use a pipeline, then send a message: its run is kept here." size="sm">
			<Button size="sm" on:click={() => dispatchPanel({ type: 'show', tab: 'pipelines' })}>Choose a pipeline</Button>
		</EmptyState>
	{/if}
	<ul>
		{#each told as { run, bed, words, when }, at (run.message_id)}
			<li>
				<a class="oo-runs-square" href="/chat/{encodeURIComponent(run.conversation_id)}" tabindex="-1" aria-hidden="true"
					><RowSquare half number={runs.length - at} id={run.conversation_id} /></a
				>
				<div class="oo-runs-body">
					<p class="oo-runs-name">{run.name}</p>
					<p class="oo-runs-where">
						{#if run.conversation_id === $activeConversationId}In this chat{:else}<a href="/chat/{encodeURIComponent(run.conversation_id)}"
								>{run.title || 'Untitled chat'}</a
							>{/if}{#if when}, {when}{/if}
					</p>
					<div class="oo-runs-more">
						<TextButton expanded={open === run.message_id} controls="oo-run-{run.message_id}" on:click={() => (open = open === run.message_id ? null : run.message_id)}
							>{words}</TextButton
						>
					</div>
					<div id="oo-run-{run.message_id}" hidden={open !== run.message_id}>
						{#if open === run.message_id && bed}<StepList run={bed} />{/if}
					</div>
				</div>
			</li>
		{/each}
	</ul>
</div>

<style>
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li {
		display: flex;
		align-items: stretch;
	}
	p {
		margin: 0;
	}
	.oo-runs-note {
		padding: var(--oo-space-4) var(--oo-space-5);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-runs-body {
		flex: 1;
		min-width: 0;
		padding: var(--oo-space-4);
	}
	.oo-runs-name {
		font-size: var(--oo-text-md);
		font-weight: 600;
	}
	.oo-runs-where {
		overflow-wrap: anywhere;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-runs-where a {
		color: var(--oo-acc-ink);
	}
	.oo-runs-more {
		margin-left: calc(-1 * var(--oo-space-3));
		color: var(--oo-fg-muted);
	}
</style>
