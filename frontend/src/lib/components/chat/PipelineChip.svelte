<!--
  PipelineChip.svelte -- the pipeline every message runs through while one is
  armed. It is armed in Automate, which may be closed, so the composer names
  it here, with the control that disarms it.
-->
<script lang="ts">
	import IconButton from '$lib/ds/IconButton.svelte';
	import { listExecPipelines } from '$lib/api/execPipelines';
	import { selectedExecPipeline } from '$lib/stores/chatOptions';

	/** The pipeline's name, when it is known; looked up by its id otherwise. */
	export let name: string | null = null;

	let names: Record<string, string> = {};
	let asked: string | null = null;

	$: if (typeof window !== 'undefined' && $selectedExecPipeline && !name && asked !== $selectedExecPipeline) {
		void lookUp($selectedExecPipeline);
	}

	async function lookUp(id: string) {
		asked = id;
		try {
			names = Object.fromEntries((await listExecPipelines()).map((pipeline) => [pipeline.id, pipeline.name]));
		} catch {
			// The id names it until the list can be read.
		}
	}
</script>

{#if $selectedExecPipeline}
	<span class="oo-pipeline-chip">
		<span>Pipeline: {name ?? names[$selectedExecPipeline] ?? $selectedExecPipeline}</span>
		<IconButton icon="x" label="Stop using this pipeline" on:click={() => selectedExecPipeline.set(null)} />
	</span>
{/if}

<style>
	.oo-pipeline-chip {
		display: inline-flex;
		align-items: center;
		gap: var(--oo-space-1);
		align-self: flex-start;
		max-width: 100%;
		padding-inline-start: var(--oo-space-4);
		border: 1px solid var(--oo-edge);
		border-radius: var(--oo-radius-full);
		background-color: var(--oo-bg-tint-1);
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
	}
</style>
