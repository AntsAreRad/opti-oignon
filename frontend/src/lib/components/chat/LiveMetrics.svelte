<!--
  LiveMetrics.svelte -- what the machine is doing while a reply is written:
  the Inspector's Context tab holds it, and nothing opens it by itself.

  It asks the server only while it is on screen and a reply streams, and once
  more when the reply ends. A figure the server does not have is not drawn.
-->
<script lang="ts">
	import { onDestroy } from 'svelte';
	import { isStreaming } from '$lib/stores/chat';
	import { getLiveMetrics, type LiveMetricsSample } from '$lib/api/liveMetrics';

	const EVERY_MS = 1000;

	let sample: LiveMetricsSample | null = null;
	let timer: ReturnType<typeof setTimeout> | undefined;
	let gone = false;

	const gigabytes = (megabytes: number) => (megabytes / 1024).toFixed(1);

	$: figures = sample
		? ([
				['Speed', sample.tokens_per_second > 0 ? `${sample.tokens_per_second.toFixed(1)} tokens/s` : null],
				['Graphics card', sample.gpu_utilization_pct >= 0 ? `${Math.round(sample.gpu_utilization_pct)}%` : null],
				[
					'Card memory',
					sample.gpu_memory_total_mb > 0
						? `${gigabytes(sample.gpu_memory_used_mb)} of ${gigabytes(sample.gpu_memory_total_mb)} GB`
						: null
				],
				['Card temperature', sample.gpu_temperature_c > 0 ? `${Math.round(sample.gpu_temperature_c)}\u00a0\u00b0C` : null],
				[
					'System memory',
					sample.system_memory_total_mb > 0
						? `${gigabytes(sample.system_memory_used_mb)} of ${gigabytes(sample.system_memory_total_mb)} GB`
						: null
				]
			].filter(([, value]) => value !== null) as [string, string][])
		: [];

	async function read() {
		clearTimeout(timer);
		try {
			const next = await getLiveMetrics();
			if (!gone) sample = next;
		} catch {
			// A missed sample is skipped.
		}
		if (!gone && $isStreaming) timer = setTimeout(read, EVERY_MS);
	}

	$: if (typeof window !== 'undefined') {
		void $isStreaming;
		void read();
	}

	onDestroy(() => {
		gone = true;
		clearTimeout(timer);
	});
</script>

{#if figures.length > 0}
	<section class="oo-live">
		<h3>Machine</h3>
		<dl>
			{#each figures as [name, value] (name)}
				<div>
					<dt>{name}</dt>
					<dd>{value}</dd>
				</div>
			{/each}
		</dl>
	</section>
{/if}

<style>
	.oo-live {
		padding: var(--oo-space-4) var(--oo-space-5);
	}
	.oo-live h3 {
		margin: 0 0 var(--oo-space-2);
		font-size: var(--oo-text-base);
		font-weight: 600;
	}
	.oo-live dl {
		display: grid;
		gap: var(--oo-space-1);
		margin: 0;
		font-size: var(--oo-text-sm);
	}
	.oo-live dl > div {
		display: flex;
		justify-content: space-between;
		gap: var(--oo-space-4);
	}
	.oo-live dt {
		color: var(--oo-fg-secondary);
	}
	.oo-live dd {
		margin: 0;
		font-variant-numeric: tabular-nums;
	}
</style>
