<!--
  ContextGauge.svelte -- how full the conversation's context is, once on the
  screen: a small ring in the composer, whose button opens the Inspector on
  its Context tab. Nothing is drawn until the server has counted.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import { contextHealth } from '$lib/stores/contextHealth';
	import { dispatchPanel } from '$lib/stores/panels';

	const AROUND = 2 * Math.PI * 7;

	$: now = $contextHealth.data?.current_conversation;
	$: room = now?.model_context_window ?? 0;
	$: percent = room > 0 ? Math.min(100, Math.round(((now?.estimated_tokens ?? 0) / room) * 100)) : null;
	$: level = percent === null ? undefined : percent > 90 ? 'full' : percent > 70 ? 'high' : 'fine';
</script>

{#if percent !== null}
	<Button variant="ghost" shape="pill" size="sm" on:click={() => dispatchPanel({ type: 'show', tab: 'context' })}>
		<span class="oo-gauge-row"><svg class="oo-gauge" data-level={level} viewBox="0 0 18 18" aria-hidden="true">
			<circle class="oo-gauge-track" cx="9" cy="9" r="7" />
			<circle
				class="oo-gauge-fill"
				cx="9"
				cy="9"
				r="7"
				stroke-dasharray={`${(percent / 100) * AROUND} ${AROUND}`}
				transform="rotate(-90 9 9)"
			/>
		</svg>
		<span class="sr-only">Context used: </span><span class="oo-gauge-text">{percent}%</span></span>
	</Button>
{/if}

<style>
	.oo-gauge-row {
		display: inline-flex;
		align-items: center;
		gap: var(--oo-space-2);
	}
	.oo-gauge {
		width: 18px;
		height: 18px;
		fill: none;
		stroke-width: 2.5;
	}
	.oo-gauge-track {
		stroke: color-mix(in srgb, var(--oo-fg-primary) 18%, transparent);
	}
	.oo-gauge-fill {
		stroke: var(--oo-acc-mark);
	}
	.oo-gauge[data-level='high'] .oo-gauge-fill {
		stroke: var(--oo-warning);
	}
	.oo-gauge[data-level='full'] .oo-gauge-fill {
		stroke: var(--oo-error);
	}
	.oo-gauge-text {
		font-size: var(--oo-text-sm);
		font-variant-numeric: tabular-nums;
	}
</style>
