<!--
  RunBed.svelte -- a run on the sheet: one onion a step on one plain ground
  line, its number under it, and the componion that waters the step being
  worked on and walks to the next. No frame, no soil: the page is the ground. A plant shows what the reducer gave it
  (lib/chat/progress.ts), paced as the plain row is (lib/chat/pacing.ts): it
  grows on what the server says and never by the clock. Decorative: the list
  under it says every state in words, and it opens there whatever a click on a
  plant opens here.
-->
<script lang="ts">
	import Strip from './Strip.svelte';
	import { nextAt, schedule, shownAt } from '$lib/chat/pacing';
	import { WORDS, fill } from '$lib/chat/loaderWords';
	import { lookOf } from '$lib/chat/progress';
	import type { Run } from '$lib/chat/progress';
	import { dress } from '$lib/garden/dress';
	import { BED_MARGIN, SHEETS, bedOf, plant, strip, type Played } from '$lib/garden/strips';
	import { componionShown } from '$lib/stores/preferences';

	export let run: Run;
	export let now: number;
	/** Played; false: each plant's last look, still, and no one at work. */
	export let live = true;
	/** Whether anything may move now (the server answers, nothing holds it). */
	export let motion = true;
	export let current: number | null = null;
	/** The column the bed fits into, in CSS pixels. */
	export let column = 600;
	/** When the bed's drawing next changes by itself, or null (for the caller's clock). */
	export let next: number | null = null;

	/** The steps whose text a click shows, by index, and the one shown. */
	export let readable: readonly number[] = [];
	export let read: number | null = null;
	export let onRead: (index: number) => void = () => {};

	const OPEN = ['pending', 'running'];
	const WATER = strip('pepin', 'water');
	const WALK = strip('pepin', 'walk');
	const STAND = strip('pepin', 'stand');
	/** How far left of a plant the componion's cell starts, so the drops fall on it. */
	const REACH = SHEETS.pepin.w * 2 - 6;

	// A plant keeps its strip while it keeps its look, so its motion goes on.
	let kept: { look: string; played: Played | null }[] = [];
	let walking = false;
	let stood: number | null = null;

	$: open = run.steps.some((step) => OPEN.includes(step.state));
	$: ended = open
		? null
		: Math.max(run.since, ...run.steps.map((step) => (step.given.length > 0 ? step.given[step.given.length - 1].at : run.since)));
	$: plans = live ? run.steps.map((step) => schedule(step.given, run.since, ended)) : [];
	$: looks = run.steps.map((step, i) => (live ? (shownAt(plans[i], now) ?? 'skipped:soil') : lookOf(step)));
	$: kept = looks.map((look, i) => (kept[i]?.look === look ? kept[i] : { look, played: plant(look, kept[i]?.look ?? null) }));
	$: soonest = plans.map((plan) => nextAt(plan, now)).filter((at): at is number => at !== null);
	$: next = soonest.length > 0 ? Math.min(...soonest) : null;

	$: at = Math.max(0, run.steps.findIndex((step) => step.index === current));
	$: bed = bedOf(run.steps.length, at, column);
	$: inView = run.steps.map((step, i) => ({ step, i })).slice(bed.first, bed.first + bed.count);
	$: here = BED_MARGIN + (at - bed.first + 0.5) * bed.square - REACH;
	$: move(here);
	$: watering = looks[at]?.startsWith('running:') ?? false;

	function move(to: number): void {
		if (stood !== null && stood !== to && motion) walking = true;
		stood = to;
	}
</script>

<div class="oo-bed" aria-hidden="true" use:dress={{ width: `${BED_MARGIN + bed.count * bed.square}px` }}>
	{#each inView as { step, i } (step.index)}
		<!-- svelte-ignore a11y-click-events-have-key-events a11y-no-static-element-interactions -->
		<span
			class="oo-bed-square"
			data-current={step.index === current || step.index === read ? 'true' : undefined}
			data-readable={readable.includes(step.index) ? 'true' : undefined}
			use:dress={{ width: `${bed.square}px` }}
			on:click={() => readable.includes(step.index) && onRead(step.index)}
		>
			<span class="oo-bed-number" data-failed={looks[i].startsWith('failed:') ? 'true' : undefined}>{step.index + 1}</span>
			{#if kept[i]?.played}<span class="oo-bed-plant"><Strip played={kept[i].played} moving={live && motion} /></span>{/if}
		</span>
	{/each}
	{#if live && open && $componionShown}
		<span
			class="oo-bed-pepin"
			use:dress={{ transform: `translateX(${here}px)` }}
			on:transitionend|self={() => (walking = false)}
		>
			<Strip played={walking ? WALK : watering ? WATER : STAND} moving={motion} />
		</span>
	{/if}
	{#if bed.earlier > 0}<span class="oo-bed-more">{fill(WORDS.row_earlier, { n: bed.earlier })}</span>{/if}
	{#if bed.later > 0}<span class="oo-bed-more oo-bed-later">{fill(WORDS.row_later, { n: bed.later })}</span>{/if}
</div>

<style>
	/* The onion's cell is 128 px high and its ground row 36 px above its foot: the line runs there, the roots under it. */
	.oo-bed {
		position: relative;
		display: flex;
		max-width: 100%;
		height: 148px;
		overflow: hidden;
		padding-left: 60px;
	}
	.oo-bed::before {
		position: absolute;
		right: 0;
		bottom: 54px;
		left: 0;
		height: 2px;
		background-color: var(--oo-fg-decorative);
		content: '';
	}
	.oo-bed-square {
		position: relative;
		flex: none;
	}
	.oo-bed-square[data-readable] {
		cursor: pointer;
	}
	.oo-bed-number {
		position: absolute;
		right: 0;
		bottom: 0;
		left: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
		line-height: 1.2;
		text-align: center;
		font-variant-numeric: tabular-nums;
	}
	.oo-bed-square[data-readable]:hover .oo-bed-number {
		text-decoration: underline;
	}
	.oo-bed-square[data-current] .oo-bed-number {
		font-weight: 600;
		color: var(--oo-fg-primary);
	}
	.oo-bed-number[data-failed] {
		font-weight: 600;
		color: var(--oo-fg-stop);
	}
	.oo-bed-plant {
		position: absolute;
		bottom: 18px;
		left: 50%;
		transform: translateX(-50%);
	}
	.oo-bed-pepin {
		position: absolute;
		bottom: 44px;
		left: 0;
		z-index: 1;
		transition: transform 900ms linear;
	}
	.oo-bed-more {
		position: absolute;
		bottom: 0;
		left: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
		line-height: 1.2;
	}
	.oo-bed-later {
		right: 0;
		left: auto;
	}
	:global(html.oo-reduce-motion) .oo-bed-pepin {
		transition: none;
	}
	@media (prefers-reduced-motion: reduce) {
		:global(html:not(.oo-motion-full)) .oo-bed-pepin {
			transition: none;
		}
	}
</style>
