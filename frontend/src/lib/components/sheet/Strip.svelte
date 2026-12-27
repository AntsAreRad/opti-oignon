<!--
  Strip.svelte -- one strip of the garden's moving drawings, played. The
  sheet is one image behind a window of one cell; a motion slides it a whole
  cell at a time with CSS steps(): no script timer, no animation frame. A
  lead plays once, then the loop. Under reduced motion the loop's first frame
  is held. Decorative: the words beside it say the state.
-->
<script lang="ts">
	import { dress } from '$lib/garden/dress';
	import { SHEETS, type Played } from '$lib/garden/strips';
	import { darkMode } from '$lib/stores/ui';

	export let played: Played;
	export let scale: 1 | 2 = 2;
	/** False holds the loop's first frame. */
	export let moving = true;

	// The image is made again only for another strip. An object as the key
	// counts as new at every update, and each word received would start the
	// drawing over.
	$: drawing = JSON.stringify(played);
	$: sheet = SHEETS[played.sheet];
	$: w = sheet.w * scale;
	$: h = sheet.h * scale;
	$: rows = Object.keys(sheet.rows).length;
	$: lead = moving ? played.lead : null;
	$: leadMs = lead ? (lead.to - lead.from) * lead.ms : 0;
	$: loops = moving && played.loop > 1;
	$: motion = [
		lead ? `oo-strip-lead ${leadMs}ms steps(${lead.to - lead.from})` : '',
		loops ? `oo-strip-loop ${played.loop * played.ms}ms steps(${played.loop}) ${leadMs}ms infinite` : ''
	]
		.filter(Boolean)
		.join(', ');
	$: vars = {
		'--x0': `${-played.from * w}px`,
		'--x1': `${-(played.from + played.loop) * w}px`,
		'--y': `${-played.row * h}px`,
		...(lead ? { '--lx0': `${-lead.from * w}px`, '--lx1': `${-lead.to * w}px`, '--ly': `${-lead.row * h}px` } : {})
	};
</script>

<span class="oo-strip" use:dress={{ width: `${w}px`, height: `${h}px` }} aria-hidden="true">
	{#key drawing}
		<img
			class="oo-strip-sheet"
			src="/strips/{$darkMode ? 'night' : 'day'}/{played.sheet}.png"
			width={sheet.cols * w}
			height={rows * h}
			alt=""
			draggable="false"
			use:dress={{ ...vars, animation: motion || 'none' }}
		/>
	{/key}
</span>

<style>
	.oo-strip {
		display: block;
		flex: none;
		overflow: hidden;
	}
	.oo-strip-sheet {
		display: block;
		max-width: none;
		image-rendering: pixelated;
		transform: translate(var(--x0), var(--y));
	}
	@keyframes -global-oo-strip-loop {
		from {
			transform: translate(var(--x0), var(--y));
		}
		to {
			transform: translate(var(--x1), var(--y));
		}
	}
	@keyframes -global-oo-strip-lead {
		from {
			transform: translate(var(--lx0), var(--ly));
		}
		to {
			transform: translate(var(--lx1), var(--ly));
		}
	}
	:global(html.oo-reduce-motion) .oo-strip-sheet {
		animation: none !important;
	}
	@media (prefers-reduced-motion: reduce) {
		:global(html:not(.oo-motion-full)) .oo-strip-sheet {
			animation: none !important;
		}
	}
</style>
