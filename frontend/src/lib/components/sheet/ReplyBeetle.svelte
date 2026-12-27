<!--
  ReplyBeetle.svelte -- the dung beetle that rolls its ball under a plain
  reply while its words come. It walks backwards as the real one does, head
  down, its hind legs on the ball, and goes no farther than the ball rolls. It
  takes over from the onion of the waiting line, so one of the two is seen at
  a time; a run of several steps has its own drawing (RunBed) and no beetle.
  Decorative: the words say what is being done. Reduced motion holds it still.
-->
<script lang="ts">
	import Strip from './Strip.svelte';
	import { rolling, strip } from '$lib/garden/strips';
	import type { LoaderState } from '$lib/chat/progress';
	import { drawings, style } from '$lib/stores/preferences';

	/** The reply being written in this chat, or null. */
	export let loader: LoaderState | null = null;

	const ROLL = strip('beetle', 'roll');
</script>

{#if $style === 'sheet' && $drawings === 'all' && rolling(loader)}
	<div class="oo-beetle-lane" aria-hidden="true">
		<span class="oo-beetle"><Strip played={ROLL} /></span>
	</div>
{/if}

<style>
	.oo-beetle-lane {
		width: 384px;
		max-width: 100%;
		height: 38px;
		overflow: hidden;
	}
	/* Four turns of the ball, 80 px each, one a loop of the strip (12 frames of 130 ms). */
	.oo-beetle {
		display: block;
		width: 64px;
		animation: oo-beetle-roll 6240ms linear infinite;
	}
	@keyframes oo-beetle-roll {
		0% {
			opacity: 0;
			transform: translateX(0);
		}
		6%,
		94% {
			opacity: 1;
		}
		100% {
			opacity: 0;
			transform: translateX(320px);
		}
	}
	:global(html.oo-reduce-motion) .oo-beetle {
		animation: none;
	}
	@media (prefers-reduced-motion: reduce) {
		:global(html:not(.oo-motion-full)) .oo-beetle {
			animation: none;
		}
	}
</style>
