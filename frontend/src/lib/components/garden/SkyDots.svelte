<!-- The sky behind the garden's page, in dots (lib/garden/sky.ts). -->
<script lang="ts">
	import { skyDots, type Sky } from '$lib/garden/sky';
	import { placed } from '$lib/placed';

	export let sky: Sky;
	/** The page's width, and the screen pixels of one dot. */
	export let width: number;
	export let scale: number;

	let canvas: HTMLCanvasElement;
	$: wide = Math.max(1, Math.ceil(width / scale));
	$: tall = Math.ceil((sky.side * 1.1) / scale);

	function paint(drawn: Sky, across: number, down: number, dot: number): void {
		// Set here and not in the markup: a canvas is wiped when its size is set.
		canvas.width = across;
		canvas.height = down;
		const pen = canvas.getContext('2d');
		if (!pen) return;
		const out = pen.createImageData(across, down);
		skyDots(drawn, across, down, dot).forEach((held, at) => out.data.set([...drawn.ink, held], at * 4));
		pen.putImageData(out, 0, 0);
	}

	$: if (canvas) paint(sky, wide, tall, scale);
</script>

<canvas bind:this={canvas} class="oo-garden-sky" aria-hidden="true" use:placed={{ width: `${wide * scale}px`, height: `${tall * scale}px` }}
></canvas>

<style>
	canvas {
		position: absolute;
		top: 0;
		left: 0;
		image-rendering: pixelated;
		pointer-events: none;
	}
</style>
