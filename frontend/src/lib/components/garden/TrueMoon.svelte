<!-- The moon as it is tonight, where the night's sky has one (lib/garden/moon.ts). -->
<script lang="ts">
	import { MOON, moonOn } from '$lib/garden/moon';
	import { placed } from '$lib/placed';

	export let phase: string;
	export let lit: number;
	/** Screen pixels for one of its dots, and where it hangs, in screen pixels: from the top, and from the left or the right. */
	export let scale: number;
	export let top: number;
	export let left: number | null = null;
	export let right: number | null = null;

	let canvas: HTMLCanvasElement;

	function paint(named: string, share: number): void {
		const pen = canvas.getContext('2d');
		if (!pen) return;
		const out = pen.createImageData(MOON.wide, MOON.wide);
		for (const [x, y, colour] of moonOn(named, share)) {
			const value = parseInt(colour, 16);
			out.data.set([value >> 16, (value >> 8) & 255, value & 255, 255], (y * MOON.wide + x) * 4);
		}
		pen.putImageData(out, 0, 0);
	}

	$: if (canvas) paint(phase, lit);
</script>

<canvas
	bind:this={canvas}
	width={MOON.wide}
	height={MOON.wide}
	use:placed={{
		top: `${top}px`,
		left: left === null ? 'auto' : `${left}px`,
		right: right === null ? 'auto' : `${right}px`,
		width: `${MOON.wide * scale}px`,
		height: `${MOON.wide * scale}px`
	}}
	aria-hidden="true"
></canvas>

<style>
	canvas {
		position: absolute;
		image-rendering: pixelated;
		pointer-events: none;
	}
</style>
