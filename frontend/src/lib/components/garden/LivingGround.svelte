<!--
  The garden's own state laid over the plot's drawing: the earth darker where it
  is wet, the lawn brown where it sleeps, a puddle, snow, the ants and the birds that
  are there. Only open ground is touched (lib/garden/ground.ts); the drawing under it
  stays, and stays alone while the garden has not answered.
-->
<script lang="ts">
	import { HIGH, WIDE, antsOn, birdOn, grain, openGround, squareAt, turned, type GardenLife } from '$lib/garden/ground';
	import { placed } from '$lib/placed';

	export let life: GardenLife;
	export let source: string;
	export let night: boolean;
	export let scale: number;

	let canvas: HTMLCanvasElement;
	let drawn: { source: string; pixels: ImageData } | null = null;

	const hex = (pixels: Uint8ClampedArray, at: number) =>
		((pixels[at] << 16) | (pixels[at + 1] << 8) | pixels[at + 2]).toString(16).padStart(6, '0');

	/** The drawing's own pixels, read once a drawing. */
	async function read(from: string): Promise<void> {
		const image = new Image();
		image.src = from;
		try {
			await image.decode();
		} catch {
			return;
		}
		const held = document.createElement('canvas');
		held.width = WIDE;
		held.height = HIGH;
		const pen = held.getContext('2d', { willReadFrequently: true });
		if (!pen || from !== source) return;
		pen.drawImage(image, 0, 0);
		drawn = { source: from, pixels: pen.getImageData(0, 0, WIDE, HIGH) };
	}

	function paint(from: ImageData, now: GardenLife): void {
		const pen = canvas.getContext('2d');
		if (!pen) return;
		const out = pen.createImageData(WIDE, HIGH);
		const put = (x: number, y: number, colour: string) => {
			if (x < 0 || y < 0 || x >= WIDE || y >= HIGH) return;
			const value = parseInt(colour, 16);
			out.data.set([value >> 16, (value >> 8) & 255, value & 255, 255], (y * WIDE + x) * 4);
		};
		const back = now.picture.turned;
		const open = openGround(now.picture.open);
		for (let at = 0; at < open.length; at++) {
			if (open[at] === '.') continue;
			const [x, y] = [at % WIDE, Math.floor(at / WIDE)];
			const square = squareAt(x, y, back);
			if (square === null) continue;
			const was = hex(from.data, at * 4);
			const is = turned(open[at], was, square, grain(x, y), now, night);
			if (is !== was) put(x, y, is);
		}
		// Ants go under the trees and the stones, as the drawing has them.
		for (const [x, y, colour] of antsOn(now, night)) if (open[y * WIDE + x] !== '.') put(x, y, colour);
		now.birds.forEach(([, place, fed], who) => {
			if (place >= 0) birdOn(who, place, fed % 2 === 1, night, back).forEach(([x, y, colour]) => put(x, y, colour));
		});
		pen.putImageData(out, 0, 0);
	}

	$: void read(source);
	$: if (canvas && drawn && drawn.source === source) paint(drawn.pixels, life);
</script>

<canvas bind:this={canvas} width={WIDE} height={HIGH} use:placed={{ width: `${WIDE * scale}px`, height: `${HIGH * scale}px` }} aria-hidden="true"></canvas>

<style>
	canvas {
		position: absolute;
		inset: 0;
		image-rendering: pixelated;
		pointer-events: none;
	}
</style>
