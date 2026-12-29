<!--
  ColourWheel.svelte (lib/ds) -- a hue and a strength picked on a disc: the
  hue goes around, the strength from the middle out, and the disc shows them
  at the `brightness` given. It is dragged, or moved by the arrows: left and
  right turn the hue, up and down change the strength. It says both, and
  sends what was picked (`pick`); it keeps nothing.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import { placed } from '$lib/placed';

	export let label: string;
	/** 0 to 360. */
	export let hue: number;
	/** 0 to 1. */
	export let strength: number;
	/** 0 to 1. */
	export let brightness: number;
	/** The colour under the hand, as the page writes it. */
	export let colour: string;

	const SIDE = 208;
	const dispatch = createEventDispatcher<{ pick: { hue: number; strength: number } }>();
	let disc: HTMLCanvasElement | undefined;
	let held = false;

	// A dark colour is still found on a disc that can be read.
	$: lit = Math.max(0.45, brightness);
	$: if (disc) paint(disc, lit);

	function paint(on: HTMLCanvasElement, bright: number) {
		const pen = on.getContext('2d');
		if (!pen) return;
		const image = pen.createImageData(SIDE, SIDE);
		const half = SIDE / 2;
		for (let y = 0; y < SIDE; y += 1) {
			for (let x = 0; x < SIDE; x += 1) {
				const [dx, dy] = [x + 0.5 - half, y + 0.5 - half];
				const far = Math.hypot(dx, dy);
				if (far > half) continue;
				const turn = ((Math.atan2(dy, dx) / Math.PI) * 3 + 6) % 6;
				const full = Math.min(1, far / (half - 1));
				const at = (y * SIDE + x) * 4;
				[5, 3, 1].forEach((n, i) => {
					const k = (n + turn) % 6;
					image.data[at + i] = 255 * bright * (1 - full * Math.max(0, Math.min(k, 4 - k, 1)));
				});
				image.data[at + 3] = 255 * Math.min(1, half - far);
			}
		}
		pen.putImageData(image, 0, 0);
	}

	function pick(event: PointerEvent) {
		const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
		const [dx, dy] = [event.clientX - box.left - box.width / 2, event.clientY - box.top - box.height / 2];
		dispatch('pick', {
			hue: ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360,
			strength: Math.min(1, Math.hypot(dx, dy) / (box.width / 2 - 1))
		});
	}

	function down(event: PointerEvent) {
		held = true;
		(event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
		pick(event);
	}

	function move(event: KeyboardEvent) {
		const step = { ArrowLeft: [-3, 0], ArrowRight: [3, 0], ArrowUp: [0, 0.03], ArrowDown: [0, -0.03] }[event.key];
		if (!step) return;
		event.preventDefault();
		dispatch('pick', { hue: (hue + step[0] + 360) % 360, strength: Math.min(1, Math.max(0, strength + step[1])) });
	}

	$: angle = (hue * Math.PI) / 180;
	$: hand = {
		left: `${50 + Math.cos(angle) * strength * 49.5}%`,
		top: `${50 + Math.sin(angle) * strength * 49.5}%`,
		'background-color': colour
	};
</script>

<div
	class="oo-wheel"
	role="slider"
	tabindex="0"
	aria-label={label}
	aria-valuemin={0}
	aria-valuemax={360}
	aria-valuenow={Math.round(hue)}
	aria-valuetext={`Hue ${Math.round(hue)}, strength ${Math.round(strength * 100)} percent`}
	on:pointerdown={down}
	on:pointermove={(event) => held && pick(event)}
	on:pointerup={() => (held = false)}
	on:pointercancel={() => (held = false)}
	on:keydown={move}
>
	<canvas bind:this={disc} width={SIDE} height={SIDE} aria-hidden="true"></canvas>
	<span class="oo-wheel-hand" aria-hidden="true" use:placed={hand}></span>
</div>

<style>
	.oo-wheel {
		position: relative;
		width: 208px;
		height: 208px;
		border-radius: var(--oo-radius-full);
		cursor: crosshair;
		touch-action: none;
	}
	.oo-wheel canvas {
		display: block;
		width: 100%;
		height: 100%;
	}
	.oo-wheel-hand {
		position: absolute;
		width: 20px;
		height: 20px;
		margin: -10px;
		border-radius: var(--oo-radius-full);
		border: 2px solid var(--oo-bg-base);
		box-sizing: border-box;
		outline: 2px solid var(--oo-fg-primary);
		pointer-events: none;
	}
</style>
