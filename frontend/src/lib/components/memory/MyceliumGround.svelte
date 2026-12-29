<!--
  MyceliumGround.svelte -- the index as a mycelium: a ground wider than the
  page, moved by hand, whose knots are the files and whose threads are their
  folders and their links (lib/mycelium/mycelium.ts).

  What arrives in the index while the page is open grows; what leaves it draws
  back. A knot chosen is told to the page (`choose`), which says what it is.
-->
<script lang="ts">
	import { Button } from '$lib/ds';
	import { placed } from '$lib/placed';
	import { createEventDispatcher, onDestroy, onMount } from 'svelte';
	import type { Growth, IndexKnot } from '$lib/api/mycelium';
	import { scrollBehavior } from '$lib/motion';
	import { DEEP, FOOT, INKS, INK_TOKENS, Mycelium, WIDE, draw, type Inks, type Knot, type Link, type Thread } from '$lib/mycelium/mycelium';
	import { darkMode } from '$lib/stores/ui';

	export let growth: Growth;
	/** What the reader looks for: the knots that hold it are ringed. */
	export let sought = '';
	export let chosen: Knot<IndexKnot> | null = null;
	/** How many knots are drawn, and whether the growth is being shown again from its first file. */
	export let count = 0;
	export let playing = false;

	const dispatch = createEventDispatcher<{ open: IndexKnot; found: number }>();
	/** Shown again, a file comes at most this often (ms), a few threads growing at once. */
	const PACE = 70;
	/** Each dot of the drawing is two of the page's. */
	const SCALE = 2;

	let ground: HTMLDivElement;
	let canvas: HTMLCanvasElement;
	let swatch: HTMLSpanElement;
	let pen: CanvasRenderingContext2D | null = null;
	let sheet: ImageData;
	let dots: Uint32Array;
	let inks: Inks | null = null;

	let myc = new Mycelium<IndexKnot>();
	let links: Link<IndexKnot>[] = [];
	let byId = new Map<number, Knot<IndexKnot>>();
	let linked = new Set<string>();
	let growing = new Map<Thread, number>();
	let waiting: number[] = [];
	let shown: Growth | null = null;
	let over: Knot<IndexKnot> | null = null;
	let lit: Set<Knot<IndexKnot>> | null = null;
	let places: { name: string; x: number; y: number }[] = [];

	let view: [number, number] = [0, 0];
	let away = false;
	let held: { x: number; y: number; at: [number, number]; moved: boolean } | null = null;
	let dragged = false;
	let gliding = 0;
	let frame = 0;
	let last = 0;
	let rest = 0;

	const still = () => scrollBehavior() === 'auto';
	const nameOf = (knot: Knot<IndexKnot>) => knot.file.path.split('/').pop() ?? knot.file.path;

	/** The inks as the palette in use gives them, each read through a dot of the canvas. */
	function readInks() {
		const probe = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
		if (!probe || !swatch) return;
		probe.canvas.width = probe.canvas.height = 1;
		inks = Object.fromEntries(INKS.map((name) => {
			swatch.style.color = INK_TOKENS[name];
			probe.fillStyle = getComputedStyle(swatch).color;
			probe.fillRect(0, 0, 1, 1);
			return [name, new Uint32Array(probe.getImageData(0, 0, 1, 1).data.buffer)[0]];
		})) as Inks;
	}

	function arrive(at: number, slow: boolean) {
		if (!shown) return;
		const file = shown.knots[at];
		const mine = shown.links.filter(([from, to]) => from === at || to === at);
		const kin = mine.map(([from, to]) => byId.get(shown!.knots[from === at ? to : from].id)).filter((one): one is Knot<IndexKnot> => !!one && !one.gone);
		const before = myc.threads.length;
		byId.set(file.id, myc.arrive(file, kin));
		count = byId.size;
		if (slow) for (const thread of myc.threads.slice(before)) growing.set(thread, 0);
	}

	/** The links between the knots that are there, those of a file taken out left with it. */
	function link() {
		if (!shown) return;
		links = [];
		linked = new Set();
		for (const [from, to, times] of shown.links) {
			const [one, other] = [byId.get(shown.knots[from].id), byId.get(shown.knots[to].id)];
			if (one && other && !one.gone && !other.gone) links.push({ from: one, to: other, places: times });
		}
	}

	/** The drawing brought to what the index holds: grown whole at first, then by what came and what left. */
	function follow(next: Growth) {
		const first = shown === null;
		const slow = !first && !still();
		shown = next;
		const kept = new Map(next.knots.map((file, at) => [file.id, at]));
		for (const [id, knot] of byId) {
			const at = kept.get(id);
			if (at !== undefined && next.knots[at].path === knot.file.path) {
				knot.file = next.knots[at];
				continue;
			}
			myc.leave(knot);
			byId.delete(id);
			count = byId.size;
			if (chosen === knot) choose(null);
		}
		waiting = next.knots.map((_, at) => at).filter((at) => !byId.has(next.knots[at].id));
		if (!slow) while (waiting.length > 0) arrive(waiting.shift()!, false);
		link();
		settle();
	}

	/** What the reader sees around the drawing: the folders' names under their knots, and what a search found. */
	function settle() {
		places = [...myc.folders.values()].filter((folder) => folder.name && folder.count > 0 && (growing.get(folder.cord) ?? 1) >= 1).map((folder) => {
			const own = myc.knots.filter((knot) => knot.folder === folder && !knot.gone);
			const low = Math.max(folder.knot[1], ...own.map((knot) => knot.spot[1]));
			return { name: folder.name.split('/').pop() ?? '', x: folder.knot[0] * SCALE, y: Math.min(DEEP * SCALE - 24, low * SCALE + 11) };
		});
		paint();
	}

	function paint() {
		if (!pen || !inks) return;
		draw(dots, myc, links, inks, { chosen, over, growing, lit });
		pen.putImageData(sheet, 0, 0);
	}

	function step(now: number) {
		frame = 0;
		const spent = Math.min(50, now - (last || now));
		last = now;
		for (const [thread, part] of growing) {
			if (thread.parent && (growing.get(thread.parent) ?? 1) < 1) continue;
			const next = part + spent / Math.min(thread.length / 0.055, 1500);
			if (next >= 1) growing.delete(thread);
			else growing.set(thread, next);
		}
		rest -= spent;
		if (waiting.length > 0 && growing.size < 3 && rest <= 0) {
			rest = playing ? PACE : 0;
			arrive(waiting.shift()!, true);
			link();
		}
		if (growing.size > 0 || waiting.length > 0) {
			paint();
			go();
		} else {
			last = 0;
			playing = false;
			settle();
		}
	}
	const go = () => {
		if (!frame) frame = requestAnimationFrame(step);
	};

	/** The drawing as it was when the index held its first `many` files. */
	export function upTo(many: number) {
		if (!shown) return;
		if (chosen) choose(null);
		myc = new Mycelium<IndexKnot>();
		byId = new Map();
		growing.clear();
		waiting = [];
		playing = false;
		count = 0;
		for (let at = 0; at < Math.min(many, shown.knots.length); at += 1) arrive(at, false);
		link();
		settle();
	}

	/** Shows the growth again from the first file, or stops where it is. Whole at once when motion is reduced. */
	export function replay() {
		if (!shown) return;
		if (playing) {
			waiting = [];
			growing.clear();
			playing = false;
			return settle();
		}
		if (still()) return upTo(shown.knots.length);
		upTo(0);
		waiting = shown.knots.map((_, at) => at);
		playing = true;
		go();
	}

	const home = (): [number, number] => [ground.clientWidth / 2 - FOOT[0] * SCALE, 0];

	/** The ground moved, as far as something has grown and a little more, never past its edge. */
	function move(x: number, y: number) {
		const spots = [...myc.knots.filter((knot) => !knot.gone).map((knot) => knot.spot), FOOT];
		const start = home();
		const bound = (value: number, axis: 0 | 1, room: number, size: number, start: number) => {
			const least = Math.max(0, Math.min(...spots.map((spot) => spot[axis])) * SCALE - 90);
			const most = Math.min(size, Math.max(...spots.map((spot) => spot[axis])) * SCALE + 90);
			return Math.round(Math.max(Math.min(room - most, start), Math.min(Math.max(-least, start), value)));
		};
		view = [bound(x, 0, ground.clientWidth, WIDE * SCALE, start[0]), bound(y, 1, ground.clientHeight, DEEP * SCALE, start[1])];
		away = Math.hypot(view[0] - start[0], view[1] - start[1]) > 40;
	}

	function glide(x: number, y: number) {
		const mine = ++gliding;
		if (still()) return move(x, y);
		const [fromX, fromY] = view;
		const began = performance.now();
		const on = (now: number) => {
			if (mine !== gliding || !ground) return;
			const part = Math.min(1, Math.max(0, (now - began) / 420));
			const eased = 1 - (1 - part) ** 3;
			move(fromX + (x - fromX) * eased, fromY + (y - fromY) * eased);
			if (part < 1) requestAnimationFrame(on);
		};
		requestAnimationFrame(on);
	}

	/** Chooses a knot, and brings it into sight when it is out of it. */
	export function choose(knot: Knot<IndexKnot> | null) {
		chosen = knot;
		if (!knot) return;
		const [x, y] = [knot.spot[0] * SCALE + view[0], knot.spot[1] * SCALE + view[1]];
		if (x < 60 || x > ground.clientWidth - 60 || y < 60 || y > ground.clientHeight - 60) {
			glide(ground.clientWidth / 2 - knot.spot[0] * SCALE, ground.clientHeight / 2 - knot.spot[1] * SCALE);
		}
	}
	/** The knots of these files, of those that are drawn. */
	export const knotsOf = (ids: number[]) =>
		ids.flatMap((id) => myc.knots.find((one) => !one.gone && !one.file.files && one.file.id === id) ?? []);
	export const linksOf = (knot: Knot<IndexKnot>) => ({
		names: links.filter((one) => one.from === knot).sort((a, b) => b.places - a.places),
		named: links.filter((one) => one.to === knot).sort((a, b) => b.places - a.places)
	});
	/** Chooses the first knot the search found. */
	export function chooseFound() {
		const [first] = lit ?? [];
		if (first) choose(first);
	}

	const under = (event: MouseEvent) => {
		const box = canvas.getBoundingClientRect();
		return myc.near(((event.clientX - box.left) * WIDE) / box.width, ((event.clientY - box.top) * DEEP) / box.height);
	};

	function press(event: PointerEvent) {
		if (event.button !== 0 || (event.target as HTMLElement).closest('button')) return;
		gliding += 1;
		dragged = false;
		held = { x: event.clientX - view[0], y: event.clientY - view[1], at: [event.clientX, event.clientY], moved: false };
	}
	function drag(event: PointerEvent) {
		if (!held) return;
		if (!held.moved && Math.hypot(event.clientX - held.at[0], event.clientY - held.at[1]) < 5) return;
		held.moved = dragged = true;
		move(event.clientX - held.x, event.clientY - held.y);
	}
	function wheel(event: WheelEvent) {
		// A ground at its edge lets the page go on.
		const before = view;
		gliding += 1;
		move(view[0] - (event.shiftKey ? event.deltaY : event.deltaX), view[1] - (event.shiftKey ? 0 : event.deltaY));
		if (before[0] !== view[0] || before[1] !== view[1]) event.preventDefault();
	}

	const STEPS: Record<string, [number, number]> = { ArrowLeft: [80, 0], ArrowRight: [-80, 0], ArrowUp: [0, 80], ArrowDown: [0, -80] };
	/** The arrows move the ground; Enter goes from a knot to the next, Escape lets it go. */
	function keys(event: KeyboardEvent) {
		if (event.target !== ground) return;
		const by = STEPS[event.key];
		if (by) move(view[0] + by[0], view[1] + by[1]);
		else if (event.key === 'Enter') {
			const living = myc.knots.filter((knot) => !knot.gone && (!lit || lit.has(knot)));
			if (living.length > 0) choose(living[(chosen ? living.indexOf(chosen) + 1 : 0) % living.length]);
		} else if (event.key === 'Escape' && chosen) choose(null);
		else return;
		event.preventDefault();
	}

	$: if (pen && growth !== shown) {
		follow(growth);
		if (waiting.length > 0) go();
	}
	$: seek(sought.trim().toLowerCase(), places);
	function seek(words: string, _drawn: unknown) {
		lit = words ? new Set(myc.knots.filter((knot) => !knot.gone && `${knot.file.path} ${knot.file.said ?? ''}`.toLowerCase().includes(words))) : null;
		dispatch('found', lit?.size ?? 0);
		paint();
	}
	$: redraw(chosen, over);
	function redraw(_chosen: unknown, _over: unknown) {
		if (!frame) paint();
	}
	$: recolour($darkMode);
	function recolour(_dark: boolean) {
		if (!pen) return;
		// The palette is on the page once this tick has gone.
		requestAnimationFrame(() => {
			readInks();
			paint();
		});
	}

	onMount(() => {
		pen = canvas.getContext('2d');
		if (!pen) return;
		sheet = pen.createImageData(WIDE, DEEP);
		dots = new Uint32Array(sheet.data.buffer);
		readInks();
		move(...home());
	});
	onDestroy(() => {
		gliding += 1;
		if (frame) cancelAnimationFrame(frame);
	});
</script>

<svelte:window on:pointermove={drag} on:pointerup={() => (held = null)} on:pointercancel={() => (held = null)}
	on:resize={() => ground && move(...view)} />

<!-- svelte-ignore a11y-no-noninteractive-tabindex a11y-no-noninteractive-element-interactions -->
<div class="oo-myc" class:oo-myc-held={held?.moved} role="group" tabindex="0" bind:this={ground}
	aria-label="The mycelium: {growth.knots.length} knots. The arrows move it, Enter goes from one to the next."
	on:pointerdown={press} on:wheel|nonpassive={wheel} on:keydown={keys}>
	<div class="oo-myc-world" use:placed={{ width: `${WIDE * SCALE}px`, height: `${DEEP * SCALE}px`, transform: `translate(${view[0]}px, ${view[1]}px)` }}>
		<canvas bind:this={canvas} width={WIDE} height={DEEP} class:oo-myc-on={over !== null}
			on:mousemove={(event) => !held?.moved && (over = under(event))} on:mouseleave={() => (over = null)}
			on:click={(event) => !dragged && choose(under(event))}
			on:dblclick={(event) => { const knot = under(event); if (knot?.file.files) dispatch('open', knot.file); }}></canvas>
		<slot name="onion" />
		{#each places as place (`${place.name} ${place.x} ${place.y}`)}
			<span class="oo-myc-place" aria-hidden="true" use:placed={{ left: `${place.x}px`, top: `${place.y}px` }}>{place.name}</span>
		{/each}
		{#if over}
			<span class="oo-myc-name" aria-hidden="true" use:placed={{ left: `${over.spot[0] * SCALE + 14}px`, top: `${over.spot[1] * SCALE - 34}px` }}>{nameOf(over)}</span>
		{/if}
	</div>
	{#if away}<div class="oo-myc-home"><Button size="sm" variant="secondary" on:click={() => glide(...home())}>Back to the onion</Button></div>{/if}
	<span bind:this={swatch} hidden></span>
</div>

<style>
	.oo-myc {
		position: relative;
		overflow: hidden;
		cursor: grab;
		touch-action: none;
		user-select: none;
	}
	.oo-myc-held {
		cursor: grabbing;
	}
	.oo-myc-world {
		position: absolute;
		inset: 0 auto auto 0;
		will-change: transform;
	}
	canvas {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		image-rendering: pixelated;
	}
	.oo-myc-place,
	.oo-myc-name {
		position: absolute;
		pointer-events: none;
		white-space: nowrap;
		font-size: var(--oo-text-xs);
	}
	.oo-myc-place {
		transform: translateX(-50%);
		color: var(--oo-fg-secondary);
	}
	.oo-myc-name {
		padding: var(--oo-space-1) var(--oo-space-2);
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-elevated);
		color: var(--oo-fg-primary);
	}
	.oo-myc-home {
		position: absolute;
		right: var(--oo-space-4);
		bottom: var(--oo-space-4);
	}
	.oo-myc-on {
		cursor: pointer;
	}
</style>
