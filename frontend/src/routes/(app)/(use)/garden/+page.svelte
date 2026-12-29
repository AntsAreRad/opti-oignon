<!--
  The garden: its four views, one at a time, on the page's own ground, with
  the title and the choice of a view laid on it and no band above. By night
  the page has a sky.

  What is drawn and where is lib/garden/views.ts's. The garden does not live
  yet, and the page says so: a name is shown on the drawing it is in, and
  nothing is told as if it had happened.
-->
<script lang="ts">
	import { goto } from '$app/navigation';
	import { page } from '$app/stores';
	import Tabs from '$lib/ds/Tabs.svelte';
	import { SIGNS, VIEWS, drawingSource, scaleIn, thingAt, thingsOf, viewOf, type Thing } from '$lib/garden/views';
	import { RowButton } from '$lib/ds';
	import { placed } from '$lib/placed';
	import { darkMode } from '$lib/stores/ui';

	const tabs = VIEWS.map(({ id, label }) => ({ id, label }));

	$: view = viewOf($page.url.searchParams.get('view'));
	$: things = thingsOf(view, $darkMode);

	let width = 0;
	let height = 0;
	let room = 0;
	let dots = 1;
	$: scale = scaleIn(view, room || view.size[0] * view.scale, dots, width >= 1040 ? height : 0);
	$: signScale = Math.max(1, Math.floor(Math.min(scale, view.scale) / 2.5));
	// The sky's own drawing is 571 across: whole screen pixels, wide enough for the page.
	// Where the page is one column, a larger one leaves its moon past the edge: it would sit on the choice of a view.
	$: skyScale = Math.max(width > 640 && width < 1040 ? 3 : 2, Math.ceil(width / 571));

	// The name shown: what the pointer or the keys are on, else what was chosen.
	let over: Thing | null = null;
	let chosen: Thing | null = null;
	$: if (chosen && !things.includes(chosen)) chosen = null;
	$: if (over && !things.includes(over)) over = null;
	$: named = over ?? chosen;

	const show = (id: string) =>
		goto(id === VIEWS[0].id ? '/garden' : `/garden?view=${id}`, { replaceState: true, keepFocus: true, noScroll: true });

	function under(event: MouseEvent): Thing | null {
		const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
		return thingAt(things, (event.clientX - box.left) / scale, (event.clientY - box.top) / scale);
	}
	const choose = (thing: Thing | null) => (chosen = thing === chosen ? null : thing);
</script>

<svelte:head>
	<title>The garden</title>
</svelte:head>

<svelte:window bind:devicePixelRatio={dots} />

<div class="oo-garden-scroll" bind:clientWidth={width} bind:clientHeight={height}>
	<div class="oo-garden" data-view={view.id}>
		{#if $darkMode && view.sky}
			<img
				class="oo-garden-sky"
				src={drawingSource(view.sky, true)}
				width={571 * skyScale}
				height={375 * skyScale}
				alt=""
				draggable="false"
			/>
		{/if}
		<h1>The garden, <span class="oo-title-aside">before day 1</span></h1>
		<Tabs variant="pill" size="sm" {tabs} value={view.id} on:change={(event) => show(event.detail)}>
			<div class="oo-garden-view">
				<div class="oo-garden-stage" bind:clientWidth={room}>
					<!-- The names are in the list beside it, where the keys reach them. -->
					<div
						class="oo-garden-drawing"
						role="presentation"
						on:pointermove={(event) => (over = under(event))}
						on:pointerleave={() => (over = null)}
						on:click={(event) => choose(under(event))}
					>
						<img
							src={drawingSource(view.id, $darkMode)}
							width={view.size[0] * scale}
							height={view.size[1] * scale}
							alt={view.said}
							draggable="false"
						/>
						{#if named}
							<span
								class="oo-garden-name"
								aria-hidden="true"
								use:placed={{ left: `${((named.box[0] + named.box[2]) / 2) * scale}px`, top: `${named.box[1] * scale}px` }}>{named.name}</span
							>
						{/if}
					</div>
				</div>
				<div class="oo-garden-side">
					{#if view.id === 'branch'}
						<h2 class="oo-title-aside">What it will say</h2>
						<ul class="oo-garden-signs">
							{#each SIGNS as sign (sign.drawing)}
								<li>
									<img
										src={drawingSource(sign.drawing, $darkMode)}
										width={62 * signScale}
										height={54 * signScale}
										alt=""
										draggable="false"
									/>
									<div><b class="oo-garden-aside">{sign.name}</b>{sign.means}</div>
								</li>
							{/each}
						</ul>
					{:else}
						<h2 class="oo-title-aside">In the garden</h2>
						<ul class="oo-garden-things">
							{#each things as thing (thing.name)}
								<li>
									<RowButton
										pressed={chosen === thing}
										on:click={() => choose(thing)}
										on:pointerenter={() => (over = thing)}
										on:pointerleave={() => (over = null)}
										on:focus={() => (over = thing)}
										on:blur={() => (over = null)}
									>
										<span class:oo-garden-lit={named === thing}>{thing.name}</span><span class="oo-garden-aside">{thing.where}</span>
									</RowButton>
								</li>
							{/each}
						</ul>
					{/if}
				</div>
			</div>
			<footer>
				<p>{view.said}</p>
				<p class="oo-garden-note">
					A drawing for now. The garden starts living on its first day, on this PC, and nothing here has happened yet.
				</p>
			</footer>
		</Tabs>
	</div>
</div>

<style>
	.oo-garden-scroll {
		box-sizing: border-box;
		height: 100%;
		overflow-y: auto;
		overscroll-behavior: contain;
		container-type: inline-size;
	}
	.oo-garden {
		position: relative;
		box-sizing: border-box;
		min-height: 100%;
		overflow: hidden;
	}
	.oo-garden-sky {
		position: absolute;
		top: 0;
		right: 0;
		max-width: none;
		image-rendering: pixelated;
		pointer-events: none;
	}
	h1 {
		position: relative;
		margin: 0;
		padding: var(--oo-space-5) var(--oo-space-4) var(--oo-space-3);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: clamp(34px, 9cqw, 62px);
		font-weight: 300;
		letter-spacing: -0.045em;
		line-height: 1.05;
	}
	h1 span {
		display: block;
		font-family: var(--oo-font-aside);
		font-style: italic;
	}
	.oo-garden :global(.oo-tabs) {
		position: relative;
	}
	.oo-garden :global(.oo-tablist) {
		padding-inline: var(--oo-space-4);
	}
	.oo-garden :global(.oo-tabpanel) {
		margin: 0;
	}
	.oo-garden-stage {
		display: flex;
		align-items: flex-end;
		justify-content: center;
		overflow: hidden;
	}
	.oo-garden-drawing {
		position: relative;
		flex: none;
	}
	.oo-garden-drawing img,
	.oo-garden-signs img {
		display: block;
		flex: none;
		max-width: none;
		image-rendering: pixelated;
	}
	.oo-garden-name {
		position: absolute;
		padding: 5px 9px 6px;
		background-color: var(--oo-bg-surface);
		box-shadow: 0 0 0 1px var(--oo-fg-decorative);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: var(--oo-text-md);
		font-style: italic;
		line-height: 1;
		white-space: nowrap;
		pointer-events: none;
		transform: translate(-50%, calc(-100% - 6px));
	}
	.oo-garden-side {
		padding: var(--oo-space-5) var(--oo-space-4);
	}
	h2 {
		margin: 0 0 var(--oo-space-2);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: 30px;
		font-style: italic;
		font-weight: 300;
		line-height: 1.1;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-garden-lit {
		color: var(--oo-acc-ink);
	}
	.oo-garden-aside {
		color: var(--oo-fg-muted);
		font-family: var(--oo-font-aside);
		font-style: italic;
		font-weight: 400;
	}
	.oo-garden-signs li {
		display: flex;
		align-items: center;
		gap: var(--oo-space-4);
		padding: var(--oo-space-3) 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
	.oo-garden-signs b {
		display: block;
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-lg);
	}
	footer {
		padding: var(--oo-space-4);
		box-shadow: inset 0 1px 0 var(--oo-fg-decorative);
	}
	footer p {
		margin: 0;
		color: var(--oo-fg-primary);
	}
	footer .oo-garden-note {
		margin-top: var(--oo-space-1);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
	/* Where there is room, the title and the views are laid on the drawing itself, which stands at the foot of the
	   page: whatever height the page has more than it is above the drawing, never under the words. */
	@container (min-width: 1040px) {
		.oo-garden,
		.oo-garden :global(.oo-tabs) {
			display: flex;
			flex-direction: column;
		}
		.oo-garden :global(.oo-tabs) {
			position: static;
			flex: 1;
		}
		/* Over the night's sky, as the drawing is. */
		.oo-garden :global(.oo-tabpanel) {
			position: relative;
			display: grid;
			flex: 1;
			grid-template-rows: 1fr auto;
		}
		h1 {
			position: absolute;
			z-index: 1;
			top: 0;
			left: 0;
			padding: 22px 0 0 16px;
			font-size: 62px;
			pointer-events: none;
		}
		.oo-garden :global(.oo-tablist) {
			position: absolute;
			z-index: 1;
			top: 20px;
			right: 16px;
			padding-inline: 0;
		}
		.oo-garden-view {
			display: grid;
			grid-template-columns: minmax(0, 1fr) 286px;
			min-height: 750px;
		}
		/* A window has a frame, which no word crosses: its title stands over it. */
		.oo-garden[data-view='window'] h1 {
			position: relative;
			padding-bottom: var(--oo-space-4);
		}
		.oo-garden[data-view='window'] .oo-garden-view {
			min-height: 600px;
		}
		.oo-garden-side {
			align-self: center;
			padding: 80px 16px 0;
		}
		.oo-garden[data-view='below'] .oo-garden-stage {
			justify-content: flex-start;
		}
	}
</style>
