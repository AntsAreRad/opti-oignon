<!--
  The garden: its four views, one at a time, on the page's own ground, with
  the title and the choice of a view laid on it and no band above or below.
  The page has a sky, and stars down to its foot: blue by night, and on
  the light page a ground of charcoal. The beetle says its
  line of the day at the foot of the plot, when it is asked.

  What is drawn and where is lib/garden/views.ts's. Under the drawings a
  first garden lives: its sky, its water, its plants and its animals
  (`/api/garden/life`). Each view is drawn as it is now, in the
  garden's own season and weather, and the page tells what happened today and
  what the earth is like; the room and the fence are still drawings, and the
  page says so. The moon of the night's sky is tonight's.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { fade } from 'svelte/transition';
	import { goto } from '$app/navigation';
	import { page } from '$app/stores';
	import { readGardenLife, readGardenSky } from '$lib/api/garden';
	import LivingGround from '$lib/components/garden/LivingGround.svelte';
	import SkyDots from '$lib/components/garden/SkyDots.svelte';
	import TrueMoon from '$lib/components/garden/TrueMoon.svelte';
	import Tabs from '$lib/ds/Tabs.svelte';
	import { belowNow, birdsNow, flowersNow, onionNow, smallNow, told, treesNow, wildNow, type GardenLife } from '$lib/garden/ground';
	import { MOON, PLOT_MOON } from '$lib/garden/moon';
	import { NIGHT } from '$lib/garden/sky';
	import { dayOf, lightSaid, skySaid, type GardenSky } from '$lib/garden/weather';
	import { SIGNS, SPEAKS, TREE, VIEWS, drawingSource, scaleIn, thingAt, thingsDrawn, thingsOf, viewOf, type Thing } from '$lib/garden/views';
	import { RowButton } from '$lib/ds';
	import { placed } from '$lib/placed';
	import { darkMode } from '$lib/stores/ui';

	const tabs = VIEWS.map(({ id, label }) => ({ id, label }));

	$: view = viewOf($page.url.searchParams.get('view'));
	// The plot and the section as the engine draws them now; the page's own drawing until it has answered, or when it cannot.
	$: alive = view.id === 'plot' ? life : null;
	$: below = view.id === 'below' && life ? life.below : null;
	$: glass = view.id === 'window' && life ? life.window : null;
	$: tree = view.id === 'branch' && life ? life.tree : null;
	$: shape = tree ? { ...view, ...TREE } : view;
	const NOW = {
		plot: 'The whole plot as it is now, with the wood behind it.',
		window: 'The same garden seen from the room, as it is now.',
		below: 'The garden as it is now, cut open to show what lives under it.',
		branch: 'The apple tree as it is now, with its low branch.'
	};
	$: said = life ? NOW[view.id] : view.said;
	$: source = (alive?.picture ?? below ?? glass ?? tree)?.image ?? drawingSource(view.id, $darkMode);
	$: things = alive ? thingsDrawn(alive.picture.things) : below || glass ? thingsDrawn((below ?? glass)?.things ?? {}, view.id) : thingsOf(view, $darkMode);

	/** The rows of the garden cut open that are earth: no star is seen through them. */
	const EARTH = 123;

	let width = 0;
	let height = 0;
	let room = 0;
	let dots = 1;
	$: scale = scaleIn(shape, room || shape.size[0] * shape.scale, dots, width >= 1040 ? height : 0);
	$: signScale = Math.max(1, Math.min(2, Math.floor(Math.min(tree ? 5 : scale, view.scale) / 2.5)));
	// The sky's own drawing is 571 across: whole screen pixels, wide enough for the page.
	// Where the page is one column, a larger one leaves its moon past the edge: it would sit on the choice of a view.
	$: skyScale = Math.max(width > 640 && width < 1040 ? 3 : 2, Math.ceil(width / 571));

	$: starry =
		view.id !== 'below'
			? { bottom: '0px', height: 'auto' }
			: width >= 1040
				? { bottom: `${EARTH * scale}px`, height: 'auto' }
				: { bottom: 'auto', height: `${NIGHT.crown}px` };

	// Clear of the wood whichever corner the plot is seen from.
	$: moonScale = Math.max(1 / dots, Math.floor((scale * dots) / 2) / dots);
	$: moonLeft = alive?.picture.turned ? (view.size[0] - PLOT_MOON.left) * scale - MOON.wide * moonScale : PLOT_MOON.left * scale;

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

	let sky: GardenSky | null = null;
	let life: GardenLife | null = null;
	// The colours `life` was drawn in: they change with it, never before it.
	let dark = false;
	$: today = life ? [onionNow(life), ...birdsNow(life), ...wildNow(life), ...flowersNow(life), ...treesNow(life), ...smallNow(life), ...told(life.events)] : [];
	// The sky moves by quarters of an hour, and is asked again at each, and when the page is looked at again.
	onMount(() => {
		let timer: ReturnType<typeof setTimeout>;
		let gone = false;
		let asked = 0;
		const look = async () => {
			const turn = ++asked;
			const night = $darkMode;
			clearTimeout(timer);
			if (document.hidden) return;
			const [seen, lives] = await Promise.all([readGardenSky().catch(() => null), readGardenLife(night).catch(() => null)]);
			// A later look has the last word.
			if (gone || turn !== asked) return;
			sky = seen;
			life = lives;
			dark = night;
			clearTimeout(timer);
			timer = setTimeout(look, 900_000 - (Date.now() % 900_000) + 1000);
		};
		// Asked at once, and again when the page turns to the night or to the day.
		const leave = darkMode.subscribe(() => void look());
		document.addEventListener('visibilitychange', look);
		return () => {
			gone = true;
			leave();
			clearTimeout(timer);
			document.removeEventListener('visibilitychange', look);
		};
	});
</script>

<svelte:head>
	<title>The garden</title>
</svelte:head>

<svelte:window bind:devicePixelRatio={dots} />

<div class="oo-garden-scroll" bind:clientWidth={width} bind:clientHeight={height}>
	<div class="oo-garden" class:oo-garden-inked={!$darkMode && view.sky} data-view={view.id}>
		{#if view.sky}
			{#if $darkMode}<SkyDots sky={NIGHT} {width} scale={skyScale} />{/if}
			<!-- The view's own sheet once, and its stars again under it for as far as the page goes. The light page has no moon. -->
			<div
				class="oo-garden-stars"
				aria-hidden="true"
				use:placed={{
					'background-image': `url('${drawingSource('sky_stars', true)}')`,
					'background-size': `${MOON.sky * skyScale}px auto`,
					...starry
				}}
			>
				<img
					src={drawingSource($darkMode ? view.sky : 'sky_stars', true)}
					width={MOON.sky * skyScale}
					height={375 * skyScale}
					alt=""
					draggable="false"
				/>
			</div>
			{#if $darkMode && sky && view.sky === 'sky_full'}
				<TrueMoon
					phase={sky.moon}
					lit={sky.lit}
					scale={skyScale}
					top={MOON.top * skyScale}
					right={(MOON.sky - MOON.left - MOON.wide) * skyScale}
				/>
			{/if}
		{/if}
		<h1>The garden, <span class="oo-title-aside">before day 1</span></h1>
		{#if sky}
			<div class="oo-garden-today">
				<p class="oo-garden-date">{dayOf(sky.day)}</p>
				<p>{skySaid(sky)} {lightSaid(sky)}</p>
			</div>
		{/if}
		<Tabs variant="pill" size="sm" {tabs} value={view.id} on:change={(event) => show(event.detail)}>
			<div class="oo-garden-view">
				<!-- What keeps its place is not what is measured: a box whose width is bound is given a position of its own. -->
				<div class="oo-garden-keep">
					<div class="oo-garden-stage" bind:clientWidth={room}>
						<!-- The names are in the list beside it, where the keys reach them. -->
						<div
							class="oo-garden-drawing"
							class:oo-garden-on={over}
							role="presentation"
							on:pointermove={(event) => (over = under(event))}
							on:pointerleave={() => (over = null)}
							on:click={(event) => choose(under(event))}
						>
							{#if $darkMode && sky && view.id === 'plot'}
								<TrueMoon phase={sky.moon} lit={sky.lit} scale={moonScale} top={PLOT_MOON.top * scale} left={moonLeft} />
							{/if}
							<img
								src={source}
								width={shape.size[0] * scale}
								height={shape.size[1] * scale}
								alt={said}
								draggable="false"
							/>
							{#if alive}
								<LivingGround life={alive} {source} night={dark} {scale} />
							{/if}
							{#if glass}
								<img class="oo-garden-frame" src="/garden/frame/{dark ? 'night' : 'day'}.png" alt="" draggable="false" />
							{/if}
							{#if named && !(view.id === 'plot' && chosen === named && named.name === SPEAKS)}
								<span
									class="oo-garden-name"
									aria-hidden="true"
									use:placed={{ left: `${((named.box[0] + named.box[2]) / 2) * scale}px`, top: `${named.box[1] * scale}px` }}>{named.name}</span
								>
							{/if}
						</div>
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
						{#if view.id === 'plot' && life}
							<h2 class="oo-title-aside">Today</h2>
							<ul class="oo-garden-told">
								{#each today as line}
									<li>{line}</li>
								{:else}
									<li>Nothing has happened yet today.</li>
								{/each}
							</ul>
						{/if}
						{#if below}
							<h2 class="oo-title-aside">Under the grass</h2>
							<ul class="oo-garden-told">
								{#each belowNow(below) as line}
									<li>{line}</li>
								{/each}
							</ul>
						{/if}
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
					<p class="oo-garden-note">
						{#if alive}
							The beetle only passes through: nothing in the garden meets it.
						{:else if below}
							The fence and the ivy on it are still a drawing.
						{:else if glass}
							The room is still a drawing; the garden is not.
						{:else if tree}
							The branch says nothing yet: the tree is as it is in the garden.
						{:else}
							{said} A drawing for now. The onion's garden starts on its first day, on this PC, and nothing here has happened yet.
						{/if}
						{#if sky}Its sky is its own, not the one at your window.{/if}
					</p>
				</div>
			</div>
			{#if view.id === 'plot'}
				<div class="oo-garden-voice" role="status" aria-label="The beetle">
					{#if sky && chosen?.name === SPEAKS}
						<p out:fade={{ duration: 700 }}>
							{#if sky.line}<q>{sky.line}</q>{:else}<span>The beetle has nothing to say for now.</span>{/if}
						</p>
					{/if}
				</div>
			{/if}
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
		/* Clipped, not hidden: the drawing keeps to the foot of the window while a long list is read. */
		overflow: clip;
	}
	.oo-garden-stars {
		position: absolute;
		top: 0;
		right: 0;
		left: 0;
		pointer-events: none;
		overflow: hidden;
		background-position: right top;
		image-rendering: pixelated;
		/* Cut out under the title and the weather: a star beside a letter reads as a dot of the sentence. */
		clip-path: polygon(330px 0, 100% 0, 100% 100%, 0 100%, 0 226px, 330px 226px);
	}
	.oo-garden-stars img {
		position: absolute;
		top: 0;
		right: 0;
		max-width: none;
	}
	/* The light page's garden stands on charcoal: its words are of the page's own ground, and its stars a little brighter. */
	.oo-garden-inked,
	.oo-garden-inked .oo-garden-voice p {
		background-color: color-mix(in srgb, var(--oo-fg-primary) 87%, var(--oo-bg-base));
	}
	.oo-garden-inked .oo-garden-voice :is(q, span),
	.oo-garden-inked h1,
	.oo-garden-inked .oo-garden-today,
	.oo-garden-inked .oo-garden-today .oo-garden-date {
		color: var(--oo-bg-base);
	}
	.oo-garden-inked .oo-garden-stars {
		filter: brightness(1.2);
	}
	.oo-garden-inked :global(.oo-tablist) {
		width: fit-content;
		max-width: calc(100% - 16px);
		margin-inline: 8px;
		padding: 4px;
		clip-path: inset(0 round 99px);
		background-color: var(--oo-bg-surface);
	}
	h1 {
		position: relative;
		margin: 0;
		padding: var(--oo-space-5) var(--oo-space-4) var(--oo-space-3);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: clamp(34px, 9cqw, 62px);
		font-weight: 500;
		letter-spacing: -0.045em;
		line-height: 1.05;
	}
	h1 span {
		display: block;
		font-family: var(--oo-font-aside);
		font-style: var(--oo-font-slant, italic);
	}
	.oo-garden-today {
		position: relative;
		display: grid;
		gap: var(--oo-space-1);
		padding: 0 var(--oo-space-4) var(--oo-space-3);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
	.oo-garden-today p {
		margin: 0;
	}
	.oo-garden-today .oo-garden-date {
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: 30px;
		font-style: var(--oo-font-slant, italic);
		font-weight: 500;
		line-height: 1.1;
	}
	/* What the beetle says comes up out of the page's own ground, from its first word to its last, and goes back to it. */
	.oo-garden-voice {
		position: sticky;
		z-index: 1;
		bottom: 0;
		display: grid;
		pointer-events: none;
	}
	.oo-garden-voice p {
		justify-self: center;
		margin: 0 var(--oo-space-3) var(--oo-space-3);
		padding: var(--oo-space-2) 28px 10px;
		clip-path: inset(0 round 24px);
		background-color: var(--oo-bg-surface);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: 21px;
		font-style: var(--oo-font-slant, italic);
		line-height: 1.25;
		text-align: center;
		text-wrap: balance;
	}
	.oo-garden-voice q,
	.oo-garden-voice span {
		display: block;
		quotes: none;
		-webkit-mask-image: url('/garden/veil.png');
		mask-image: url('/garden/veil.png');
		-webkit-mask-size: 2400px 27px;
		mask-size: 2400px 27px;
		image-rendering: pixelated;
		animation: oo-garden-rises 2.8s ease-out both;
	}
	.oo-garden-voice span {
		color: var(--oo-fg-muted);
	}
	@keyframes oo-garden-rises {
		from {
			-webkit-mask-position: -1330px 0;
			mask-position: -1330px 0;
			opacity: 0;
			filter: blur(4px);
			transform: translateY(6px);
		}
		to {
			-webkit-mask-position: 0 0;
			mask-position: 0 0;
			opacity: 1;
			filter: blur(0);
			transform: none;
		}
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
	.oo-garden-on {
		cursor: pointer;
	}
	.oo-garden-drawing img {
		position: relative;
	}
	.oo-garden-drawing .oo-garden-frame {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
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
		padding: 5px 14px 7px;
		clip-path: inset(0 round 99px);
		background-color: var(--oo-bg-surface);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: var(--oo-text-md);
		font-style: var(--oo-font-slant, italic);
		line-height: 1;
		white-space: nowrap;
		pointer-events: none;
		transform: translate(-50%, calc(-100% - 6px));
	}
	/* The lists stand in a bubble of the page's ground: neither the sky nor a star is behind their words. */
	.oo-garden-side {
		margin: 8px;
		padding: var(--oo-space-4);
		clip-path: inset(0 round 24px);
		background-color: var(--oo-bg-surface);
	}
	h2 {
		margin: 0 0 var(--oo-space-2);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: 30px;
		font-style: var(--oo-font-slant, italic);
		font-weight: 500;
		line-height: 1.1;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-garden-told {
		margin-bottom: var(--oo-space-5);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
		line-height: 1.6;
	}
	.oo-garden-lit {
		color: var(--oo-acc-ink);
	}
	.oo-garden-aside {
		color: var(--oo-fg-muted);
		font-family: var(--oo-font-aside);
		font-style: var(--oo-font-slant, italic);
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
	.oo-garden-note {
		margin: var(--oo-space-4) 0 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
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
		/* The weather under the title, over the empty air at the left of the drawing. */
		.oo-garden-today {
			position: absolute;
			z-index: 1;
			top: 172px;
			left: 0;
			max-width: 330px;
			padding-left: 18px;
			pointer-events: none;
		}
		.oo-garden-stars {
			clip-path: polygon(344px 0, 100% 0, 100% 100%, 0 100%, 0 266px, 344px 266px);
		}
		.oo-garden :global(.oo-tablist) {
			position: absolute;
			z-index: 1;
			top: 16px;
			right: 12px;
			/* The crowns come up behind the views: they stand in a bubble of the page's own ground. */
			padding: 4px;
			margin: 0;
			/* Cut round, not given round corners: by night the paper would leave a pale line along them. */
			clip-path: inset(0 round 99px);
			background-color: var(--oo-bg-surface);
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
		.oo-garden[data-view='window'] .oo-garden-today {
			position: relative;
			top: 0;
			max-width: none;
		}
		.oo-garden[data-view='window'] .oo-garden-view {
			min-height: 600px;
		}
		.oo-garden-keep {
			position: sticky;
			bottom: 0;
			align-self: end;
			min-width: 0;
		}
		/* The plot stands over the place where the beetle's words come; they are under the drawing, never on the list. */
		.oo-garden[data-view='plot'] .oo-garden-keep {
			bottom: 48px;
		}
		.oo-garden-voice {
			align-items: end;
			justify-items: center;
			min-height: 48px;
			margin-right: 286px;
		}
		.oo-garden-voice p {
			margin: 0;
			padding: var(--oo-space-2) 84px 10px;
		}
		.oo-garden-side {
			align-self: center;
			margin: 72px 12px 16px 0;
			padding: 16px;
		}
		.oo-garden[data-view='below'] .oo-garden-stage {
			justify-content: flex-start;
		}
	}
</style>
