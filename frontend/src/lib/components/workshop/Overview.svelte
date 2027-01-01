<!--
  Overview.svelte -- the Workshop at a glance: a tile for each page with what
  it holds, the machine now, and what is worth a look. Each figure is read on
  its own: one that fails leaves the others (lib/workshop/overview.ts).
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import Sprite from '$lib/components/sheet/Sprite.svelte';
	import { getGovernorStatus } from '$lib/api/governor';
	import { getHealthDashboard } from '$lib/api/health';
	import { listModels } from '$lib/api/models';
	import { listPlugins } from '$lib/api/plugins';
	import { listSkills } from '$lib/api/skills';
	import { listSyncPeers } from '$lib/api/sync';
	import { getTelemetryTrends } from '$lib/api/telemetry';
	import type { SpriteName } from '$lib/garden/sprites';
	import { DESTINATIONS } from '$lib/nav/destinations';
	import { drawings, style } from '$lib/stores/preferences';
	import { securityModeStatus } from '$lib/stores/securityMode';
	import { asideOf, looksOf, rowsOf, tilesOf, type Figures } from '$lib/workshop/overview';

	const DRAWN: Record<string, SpriteName> = { models: 'beetle', extensions: 'ants', security: 'hedgehog', devices: 'apple', observability: 'worm' };
	const GB = 1e9;

	let read = false;
	let figures: Figures = {
		models: null, inHand: null, plugins: null, skills: null, drafts: null, mode: null, devices: null, requests: null,
		card: null, memoryFree: null, disk: null, missing: []
	};
	$: said = { ...figures, mode: $securityModeStatus.available ? $securityModeStatus.mode : null };
	$: tiles = tilesOf(said);
	$: looks = looksOf(said);
	$: drawn = $style === 'sheet' && $drawings === 'all';
	const pageOf = (id: string) => DESTINATIONS.find((one) => one.id === id);

	function take(some: Partial<Figures>) {
		figures = { ...figures, ...some };
	}

	onMount(() => {
		const asked = [
			listModels().then((all) => take({ models: all.models.length })),
			listPlugins().then((all) => take({ plugins: all.plugins.length })),
			listSkills().then((all) => take({ skills: all.filter((one) => one.status === 'published').length, drafts: all.filter((one) => one.status === 'draft').length })),
			listSyncPeers().then((all) => take({ devices: all.filter((one) => !one.pending).length })),
			getTelemetryTrends(24).then((all) => take({ requests: all.buckets.reduce((sum, one) => sum + one.event_count, 0) })),
			getGovernorStatus().then(({ snapshot }) => take({
				inHand: snapshot.loaded.map((one) => one.name),
				card: snapshot.capacity_gb ? { used: snapshot.vram_in_use_gb, of: snapshot.capacity_gb } : null,
				memoryFree: snapshot.ram_available_mb > 0 ? (snapshot.ram_available_mb * 1048576) / GB : null
			})),
			getHealthDashboard().then((all) => take({
				missing: Object.entries(all.modules).filter(([, there]) => !there).map(([name]) => name),
				disk: all.disk_total_bytes ? { free: all.disk_free_bytes / GB, of: all.disk_total_bytes / GB } : null
			}))
		];
		void Promise.allSettled(asked).then(() => (read = true));
	});
</script>

<header class="oo-over-head">
	<h1>Workshop{#if read}, <span class="oo-title-aside">{asideOf(said)}</span>{/if}</h1>
	<p>What this PC runs for you, and what is worth a look.</p>
</header>

<ul class="oo-over-tiles">
	{#each tiles as tile (tile.page)}
		{@const page = pageOf(tile.page)}
		<li>
			<a href={page?.href}>
				<span class="oo-over-art" aria-hidden="true">
					{#if drawn}<Sprite name={DRAWN[tile.page]} scale={tile.page === 'devices' ? 1 : 2} />{:else}<Icon name={page?.icon ?? 'box'} size="lg" />{/if}
				</span>
				<b>{tile.title}</b>
				<span>{read || tile.said !== 'Not read' ? tile.said : 'Reading'}</span>
				{#if tile.more}<small>{tile.more}</small>{/if}
			</a>
		</li>
	{/each}
</ul>

<div class="oo-over-two">
	<section>
		<h2>Right now</h2>
		<dl>{#each rowsOf(said) as [name, value] (name)}<div><dt>{name}</dt><dd>{value}</dd></div>{/each}</dl>
	</section>
	<section>
		<h2>Worth a look</h2>
		{#if !read}<p role="status">Reading</p>
		{:else if looks.length === 0}<p>Nothing now.</p>
		{:else}
			<ul class="oo-over-looks">
				{#each looks as look (look.title)}<li><div><b>{look.title}</b><span>{look.said}</span></div><a href={look.href}>{look.go}</a></li>{/each}
			</ul>
		{/if}
	</section>
</div>

<style>
	h1 {
		margin: 0;
		font-family: var(--oo-font-serif);
		font-size: clamp(34px, 6vw, 62px);
		font-weight: 500;
		letter-spacing: -0.045em;
		line-height: 1.05;
	}
	h1 span,
	h2 {
		font-family: var(--oo-font-aside);
		font-style: var(--oo-font-slant, italic);
	}
	h2 {
		margin: 0 0 var(--oo-space-2);
		font-size: 28px;
		font-weight: 500;
		letter-spacing: -0.03em;
	}
	p {
		margin: var(--oo-space-2) 0 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-over-tiles {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
		margin: var(--oo-space-5) 0 var(--oo-space-6);
		box-shadow: inset 0 1px 0 var(--oo-fg-decorative), inset 0 -1px 0 var(--oo-fg-decorative);
	}
	.oo-over-tiles a {
		display: flex;
		flex-direction: column;
		height: 100%;
		box-sizing: border-box;
		padding: var(--oo-space-4) var(--oo-space-3);
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
		text-decoration: none;
	}
	.oo-over-tiles li + li a {
		box-shadow: inset 1px 0 0 var(--oo-fg-decorative);
	}
	.oo-over-tiles a:hover {
		background-color: var(--oo-bg-elevated);
	}
	.oo-over-art {
		display: grid;
		height: 130px;
		place-items: center;
	}
	.oo-over-tiles b {
		font-family: var(--oo-font-aside);
		font-size: 20px;
		font-style: var(--oo-font-slant, italic);
		font-weight: 500;
	}
	small {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-xs);
		overflow-wrap: anywhere;
	}
	.oo-over-two {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
		gap: var(--oo-space-6);
	}
	dl {
		margin: 0;
	}
	dl div,
	.oo-over-looks li {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
		padding: var(--oo-space-2) 0;
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
		font-size: var(--oo-text-sm);
	}
	dd {
		margin: 0;
	}
	.oo-over-looks b,
	.oo-over-looks span {
		display: block;
		font-weight: 600;
	}
	.oo-over-looks span {
		color: var(--oo-fg-secondary);
		font-weight: 400;
	}
	.oo-over-looks a {
		flex: none;
		color: var(--oo-acc-ink);
	}
</style>
