<!--
  ResumeTiles.svelte -- under Home's composer, what the reader can go back to:
  the last chat, the recent project, the pinned notes (lib/home/resume.ts).
  A tile with nothing to show is not drawn; a list that could not be read is
  nothing to show here, its own page says why. On Home's sheet each tile takes
  the squares it is given, under the drawing of its first thing's specimen.
  A tile that holds one thing is, whole, the way to it: its drawing too.
-->
<script lang="ts">
	import Sprite from '$lib/components/sheet/Sprite.svelte';
	import type { Box } from '$lib/garden/homeSheet';
	import { place } from '$lib/garden/place';
	import type { Specimen } from '$lib/garden/specimens';
	import type { ResumeTile } from '$lib/home/resume';

	export let tiles: ResumeTile[] = [];
	/** The squares of each tile, on the sheet; none elsewhere. */
	export let boxes: Box[] = [];
	export let specimens: Specimen[] = [];
</script>

{#if tiles.length}
	<div class="oo-resume" data-sheet={boxes.length ? 'true' : undefined}>
		{#each tiles as tile, i (tile.id)}
			<section class="oo-resume-tile" data-whole={tile.links.length === 1 ? 'true' : undefined} aria-labelledby={`oo-resume-${tile.id}`} use:place={boxes[i]}>
				{#if boxes[i]}
					<span class="oo-resume-number" aria-hidden="true">{boxes[i].number ?? ''}</span>
					<span class="oo-resume-drawing" aria-hidden="true">
						{#if specimens[i]}<Sprite name={tile.links.length > 1 ? specimens[i].small : specimens[i].large} scale={tile.links.length > 1 && specimens[i].small === 'mushroom' ? 1 : 2} />{/if}
					</span>
				{/if}
				<h2 id={`oo-resume-${tile.id}`}>{tile.heading}</h2>
				<ul>
					{#each tile.links as link (link.id)}
						<li>
							<a href={link.href}>
								<span class="oo-resume-label">{link.label}</span>
								{#if link.when}<span class="oo-resume-when">{link.when}</span>{/if}
							</a>
						</li>
					{/each}
				</ul>
			</section>
		{/each}
	</div>
{/if}

<style>
	.oo-resume {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr));
		gap: var(--oo-space-5) var(--oo-space-6);
	}
	.oo-resume-tile {
		min-width: 0;
	}
	h2 {
		margin: 0 0 var(--oo-space-1);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
		font-weight: 500;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	a {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
		min-height: 44px;
		color: var(--oo-fg-primary);
		text-decoration: none;
	}
	a:hover .oo-resume-label {
		text-decoration: underline;
	}
	/* One thing: its link covers the tile. */
	.oo-resume-tile[data-whole] {
		position: relative;
	}
	.oo-resume-tile[data-whole] a::after {
		position: absolute;
		inset: 0;
		content: '';
	}
	.oo-resume-tile[data-whole]:hover {
		background-color: var(--oo-bg-hover);
	}
	.oo-resume-label {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-resume-when {
		flex: none;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
		font-variant-numeric: tabular-nums;
	}
	/* On the sheet: four squares, the drawing over the words. */
	.oo-resume[data-sheet] {
		display: contents;
	}
	.oo-resume[data-sheet] .oo-resume-tile {
		position: relative;
		display: flex;
		flex-direction: column;
		box-sizing: border-box;
		padding: 0 14px 6px;
	}
	.oo-resume[data-sheet] h2 {
		margin: 0;
		font-weight: 400;
	}
	.oo-resume[data-sheet] .oo-resume-label {
		font-size: var(--oo-text-lg);
		font-weight: 500;
		letter-spacing: -0.015em;
		line-height: 1.2;
	}
	.oo-resume-number {
		position: absolute;
		top: 7px;
		left: 9px;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-2xs);
		line-height: 1.2;
	}
	.oo-resume-drawing {
		display: flex;
		flex: 1;
		align-items: center;
		justify-content: center;
		min-height: 0;
		padding-top: var(--oo-space-3);
	}
	/* On a phone, a rail that scrolls to the screen's edge: the next tile shows by 40 px. Its tiles take a ground of
	   their own, since no column tells them apart there. */
	@media (max-width: 767.98px) {
		.oo-resume {
			display: flex;
			gap: var(--oo-space-3);
			margin-inline: calc(-1 * var(--oo-space-4));
			padding-inline: var(--oo-space-4);
			overflow-x: auto;
			scrollbar-width: none;
		}
		.oo-resume-tile {
			flex: none;
			box-sizing: border-box;
			width: calc(100% - 40px - var(--oo-space-3));
			max-width: 260px;
			padding: var(--oo-space-3) var(--oo-space-4);
			border: 1px solid var(--oo-edge);
			border-radius: 22px;
			background-color: var(--oo-bg-tint-1);
		}
		.oo-resume-tile:nth-child(2) {
			background-color: var(--oo-bg-tint-2);
		}
		.oo-resume-tile:nth-child(3) {
			background-color: var(--oo-bg-tint-3);
		}
		h2,
		.oo-resume-when {
			color: var(--oo-fg-secondary);
		}
	}
</style>
