<!--
  KnotCard.svelte -- what a knot of the mycelium is: a file of the index with
  the first thing it says, what it holds, the files it names and those that
  name it; or a folder, which opens.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import { Button, IconButton, RowButton } from '$lib/ds';
	import type { IndexKnot } from '$lib/api/mycelium';
	import type { Knot, Link } from '$lib/mycelium/mycelium';

	export let knot: Knot<IndexKnot>;
	export let names: Link<IndexKnot>[] = [];
	export let named: Link<IndexKnot>[] = [];
	/** The files closest to it in meaning, of those drawn; null while they are looked for. */
	export let close: Knot<IndexKnot>[] | null = null;

	const dispatch = createEventDispatcher<{ choose: Knot<IndexKnot>; open: IndexKnot; close: null }>();
	const SHOWN = 6;

	const counted = (count: number, one: string) => `${count.toLocaleString('en')} ${one}${count === 1 ? '' : 's'}`;
	const nameOf = (path: string) => path.split('/').pop() ?? path;
	const dayOf = (seconds: number) => new Date(seconds * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });

	$: file = knot.file;
	$: folder = file.path.includes('/') ? file.path.slice(0, file.path.lastIndexOf('/')) : '';
	$: kin = [
		{ title: 'It names', kind: 'names', list: names.map((link) => ({ knot: link.to, places: link.places })) },
		{ title: 'Named by', kind: 'named', list: named.map((link) => ({ knot: link.from, places: link.places })) }
	].filter((one) => one.list.length > 0);
</script>

<section class="oo-knot" aria-label="What this knot is">
	<header>
		<h2>{nameOf(file.path)}</h2>
		<IconButton icon="x" label="Close" on:click={() => dispatch('close', null)} />
	</header>
	{#if folder}<p class="oo-knot-where">{folder}</p>{/if}
	{#if file.said}<p class="oo-knot-said">{file.said}</p>{/if}
	<dl>
		<div><dt>Holds</dt><dd>{file.files ? `${counted(file.files, 'file')}, ` : ''}{counted(file.passages, 'passage')}{file.lines ? `, ${counted(file.lines, 'line')}` : ''}</dd></div>
		{#if file.changed}<div><dt>Last changed</dt><dd>{dayOf(file.changed)}</dd></div>{/if}
	</dl>
	{#if file.files}<Button size="sm" variant="secondary" on:click={() => dispatch('open', file)}>Open this folder</Button>{/if}
	{#each kin as { title, kind, list } (kind)}
		<h3><i data-kind={kind}></i>{title}, {list.length}</h3>
		<ul>
			{#each list.slice(0, SHOWN) as one (one.knot.file.id)}
				<li>
					<RowButton on:click={() => dispatch('choose', one.knot)}>
						<span>{nameOf(one.knot.file.path)}</span><span class="oo-knot-places">{one.places > 1 ? `${one.places} places` : 'once'}</span>
					</RowButton>
				</li>
			{/each}
		</ul>
		{#if list.length > SHOWN}<p class="oo-knot-where">and {list.length - SHOWN} more, lit on the drawing</p>{/if}
	{/each}
	{#if close && close.length > 0}
		<h3>Closest in meaning</h3>
		<ul>
			{#each close as one (one.file.id)}
				<li><RowButton on:click={() => dispatch('choose', one)}><span>{nameOf(one.file.path)}</span></RowButton></li>
			{/each}
		</ul>
	{/if}
</section>

<style>
	header {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: var(--oo-space-2);
	}
	h2 {
		margin: 0;
		overflow-wrap: anywhere;
		font-family: var(--oo-font-aside);
		font-size: 28px;
		font-style: var(--oo-font-slant, italic);
		font-weight: 500;
		letter-spacing: -0.03em;
		line-height: 1.1;
	}
	h3 {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		margin: var(--oo-space-4) 0 var(--oo-space-1);
		font-size: var(--oo-text-sm);
		font-weight: 600;
	}
	i {
		width: 10px;
		height: 10px;
		border-radius: var(--oo-radius-sm);
	}
	i[data-kind='names'] {
		background-color: var(--oo-myc-names);
	}
	i[data-kind='named'] {
		background-color: var(--oo-myc-named);
	}
	.oo-knot-where,
	.oo-knot-places {
		margin: var(--oo-space-1) 0 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		overflow-wrap: anywhere;
	}
	.oo-knot-said {
		margin: var(--oo-space-3) 0;
		font-family: var(--oo-font-serif);
	}
	dl {
		margin: var(--oo-space-3) 0;
	}
	dl div {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: var(--oo-space-3);
		padding: var(--oo-space-2) 0;
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
		font-size: var(--oo-text-sm);
	}
	dd {
		margin: 0;
		color: var(--oo-fg-secondary);
		text-align: end;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li {
		overflow-wrap: anywhere;
	}
	li .oo-knot-places {
		margin: 0;
		white-space: nowrap;
	}
</style>
