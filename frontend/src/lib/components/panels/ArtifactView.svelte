<!--
  ArtifactView.svelte -- one artifact as what it is: a page or a drawing in the
  closed frame, a text, a table; or its source.
-->
<script lang="ts">
	import { Button, Tabs } from '$lib/ds';
	import Markdown from '$lib/components/chat/markdown/Markdown.svelte';
	import { frameOf, hasScripts, shownAs, tableOf } from '$lib/chat/artifactViews';
	import type { ArtifactContent } from '$lib/types';

	export let artifact: ArtifactContent;
	export let conversation: string;

	const MODES = [{ id: 'shown', label: 'Shown' }, { id: 'source', label: 'Source' }];

	let mode = 'shown';
	let scripts = false;
	let undrawn = false;

	$: view = shownAs(artifact.artifact_type);
	$: runs = view === 'page' && hasScripts(artifact.content);
	$: table = view === 'table' ? tableOf(artifact.content) : null;
	// Another artifact starts closed again: the leave to run was given to the one before.
	$: begin(artifact.id);

	function begin(_id: string) {
		mode = 'shown';
		scripts = false;
		undrawn = false;
	}
</script>

{#if view}
	<Tabs bind:value={mode} tabs={MODES} variant="underline" size="sm">
		{#if mode === 'source'}
			<pre class="oo-made-source"><code>{artifact.content}</code></pre>
		{:else if view === 'page'}
			{#key `${artifact.id} ${scripts}`}
				<iframe class="oo-made-frame" title={artifact.title} src={frameOf(artifact.id, conversation, scripts)}
					sandbox={scripts ? 'allow-scripts' : ''} referrerpolicy="no-referrer"></iframe>
			{/key}
			{#if runs && !scripts}
				<div class="oo-made-ask">
					<p>This page has scripts, and they are stopped.</p>
					<Button variant="secondary" size="sm" on:click={() => (scripts = true)}>Let them run</Button>
				</div>
			{/if}
			<p class="oo-made-note">Shown in a closed frame: it reaches neither the network, nor your files, nor the app.</p>
		{:else if view === 'drawing'}
			{#if undrawn}
				<p class="oo-made-note" role="status">This drawing cannot be shown: its source is not complete.</p>
			{:else}
				<img class="oo-made-drawing" src={frameOf(artifact.id, conversation)} alt={artifact.title} on:error={() => (undrawn = true)} />
			{/if}
		{:else if view === 'text'}
			<Markdown source={artifact.content} />
		{:else if table}
			<div class="oo-made-table">
				<table>
					<thead><tr>{#each table.head as cell}<th scope="col">{cell}</th>{/each}</tr></thead>
					<tbody>{#each table.rows as row}<tr>{#each row as cell}<td>{cell}</td>{/each}</tr>{/each}</tbody>
				</table>
			</div>
			{#if table.more > 0}<p class="oo-made-note">{table.more} more lines, in the source.</p>{/if}
		{/if}
	</Tabs>
{:else}
	<pre class="oo-made-source"><code>{artifact.content}</code></pre>
{/if}

<style>
	.oo-made-frame,
	.oo-made-drawing {
		display: block;
		width: 100%;
		border: 0;
		box-shadow: 0 0 0 1px var(--oo-fg-decorative);
		border-radius: var(--oo-radius-md);
		/* A page is written for white paper unless it says otherwise. */
		background-color: var(--oo-qr-bg);
	}
	.oo-made-frame {
		height: min(60vh, 34rem);
	}
	.oo-made-drawing {
		height: auto;
		max-height: 60vh;
		object-fit: contain;
	}
	.oo-made-note,
	.oo-made-ask p {
		margin: var(--oo-space-2) 0 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-made-ask {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	.oo-made-source {
		margin: 0;
		padding: var(--oo-space-3);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-code);
		font-family: var(--oo-font-mono);
		font-size: 13px;
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	.oo-made-table {
		overflow: auto;
		max-height: 60vh;
	}
	table {
		border-collapse: collapse;
		font-size: var(--oo-text-sm);
	}
	th,
	td {
		padding: var(--oo-space-1) var(--oo-space-3);
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
		text-align: start;
		white-space: nowrap;
	}
</style>
