<!--
  WebSources.svelte
  Under an answer, the pages its web search gave it, by the numbers the answer
  cites (`web_sources`): closed at first, one line. Nothing is asked of the
  sites themselves, no icon of theirs is loaded: a page is reached only by
  opening its link.
-->
<script lang="ts">
	import { sourceRows } from '$lib/chat/webSources';

	export let sources: unknown = null;

	$: rows = sourceRows(sources);
</script>

{#if rows.length}
	<details class="oo-web-sources">
		<summary>{rows.length === 1 ? '1 web source' : `${rows.length} web sources`}</summary>
		<ol>
			{#each rows as row (row.n)}
				<li>
					<span class="oo-web-sources-n">[{row.n}]</span>
					<a href={row.url} title={row.url} target="_blank" rel="noopener noreferrer">{row.label}</a>
					{#if row.label !== row.site}<span class="oo-web-sources-site">{row.site}</span>{/if}
				</li>
			{/each}
		</ol>
	</details>
{/if}

<style>
	/* The run summary's own size and colour: the answer's footer, one voice. */
	.oo-web-sources {
		margin: var(--oo-space-2) 0 0;
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-muted);
	}
	summary {
		width: fit-content;
		cursor: pointer;
	}
	ol {
		margin: var(--oo-space-1) 0 0;
		padding: 0;
		list-style: none;
	}
	li {
		display: flex;
		flex-wrap: wrap;
		column-gap: var(--oo-space-2);
		padding: var(--oo-space-1) 0;
	}
	a {
		min-width: 0;
		overflow-wrap: anywhere;
		color: var(--oo-fg-primary);
		text-decoration: underline;
	}
	@media (pointer: coarse) {
		summary,
		a {
			display: flex;
			align-items: center;
			min-height: 44px;
		}
	}
</style>
