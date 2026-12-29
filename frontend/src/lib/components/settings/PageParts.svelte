<!--
  PageParts.svelte -- the tabs of a Workshop page, from the settings catalog
  (WORKSHOP_PARTS): each a link, to a part of the page or to the page that
  part leads to. Nothing on a page that has no parts.
-->
<script lang="ts">
	import { DESTINATIONS } from '$lib/nav/destinations';
	import { WORKSHOP_PARTS } from '$lib/settings/catalog';

	/** The Workshop page, by the last segment of its URL. */
	export let section: string;
	/** The part shown now, by its id. */
	export let current: string | null = null;

	$: parts = WORKSHOP_PARTS[section] ?? [];
	const pageOf = (id: string) => DESTINATIONS.find((one) => one.id === id)?.href;
</script>

{#if parts.length > 0}
	<nav class="oo-parts" aria-label="Parts of this page">
		{#each parts as part (part.id)}
			<a href={part.page ? pageOf(part.page) : `/workshop/${section}?t=${part.id}`} aria-current={part.id === current ? 'true' : undefined}>{part.label}</a>
		{/each}
	</nav>
{/if}

<style>
	.oo-parts {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-1) var(--oo-space-5);
		max-width: 880px;
		margin: 0 auto var(--oo-space-4);
	}
	a {
		display: inline-flex;
		align-items: center;
		min-height: 32px;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		text-decoration: none;
	}
	a:hover {
		color: var(--oo-fg-primary);
	}
	a[aria-current] {
		box-shadow: inset 0 -2px 0 var(--oo-acc-ink);
		color: var(--oo-fg-primary);
		font-weight: 600;
	}
	@media (pointer: coarse) {
		a {
			min-height: 44px;
		}
	}
</style>
