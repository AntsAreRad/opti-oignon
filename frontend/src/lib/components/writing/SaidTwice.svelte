<!--
  SaidTwice.svelte -- the sentences of a long document that say one thing two ways, side by side.

  Whether both speak of the same thing, and which is right, is for the person to say. Nothing is shown when no pair was
  found, which does not say that the document agrees with itself.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import type { LongDocument } from '$lib/api/writing';
	import { kindOf, still, type pairsOf } from '$lib/writing/words';

	export let held: LongDocument;
	export let clashes: ReturnType<typeof pairsOf>;
	/** Whether every sentence was compared. */
	export let whole = true;

	const SHOWN = 5;
	let all = false;

	/** A pair one side of which was changed since is no longer one. */
	$: pairs = still(held, clashes);

	function go(block: string) {
		const there = document.getElementById(`written-${block}`);
		there?.scrollIntoView({ block: 'center' });
		there?.focus({ preventScroll: true });
	}
</script>

{#if !pairs.length && !whole}
	<p class="oo-twice-part">This document is too long to be compared with itself all through.</p>
{:else if pairs.length}
	<section class="oo-twice" aria-labelledby="oo-twice">
		<h2 id="oo-twice">Said two ways</h2>
		<p>
			Nearly the same sentence, with another figure or a denial. If both speak of the same thing, one of them is wrong.
			{#if !whole}Only a part of the document was compared: there may be others.{/if}
		</p>
		<ul>
			{#each all ? pairs : pairs.slice(0, SHOWN) as pair}
				<li>
					<strong>{kindOf(pair.differs[0].kind)}</strong>
					{#each pair.sides as side}
						<div class="oo-twice-side">
							<blockquote>
								<p>{side.text}</p>
								<cite>{held.numbers[side.home]} {held.document.sections[side.home].title}</cite>
							</blockquote>
							<Button variant="ghost" shape="pill" size="sm" ariaLabel={`Go to: ${side.text.slice(0, 80)}`} on:click={() => go(side.block)}
								>Go there</Button
							>
						</div>
					{/each}
				</li>
			{/each}
		</ul>
		{#if pairs.length > SHOWN && !all}
			<Button variant="secondary" shape="pill" size="sm" on:click={() => (all = true)}>Show the {pairs.length - SHOWN} others</Button>
		{/if}
	</section>
{/if}

<style>
	h2 {
		margin: 0;
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-xl);
		font-weight: 400;
	}
	.oo-twice-part {
		margin: 0;
	}
	.oo-twice > p {
		margin: var(--oo-space-1) 0 var(--oo-space-3);
	}
	.oo-twice-part,
	.oo-twice > p {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	ul {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		margin: 0 0 var(--oo-space-3);
		padding: 0;
		list-style: none;
	}
	li {
		padding-left: var(--oo-space-3);
		border-left: 2px solid var(--oo-fg-decorative);
	}
	li strong {
		font-size: var(--oo-text-sm);
	}
	.oo-twice-side {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	blockquote {
		min-width: 0;
		margin: var(--oo-space-2) 0 0;
	}
	blockquote p {
		margin: 0;
		overflow-wrap: anywhere;
	}
	cite {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		font-style: normal;
	}
</style>
