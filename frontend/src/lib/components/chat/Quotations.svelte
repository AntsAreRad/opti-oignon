<!--
  Quotations.svelte
  Under an answer, the sentences it quotes of its project's files, each with
  the place where it was found again (`quotations`): closed at first, one
  line. What is not a complete sentence of the file says so, and what the
  answer states otherwise than the sentence it quotes is shown beside it. On
  a wide page those shown beside the answer (Proofs) are left out here.
-->
<script lang="ts">
	import { quotationRows, quotationSummary } from '$lib/chat/quotations';

	export let entries: unknown = null;

	/** The rows shown beside the answer already. */
	export let beside: readonly number[] = [];

	$: rows = quotationRows(entries).filter((_, index) => !beside.includes(index));
	$: summary = quotationSummary(entries, beside);
</script>

{#if rows.length}
	<details class="oo-quotations">
		<summary>{summary}</summary>
		<ul>
			{#each rows as row}
				<li>
					{#if row.said}<q>{row.said}</q>{/if}
					<span class="oo-quotations-place">{row.place}</span>
					{#if row.note}<span class="oo-quotations-note">{row.note}</span>{/if}
					{#if row.differs.length}
						{#if row.stated}<span class="oo-quotations-stated">The answer: {row.stated}</span>{/if}
						{#each row.differs as differs}<span class="oo-quotations-note">{differs}</span>{/each}
					{/if}
				</li>
			{/each}
		</ul>
	</details>
{:else if summary}
	<p class="oo-quotations">{summary}</p>
{/if}

<style>
	/* The run summary's own size and colour: the answer's footer, one voice. */
	.oo-quotations {
		margin: var(--oo-space-2) 0 0;
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-muted);
	}
	summary {
		width: fit-content;
		cursor: pointer;
	}
	ul {
		margin: var(--oo-space-1) 0 0;
		padding: 0;
		list-style: none;
	}
	li {
		padding: var(--oo-space-2) 0;
		overflow-wrap: anywhere;
	}
	q {
		display: block;
		color: var(--oo-fg-primary);
	}
	.oo-quotations-stated {
		display: block;
	}
	.oo-quotations-note {
		display: block;
		color: var(--oo-warning);
	}
	@media (pointer: coarse) {
		summary {
			display: flex;
			align-items: center;
			min-height: 44px;
		}
	}
</style>
