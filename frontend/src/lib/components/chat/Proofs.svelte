<!--
  Proofs.svelte
  Beside an answer, where the page is wide enough: each sentence of the
  project's files the answer quotes, level with the statement it bears out,
  which is underlined. What the two say differently is told there. The
  statement's place comes from the server and is found again in the words on
  the page (lib/chat/proofs.ts); a proof whose statement is not on the page,
  or for which there is no room, stays in the list under the answer.
-->
<script lang="ts">
	import { onMount, tick } from 'svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import { markRanges, pageText } from '$lib/chat/marks';
	import { proofsOf, stacked, type Proof } from '$lib/chat/proofs';
	import { quotationRows } from '$lib/chat/quotations';

	export let entries: unknown = null;
	/** The answer's text, as the server read it. */
	export let answer = '';
	/** What shows the answer on the page. */
	export let host: HTMLElement;
	/** The rows shown here, for the list under the answer to leave out. */
	export let beside: number[] = [];

	/** The space before the column and the page's edge after it; the narrowest column, and the widest. */
	const AROUND = 16 + 8;
	const NARROWEST = 168;
	const WIDEST = 208;
	let wide = WIDEST;
	$: if (column) column.style.width = `${wide}px`;
	const GAP = 18;
	let column: HTMLElement;
	let proofs: Proof[] = [];
	let tops: number[] = [];
	let ranges: (Range | null)[] = [];
	let unmark = () => {};
	/** Which laying out is the last asked for: an older one gives way. */
	let turn = 0;

	// By their words: `beside` told to the message hands the same entries back, and they must not be laid out for that.
	$: key = JSON.stringify(entries ?? null);
	$: rows = quotationRows(JSON.parse(key));
	$: if (column) void lay(rows, answer);

	/** Whether a column stands beside the answer, which takes the room there is. */
	function room(): boolean {
		const page = host.closest('.oo-chat-scroll') ?? document.documentElement;
		const left = page.getBoundingClientRect().left + page.clientWidth - host.getBoundingClientRect().right - AROUND;
		wide = Math.min(WIDEST, Math.max(NARROWEST, Math.floor(left)));
		return left >= NARROWEST;
	}

	async function lay(all = rows, text = answer) {
		const mine = ++turn;
		unmark();
		unmark = () => {};
		const page = pageText(host);
		proofs = all.length > 0 && room() ? proofsOf(all, text, page.text) : [];
		ranges = proofs.map((one) => page.range(one.from, one.to));
		beside = proofs.map((one) => one.index);
		await tick();
		if (mine !== turn) return;
		const from = column.getBoundingClientRect().top;
		const cards = Array.from(column.querySelectorAll<HTMLElement>('li'));
		const lines = ranges.map((range) => Math.max(0, (range?.getClientRects()[0]?.top ?? from) - from));
		const heights = cards.map((card) => card.offsetHeight);
		tops = stacked(lines, heights, GAP);
		// The answer is as tall as its proofs: the next one's never meet them.
		const body = column.parentElement;
		if (body) body.style.minHeight = proofs.length ? `${Math.max(...tops.map((top, n) => top + heights[n]))}px` : '';
		const of = (differs: boolean) => ranges.filter((range, n): range is Range => !!range && proofs[n].differs.length > 0 === differs);
		const off = [markRanges('oo-proof', of(false)), markRanges('oo-proof-differs', of(true))];
		unmark = () => off.forEach((take) => take());
	}

	/** Puts a proof level with its line; its statement stands out while the proof is pointed at. */
	function level(node: HTMLElement, given: { top: number; range: Range | null }) {
		let { range } = given;
		let off = () => {};
		const update = (next: typeof given) => {
			node.style.top = `${next.top}px`;
			range = next.range;
		};
		const enter = () => (off = markRanges('oo-proof-on', range ? [range] : []));
		const leave = () => off();
		update(given);
		node.addEventListener('pointerenter', enter);
		node.addEventListener('pointerleave', leave);
		return { update, destroy: leave };
	}

	onMount(() => {
		// The page's room and the answer's own words change: its blocks folded, a panel opened beside it.
		const sizes = new ResizeObserver(() => void lay());
		const words = new MutationObserver(() => void lay());
		const page = host.closest('.oo-chat-scroll');
		const body = column.parentElement;
		if (page) sizes.observe(page);
		sizes.observe(host);
		words.observe(host, { childList: true, subtree: true });
		return () => {
			turn += 1;
			sizes.disconnect();
			words.disconnect();
			unmark();
			// The answer is as tall as its words again.
			if (body) body.style.minHeight = '';
		};
	});
</script>

<aside class="oo-proofs" bind:this={column} aria-label="Sentences this reply stands on" hidden={proofs.length === 0}>
	<ul>
		{#each proofs as proof, n (proof.index)}
			<li data-differs={proof.differs.length > 0 ? 'true' : undefined} use:level={{ top: tops[n] ?? 0, range: ranges[n] ?? null }}>
				<q>{proof.said}</q>
				<span class="oo-proofs-place">{proof.place}</span>
				{#if proof.state === 'whole'}<span class="oo-proofs-found"><Icon name="check" size="sm" />Found in the file</span>{/if}
				{#if proof.note}<span class="oo-proofs-note">{proof.note}</span>{/if}
				{#each proof.differs as differs}<span class="oo-proofs-note">{differs}</span>{/each}
			</li>
		{/each}
	</ul>
</aside>

<style>
	.oo-proofs {
		position: absolute;
		top: 0;
		left: calc(100% + 16px);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
		line-height: 1.45;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li {
		position: absolute;
		left: 0;
		box-sizing: border-box;
		width: 100%;
		padding-left: var(--oo-space-3);
		box-shadow: inset 1px 0 0 var(--oo-fg-decorative);
		overflow-wrap: anywhere;
	}
	li[data-differs='true'] {
		box-shadow: inset 2px 0 0 var(--oo-warning);
	}
	q {
		display: block;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: var(--oo-text-sm);
		font-style: var(--oo-font-slant, italic);
	}
	span {
		display: block;
	}
	.oo-proofs-place {
		margin-top: 2px;
	}
	.oo-proofs-found {
		display: flex;
		align-items: center;
		gap: var(--oo-space-1);
		color: var(--oo-success);
	}
	.oo-proofs-note {
		color: var(--oo-warning);
	}
	:global(::highlight(oo-proof)) {
		text-decoration: underline 1px var(--oo-acc-mark);
		text-underline-offset: 4px;
	}
	:global(::highlight(oo-proof-differs)) {
		text-decoration: underline 1px var(--oo-warning);
		text-underline-offset: 4px;
	}
	:global(::highlight(oo-proof-on)) {
		background-color: var(--oo-bg-hover);
	}
</style>
