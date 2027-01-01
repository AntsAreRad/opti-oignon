<!--
  Memory: what is kept, and where. The onion of the open chat, cut in its
  length; under it the index as a mycelium that is moved by hand; beside them
  what waits for the reader, what is known of them, and the chosen file.

  Every figure is the store's own. One that cannot be read is said so, and
  nothing is drawn in its place.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, InlineError, Input, Range, Select, TextButton } from '$lib/ds';
	import { whileSeen } from '$lib/placed';
	import KnotCard from '$lib/components/memory/KnotCard.svelte';
	import OnionWords from '$lib/components/memory/OnionWords.svelte';
	import MyceliumGround from '$lib/components/memory/MyceliumGround.svelte';
	import MemoryPanel from '$lib/components/panels/MemoryPanel.svelte';
	import PendingWritesReview from '$lib/components/panels/PendingWritesReview.svelte';
	import { parseApiError } from '$lib/api/errorHandler';
	import { listFacts, readOnion, type OnionState } from '$lib/api/memory';
	import { listCorpora, readGrowth, readNear, type Corpus, type Growth, type IndexKnot } from '$lib/api/mycelium';
	import { listCollections } from '$lib/api/rag';
	import type { Knot } from '$lib/mycelium/mycelium';
	import { contextHealth, refreshContextHealth } from '$lib/stores/contextHealth';
	import { selectedModel } from '$lib/stores/chatOptions';
	import { activeConversation, activeConversationId } from '$lib/stores/conversations';
	import { darkMode, isPhone } from '$lib/stores/ui';
	import type { MemoryFact, RAGCollection } from '$lib/types';

	/** How often an open page asks whether the index has moved. */
	const AGAIN_MS = 15_000;

	let corpora: Corpus[] | null = null;
	let corpus = '';
	let under = '';
	let growth: Growth | null = null;
	let failure = '';
	let sought = '';
	let found = 0;
	let drawn = 0;
	let playing = false;
	let chosen: Knot<IndexKnot> | null = null;
	let ground: MyceliumGround | undefined;
	let facts: MemoryFact[] | null = null;
	let collections: RAGCollection[] | null = null;
	let onion: OnionState | null = null;
	let allFacts = false;

	$: held = corpora?.find((one) => one.corpus === corpus);
	$: readable = (corpora ?? []).filter((one) => one.read);
	$: unread = (corpora ?? []).length - readable.length;
	$: chat = $contextHealth.data?.current_conversation;
	$: openTitle = $activeConversationId ? ($activeConversation?.title ?? 'The open chat') : null;
	$: void look($activeConversationId, $selectedModel);
	/** The files closest to the chosen one: an answer that comes once another is chosen is dropped. */
	let close: Knot<IndexKnot>[] | null = null;
	$: void lookNear(chosen);
	let looked: Knot<IndexKnot> | null = null;
	async function lookNear(knot: Knot<IndexKnot> | null) {
		if (knot === looked) return;
		looked = knot;
		close = null;
		if (!knot || knot.file.files) return;
		const found = await readNear(corpus, knot.file.id).catch(() => []);
		if (looked === knot) close = ground?.knotsOf(found.map((one) => one.id)) ?? [];
	}
	$: kin = chosen && ground ? ground.linksOf(chosen) : { names: [], named: [] };

	const counted = (count: number, one: string) => `${count.toLocaleString('en')} ${one}${count === 1 ? '' : 's'}`;

	async function look(conversation: string | null, model: string | null) {
		onion = null;
		void refreshContextHealth(conversation, model);
		if (!conversation) return;
		try {
			const read = await readOnion(conversation);
			if (conversation === $activeConversationId) onion = read;
		} catch {
			// The onion is off, or its store refuses: the drawing says what each layer is, with no figure.
		}
	}

	let asked = 0;
	async function read(name: string, folder: string) {
		const mine = ++asked;
		try {
			const grown = await readGrowth(name, folder);
			if (mine !== asked) return;
			growth = grown;
			failure = '';
		} catch (error) {
			if (mine === asked) failure = parseApiError(error, 'reading the index').message;
		}
	}

	/** Another corpus, or another folder of it: a drawing of its own. */
	function show(name: string, folder = '') {
		corpus = name;
		under = folder;
		growth = null;
		chosen = null;
		void read(name, folder);
	}

	async function follow() {
		const before = held;
		try {
			corpora = await listCorpora();
		} catch (error) {
			failure = parseApiError(error, 'reading the index').message;
			return;
		}
		const now = corpora.find((one) => one.corpus === corpus && one.read);
		if (!now) {
			const first = corpora.filter((one) => one.read).sort((a, b) => (b.files ?? 0) - (a.files ?? 0))[0];
			if (first) show(first.corpus);
			else {
				corpus = '';
				growth = null;
				chosen = null;
			}
		} else if (!growth || before?.files !== now.files || before?.passages !== now.passages || before?.links !== now.links) await read(corpus, under);
	}

	async function readFacts() {
		facts = await listFacts().catch(() => null);
	}

	onMount(() => {
		void follow();
		void readFacts();
		void listCollections().then((said) => (collections = said.collections), () => (collections = null));
		return whileSeen(follow, AGAIN_MS);
	});
</script>

<svelte:head>
	<title>Memory</title>
</svelte:head>

<div class="oo-memory-scroll">
	<div class="oo-memory">
		<div class="oo-memory-main">
			<h1>Memory, <span class="oo-title-aside">what is kept</span></h1>
			<div class="oo-memory-find">
				<Input label="Find a file by its name or its first words" bind:value={sought} on:keydown={(event) => event.key === 'Enter' && ground?.chooseFound()} />
				{#if readable.length > 1}
					<Select label="Index" options={readable.map((one) => ({ value: one.corpus, label: one.name }))} value={corpus}
						on:change={(event) => show(String(event.detail))} />
				{/if}
			</div>
			<p class="oo-memory-note" role="status">
				{#if sought.trim() && growth}{found === 0 ? 'No file of this index says that.' : `${counted(found, 'file')}, ringed below. Enter opens the first.`}{/if}
			</p>

			{#if growth}
				{#key `${corpus} ${under}`}
					<div class="oo-memory-ground">
						<MyceliumGround bind:this={ground} {growth} {sought} bind:chosen bind:count={drawn} bind:playing on:found={(event) => (found = event.detail)}
							on:open={(event) => show(corpus, event.detail.path)}>
							<div slot="onion" class="oo-onion">
								<img src="/memory/{$darkMode ? 'night' : 'day'}/bulb.png" width="300" height="284" alt="" draggable="false" />
								{#if !$isPhone}<OnionWords {onion} {chat} title={openTitle} />{/if}
							</div>
						</MyceliumGround>
					</div>
				{/key}
				{#if $isPhone}<OnionWords {onion} {chat} title={openTitle} listed />{/if}
			{:else if failure}
				<InlineError message={failure} onRetry={follow} />
			{:else if corpora === null}
				<p class="oo-memory-note" role="status">Reading the index</p>
			{:else}
				<div class="oo-memory-empty">
					<img src="/memory/{$darkMode ? 'night' : 'day'}/bulb.png" width="300" height="284" alt="" />
					<p>Nothing is indexed yet. A project's files grow the mycelium: add some to a project, and they appear here.</p>
					<a href="/projects">Open the projects</a>
				</div>
			{/if}

			{#if growth && held}
				<div class="oo-memory-sum">
					<p>
						<b>The mycelium</b>
						{counted(growth.files, 'file')}, {counted(growth.passages, 'passage')}, {counted(growth.links.length, 'link')} between them. All on this PC.
						{#if growth.left > 0}{counted(growth.left, 'file')} more, not drawn.{/if}
						{#if unread > 0}{unread === 1 ? 'Another index' : `${unread} other indexes`} could not be read.{/if}
					</p>
					<div class="oo-memory-time">
						<Button size="sm" variant="secondary" on:click={() => ground?.replay()}>{playing ? 'Stop' : 'Watch it grow'}</Button>
						<Range max={growth.knots.length} value={drawn} label="How many files, from the first that came"
							said={`${drawn} of ${growth.knots.length}`} on:input={(event) => ground?.upTo(event.detail)} />
					</div>
					{#if under}<Button size="sm" on:click={() => show(corpus, under.includes('/') ? under.slice(0, under.lastIndexOf('/')) : '')}>Back up from {under}</Button>{/if}
				</div>
			{/if}
		</div>

		<aside class="oo-memory-side" aria-label="Beside the drawing">
			{#if chosen}
				<KnotCard knot={chosen} names={kin.names} named={kin.named} {close} on:close={() => ground?.choose(null)}
					on:choose={(event) => ground?.choose(event.detail)} on:open={(event) => show(corpus, event.detail.path)} />
			{:else if allFacts}
				<TextButton on:click={() => { allFacts = false; void readFacts(); }}>Back</TextButton>
				<MemoryPanel />
			{:else}
				<PendingWritesReview store="memory" on:decided={readFacts} />
				<section>
					<h2>About you</h2>
					{#if facts === null}<p class="oo-memory-note">The facts cannot be read now.</p>
					{:else if facts.length === 0}<p class="oo-memory-note">Nothing is kept about you.</p>
					{:else}
						<ul>{#each facts.slice(0, 5) as one (one.id)}<li><span>{one.fact}</span><em>{one.category}</em></li>{/each}</ul>
					{/if}
					<TextButton on:click={() => (allFacts = true)}>{facts && facts.length > 5 ? `All ${facts.length} facts` : 'Change them'}</TextButton>
				</section>
				<section>
					<h2>Collections</h2>
					{#if collections === null}<p class="oo-memory-note">The collections cannot be read now.</p>
					{:else if collections.length === 0}<p class="oo-memory-note">No collection yet.</p>
					{:else}
						<ul>{#each collections.slice(0, 6) as one (one.name)}<li><span>{one.name}</span><em>{counted(one.document_count, 'file')}</em></li>{/each}</ul>
					{/if}
					<a href="/workshop/knowledge">Add files and settings</a>
				</section>
				<section>
					<h2>Check</h2>
					<a href="/workshop/verify">Check a text against its sources</a>
				</section>
			{/if}
		</aside>
	</div>
</div>

<style>
	.oo-memory-scroll {
		box-sizing: border-box;
		height: 100%;
		overflow-y: auto;
		container-type: inline-size;
	}
	.oo-memory {
		display: grid;
		grid-template-columns: minmax(0, 1fr) 336px;
		min-height: 100%;
	}
	.oo-memory-main {
		display: flex;
		flex-direction: column;
		min-width: 0;
	}
	h1 {
		margin: 0;
		padding: var(--oo-space-5) var(--oo-space-4) var(--oo-space-3);
		font-family: var(--oo-font-serif);
		font-size: clamp(34px, 6cqw, 62px);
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
		line-height: 1.1;
	}
	.oo-memory-find {
		display: flex;
		align-items: flex-end;
		gap: var(--oo-space-3);
		padding: 0 var(--oo-space-4);
	}
	.oo-memory-find > :global(:first-child) {
		flex: 1;
	}
	.oo-memory-note {
		min-height: 1.4em;
		margin: 0;
		padding: var(--oo-space-1) var(--oo-space-4);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-memory-side .oo-memory-note {
		padding: 0;
	}
	.oo-memory-ground {
		flex: 1;
		min-height: 520px;
		box-shadow: inset 0 1px 0 var(--oo-fg-decorative), inset 0 -1px 0 var(--oo-fg-decorative);
	}
	.oo-memory-ground > :global(.oo-myc) {
		height: 100%;
		min-height: 520px;
	}
	.oo-onion img {
		position: absolute;
		top: 2px;
		left: 650px;
		image-rendering: pixelated;
		pointer-events: none;
	}
	.oo-memory-sum {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
		padding: var(--oo-space-3) var(--oo-space-4);
		font-size: var(--oo-text-sm);
	}
	.oo-memory-time {
		display: flex;
		flex: none;
		align-items: center;
		gap: var(--oo-space-3);
	}
	.oo-memory-sum p {
		margin: 0;
		color: var(--oo-fg-secondary);
	}
	.oo-memory-sum b {
		margin-inline-end: var(--oo-space-2);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: 17px;
		font-style: var(--oo-font-slant, italic);
		font-weight: 400;
	}
	.oo-memory-empty {
		display: grid;
		justify-items: center;
		gap: var(--oo-space-3);
		padding: var(--oo-space-6);
		text-align: center;
	}
	.oo-memory-empty img {
		image-rendering: pixelated;
	}
	.oo-memory-side {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-6);
		min-width: 0;
		padding: var(--oo-space-5) var(--oo-space-4);
		box-shadow: inset 1px 0 0 var(--oo-fg-decorative);
	}
	.oo-memory-side a,
	.oo-memory-empty a {
		color: var(--oo-acc-ink);
		font-size: var(--oo-text-sm);
		text-decoration: underline;
	}
	ul {
		margin: 0 0 var(--oo-space-2);
		padding: 0;
		list-style: none;
	}
	li {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: var(--oo-space-3);
		padding: var(--oo-space-2) 0;
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
		font-size: var(--oo-text-sm);
	}
	li span {
		overflow-wrap: anywhere;
	}
	li em {
		color: var(--oo-fg-secondary);
		font-family: var(--oo-font-aside);
		font-style: var(--oo-font-slant, italic);
		white-space: nowrap;
	}
	@container (max-width: 860px) {
		.oo-memory {
			grid-template-columns: minmax(0, 1fr);
		}
		.oo-memory-side {
			box-shadow: none;
		}
		.oo-memory-ground,
		.oo-memory-ground > :global(.oo-myc) {
			min-height: 400px;
		}
		.oo-memory-find,
		.oo-memory-sum {
			flex-wrap: wrap;
		}
	}
</style>
