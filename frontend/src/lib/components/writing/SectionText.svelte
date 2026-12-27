<!--
  SectionText.svelte -- one section of a long document: its title and what it must say, its paragraphs, and what each
  sentence stands on. A sentence's mark opens the complete source sentence, with where it is; a paragraph is changed in
  the person's words, and what is typed is kept until it is saved or left on purpose.
-->
<script lang="ts">
	import { onDestroy, tick } from 'svelte';
	import Button from '$lib/ds/Button.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import InlineMark from '$lib/ds/InlineMark.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import type { LongDocument, Operation, SectionReport } from '$lib/api/writing';
	import { isPhone } from '$lib/stores/ui';
	import { MARK, kindOf, moved, placeOf, typed, whyNot } from '$lib/writing/words';

	export let held: LongDocument;
	export let name: string;
	export let depth: number;
	/** The model is writing: no other section can be asked. */
	export let working = false;
	/** This section is the one being written. */
	export let writing = false;
	export let report: SectionReport | undefined = undefined;
	/** Each gives why it was refused; '' when it was done. */
	export let change: (operations: Operation[]) => Promise<string>;
	export let changeText: (block: string, text: string, was: string) => Promise<string>;
	export let addText: (text: string) => Promise<string>;
	export let own: (block: string, at: number, own: boolean) => Promise<string>;
	export let write: () => void;
	/** Words that were typed in a section that is gone. */
	export let left: (text: string) => void;

	$: section = held.document.sections[name];
	$: leaf = section.children.length === 0;
	$: words = (block: string) => held.document.blocks[block].sentences.map((one) => one.text).join(' ');

	/** The sentence whose source is shown: its block and its place. */
	let shown = '';
	/** The paragraph being changed; '+' for a new one. */
	let editing = '';
	let was = '';
	/** The paragraph as another page left it, shown beside what is typed; saving again replaces it. */
	let theirs = '';
	let draft = '';
	const plain = () => ({ title: section.title, goal: section.goal, points: section.points, words: section.words });
	let planning = false;
	let opened = { title: '', goal: '', points: [] as string[], words: 0 };
	let fields = { title: '', goal: '', points: '', words: '' as string | number };
	let failure = '';
	let saving = false;
	let pending: Promise<void> | null = null;

	/** The paragraph being changed is no longer there: what is typed goes on as a new one. */
	$: orphan = editing !== '' && editing !== '+' && !section.blocks.includes(editing);

	const form = () => ({
		title: fields.title.trim(),
		goal: fields.goal.trim(),
		points: fields.points.split('\n').map((one) => one.trim()).filter(Boolean),
		words: Math.max(0, Math.round(Number(fields.words) || 0))
	});
	const wordsTyped = () => editing !== '' && draft.trim() !== was.trim();
	const planTyped = () => planning && Object.keys(typed(opened, opened, form()).fields).length > 0;

	/** Whether something typed here is not saved. */
	export const dirty = () => wordsTyped() || planTyped();

	/** What is typed here saved; whether all of it is. */
	export async function flush(): Promise<boolean> {
		if (pending) await pending;
		// Over another page's words, only the person's own Save.
		if (wordsTyped() && !theirs) await save();
		if (planTyped()) await savePlan();
		return !dirty();
	}

	async function run(act: () => Promise<string>, then: () => void) {
		if (saving) return;
		saving = true;
		pending = act().then((why) => {
			failure = why;
			saving = false;
			pending = null;
			if (!why) then();
		});
		await pending;
	}

	/** The words of a paragraph put in the field; those typed in another are saved first, and kept there if they cannot be. */
	async function edit(block: string) {
		if (pending) await pending;
		if (wordsTyped() && !theirs) await save();
		if (wordsTyped()) return;
		editing = block;
		was = draft = block === '+' ? '' : words(block);
		theirs = '';
		failure = '';
	}

	async function save() {
		const [block, text, before] = [editing, draft, was];
		if (!wordsTyped()) {
			editing = '';
			return;
		}
		await run(
			() => (block === '+' || !section.blocks.includes(block) ? addText(text) : changeText(block, text, before)),
			() => (editing = '')
		);
		await tick();
		if (editing === block && section.blocks.includes(block) && words(block) !== before) was = theirs = words(block);
	}

	function plan() {
		if (planning) return;
		opened = plain();
		fields = { ...opened, points: opened.points.join('\n'), words: opened.words || '' };
		planning = true;
		failure = '';
	}

	async function savePlan() {
		const { fields: changed, clash } = typed(opened, plain(), form());
		if (clash) {
			failure = 'Changed elsewhere meanwhile: not saved, so as not to replace it. Cancel shows what is there now.';
			return;
		}
		if (Object.keys(changed).length === 0) {
			planning = false;
			return;
		}
		await run(
			() => change([{ op: 'edit_section', id: name, ...changed }]),
			() => (planning = false)
		);
	}

	$: up = moved(held.document, name, -1);
	$: down = moved(held.document, name, 1);

	function choose(id: string) {
		if (id === 'plan') plan();
		else if (id === 'words') void edit('+');
		else if (id === 'inside') void run(() => change([{ op: 'add_section', in: name, after: section.children.at(-1) ?? null, title: 'New section' }]), () => {});
		else if (id === 'up' && up) void run(() => change([up as Operation]), () => {});
		else if (id === 'down' && down) void run(() => change([down as Operation]), () => {});
		else if (id === 'remove') void run(() => change([{ op: 'remove_section', id: name }]), () => {});
	}

	// The section went while words were typed in it, from another page: they are handed back, not lost.
	onDestroy(() => {
		if (wordsTyped()) left(draft);
		if (planTyped()) left(Object.values(typed(opened, opened, form()).fields).flat().join('\n'));
	});
</script>

<section class="oo-written" data-writing={writing || undefined} aria-labelledby={`oo-written-${name}`} aria-busy={writing}>
	<div class="oo-written-head">
		<svelte:element this={`h${Math.min(depth + 1, 6)}`} id={`oo-written-${name}`} class="oo-written-title" data-depth={Math.min(depth, 3)}>
			<span class="oo-written-number">{held.numbers[name]}</span>
			{section.title}
		</svelte:element>
		<div class="oo-written-acts">
			{#if leaf}
				<Button variant="ghost" shape="pill" size="sm" disabled={working || editing !== ''} on:click={write}>
					{section.blocks.length ? 'Write again' : 'Write'}
				</Button>
			{/if}
			<Menu
				label={`More for ${section.title}`}
				icon="more"
				size={$isPhone ? 'lg' : 'md'}
				items={[
					{ id: 'plan', label: 'Change what it says', icon: 'pencil' },
					{ id: 'words', label: 'Add a paragraph', icon: 'plus' },
					{ id: 'inside', label: 'Add a section inside', icon: 'plus' },
					{ id: 'up', label: 'Move up', icon: 'chevron-up', disabled: !up },
					{ id: 'down', label: 'Move down', icon: 'chevron-down', disabled: !down },
					{ id: 'remove', label: 'Remove the section', icon: 'trash', danger: true }
				]}
				on:select={(event) => choose(event.detail)}
			/>
		</div>
	</div>

	{#if planning}
		<form class="oo-written-plan" on:submit|preventDefault={savePlan}>
			<Input label="Title" bind:value={fields.title} required />
			<Input label="What it must establish" bind:value={fields.goal} />
			<Input type="textarea" label="Points to cover, one a line" rows={4} bind:value={fields.points} />
			<Input type="number" label="Length, in words" bind:value={fields.words} />
			<div class="oo-written-row">
				<Button type="submit" variant="primary" shape="pill" loading={saving} disabled={!fields.title.trim()}>Save</Button>
				<Button variant="ghost" shape="pill" on:click={() => (planning = false)}>Cancel</Button>
			</div>
		</form>
	{:else if section.goal || (section.points.length && !section.blocks.length)}
		<div class="oo-written-goal">
			{#if section.goal}<p>{section.goal}</p>{/if}
			{#if section.points.length && !section.blocks.length}
				<ul>{#each section.points as point}<li>{point}</li>{/each}</ul>
			{/if}
		</div>
	{/if}

	{#if writing}<p class="oo-written-now" role="status">Writing this section...</p>{/if}
	{#if whyNot(report)}<p class="oo-written-now">{whyNot(report)}</p>{/if}

	{#each section.blocks as block (block)}
		{#if editing === block}
			<form class="oo-written-plan" on:submit|preventDefault={save}>
				<Input
					type="textarea"
					label="Paragraph"
					hint="A sentence you leave or reword keeps its source, compared again. No words, and the paragraph goes."
					rows={Math.min(14, Math.ceil(was.length / 80) + 2)}
					disabled={saving}
					bind:value={draft}
				/>
				{#if theirs}
					<div class="oo-written-theirs">
						<p>Changed elsewhere meanwhile. It now reads:</p>
						<blockquote>{theirs}</blockquote>
						<p>Save puts yours in its place; Cancel keeps it.</p>
					</div>
				{/if}
				<div class="oo-written-row">
					<Button type="submit" variant="primary" shape="pill" loading={saving}>Save</Button>
					<Button variant="ghost" shape="pill" on:click={() => (editing = '')}>Cancel</Button>
				</div>
			</form>
		{:else}
			<div class="oo-written-block" id={`written-${block}`} tabindex="-1">
				<p>
					{#each held.document.blocks[block].sentences as one, at}
						{@const state = held.states[block][at]}
						{@const key = `${block}:${at}`}
						<span class="oo-said" data-state={state} data-open={shown === key || undefined}>{one.text}</span>
						<InlineMark
							label={`${MARK[state].means}: ${one.text.slice(0, 80)}`}
							title={MARK[state].means}
							expanded={shown === key}
							alert={state === 'differs' || state === 'lost'}
							on:click={() => (shown = shown === key ? '' : key)}>{MARK[state].mark}</InlineMark
						>{' '}
					{/each}
				</p>
				<IconButton icon="pencil" label="Change this paragraph" size={$isPhone ? 'lg' : 'md'} on:click={() => void edit(block)} />
			</div>
			{#if shown.startsWith(`${block}:`)}
				{@const at = Number(shown.slice(block.length + 1))}
				{@const one = held.document.blocks[block].sentences[at]}
				{#if one}
					<div class="oo-said-source" role="region" aria-label="What this sentence stands on">
						{#each one.differs as gap}
							<div class="oo-said-gap">
								<strong>{kindOf(gap.kind)}</strong>
								<dl>
									<dt>Here</dt>
									<dd>{gap.statement || (gap.kind === 'number' ? 'no figure' : 'nothing of the kind')}</dd>
									<dt>Source</dt>
									<dd>{gap.sentence || (gap.kind === 'number' ? 'no figure' : 'nothing of the kind')}</dd>
								</dl>
							</div>
						{/each}
						{#each one.supports as source}
							<blockquote>
								<p>{source.said}</p>
								<cite>{placeOf(source)}{source.lost ? ' -- no longer in the file' : ''}</cite>
							</blockquote>
						{:else}
							<p>
								{#if one.own === 'link'}
									The model says this sentence states no fact, only links two ideas. Nothing checks it: read it.
								{:else if one.own}
									You said this sentence needs no source.
								{:else}
									No sentence of the files was given for it.
								{/if}
							</p>
							<Button
								variant="secondary"
								shape="pill"
								size="sm"
								disabled={saving}
								on:click={() => run(() => own(block, at, one.own !== true), () => {})}
							>
								{one.own === true ? 'It needs a source' : 'It needs no source'}
							</Button>
						{/each}
					</div>
				{/if}
			{/if}
		{/if}
	{/each}

	{#if editing === '+' || orphan}
		<form class="oo-written-plan" on:submit|preventDefault={save}>
			<Input
				type="textarea"
				label="New paragraph"
				hint={orphan ? 'The paragraph you were changing was replaced or removed meanwhile. Your words are here: saving adds them.' : undefined}
				rows={orphan ? 8 : 5}
				disabled={saving}
				bind:value={draft}
			/>
			<div class="oo-written-row">
				<Button type="submit" variant="primary" shape="pill" loading={saving} disabled={!draft.trim()}>Save</Button>
				<Button variant="ghost" shape="pill" on:click={() => (editing = '')}>Cancel</Button>
			</div>
		</form>
	{/if}
	{#if failure}<InlineError message={failure} />{/if}
</section>

<style>
	.oo-written-theirs blockquote {
		margin: var(--oo-space-1) 0;
		color: var(--oo-fg-primary);
		white-space: pre-wrap;
	}
	.oo-written-theirs p {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-written:not(:last-child) {
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
	}
	.oo-written {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		padding: var(--oo-space-5) 0;
	}
	.oo-written-head,
	.oo-written-block {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	.oo-written-title {
		flex: 1;
		min-width: 0;
		margin: 0;
		overflow-wrap: anywhere;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-xl);
		font-weight: 400;
		line-height: var(--oo-leading-tight);
	}
	.oo-written-title[data-depth='2'],
	.oo-written-title[data-depth='3'] {
		font-size: var(--oo-text-lg);
	}
	.oo-written-number {
		margin-right: var(--oo-space-1);
		color: var(--oo-fg-secondary);
		font-size: 0.8em;
	}
	.oo-written-acts,
	.oo-written-row {
		display: flex;
		flex: none;
		align-items: center;
		gap: var(--oo-space-2);
	}
	.oo-written-plan {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
	}
	.oo-written-goal,
	.oo-written-now {
		max-width: 68ch;
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		line-height: 1.5;
	}
	.oo-written-goal p {
		margin: 0;
	}
	.oo-written-goal ul {
		margin: var(--oo-space-2) 0 0;
		padding-left: var(--oo-space-5);
		list-style: disc;
	}
	.oo-written-block > p {
		flex: 1;
		max-width: 68ch;
		min-width: 0;
		margin: 0;
		overflow-wrap: anywhere;
		color: var(--oo-fg-primary);
		line-height: 1.7;
	}
	.oo-said[data-state='differs'],
	.oo-said[data-state='lost'] {
		text-decoration: underline;
		text-decoration-color: var(--oo-fg-stop);
		text-decoration-thickness: 1px;
		text-underline-offset: 4px;
	}
	.oo-said[data-open] {
		background-color: var(--oo-bg-hover);
	}
	.oo-said-source {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: var(--oo-space-3);
		max-width: 68ch;
		padding: var(--oo-space-3) var(--oo-space-4);
		border-left: 2px solid var(--oo-fg-decorative);
		font-size: var(--oo-text-sm);
		line-height: 1.5;
	}
	.oo-said-source :is(p, dl, dd, blockquote) {
		margin: 0;
	}
	.oo-said-gap dl {
		display: grid;
		grid-template-columns: auto minmax(0, 1fr);
		gap: var(--oo-space-1) var(--oo-space-3);
	}
	.oo-said-gap dt,
	.oo-said-source cite {
		color: var(--oo-fg-secondary);
		font-style: normal;
	}
	.oo-said-source cite {
		overflow-wrap: anywhere;
	}
</style>
