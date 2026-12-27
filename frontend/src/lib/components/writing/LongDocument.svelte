<!--
  LongDocument.svelte -- a long document: its plan and its text on one page, written a section at a time.

  Every change is sent with the revision it was made from. While the model writes, its state is asked each second and
  the document read again when it moved, so a section appears as soon as it is written. A change refused because the
  document moved is done again once, over what is there now, if what it names is still what the person saw; otherwise
  it is said, and what was typed stays. Leaving the page saves what is typed first, and stays when it cannot.
-->
<script lang="ts">
	import { beforeNavigate, goto } from '$app/navigation';
	import { onDestroy, onMount } from 'svelte';
	import Button from '$lib/ds/Button.svelte';
	import ConfirmDialog from '$lib/ds/ConfirmDialog.svelte';
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import Input from '$lib/ds/Input.svelte';
	import Menu from '$lib/ds/Menu.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import ModelSelector from '$lib/components/chat/ModelSelector.svelte';
	import Margin from '$lib/components/sheet/Margin.svelte';
	import SaidTwice from './SaidTwice.svelte';
	import SectionText from './SectionText.svelte';
	import * as api from '$lib/api/writing';
	import type { LongDocument, Operation, WritingJob } from '$lib/api/writing';
	import { titleParts } from '$lib/chat/titleParts';
	import { BESIDE } from '$lib/garden/margin';
	import { seasonOf } from '$lib/garden/specimens';
	import { automaticModel } from '$lib/projects/words';
	import { availableModels, effectiveModel, loadOptions, selectedModel, selectedPreset } from '$lib/stores/chatOptions';
	import { style } from '$lib/stores/preferences';
	import { activeProjectDetail, selectProject } from '$lib/stores/projects';
	import { isPhone } from '$lib/stores/ui';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { foundSaid, pairsOf, proposed, reading, standing, typed, unreadFiles, untouched } from '$lib/writing/words';

	export let project: string;
	export let id: string;

	const EACH_MS = 1000;
	const beside = BESIDE[seasonOf(new Date())];
	let held: LongDocument | null = null;
	let job: WritingJob | null = null;
	let failure = '';
	let missing = false;
	/** What the last act could not do, and what a look at the files found. */
	let refused = '';
	let said = '';
	let busy = false;
	let gone = false;
	let timer: ReturnType<typeof setTimeout> | undefined;
	/** The plan the person left or used: its job is not offered again. */
	let answered: WritingJob | null = null;
	let describing = false;
	let fields = { title: '', brief: '' };
	let opened = { title: '', brief: '' };
	/** The sections on the page, and words typed in one that is gone. */
	const parts: Record<string, SectionText | null> = {};
	let leftWords: string[] = [];
	let leaving = false;
	/** The sentences that say one thing two ways, as they were when they were compared. */
	let clashes: ReturnType<typeof pairsOf> = [];
	let compared = 0;
	let whole = true;
	let deleting = false;
	let deleteFailure: string | null = null;

	$: sheet = $style === 'sheet' && !$isPhone;
	$: detail = $activeProjectDetail?.id === project ? $activeProjectDetail : null;
	$: model = $selectedModel || automaticModel(detail, $selectedPreset, $availableModels, $effectiveModel);
	$: [named, aside] = titleParts(held?.document.title ?? '');
	$: sections = held ? reading(held.document) : [];
	$: empty = held ? held.order.filter((name) => !held?.document.sections[name].blocks.length) : [];
	$: working = job?.state === 'running';
	$: offered = job?.kind === 'plan' && job.state === 'done' && job.operations.length && job !== answered ? proposed(job.operations) : [];

	const why = (error: unknown) =>
		httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');

	function show(now: LongDocument) {
		if (gone || (held && now.revision < held.revision)) return;
		held = now;
		follow(now.job);
		if (now.revision !== compared) void compare(now.revision);
	}

	/** The document compared with itself, apart from what is shown: a page waits for no comparison. */
	async function compare(revision: number) {
		compared = revision;
		try {
			const found = await api.readClashes(project, id);
			if (held && found.revision === held.revision) [clashes, whole] = [pairsOf(held, found.clashes), found.whole];
			// It moved while it was compared: read again, and compared as it is now.
			else if (held && found.revision > held.revision) await read();
		} catch {
			// The pairs whose sentences did not move stay; compared again at the next change.
			if (compared === revision) compared = 0;
		}
	}

	function follow(now: WritingJob | null) {
		// The same finished plan, read again, is the one already answered.
		if (!(answered && now && now.kind === 'plan' && now.state === 'done' && JSON.stringify(now) === JSON.stringify(answered))) job = now;
		clearTimeout(timer);
		if (now?.state === 'running' && !gone) timer = setTimeout(ask, EACH_MS);
	}

	async function ask() {
		try {
			const now = await api.readWritingJob(project, id);
			if (gone) return;
			if (held && now.revision !== held.revision) show(await api.readLongDocument(project, id));
			else follow(now.job);
		} catch {
			// The server may be back in a moment: asked again, more slowly.
			if (!gone) timer = setTimeout(ask, 5 * EACH_MS);
		}
	}

	async function read() {
		failure = '';
		try {
			show(await api.readLongDocument(project, id));
		} catch (error) {
			missing = httpRefusal(error)?.status === 404;
			failure = why(error);
		}
	}

	const MOVED = 'This was changed elsewhere meanwhile: look at it, then do this again.';

	/** An act on the document as it is held: '' when done, else why not. `again` says whether it may be done over a
	 *  document, the one held or, when it moved, the one there now. */
	async function act(
		send: (revision: number) => Promise<LongDocument>,
		again: (now: LongDocument) => boolean
	): Promise<string> {
		if (!held) return 'The document is not read yet';
		refused = said = '';
		if (!again(held)) return MOVED;
		try {
			show(await send(held.revision));
			return '';
		} catch (error) {
			if (httpRefusal(error)?.status !== 409) return why(error);
		}
		try {
			const now = await api.readLongDocument(project, id);
			show(now);
			if (!again(now)) return MOVED;
			show(await send(now.revision));
			return '';
		} catch (error) {
			return why(error);
		}
	}

	async function change(operations: Operation[]): Promise<string> {
		const seen = held?.document;
		const why = await act(
			(revision) => api.changeLongDocument(project, id, revision, operations),
			(now) => seen !== undefined && untouched(seen, now.document, operations)
		);
		if (!why && operations[0]?.op === 'remove_section') said = 'Section removed. Undo brings it back.';
		return why;
	}
	const changeText = (block: string, text: string, was: string) =>
		act(
			(revision) => api.changeParagraph(project, id, revision, block, text),
			(now) => now.document.blocks[block]?.sentences.map((one) => one.text).join(' ') === was
		);

	async function start(call: () => Promise<{ job: WritingJob }>) {
		refused = said = '';
		if (!model) {
			refused = 'No model is chosen, and none answers by itself.';
			return;
		}
		try {
			follow((await call()).job);
		} catch (error) {
			refused = why(error);
		}
	}

	const plan = () => start(() => api.askPlan(project, id, model));
	const write = (section?: string) => start(() => api.writeSections(project, id, model, section));

	async function stop() {
		try {
			await api.stopWriting(project, id);
		} catch (error) {
			refused = `Not stopped: ${why(error)}`;
		}
	}

	async function use() {
		const wanted = job;
		if (!wanted) return;
		busy = true;
		refused = await change(wanted.operations);
		if (!refused) answered = wanted;
		busy = false;
	}

	async function add() {
		if (!held) return;
		refused = await change([{ op: 'add_section', in: null, after: held.document.roots.at(-1) ?? null, title: 'New section' }]);
	}

	async function check() {
		busy = true;
		refused = said = '';
		try {
			const now = await api.checkSources(project, id);
			show(now);
			said = foundSaid(now.found);
		} catch (error) {
			refused = `The sources were not checked: ${why(error)}`;
		}
		busy = false;
	}

	async function download() {
		try {
			const url = URL.createObjectURL(await api.longDocumentPage(project, id));
			const link = document.createElement('a');
			link.href = url;
			link.download = `${(held?.document.title ?? 'document').slice(0, 80)}.md`;
			link.click();
			setTimeout(() => URL.revokeObjectURL(url), 1000);
		} catch (error) {
			refused = `Not downloaded: ${why(error)}`;
		}
	}

	async function remove() {
		busy = true;
		deleteFailure = null;
		try {
			await api.deleteLongDocument(project, id);
			gone = true;
			await goto(`/projects/${encodeURIComponent(project)}`);
		} catch (error) {
			deleteFailure = why(error);
		}
		busy = false;
	}

	async function describe() {
		if (!held) return;
		const now = { title: held.document.title, brief: held.document.brief };
		const { fields: changed, clash } = typed(opened, now, { title: fields.title.trim(), brief: fields.brief.trim() });
		if (clash) {
			refused = MOVED;
			return;
		}
		busy = true;
		if (Object.keys(changed).length) refused = await change([{ op: 'edit_document', ...changed }]);
		if (!refused) describing = false;
		busy = false;
	}

	const describingTyped = () => describing && (fields.title.trim() !== opened.title || fields.brief.trim() !== opened.brief);
	const dirty = () => leftWords.length > 0 || describingTyped() || Object.values(parts).some((one) => one?.dirty());

	async function flush(): Promise<boolean> {
		if (describingTyped()) await describe();
		for (const one of Object.values(parts)) await one?.flush();
		return !dirty();
	}

	// What is typed is saved before the page is left; when it cannot be, the page stays, and says why where it was typed.
	// Closing the window asks first: the browser waits for no save.
	beforeNavigate((navigation) => {
		if (gone || leaving || !dirty()) return;
		navigation.cancel();
		if (navigation.type === 'leave' || navigation.willUnload) return;
		void flush().then((saved) => {
			if (!saved) {
				if (leftWords.length) refused = 'Words typed in a section that is gone are below: copy them or forget them, then leave.';
				return;
			}
			leaving = true;
			if (navigation.type === 'popstate') history.go(navigation.delta);
			else if (navigation.to) void goto(navigation.to.url);
		});
	});

	async function step(redo: boolean) {
		const revision = held?.revision;
		refused = await act(
			(at) => api.undoLongDocument(project, id, at, redo),
			(now) => now.revision === revision
		);
	}

	async function choose(event: CustomEvent<string>) {
		if (event.detail === 'about' && held) {
			if (describing) return;
			opened = { title: held.document.title, brief: held.document.brief };
			fields = { ...opened };
			describing = true;
		} else if (event.detail === 'undo' || event.detail === 'redo') await step(event.detail === 'redo');
		else if (event.detail === 'check') await check();
		else if (event.detail === 'download') await download();
		else if (event.detail === 'delete') {
			deleteFailure = null;
			deleting = true;
		}
	}

	onMount(() => {
		void loadOptions();
		void selectProject(project);
		void read();
	});
	onDestroy(() => {
		gone = true;
		clearTimeout(timer);
	});
</script>

<svelte:head>
	<title>{held?.document.title ?? 'Long document'}</title>
</svelte:head>

<div class="oo-project-scroll" data-sheet={sheet ? 'true' : undefined}>
	<div class="oo-project">
		<a class="oo-long-back" href={`/projects/${encodeURIComponent(project)}`}>{detail?.name ?? 'The project'}</a>
		{#if held}
			<header>
				<div>
					<h1>{named}{#if aside}<span class="oo-title-aside">{aside}</span>{/if}</h1>
					{#if held.document.brief && !describing}<p>{held.document.brief}</p>{/if}
				</div>
				<Menu
					label="More for this document"
					icon="more"
					size={$isPhone ? 'lg' : 'md'}
					items={[
						{ id: 'about', label: 'Change what it is about', icon: 'pencil' },
						{ id: 'undo', label: 'Undo the last change', icon: 'retry', disabled: !held.undo },
						{ id: 'redo', label: 'Do it again', icon: 'arrow-right', disabled: !held.redo },
						{ id: 'check', label: 'Check the sources again', icon: 'search', disabled: busy },
						{ id: 'download', label: 'Download as Markdown', icon: 'download' },
						{ id: 'delete', label: 'Delete the document', icon: 'trash', danger: true }
					]}
					on:select={choose}
				/>
			</header>

			{#if describing}
				<form class="oo-long-about" on:submit|preventDefault={describe}>
					<Input label="Title" bind:value={fields.title} required />
					<Input type="textarea" label="What it is about" rows={5} bind:value={fields.brief} />
					<div class="oo-long-row">
						<Button type="submit" variant="primary" shape="pill" loading={busy} disabled={!fields.title.trim()}>Save</Button>
						<Button variant="ghost" shape="pill" on:click={() => (describing = false)}>Cancel</Button>
					</div>
				</form>
			{/if}

			<div class="oo-long-tools">
				<ModelSelector project={detail} />
				{#if working && job}
					<p role="status">
						{job.kind === 'plan' ? 'Drawing the plan...' : `Writing section ${Math.min(job.done + 1, job.total)} of ${job.total}...`}
					</p>
					<Button variant="secondary" shape="pill" iconLeft="stop" on:click={stop}>Stop writing</Button>
				{:else if sections.length === 0}
					<Button variant="primary" shape="pill" on:click={plan}>Propose a plan</Button>
				{:else if empty.length}
					<Button variant="primary" shape="pill" on:click={() => write()}>
						{empty.length === 1 ? 'Write the empty section' : `Write the ${empty.length} empty sections`}
					</Button>
				{/if}
			</div>
			<div class="oo-long-said" aria-live="polite">
				<p>{standing(held.counts)}</p>
				{#if said}<p>{said}</p>{/if}
				{#if job?.state === 'stopped'}<p>Stopped. What was written before is kept.</p>{/if}
				{#if job?.kind === 'write' && unreadFiles(job.unread)}<p>{unreadFiles(job.unread)}</p>{/if}
				{#if job && !working && job.said}<p>{job.state === 'failed' ? `The model stopped on an error: ${job.said}` : `${job.said}.`}</p>{/if}
			</div>
			{#if refused}<InlineError message={refused} />{/if}
			{#each leftWords as words}
				<div class="oo-long-left">
					<p>The section these words were typed in is gone. Copy them where you want them:</p>
					<blockquote>{words}</blockquote>
					<Button variant="ghost" shape="pill" size="sm" on:click={() => (leftWords = leftWords.filter((one) => one !== words))}>Forget them</Button>
				</div>
			{/each}

			{#if offered.length && !working}
				<section class="oo-long-plan" aria-labelledby="oo-long-plan">
					<h2 id="oo-long-plan">Proposed plan</h2>
					<ul>
						{#each offered as line}
							<li data-depth={line.depth}>
								<strong>{line.title}</strong>
								{#if line.goal}<span>{line.goal}</span>{/if}
							</li>
						{/each}
					</ul>
					<div class="oo-long-row">
						<Button variant="primary" shape="pill" loading={busy} on:click={use}>Use this plan</Button>
						<Button variant="ghost" shape="pill" on:click={() => (answered = job)}>Leave it</Button>
					</div>
				</section>
			{/if}

			{#if sections.length === 0 && !offered.length && !working}
				<p class="oo-long-note">
					No section yet. The model can propose a plan from the title and what the document is about, for you to use or
					leave; or add the sections yourself.
				</p>
			{/if}
			<SaidTwice {held} {clashes} {whole} />
			<div class="oo-long-text">
				{#each sections as { name, depth } (name)}
					<SectionText
						bind:this={parts[name]}
						left={(text) => (leftWords = [...leftWords, text])}
						{held}
						{name}
						{depth}
						{working}
						writing={working && job?.section === name}
						report={job?.reports[name]}
						{change}
						{changeText}
						addText={(text) =>
							act(
								(revision) => api.addParagraph(project, id, revision, name, text),
								(now) => name in now.document.sections
							)}
						own={(block, at, mine) => {
							const one = JSON.stringify(held?.document.blocks[block]);
							return act(
								(revision) => api.changeOwn(project, id, revision, block, at, mine),
								(now) => JSON.stringify(now.document.blocks[block]) === one
							);
						}}
						write={() => write(name)}
					/>
				{/each}
			</div>
			<div><Button variant="secondary" shape="pill" iconLeft="plus" on:click={add}>Add a section</Button></div>
		{:else if missing}
			<EmptyState icon="note" title="This document is not here" description="It was deleted, or belongs to another project." />
		{:else if failure}
			<InlineError message={`The document could not be read: ${failure}`} onRetry={read} />
		{:else}
			<p class="oo-long-note" role="status">Reading the document...</p>
		{/if}
	</div>
	{#if sheet}<Margin cols={3} across={8} skip={1} extras={beside} />{/if}
</div>

<ConfirmDialog
	open={deleting}
	title="Delete this document?"
	message="Its plan, its text and the versions kept for Undo are removed. The project's files stay."
	confirmLabel="Delete"
	danger
	{busy}
	error={deleteFailure}
	onConfirm={remove}
	onCancel={() => (deleting = false)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	.oo-project-scroll {
		height: 100%;
		overflow-y: auto;
		overscroll-behavior: contain;
	}
	.oo-project {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		box-sizing: border-box;
		width: 100%;
		max-width: 800px;
		margin: 0 auto;
		padding: var(--oo-space-5) var(--oo-space-5) var(--oo-space-8);
	}
	.oo-long-back {
		display: inline-flex;
		align-items: center;
		align-self: flex-start;
		min-height: 44px;
		color: var(--oo-acc-ink);
		font-weight: 500;
		text-decoration: none;
	}
	header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	header > div {
		flex: 1 1 260px;
		min-width: 0;
	}
	h1 {
		margin: 0;
		overflow-wrap: anywhere;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-2xl);
		font-weight: 400;
		line-height: var(--oo-leading-tight);
	}
	header p {
		max-width: 68ch;
		margin: var(--oo-space-1) 0 0;
		color: var(--oo-fg-secondary);
		white-space: pre-line;
	}
	.oo-long-tools,
	.oo-long-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-3);
	}
	.oo-long-tools p,
	.oo-long-said p,
	.oo-long-note {
		max-width: 68ch;
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		line-height: 1.5;
	}
	.oo-long-left blockquote {
		margin: var(--oo-space-2) 0;
		color: var(--oo-fg-primary);
		white-space: pre-wrap;
	}
	.oo-long-left p {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-long-about {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
	}
	.oo-long-plan h2 {
		margin: 0 0 var(--oo-space-3);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-xl);
		font-weight: 400;
	}
	.oo-long-plan ul {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-2);
		margin: 0 0 var(--oo-space-4);
		padding: 0;
		list-style: none;
	}
	.oo-long-plan li[data-depth='2'] {
		margin-left: 20px;
	}
	.oo-long-plan li[data-depth='3'] {
		margin-left: 40px;
	}
	.oo-long-plan li:is([data-depth='4'], [data-depth='5'], [data-depth='6']) {
		margin-left: 60px;
	}
	.oo-long-plan li span {
		display: block;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	/* On the sheet the page's own gap is none: each part keeps its room. */
	.oo-project-scroll[data-sheet] .oo-project > :global(:not(header)) {
		margin: 0 16px;
	}
	.oo-project-scroll[data-sheet] .oo-project > :global(:not(header, .oo-long-back, .oo-long-text)) {
		margin-top: 16px;
	}
	.oo-project-scroll[data-sheet] .oo-project > :global(:last-child) {
		margin-bottom: var(--oo-space-8);
	}
	@media (max-width: 767.98px) {
		.oo-project {
			padding: var(--oo-space-2) var(--oo-space-4) var(--oo-space-6);
		}
	}
</style>
