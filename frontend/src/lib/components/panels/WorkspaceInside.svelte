<!--
  WorkspaceInside.svelte -- the inside of one workspace: its files as a tree, the chosen one read or written, the
  commands that ran, and the reader's own command line in it. All of it stays in the workspace: a command typed here is
  held as the agent's are, and what is to leave goes through the review of the changes (SandboxDiffReview).
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, ConfirmDialog, Icon, InlineError, Input, RowButton, TextButton } from '$lib/ds';
	import { parseApiError } from '$lib/api/errorHandler';
	import {
		executeSandboxTool, exploreWorkspace, getAuditLog, getDiff, listSandboxFiles, listSessions, previewSandboxFile,
		readPicture, stopSandboxCommand
	} from '$lib/api/sandbox';
	import type { SandboxAuditEntry, SandboxDiffEntry, SandboxFileEntry, SandboxPreviewResponse, SandboxSessionInfo } from '$lib/types';
	import { doneIn, foldersOf, MOST_ROWS, openAtFirst, treeOf, whyNotWritten } from '$lib/sandbox/inside';
	import { ago, size, workspaceName } from '$lib/sandbox/words';
	import { whileSeen } from '$lib/placed';
	import { conversations } from '$lib/stores/conversations';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { isPhone } from '$lib/stores/ui';
	import SandboxDiffReview from './SandboxDiffReview.svelte';
	import SandboxUploadZone from './SandboxUploadZone.svelte';

	export let id: string;

	let session: SandboxSessionInfo | null = null;
	let files: SandboxFileEntry[] = [];
	let changes: SandboxDiffEntry[] = [];
	let ran: SandboxAuditEntry[] = [];
	let open: Set<string> = new Set();
	let read = false;
	let gone = false;
	let error: string | null = null;

	let shown = '';
	let held: SandboxPreviewResponse | null = null;
	let picture = '';
	let mode = 'read';
	let draft = '';
	let saving = false;

	let typed = '';
	let running = false;
	let said: { command: string; result: string }[] = [];
	let before: string[] = [];
	let asking = false;
	let reviewing = false;

	$: titles = new Map($conversations.map((one) => [String(one.id), one.title]));
	$: rows = treeOf(files, changes, open);
	$: done = doneIn(ran, session?.created_at ?? 0);
	$: why = held ? whyNotWritten(held) : '';
	$: unsaved = held !== null && mode === 'write' && draft !== held.content;

	async function load() {
		try {
			const [all, listed, log] = await Promise.all([listSessions(), listSandboxFiles(id), getAuditLog(id)]);
			session = all.find((one) => one.session_id === id) ?? null;
			files = listed.files;
			ran = log.entries;
			// A workspace nothing was cloned into has no baseline: all of it is new, and saying so of each file says nothing.
			const diff = await getDiff(id).catch(() => null);
			changes = diff?.baseline_present ? diff.entries : [];
			if (!read) open = openAtFirst(files, changes);
			read = true;
			gone = false;
			error = null;
		} catch (e) {
			const failed = parseApiError(e, 'reading the workspace');
			gone = failed.status === 404;
			error = gone ? null : failed.message;
		}
	}

	onMount(() => {
		void load();
		// The agent may be at work in it: what is listed follows, while the page is seen.
		return whileSeen(() => (read && !gone && !running ? load() : null), 8000);
	});

	function fold(path: string) {
		const next = new Set(open);
		if (!next.delete(path)) next.add(path);
		open = next;
	}

	async function choose(path: string) {
		if (unsaved && path !== shown) {
			error = `${shown} has changes that are not saved: save them, or take them out.`;
			return;
		}
		shown = path;
		held = null;
		picture = '';
		mode = 'read';
		error = null;
		open = new Set([...open, ...foldersOf(path)]);
		try {
			const answer = await previewSandboxFile(id, path);
			const seen = answer.is_binary ? await readPicture(id, path).catch(() => '') : '';
			if (shown !== path) return;
			held = answer;
			picture = seen;
			draft = answer.content;
		} catch (e) {
			if (shown === path) error = parseApiError(e, 'reading the file').message;
		}
	}

	async function save() {
		if (!held || why) return;
		saving = true;
		error = null;
		try {
			// The agent may have written it since it was read here: its words are not lost under these.
			const now = await previewSandboxFile(id, held.path);
			if (now.content !== held.content || now.size !== held.size) {
				error = 'It was changed since you opened it. Copy what you wrote, then open it again.';
				return;
			}
			const answer = await executeSandboxTool({ session_id: id, tool_name: 'create_file', arguments: { path: held.path, content: draft } });
			if (answer.result.startsWith('Error')) {
				error = answer.result;
				return;
			}
			held = await previewSandboxFile(id, held.path);
			draft = held.content;
			await load();
		} catch (e) {
			error = parseApiError(e, 'writing the file').message;
		} finally {
			saving = false;
		}
	}

	async function run() {
		const command = typed.trim();
		if (!command || running) return;
		running = true;
		typed = '';
		before = [];
		try {
			const answer = await executeSandboxTool({ session_id: id, tool_name: 'bash', arguments: { command } });
			said = [...said, { command, result: answer.result }].slice(-20);
		} catch (e) {
			said = [...said, { command, result: parseApiError(e, 'running the command').message }].slice(-20);
		} finally {
			running = false;
			void load();
		}
	}

	/** The arrows bring back the lines typed before. */
	function recall(event: KeyboardEvent) {
		if (event.key === 'ArrowUp' && said.length > before.length) {
			before = [...before, typed];
			typed = said[said.length - before.length].command;
			event.preventDefault();
		} else if (event.key === 'ArrowDown' && before.length > 0) {
			typed = before[before.length - 1];
			before = before.slice(0, -1);
			event.preventDefault();
		}
	}

	async function explore() {
		asking = false;
		try {
			await exploreWorkspace(id);
		} catch (e) {
			error = parseApiError(e, 'opening the file explorer').message;
		}
	}
</script>

<div class="oo-inside">
	<header>
		<div>
			<h1>{session ? workspaceName(session, titles) : 'Workspace'}{#if session}, <span>its inside</span>{/if}</h1>
			{#if session}
				<p>
					{size(session.disk_use_bytes)} in {files.length} file{files.length === 1 ? '' : 's'}.
					{session.kept ? 'Kept encrypted on the disk.' : 'It goes once idle.'}
					{session.network_enabled ? 'Its network is on.' : 'No network.'}
				</p>
			{/if}
		</div>
		{#if session}
			<div class="oo-inside-acts">
				<Button size="sm" variant="ghost" on:click={() => (asking = true)}>Open in the file explorer</Button>
				{#if changes.length > 0}
					<Button size="sm" variant="secondary" on:click={() => (reviewing = !reviewing)}>
						{reviewing ? 'Close the review' : `Review ${changes.length} change${changes.length === 1 ? '' : 's'}`}
					</Button>
				{/if}
			</div>
		{/if}
	</header>
	<InlineError message={error} />

	{#if gone}
		<p>This workspace is not open: it was put away, or deleted. A saved one opens again from the Sandbox panel of a chat.</p>
	{:else if !read}
		{#if !error}<p role="status">Reading</p>{/if}
	{:else}
		{#if reviewing}
			<section class="oo-inside-review"><SandboxDiffReview sessionId={id} on:applied={load} /></section>
		{/if}
		<div class="oo-inside-two">
			<nav aria-label="Files">
				{#if rows.length === 0}<p>Nothing in it yet.</p>{/if}
				<ul>
					{#each rows.slice(0, MOST_ROWS) as row (row.path)}
						<li>
							<RowButton line={false} indent={row.depth} expanded={row.folder ? open.has(row.path) : undefined}
								current={!row.folder && row.path === shown}
								on:click={() => (row.folder ? fold(row.path) : choose(row.path))}>
								<Icon name={row.folder ? 'folder' : 'note'} size="sm" />
								<span>{row.name}</span>
								{#if row.mark}<em>{row.mark}</em>{/if}
							</RowButton>
						</li>
					{/each}
				</ul>
				{#if rows.length > MOST_ROWS}<p>The first {MOST_ROWS} are shown: close a folder to see the rest.</p>{/if}
				<SandboxUploadZone sessionId={id} on:uploaded={load} />
				<p>Nothing leaves it until you say so.</p>
			</nav>

			<div class="oo-inside-main">
				{#if held}
					<div class="oo-inside-bar">
						<b>{held.path}</b>
						<span>{size(held.size)}</span>
						{#if !why}
							<Button size="sm" variant="ghost" on:click={() => (mode = mode === 'read' ? 'write' : 'read')}>
								{mode === 'read' ? 'Write in it' : 'Back to reading'}
							</Button>
						{/if}
					</div>
					{#if picture}
						<img src={picture} alt={held.path} />
					{:else if held.is_binary}
						<p>It is not text, nor a picture that can be shown here.</p>
					{:else if mode === 'write'}
						<div class="oo-inside-text"><Input type="textarea" rows={22} hideLabel label="The text of {held.path}" bind:value={draft} disabled={saving} /></div>
						<Button size="sm" variant="secondary" loading={saving} disabled={!unsaved} on:click={save}>Save in the workspace</Button>
					{:else}
						<pre>{held.content}</pre>
						{#if why}<p>{why}</p>{/if}
					{/if}
				{:else if shown && !error}
					<p role="status">Reading {shown}</p>
				{:else if !shown}
					<p>Choose a file to see it.</p>
				{/if}

				<section>
					<h2>What was done in it</h2>
					{#if done.length === 0}<p>No command has run since it was opened.</p>{/if}
					<ul class="oo-inside-done">
						{#each done as one (one.at + one.command)}
							<li><code>{one.command}</code><span>{one.ended}, {ago(Date.now() / 1000 - one.at)}</span></li>
						{/each}
					</ul>
				</section>

				<section class="oo-inside-line" aria-label="Your command line">
					<div aria-live="polite">
						{#each said as one}
							<p><b>$</b> {one.command}</p>
							<pre>{one.result}</pre>
						{/each}
					</div>
					<form on:submit|preventDefault={run}>
						<b aria-hidden="true">$</b>
						<div class="oo-inside-field">
							<Input hideLabel label="A command to run in the workspace" bind:value={typed} disabled={running} autocomplete="off"
								placeholder={running ? 'Running' : 'ls'} on:keydown={recall} />
						</div>
						{#if running}<TextButton on:click={() => void stopSandboxCommand(id)}>Stop</TextButton>{/if}
					</form>
				</section>
				<p>Your own command line in it, closed like the rest. Each line runs alone, from the top folder.</p>
			</div>
		</div>
	{/if}
</div>

<ConfirmDialog
	open={asking}
	title="Open it in the file explorer?"
	message="The explorer is outside the sandbox: a file you open from it, a program above all, runs with your own rights. Look at the files, and start nothing you did not write."
	confirmLabel="Open"
	onConfirm={explore}
	onCancel={() => (asking = false)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	.oo-inside {
		box-sizing: border-box;
		max-width: 1200px;
		margin: 0 auto;
		padding: var(--oo-space-5) var(--oo-space-4);
	}
	header {
		display: flex;
		flex-wrap: wrap;
		align-items: flex-start;
		justify-content: space-between;
		gap: var(--oo-space-3);
		margin-bottom: var(--oo-space-4);
	}
	h1 {
		margin: 0;
		font-family: var(--oo-font-serif);
		font-size: clamp(28px, 4vw, 43px);
		font-weight: 500;
		letter-spacing: -0.04em;
		overflow-wrap: anywhere;
	}
	h1 span,
	h2,
	em {
		font-family: var(--oo-font-aside);
		font-style: var(--oo-font-slant, italic);
	}
	h2 {
		margin: 0 0 var(--oo-space-2);
		font-size: 24px;
		font-weight: 500;
	}
	p {
		margin: var(--oo-space-2) 0 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-inside-acts {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
	.oo-inside-review {
		margin-bottom: var(--oo-space-4);
		padding: var(--oo-space-3);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
	}
	.oo-inside-two {
		display: grid;
		grid-template-columns: minmax(200px, 280px) minmax(0, 1fr);
		gap: var(--oo-space-5);
		box-shadow: inset 0 1px 0 var(--oo-fg-decorative);
		padding-top: var(--oo-space-3);
	}
	nav ul {
		max-height: 60vh;
		margin-bottom: var(--oo-space-3);
		overflow-y: auto;
	}
	nav li span {
		flex: 1;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	em {
		color: var(--oo-acc-ink);
	}
	.oo-inside-main {
		display: flex;
		min-width: 0;
		flex-direction: column;
		align-items: stretch;
		gap: var(--oo-space-4);
	}
	.oo-inside-bar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-3);
		font-size: var(--oo-text-sm);
	}
	.oo-inside-bar b {
		overflow-wrap: anywhere;
	}
	.oo-inside-bar span {
		flex: 1;
		color: var(--oo-fg-secondary);
	}
	pre,
	code,
	.oo-inside-line,
	.oo-inside-text :global(textarea),
	.oo-inside-field :global(input) {
		font-family: var(--oo-font-mono);
		font-size: 13px;
		line-height: 1.55;
	}
	.oo-inside-main > pre {
		box-sizing: border-box;
		width: 100%;
		max-height: 52vh;
		margin: 0;
		padding: var(--oo-space-3);
		overflow: auto;
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-elevated);
		color: var(--oo-fg-primary);
	}
	img {
		max-width: 100%;
		max-height: 60vh;
		align-self: flex-start;
		border-radius: var(--oo-radius-md);
	}
	.oo-inside-done li {
		display: flex;
		justify-content: space-between;
		gap: var(--oo-space-3);
		padding: var(--oo-space-2) 0;
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
		font-size: var(--oo-text-sm);
	}
	.oo-inside-done code {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-inside-done span {
		flex: none;
		color: var(--oo-fg-secondary);
	}
	.oo-inside-line {
		max-height: 40vh;
		padding: var(--oo-space-3);
		overflow: auto;
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-elevated);
	}
	.oo-inside-line p {
		margin: 0;
		color: var(--oo-fg-primary);
		font-size: inherit;
	}
	.oo-inside-line pre {
		margin: 0 0 var(--oo-space-2);
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	form {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
	}
	.oo-inside-field {
		flex: 1;
	}
	@media (max-width: 760px) {
		.oo-inside-two {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
