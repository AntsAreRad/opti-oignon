<!--
  CodePanel.svelte -- the Inspector's Code tab: code to run in the sandbox,
  written here, taken from the last reply, or opened from a block of one, and
  what the run gave: its text, its errors, its pictures.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, InlineError, Select, TextButton } from '$lib/ds';
	import { executeCode, extractCodeBlocks, whatRuns } from '$lib/api/code';
	import { parseApiError } from '$lib/api/errorHandler';
	import { updateSetting } from '$lib/api/settings';
	import { DETECT, runsAs, SAID, took, writtenIn } from '$lib/chat/runnable';
	import { activeConversationId, messages } from '$lib/stores/conversations';
	import { bringBack, codeBefore, codeDraft, takeCode } from '$lib/stores/codeDraft';
	import type { CodeBlockInfo, CodeExecuteResponse } from '$lib/types';

	let languages: string[] = ['python'];
	/** Whether the reader lets code run; off until they say so. */
	let enabled = true;
	let turning = false;
	let running = false;
	let result: CodeExecuteResponse | null = null;
	let failure = '';
	let note = '';
	let blocks: CodeBlockInfo[] = [];

	const named = (language: string) => SAID[language] ?? language;

	/** The language the code runs as: the one chosen, or the one it is written in, null when that is not plain. */
	$: detects = $codeDraft.language === DETECT;
	$: language = detects ? writtenIn($codeDraft.code) : $codeDraft.language;
	$: written = $codeDraft.code.trim().length > 0;
	$: options = [
		{ value: DETECT, label: detects && language ? `Detected: ${named(language)}` : 'Detect' },
		...Object.keys(SAID).filter((value) => languages.includes(value)).map((value) => ({ value, label: named(value) }))
	];
	$: missing = language !== null && !languages.includes(language);
	$: canRun = enabled && !running && !missing && language !== null && written;
	/** The files a run made that are not shown as pictures. */
	$: others = (result?.output_files ?? [])
		.map((path) => path.split('/').pop() ?? path)
		.filter((name) => !result?.images?.some((image) => image.name === name));

	onMount(async () => {
		try {
			({ languages, enabled } = await whatRuns());
		} catch (error) {
			failure = parseApiError(error, 'asking what can be run').message;
		}
	});

	async function turnOn() {
		turning = true;
		failure = '';
		try {
			await updateSetting('code_execution', true);
			({ languages, enabled } = await whatRuns());
		} catch (error) {
			failure = parseApiError(error, 'turning code execution on').message;
		} finally {
			turning = false;
		}
	}

	async function run() {
		if (!canRun || language === null) return;
		running = true;
		result = null;
		failure = '';
		try {
			// The run's pictures are kept by the conversation the panel is open on, and go with it.
			result = await executeCode({ code: $codeDraft.code, language, conv_id: $activeConversationId ?? undefined });
		} catch (error) {
			failure = parseApiError(error, 'running the code').message;
		} finally {
			running = false;
		}
	}

	/** Takes the code of the last reply: at once when it has one block, else by a choice. */
	async function fromReply() {
		note = '';
		blocks = [];
		const reply = $messages.findLast((message) => message.role === 'assistant');
		try {
			const found = reply ? (await extractCodeBlocks(reply.content)).filter((block) => runsAs(block.language)) : [];
			if (found.length === 0) note = 'The last reply has no code that can be run here.';
			else if (found.length === 1) take(found[0]);
			else blocks = found;
		} catch (error) {
			failure = parseApiError(error, 'reading the last reply').message;
		}
	}

	function take(block: CodeBlockInfo) {
		takeCode({ code: block.code, language: runsAs(block.language) ?? DETECT });
		blocks = [];
	}

	function clear() {
		codeDraft.update((draft) => ({ ...draft, code: '' }));
		result = null;
		failure = '';
		note = '';
		blocks = [];
	}

	function keys(event: KeyboardEvent) {
		if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
			event.preventDefault();
			void run();
		}
	}
</script>

<div class="oo-code">
	<div class="oo-code-top">
		<Select label="Language" size="sm" {options} value={$codeDraft.language}
			on:change={(event) => codeDraft.update((draft) => ({ ...draft, language: String(event.detail) }))} />
		<TextButton on:click={fromReply}>Take from the last reply</TextButton>
	</div>
	{#if note}<p class="oo-code-note" role="status">{note}</p>{/if}
	{#if $codeBefore}
		<p class="oo-code-note">The code you had here is kept. <TextButton on:click={bringBack}>Bring it back</TextButton></p>
	{/if}
	{#if blocks.length > 0}
		<ul class="oo-code-blocks" aria-label="Code of the last reply">
			{#each blocks as block, index}
				<li>
					<button type="button" on:click={() => take(block)}>
						<span>{index + 1}. {named(runsAs(block.language) ?? block.language)}</span>
						<code>{block.code.trim().split('\n')[0]}</code>
					</button>
				</li>
			{/each}
		</ul>
	{/if}

	<textarea bind:value={$codeDraft.code} on:keydown={keys} rows="12" spellcheck="false" aria-label="Code"
		placeholder="Write or paste code"></textarea>

	{#if !enabled}
		<div class="oo-code-off" role="status">
			<p>Code does not run until you allow it. It runs in the sandbox when you press Run, and by itself if Check code in answers is on in Preferences.</p>
			<Button variant="secondary" size="sm" loading={turning} on:click={turnOn}>Allow code to run</Button>
		</div>
	{/if}
	<div class="oo-code-actions">
		<Button variant="primary" size="sm" loading={running} disabled={!canRun} on:click={run}>Run</Button>
		<Button variant="ghost" size="sm" disabled={running} on:click={clear}>Clear</Button>
		<span class="oo-code-note">Ctrl+Enter runs it, in the sandbox</span>
	</div>
	{#if language === null && written}
		<p class="oo-code-note">The language is not plain from the code. Choose it above.</p>
	{:else if missing && language}
		<p class="oo-code-note">The sandbox finds no {named(language)} on this machine.</p>
	{/if}

	<InlineError message={failure} />
	{#if result}
		<section class="oo-code-result" aria-label="What the run gave">
			<p class="oo-code-note" role="status">
				{result.success ? 'Done' : result.return_code > 0 ? `Failed, exit code ${result.return_code}` : 'Failed'} in {took(result.execution_time)}{result.truncated ? '. The output was cut' : ''}
			</p>
			{#if result.stdout}<pre>{result.stdout}</pre>{/if}
			{#if result.stderr}<pre data-kind="error">{result.stderr}</pre>{/if}
			{#if result.error_message && !result.stderr?.includes(result.error_message)}<pre data-kind="error">{result.error_message}</pre>{/if}
			{#each result.images ?? [] as image (image.name)}
				<figure>
					<img src={image.src} alt={`Picture made by the code: ${image.name}`} />
					<figcaption><a href={image.src} download={image.name}>Save {image.name}</a></figcaption>
				</figure>
			{/each}
			{#if others.length > 0}<p class="oo-code-note">Also made: {others.join(', ')}</p>{/if}
			{#if !result.stdout && !result.stderr && !result.error_message && !result.output_files.length}
				<p class="oo-code-note">It printed nothing.</p>
			{/if}
		</section>
	{/if}
</div>

<style>
	.oo-code {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		padding: var(--oo-space-4) var(--oo-space-5);
	}
	.oo-code-top,
	.oo-code-actions {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-3);
	}
	.oo-code-top {
		align-items: flex-end;
		justify-content: space-between;
	}
	.oo-code-off {
		padding: var(--oo-space-3) var(--oo-space-4);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
		font-size: var(--oo-text-sm);
	}
	.oo-code-off p {
		margin: 0 0 var(--oo-space-3);
	}
	.oo-code-note {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	textarea {
		width: 100%;
		padding: var(--oo-space-3);
		border: 1px solid var(--oo-input-bd);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-code);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-mono);
		font-size: 14px;
		line-height: 21px;
		resize: vertical;
		tab-size: 4;
	}
	.oo-code-blocks {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-code-blocks button {
		display: flex;
		gap: var(--oo-space-3);
		width: 100%;
		padding: var(--oo-space-2) 0;
		border: 0;
		border-bottom: 1px solid var(--oo-bd-subtle);
		background: none;
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
		text-align: start;
		cursor: pointer;
	}
	.oo-code-blocks code {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		color: var(--oo-fg-secondary);
	}
	pre {
		max-height: 40vh;
		margin: var(--oo-space-2) 0 0;
		padding: var(--oo-space-3);
		overflow: auto;
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-code);
		font-family: var(--oo-font-mono);
		font-size: 13px;
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	pre[data-kind='error'] {
		color: var(--oo-error);
	}
	figure {
		margin: var(--oo-space-3) 0 0;
	}
	img {
		max-width: 100%;
		border-radius: var(--oo-radius-lg);
	}
	figcaption {
		font-size: var(--oo-text-sm);
	}
	figcaption a {
		color: var(--oo-acc-ink);
		text-decoration: underline;
	}
</style>
