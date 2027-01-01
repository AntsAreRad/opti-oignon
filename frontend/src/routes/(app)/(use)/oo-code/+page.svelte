<!--
  oo code: the agent of the terminal, from the app. How it starts is chosen
  here and read by the command each time; what is typed on the command line
  wins. Its button opens a terminal of this PC, and is not there from another.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, InlineError, Input, OptionCards, Select, Switch } from '$lib/ds';
	import { getCodingSkills } from '$lib/api/agent';
	import { parseApiError } from '$lib/api/errorHandler';
	import { chooseOoCode, openOoCode, readOoCode, type OoCodeChoices } from '$lib/api/ooCode';
	import { listSaved } from '$lib/api/sandbox';
	import { availableModels, loadOptions } from '$lib/stores/chatOptions';
	import { toastSuccess } from '$lib/stores/notifications';
	import type { SandboxSavedInfo } from '$lib/types';

	const THINKING = [
		{ value: 'off', label: 'Off' },
		{ value: 'low', label: 'Short' },
		{ value: 'medium', label: 'Middle' },
		{ value: 'high', label: 'Long' }
	];
	const COLOURS = [
		{ value: 'nord', label: 'Its own', hint: 'Those of the Nord theme' },
		{ value: 'terminal', label: "The terminal's", hint: 'Whatever theme it wears' }
	];
	const LABEL = 'oo code: ';

	let choices: OoCodeChoices | null = null;
	let opens = false;
	let failure = '';
	let refused = '';
	let folder = '';
	let opening = false;
	let check = '';
	let skills: { name: string; when: string }[] = [];
	let kept: SandboxSavedInfo[] = [];

	$: models = [{ value: '', label: "The app's choice" }, ...$availableModels.map((one) => ({ value: one.name, label: one.name }))];
	$: command = `oo code${folder.trim() ? ` --dir ${/^[\w./~-]+$/.test(folder.trim()) ? folder.trim() : `'${folder.trim().replace(/'/g, "'\\''")}'`}` : ' --empty'}`;

	async function load() {
		try {
			const { opens: can, ...held } = await readOoCode();
			choices = held;
			check = held.check;
			opens = can;
			failure = '';
		} catch (error) {
			failure = parseApiError(error, 'reading how oo code starts').message;
		}
	}

	async function choose(some: Partial<OoCodeChoices>) {
		try {
			choices = await chooseOoCode(some);
			refused = '';
		} catch (error) {
			refused = parseApiError(error, 'keeping the choice').message;
			// What is shown is what is kept.
			await load();
		}
	}

	/** A choice made on a list or on cards: the server says whether it may be that. */
	const chosen = (name: 'model' | 'think' | 'colours') => (event: CustomEvent) => choose({ [name]: String(event.detail) });

	async function open() {
		opening = true;
		try {
			await openOoCode(folder.trim());
			refused = '';
			toastSuccess('oo code opens in a terminal');
		} catch (error) {
			refused = parseApiError(error, 'opening oo code').message;
		} finally {
			opening = false;
		}
	}

	onMount(() => {
		void load();
		void loadOptions();
		void getCodingSkills().then((said) => (skills = said.skills), () => (skills = []));
		void listSaved().then((all) => (kept = all.filter((one) => one.label.startsWith(LABEL)).sort((a, b) => b.last_activity - a.last_activity)), () => (kept = []));
	});
</script>

<svelte:head>
	<title>oo code</title>
</svelte:head>

<div class="oo-term-scroll">
	<h1>oo code, <span class="oo-title-aside">in your terminal</span></h1>
	<p class="oo-term-note oo-term-lead">An agent that works on a copy of a folder, and gives back only what you accept.</p>
	{#if failure}
		<InlineError message={failure} onRetry={load} />
	{:else if choices}
		<div class="oo-term">
			<div>
				<form class="oo-term-open" on:submit|preventDefault={open}>
					<Input label="The project's folder" hint="Leave it empty to start from nothing." placeholder="/home/you/project" bind:value={folder} />
					{#if opens}<Button type="submit" variant="primary" loading={opening}>Open oo code</Button>{/if}
				</form>
				<p class="oo-term-note">{opens ? 'Or type' : 'On the PC, type'} <code>{command}</code></p>
				{#if !folder.trim()}<p class="oo-term-note">It works in an empty workspace, closed on itself. There, <code>/open</code> shows what it made in your file explorer, to take what you like; <code>/apply</code> writes what is in the agent's folder to a new one in <code>~/oo-code</code>.</p>{/if}
				{#if refused}<InlineError message={refused} />{/if}

				<h2>How it starts</h2>
				<div class="oo-term-row">
					<Select label="Model" options={models} value={choices.model} on:change={chosen('model')} />
				</div>
				<div class="oo-term-row">
					<h3>Thinking</h3>
					<p class="oo-term-note">The model is told its limit before it starts.</p>
					<OptionCards label="Thinking" options={THINKING} value={choices.think || 'medium'}
						on:choose={chosen('think')} />
				</div>
				<div class="oo-term-row">
					<Input label="Check after a change" hint="A command that must pass, so that it sees its own mistakes. Empty for none." placeholder="pytest -q"
						bind:value={check} on:change={() => check.trim() !== choices?.check && choose({ check: check.trim() })} />
				</div>
				<div class="oo-term-row">
					<Switch label="Look again at each result" description="A second pass reads what it did. Slower." checked={choices.verify} on:change={() => choose({ verify: !choices?.verify })} />
				</div>
				<div class="oo-term-row">
					<h3>Colours</h3>
					<OptionCards label="Colours" options={COLOURS} value={choices.colours}
						on:choose={chosen('colours')} />
				</div>
				<p class="oo-term-note">Each call that changes something is asked about: yes, no, or all for this session. What is written to your folder is always asked about.</p>
			</div>

			<div>
				<h2>Its skills</h2>
				{#if skills.length === 0}<p class="oo-term-note">The skills cannot be read now.</p>
				{:else}
					<ul>{#each skills as one (one.name)}<li><b>{one.name}</b><span>{one.when}</span></li>{/each}</ul>
					<p class="oo-term-note">In oo code, <code>/skill NAME TASK</code> gives a task with one of them.</p>
				{/if}
				<h2>Lately</h2>
				{#if kept.length === 0}<p class="oo-term-note">No copy is kept. One you leave with its changes stays here, encrypted.</p>
				{:else}
					<ul>
						{#each kept.slice(0, 6) as one (one.vault_id)}
							<li><b>{one.label.slice(LABEL.length)}</b><span>{new Date(one.last_activity * 1000).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })}</span></li>
						{/each}
					</ul>
				{/if}
			</div>
		</div>
	{/if}
</div>

<style>
	.oo-term-scroll {
		box-sizing: border-box;
		height: 100%;
		padding: var(--oo-space-5) var(--oo-space-4);
		overflow-y: auto;
		container-type: inline-size;
	}
	h1 {
		margin: 0;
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
		margin: var(--oo-space-6) 0 var(--oo-space-2);
		font-size: 28px;
		font-weight: 500;
		letter-spacing: -0.03em;
		line-height: 1.1;
	}
	h3 {
		margin: 0;
		font-size: var(--oo-text-sm);
		font-weight: 600;
	}
	.oo-term {
		display: grid;
		grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
		gap: var(--oo-space-6);
		max-width: 1100px;
	}
	.oo-term > div:last-child > h2:first-child {
		margin-top: 0;
	}
	.oo-term-open {
		display: flex;
		align-items: flex-end;
		gap: var(--oo-space-3);
	}
	.oo-term-open > :global(:first-child) {
		flex: 1;
	}
	.oo-term-note {
		margin: var(--oo-space-1) 0 var(--oo-space-2);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-term-lead {
		margin-bottom: var(--oo-space-5);
	}
	.oo-term-row {
		padding: var(--oo-space-3) 0;
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
	}
	code {
		padding: 1px var(--oo-space-1);
		border-radius: var(--oo-radius-sm);
		background-color: var(--oo-bg-code);
		overflow-wrap: anywhere;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li {
		display: flex;
		flex-direction: column;
		padding: var(--oo-space-2) 0;
		box-shadow: inset 0 -1px 0 var(--oo-fg-decorative);
		font-size: var(--oo-text-sm);
	}
	li b {
		font-weight: 600;
	}
	li span {
		color: var(--oo-fg-secondary);
	}
	@container (max-width: 860px) {
		.oo-term {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
