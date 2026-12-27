<!--
  PipelineEditor.svelte -- a pipeline's steps, one under the other: read, or
  written. A step opens to show what it is asked, the model it runs on and
  when it runs; it moves by its buttons, or dragged by its row.
-->
<script lang="ts">
	import { createEventDispatcher, onMount } from 'svelte';
	import { Button, Checkbox, IconButton, Input, Select } from '$lib/ds';
	import Icon from '$lib/ds/Icon.svelte';
	import { STEP_KINDS, kindName } from '$lib/chat/stepKinds';
	import { availableModels, loadOptions } from '$lib/stores/chatOptions';
	import type { ExecStepInfo } from '$lib/types';

	export let steps: ExecStepInfo[] = [];
	export let readOnly = false;

	const dispatch = createEventDispatcher<{ change: { steps: ExecStepInfo[] } }>();
	const CONDITIONS: Record<string, string> = {
		if_code_detected: 'Only when the message holds code',
		if_long_input: 'Only when the message is long'
	};
	const KINDS = Object.entries(STEP_KINDS).map(([value, kind]) => ({ value, label: kind.name }));
	const WHEN = [{ value: '', label: 'Always' }, ...Object.entries(CONDITIONS).map(([value, label]) => ({ value, label }))];

	let open: number | null = null;
	let held: number | null = null;
	let over: number | null = null;

	onMount(() => {
		if (!readOnly && $availableModels.length === 0) void loadOptions();
	});

	function modelsFor(chosen: string | null) {
		const names = $availableModels.filter((one) => one.writes_text !== false).map((one) => one.name);
		if (chosen && !names.includes(chosen)) names.unshift(chosen);
		return [{ value: '', label: 'The one that suits the step' }, ...names.map((name) => ({ value: name, label: name }))];
	}

	function give(next: ExecStepInfo[]) {
		steps = next;
		dispatch('change', { steps: next });
	}

	function set(at: number, change: Partial<ExecStepInfo>) {
		give(steps.map((step, i) => (i === at ? { ...step, ...change } : step)));
	}

	const typed = (event: Event) => (event.target as HTMLInputElement | HTMLTextAreaElement).value;

	function add() {
		give([
			...steps,
			{ step_type: 'direct', label: `Step ${steps.length + 1}`, model_override: null, parameters: {}, condition: null, pass_previous_output: true, instructions: '' }
		]);
		open = steps.length - 1;
	}

	function move(from: number, to: number) {
		if (to < 0 || to >= steps.length || from === to) return;
		const next = [...steps];
		next.splice(to, 0, ...next.splice(from, 1));
		if (open === from) open = to;
		else open = null;
		give(next);
	}

	function drop(to: number) {
		if (held !== null) move(held, to);
		held = null;
		over = null;
	}
</script>

<ol class="oo-steps">
	{#each steps as step, i (i)}
		<li
			class="oo-steps-one"
			data-over={over === i && held !== i ? 'true' : undefined}
			on:dragover={(event) => {
				if (held === null) return;
				event.preventDefault();
				over = i;
			}}
			on:drop|preventDefault={() => drop(i)}
		>
			<div
				class="oo-steps-row"
				role="group"
				aria-label="Step {i + 1}, {step.label}"
				draggable={!readOnly}
				on:dragstart={(event) => {
					held = i;
					event.dataTransfer?.setData('text/plain', String(i));
				}}
				on:dragend={() => {
					held = null;
					over = null;
				}}
			>
				<span class="oo-steps-n">{i + 1}</span>
				<button type="button" class="oo-steps-open" aria-expanded={open === i} on:click={() => (open = open === i ? null : i)}>
					<span class="oo-steps-name">{step.label || kindName(step.step_type)}</span>
					<span class="oo-steps-kind"
						>{kindName(step.step_type)}{#if step.condition}, {(CONDITIONS[step.condition] ?? step.condition).toLowerCase()}{/if}</span
					>
				</button>
				{#if !readOnly}
					<IconButton icon="chevron-up" label="Move {step.label} up" disabled={i === 0} on:click={() => move(i, i - 1)} />
					<IconButton icon="chevron-down" label="Move {step.label} down" disabled={i === steps.length - 1} on:click={() => move(i, i + 1)} />
				{:else}
					<span class="oo-steps-mark"><Icon name={open === i ? 'chevron-up' : 'chevron-down'} size="sm" /></span>
				{/if}
			</div>
			{#if open === i}
				<div class="oo-steps-body">
					{#if readOnly}
						<p class="oo-steps-said">{step.instructions || STEP_KINDS[step.step_type]?.does || kindName(step.step_type)}</p>
						<p class="oo-steps-kind">Model: {step.model_override || 'the one that suits the step'}</p>
						{#if i > 0 && !step.pass_previous_output}<p class="oo-steps-kind">It does not read the steps before it.</p>{/if}
					{:else}
						<Input label="Name" size="sm" value={step.label} on:change={(event) => set(i, { label: typed(event) })} />
						<Select
							label="What it does"
							size="sm"
							searchable={false}
							options={KINDS}
							value={step.step_type}
							hint={STEP_KINDS[step.step_type]?.does}
							on:change={(event) => set(i, { step_type: String(event.detail) })}
						/>
						<Input
							type="textarea"
							label="Instructions"
							size="sm"
							rows={4}
							value={step.instructions ?? ''}
							placeholder="Reread the draft. Cut what repeats, keep the figures."
							on:change={(event) => set(i, { instructions: typed(event) })}
						/>
						<Select
							label="Model"
							size="sm"
							options={modelsFor(step.model_override)}
							value={step.model_override ?? ''}
							on:change={(event) => set(i, { model_override: String(event.detail) || null })}
						/>
						<Select
							label="When it runs"
							size="sm"
							searchable={false}
							options={WHEN}
							value={step.condition ?? ''}
							on:change={(event) => set(i, { condition: String(event.detail) || null })}
						/>
						{#if i > 0}
							<Checkbox
								label="It reads what the steps before it wrote"
								checked={step.pass_previous_output}
								on:change={(event) => set(i, { pass_previous_output: event.detail })}
							/>
						{/if}
						{#if steps.length > 1}
							<div>
								<Button
									size="sm"
									variant="danger"
									on:click={() => {
										open = null;
										give(steps.filter((_, at) => at !== i));
									}}>Remove this step</Button
								>
							</div>
						{/if}
					{/if}
				</div>
			{/if}
		</li>
	{/each}
</ol>
{#if !readOnly}<div class="oo-steps-add"><Button size="sm" iconLeft="plus" on:click={add}>Add a step</Button></div>{/if}

<style>
	.oo-steps {
		margin: 0;
		padding: 0;
		border: 1px solid var(--oo-bd-subtle);
		list-style: none;
	}
	.oo-steps-one + .oo-steps-one {
		border-top: 1px solid var(--oo-bd-subtle);
	}
	.oo-steps-one[data-over] {
		background-color: var(--oo-bg-tint-1);
	}
	.oo-steps-row {
		display: flex;
		align-items: center;
		min-height: 52px;
		padding-right: var(--oo-space-2);
	}
	.oo-steps-n {
		flex: none;
		width: 38px;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
		font-variant-numeric: tabular-nums;
		text-align: center;
	}
	.oo-steps-open {
		display: flex;
		flex: 1;
		flex-direction: column;
		gap: 2px;
		min-width: 0;
		padding: var(--oo-space-2) 0;
		border: 0;
		background: none;
		color: var(--oo-fg-primary);
		font: inherit;
		text-align: left;
		cursor: pointer;
	}
	.oo-steps-name {
		overflow-wrap: anywhere;
		font-size: var(--oo-text-md);
	}
	.oo-steps-kind {
		margin: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
	}
	.oo-steps-mark {
		padding: 0 var(--oo-space-2);
		color: var(--oo-fg-muted);
	}
	.oo-steps-body {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		padding: 0 var(--oo-space-4) var(--oo-space-4) 38px;
	}
	.oo-steps-said {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		line-height: 1.5;
		white-space: pre-line;
	}
	.oo-steps-add {
		margin-top: var(--oo-space-3);
	}
</style>
