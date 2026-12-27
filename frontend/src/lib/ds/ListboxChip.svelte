<!--
  ListboxChip.svelte (lib/ds) -- a chip that shows a choice and opens the
  list it was chosen from.

  The trigger is a Button that says it opens a listbox and whether it is
  open; its accessible name is the choice's kind and its value ("Model:
  qwen3.5"). The list is a role=listbox of role=option rows, placed beside
  the trigger by floating-ui. The chosen row says aria-selected and draws a
  check, so it is a shape as well as a tint. Rows of a group share a
  role=group named by its heading, set in sentence case.

  Keys go through menuKeys.ts, as a menu's do: the arrows move and wrap,
  Home and End jump, Escape closes and returns focus to the trigger, Tab
  closes and lets focus move on; Enter and Space choose. The list opens on
  the chosen row. Choosing dispatches `change` with the value and closes.
-->
<script lang="ts">
	import { createEventDispatcher, onDestroy, tick } from 'svelte';
	import { autoUpdate, computePosition, flip, offset, shift, size } from '@floating-ui/dom';
	import Button from './Button.svelte';
	import Icon from './Icon.svelte';
	import { menuKey, triggerKey } from './menuKeys';
	import type { ListboxOption, MenuPlacement } from './types';

	/** What is being chosen, for the accessible name. */
	export let label: string;
	export let options: ListboxOption[] = [];
	/** The chosen option's value. */
	export let value: string;
	/** What the chip shows; the chosen option's label when absent. */
	export let shown: string | undefined = undefined;
	/** A quieter word after it, such as "auto". */
	export let note: string | undefined = undefined;
	/** Said in the list when there is nothing to choose. */
	export let empty = 'Nothing to choose from';
	export let disabled = false;
	export let placement: MenuPlacement = 'bottom-start';

	const dispatch = createEventDispatcher<{ change: string }>();
	const uid = `oo-listbox-${Math.random().toString(36).slice(2, 9)}`;

	let open = false;
	let active = -1;
	let anchor: HTMLElement;
	let list: HTMLElement;
	let rows: HTMLElement[] = [];
	let stopFollowing: (() => void) | undefined;

	$: text = shown ?? options.find((option) => option.value === value)?.label ?? label;
	// Consecutive options of one group are drawn together, under its heading.
	$: groups = options.reduce<{ name: string; rows: { option: ListboxOption; index: number }[] }[]>(
		(all, option, index) => {
			const name = option.group ?? '';
			const last = all[all.length - 1];
			if (last && last.name === name) last.rows.push({ option, index });
			else all.push({ name, rows: [{ option, index }] });
			return all;
		},
		[]
	);

	function place() {
		if (!anchor || !list) return;
		computePosition(anchor, list, {
			placement,
			strategy: 'fixed',
			middleware: [
				offset(6),
				flip({ padding: 8 }),
				shift({ padding: 8 }),
				size({
					padding: 8,
					apply({ availableHeight }) {
						list.style.maxHeight = `${Math.min(availableHeight, 420)}px`;
					}
				})
			]
		}).then(({ x, y }) => {
			if (!list) return;
			list.style.left = `${x}px`;
			list.style.top = `${y}px`;
		});
	}

	async function show(start: number) {
		open = true;
		active = start;
		await tick();
		if (anchor && list) stopFollowing = autoUpdate(anchor, list, place);
		if (active >= 0) rows[active]?.focus();
		else list?.focus();
	}

	function hide(returnFocus: boolean) {
		open = false;
		active = -1;
		stopFollowing?.();
		stopFollowing = undefined;
		if (returnFocus) anchor?.querySelector<HTMLElement>('button')?.focus();
	}

	function onTriggerClick() {
		if (open) hide(false);
		else show(Math.max(options.findIndex((option) => option.value === value), options.length ? 0 : -1));
	}

	function onTriggerKey(event: KeyboardEvent) {
		if (open) {
			onListKey(event);
			return;
		}
		const start = triggerKey(event.key, options.length);
		if (start !== null) {
			event.preventDefault();
			show(start);
		}
	}

	function onListKey(event: KeyboardEvent) {
		if ((event.key === 'Enter' || event.key === ' ') && active >= 0 && list?.contains(event.target as Node)) {
			event.preventDefault();
			choose(options[active]);
			return;
		}
		const moved = menuKey(event.key, active, options.length);
		if (moved.handled) {
			event.preventDefault();
			// Escape shuts the list alone, never the panel beside the page.
			event.stopPropagation();
		}
		if (moved.close) {
			hide(moved.handled);
		} else if (moved.handled) {
			active = moved.active;
			rows[active]?.focus();
		}
	}

	function choose(option: ListboxOption) {
		hide(true);
		if (option.value !== value) dispatch('change', option.value);
	}

	function onWindowPointer(event: PointerEvent) {
		if (!open) return;
		const target = event.target as Node | null;
		if (target && (anchor?.contains(target) || list?.contains(target))) return;
		hide(false);
	}

	onDestroy(() => stopFollowing?.());
</script>

<svelte:window on:pointerdown={onWindowPointer} />

<span class="oo-listbox-anchor" bind:this={anchor}>
	<Button
		variant="secondary"
		shape="pill"
		iconRight="chevron-down"
		haspopup="listbox"
		expanded={open}
		controls={open ? uid : undefined}
		{disabled}
		on:click={onTriggerClick}
		on:keydown={onTriggerKey}
	>
		<span class="sr-only">{label}: </span><span class="oo-listbox-value">{text}</span
		>{#if note}<span class="oo-listbox-note">{note}</span>{/if}
	</Button>
</span>
{#if open}
	<div
		id={uid}
		role="listbox"
		tabindex="-1"
		aria-label={label}
		class="oo-listbox"
		bind:this={list}
		on:keydown={onListKey}
	>
		{#if options.length === 0}
			<p class="oo-listbox-empty">{empty}</p>
		{/if}
		{#each groups as group, g (g)}
			<div role={group.name ? 'group' : 'presentation'} aria-label={group.name || undefined}>
				{#if group.name}<p class="oo-listbox-group" aria-hidden="true">{group.name}</p>{/if}
				{#each group.rows as { option, index } (option.value)}
					<!-- The list handles the keys; a row only takes the pointer. -->
					<!-- svelte-ignore a11y-click-events-have-key-events -->
					<div
						role="option"
						tabindex="-1"
						aria-selected={option.value === value}
						class="oo-listbox-row"
						bind:this={rows[index]}
						on:click={() => choose(option)}
					>
						<span class="oo-listbox-check" aria-hidden="true">
							{#if option.value === value}<Icon name="check" size="sm" />{/if}
						</span>
						<span class="oo-listbox-text">
							<span class="oo-listbox-label">{option.label}</span>
							{#if option.description}<span class="oo-listbox-desc">{option.description}</span>{/if}
						</span>
						{#if option.detail}<span class="oo-listbox-detail">{option.detail}</span>{/if}
					</div>
				{/each}
			</div>
		{/each}
	</div>
{/if}

<style>
	.oo-listbox-anchor {
		display: inline-flex;
		min-width: 0;
		max-width: 100%;
	}
	.oo-listbox-value {
		overflow: hidden;
		max-width: 14rem;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-listbox-note {
		margin-inline-start: var(--oo-space-2);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		font-weight: 400;
	}
	.oo-listbox {
		position: fixed;
		top: 0;
		left: 0;
		z-index: var(--oo-z-overlay);
		overflow-y: auto;
		width: max-content;
		min-width: 14rem;
		max-width: min(24rem, calc(100vw - 16px));
		padding: var(--oo-space-1);
		background-color: var(--oo-bg-overlay);
		border: 1px solid var(--oo-edge);
		border-radius: var(--oo-radius-md);
		box-shadow: var(--oo-shadow-md);
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-sans);
		font-size: var(--oo-text-sm);
	}
	.oo-listbox-group,
	.oo-listbox-empty {
		margin: 0;
		padding: var(--oo-space-3) var(--oo-space-4) var(--oo-space-1);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-xs);
	}
	.oo-listbox-empty {
		padding-block: var(--oo-space-4);
	}
	.oo-listbox-row {
		display: flex;
		align-items: center;
		gap: var(--oo-space-3);
		min-height: var(--oo-control-md);
		padding: var(--oo-space-2) var(--oo-space-4);
		border: 1px solid transparent;
		border-radius: var(--oo-radius-sm);
		cursor: pointer;
	}
	.oo-listbox-row:hover,
	.oo-listbox-row:focus-visible {
		background-color: var(--oo-bg-hover);
	}
	.oo-listbox-row[aria-selected='true'] {
		background-color: var(--oo-bg-tint-1);
		border-color: var(--oo-edge);
		font-weight: 600;
	}
	.oo-listbox-check {
		display: inline-flex;
		flex: none;
		width: 16px;
		color: var(--oo-acc-ink);
	}
	.oo-listbox-text {
		display: flex;
		flex: 1;
		flex-direction: column;
		min-width: 0;
	}
	.oo-listbox-label {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-listbox-desc,
	.oo-listbox-detail {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-xs);
		font-weight: 400;
	}
	.oo-listbox-detail {
		flex: none;
		font-variant-numeric: tabular-nums;
	}
</style>
