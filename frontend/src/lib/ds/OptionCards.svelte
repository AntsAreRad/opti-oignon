<!--
  OptionCards.svelte (lib/ds) -- one choice among a few, each a card with its
  name and, when it needs one, a line that says what it does; the slot draws
  over the name, from the card's `value`. A radio group:
  Tab reaches the chosen card, the arrows move the focus along the cards, and
  Enter, Space or a click chooses.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';

	/** The group's name, for a screen reader. */
	export let label: string;
	export let options: { value: string; label: string; hint?: string }[];
	export let value: string;

	const dispatch = createEventDispatcher<{ choose: string }>();
	let group: HTMLElement;

	function move(event: KeyboardEvent) {
		const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
		if (!step) return;
		event.preventDefault();
		const cards = [...group.querySelectorAll<HTMLButtonElement>('button')];
		const at = cards.indexOf(document.activeElement as HTMLButtonElement);
		cards[(at + step + cards.length) % cards.length]?.focus();
	}
</script>

<!-- svelte-ignore a11y-interactive-supports-focus -->
<div class="oo-options" data-count={options.length} role="radiogroup" aria-label={label} bind:this={group} on:keydown={move}>
	{#each options as option (option.value)}
		<button
			type="button"
			class="oo-option"
			data-plain={option.hint ? undefined : 'true'}
			role="radio"
			aria-checked={value === option.value}
			tabindex={value === option.value ? 0 : -1}
			on:click={() => dispatch('choose', option.value)}
		>
			<slot value={option.value} />
			<span class="oo-option-name">{option.label}</span>
			{#if option.hint}<span class="oo-option-hint">{option.hint}</span>{/if}
		</button>
	{/each}
</div>

<style>
	.oo-options {
		display: grid;
		grid-template-columns: repeat(3, 1fr);
		gap: var(--oo-space-2);
	}
	.oo-options[data-count='2'] {
		grid-template-columns: repeat(2, 1fr);
	}
	.oo-options[data-count='4'] {
		grid-template-columns: repeat(4, 1fr);
	}
	.oo-option {
		display: flex;
		flex-direction: column;
		gap: 2px;
		min-height: 44px;
		padding: var(--oo-space-3);
		border: 1px solid var(--oo-edge);
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-elevated);
		box-shadow: 0 0 0 1px var(--oo-fg-decorative);
		cursor: pointer;
		text-align: left;
	}
	.oo-option[data-plain='true'] {
		align-items: center;
		justify-content: center;
		text-align: center;
	}
	.oo-option:hover {
		box-shadow: 0 0 0 1px var(--oo-fg-muted);
	}
	.oo-option[aria-checked='true'] {
		box-shadow: 0 0 0 1.5px var(--oo-acc-ink);
		background-color: var(--oo-accent-bg);
	}
	.oo-option-name {
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
		font-weight: 500;
	}
	.oo-option-hint {
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-2xs);
		line-height: var(--oo-leading-snug);
	}
	@media (max-width: 640px) {
		.oo-options,
		.oo-options[data-count='4'] {
			grid-template-columns: 1fr 1fr;
		}
	}
</style>
