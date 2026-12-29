<!--
  OwnTheme.svelte -- the reader's own theme: its name, and the four colours
  it is made from, picked on a wheel, with a slider for how bright and a
  field for a colour's code. The whole app wears each change at once. Every
  other colour is worked out (lib/theme/own.ts), and what had to move so
  that words are read is said.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import ColourWheel from '$lib/ds/ColourWheel.svelte';
	import Input from '$lib/ds/Input.svelte';
	import OptionCards from '$lib/ds/OptionCards.svelte';
	import Range from '$lib/ds/Range.svelte';
	import { placed } from '$lib/placed';
	import { setOwnTheme, type OwnTheme } from '$lib/stores/preferences';
	import { PICKS, PICK_LABELS, STARTS, fromWheel, isColour, own, ownName, toWheel, type Pick } from '$lib/theme/own';

	export let theme: OwnTheme;

	let at: Pick = 'accent';
	let [hue, strength, brightness] = toWheel(theme.picked[at]);
	let name = theme.name;
	let named = name;
	/** What the field holds, and what was last put in it: they part when the reader types. */
	let code = theme.picked[at];
	let put = code;

	function turnTo(pick: Pick) {
		at = pick;
		code = put = theme.picked[pick];
		[hue, strength, brightness] = toWheel(code);
	}

	function wear(colour: string) {
		put = colour;
		theme = { ...theme, picked: { ...theme.picked, [at]: colour } };
		setOwnTheme(theme);
	}

	// The wheel keeps its own hue and strength: a black or a grey holds neither.
	function turn(to: { hue?: number; strength?: number; brightness?: number }) {
		({ hue, strength, brightness } = { hue, strength, brightness, ...to });
		code = fromWheel([hue, strength, brightness]);
		wear(code);
	}

	$: typed = code.trim();
	$: asCode = typed.startsWith('#') ? typed : `#${typed}`;
	$: if (code !== put && isColour(asCode) && asCode.toUpperCase() !== put) {
		[hue, strength, brightness] = toWheel(asCode);
		wear(asCode.toUpperCase());
	}
	// A file opened while this shows brings another theme.
	$: if (theme.picked[at] !== put) turnTo(at);
	$: if (theme.name !== named) name = named = theme.name;

	function rename() {
		name = named = ownName(name);
		theme = { ...theme, name };
		setOwnTheme(theme);
	}

	function start(from: (typeof STARTS)[number]) {
		theme = { ...theme, picked: { ...from.picked } };
		setOwnTheme(theme, true);
		turnTo(at);
	}

	$: moved = own(theme.picked).moved[at];
	$: said = !moved
		? 'Worn as you picked it.'
		: at === 'ground'
			? `Worn as ${moved}, so that words can be read on it.`
			: at === 'accent'
				? `Worn as ${moved} where it is a word, so that it can be read.`
				: `Worn as ${moved}, so that it can be read.`;
</script>

<div class="oo-own">
	<Input label="Name" bind:value={name} on:change={rename} />
	<OptionCards
		label="Colour to change"
		options={PICKS.map((value) => ({ value, label: PICK_LABELS[value] }))}
		value={at}
		on:choose={(event) => turnTo(PICKS.find((one) => one === event.detail) ?? 'accent')}
		let:value
	>
		{@const colour = theme.picked[PICKS.find((one) => one === value) ?? 'accent']}
		<span class="oo-own-dot" aria-hidden="true" use:placed={{ 'background-color': colour }}></span>
	</OptionCards>
	<div class="oo-own-pick">
		<ColourWheel
			label={`${PICK_LABELS[at]}, hue and strength`}
			{hue}
			{strength}
			{brightness}
			colour={theme.picked[at]}
			on:pick={(event) => turn(event.detail)}
		/>
		<div class="oo-own-fine">
			<p id="oo-own-bright">Brightness</p>
			<Range
				label={`${PICK_LABELS[at]}, brightness`}
				max={100}
				value={Math.round(brightness * 100)}
				said={`${Math.round(brightness * 100)} percent`}
				on:input={(event) => turn({ brightness: event.detail / 100 })}
			/>
			<Input label="Code" bind:value={code} error={isColour(asCode) ? undefined : 'Six signs after the #, each from 0 to 9 or A to F.'} />
			<p role="status">{said}</p>
		</div>
	</div>
	<div class="oo-own-starts" role="group" aria-label="Start again from">
		<span>Start again from</span>
		{#each STARTS as from (from.name)}
			<Button size="sm" on:click={() => start(from)}>{from.name}</Button>
		{/each}
	</div>
</div>

<style>
	.oo-own {
		display: grid;
		gap: var(--oo-space-4);
		padding: var(--oo-space-4) var(--oo-space-3);
	}
	.oo-own-dot {
		width: 32px;
		height: 32px;
		margin-block: auto;
		border-radius: var(--oo-radius-full);
		box-shadow: 0 0 0 1px var(--oo-input-bd);
	}
	.oo-own-pick {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-5);
	}
	.oo-own-fine {
		display: grid;
		flex: 1;
		gap: var(--oo-space-2);
		min-width: 200px;
	}
	.oo-own-fine p,
	.oo-own-starts > span {
		margin: 0;
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-secondary);
	}
	.oo-own-fine p[role='status'] {
		min-height: 3em;
	}
	.oo-own-starts {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-2);
	}
</style>
