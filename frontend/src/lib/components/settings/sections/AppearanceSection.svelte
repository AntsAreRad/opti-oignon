<!--
  AppearanceSection.svelte
  The appearance groups of Preferences, and the keyboard's.

  Appearance is the one new section: it did not exist among the 12 legacy
  tabs. It owns the visual preferences in the `preferences` store -- the
  palette choice ("Match system", day, night, high contrast), 3 density
  modes, the text size, the motion preference, the style (Sheet or Linen),
  the accent
  and what of the garden shows -- and applies each
  immediately with a toast (spec 5.9 immediate-apply). Each group offers a
  reset-to-default (spec 5.9).

  It also opens the keyboard bindings (ShortcutSettings) in a right-side
  drawer.

  Each palette's preview is an element carrying that palette's attribute,
  so it shows the palette's own tokens and no colour of its own; "Match
  system" shows day and night side by side.
-->
<script lang="ts">
	import SettingsGroup from '$lib/components/settings/SettingsGroup.svelte';
	import { setTellEnded, tellEnded, tellRefused } from '$lib/stores/tellEnded';
	import Switch from '$lib/ds/Switch.svelte';
	import Modal from '$lib/ds/Modal.svelte';
	import Button from '$lib/ds/Button.svelte';
	import OptionCards from '$lib/ds/OptionCards.svelte';
	import Sprite from '$lib/components/sheet/Sprite.svelte';
	import type { SpriteName } from '$lib/garden/sprites';
	import { isPhone } from '$lib/stores/ui';
	import AppearanceFile from '$lib/components/settings/sections/AppearanceFile.svelte';
	import OwnSwatch from '$lib/components/settings/sections/OwnSwatch.svelte';
	import OwnTheme from '$lib/components/settings/sections/OwnTheme.svelte';
	import ShortcutSettings from '$lib/components/settings/ShortcutSettings.svelte';

	/** The groups to render, by id; every group when not given. The settings
	    hub renders each group on the page that holds it. */
	export let groups: string[] | undefined = undefined;
	$: shows = (id: string) => !groups || groups.includes(id);
	import {
		palette,
		LOOKS,
		lookLabels,
		ownTheme,
		resetLook,
		look,
		night,
		setLook,
		density,
		DENSITIES,
		DENSITY_LABELS,
		setDensity,
		typeScale,
		TYPE_SCALES,
		TYPE_SCALE_LABELS,
		setTypeScale,
		motionPref,
		MOTION_PREFS,
		MOTION_LABELS,
		setMotionPref,
		style,
		accent,
		ACCENTS,
		accentChosen,
		resetAccent,
		ACCENT_LABELS,
		setAccent,
		shownPalette,
		STYLES,
		STYLE_LABELS,
		setStyle,
		drawings,
		DRAWINGS,
		DRAWINGS_LABELS,
		setDrawings,
		componionShown,
		setComponionShown,
		type Look,
		type Density,
		type Drawings,
		type Style,
		type TypeScale,
		type MotionPref
	} from '$lib/stores/preferences';
	import { toastSuccess } from '$lib/stores/notifications';

	function choosePalette(p: Look) {
		if ($look === p) return;
		setLook(p);
		toastSuccess(`Theme set to ${$lookLabels[p]}`);
	}

	function chooseDensity(value: string) {
		const d = DENSITIES.find((one) => one === value);
		if (!d || $density === d) return;
		setDensity(d);
		toastSuccess(`Density set to ${DENSITY_LABELS[d]}`);
	}

	function chooseTypeScale(value: string) {
		const t = TYPE_SCALES.find((one) => one === value);
		if (!t || $typeScale === t) return;
		setTypeScale(t);
		toastSuccess(`Text size set to ${TYPE_SCALE_LABELS[t]}`);
	}

	function chooseMotion(value: string) {
		const m = MOTION_PREFS.find((one) => one === value);
		if (!m || $motionPref === m) return;
		setMotionPref(m);
		toastSuccess(`Motion set to ${MOTION_LABELS[m]}`);
	}

	function chooseStyle(value: string) {
		const s = STYLES.find((one) => one === value);
		if (!s || $style === s) return;
		setStyle(s);
		toastSuccess(`Style set to ${STYLE_LABELS[s]}`);
	}

	function chooseAccent(value: string) {
		const a = ACCENTS.find((one) => one === value);
		if (!a || ($accentChosen && $accent === a)) return;
		setAccent(a);
		toastSuccess(`Accent set to ${ACCENT_LABELS[a]}`);
	}

	function chooseDrawings(value: string) {
		const d = DRAWINGS.find((one) => one === value);
		if (!d || $drawings === d) return;
		setDrawings(d);
		toastSuccess(`Garden drawings set to ${DRAWINGS_LABELS[d]}`);
	}

	function resetStyle() {
		setStyle('sheet');
		toastSuccess('Style reset to default');
	}
	function forgetAccent() {
		resetAccent();
		toastSuccess('Accent reset to default');
	}
	function resetGarden() {
		setDrawings('all');
		toastSuccess('Garden drawings reset to default');
	}
	function resetComponion() {
		setComponionShown(true);
		toastSuccess('Componion reset to default');
	}
	function resetTheme() {
		resetLook();
		toastSuccess('Theme reset to default');
	}
	function resetDensity() {
		setDensity('comfortable');
		toastSuccess('Density reset to default');
	}
	function resetTypeScale() {
		setTypeScale('default');
		toastSuccess('Text size reset to default');
	}
	function resetMotion() {
		setMotionPref('system');
		toastSuccess('Motion reset to default');
	}

	const DENSITY_HINT: Record<Density, string> = {
		compact: 'Tighter spacing, more on screen',
		comfortable: 'Balanced default',
		spacious: 'Looser spacing, larger touch targets'
	};

	const STYLE_HINT: Record<Style, string> = {
		sheet: 'Paper, numbered squares and a specimen for each chat',
		classic: 'Plainer: cards on a quiet ground, no drawings'
	};

	const DRAWINGS_HINT: Record<Drawings, string> = {
		all: 'On Home, beside each chat and on its page',
		home: 'On Home, and nowhere else',
		none: 'Numbered squares only'
	};

	const PALETTE_HINT: Record<Look, string> = {
		system: 'Night, or day when your system is light; high contrast when it asks for more contrast',
		day: 'Light',
		night: 'Dark',
		nord: 'Dark, blue slate',
		own: 'Four colours you pick',
		'high-contrast': 'Dark, strongest contrast'
	};

	const MOTION_HINT: Record<MotionPref, string> = {
		system: 'Follow your operating system setting',
		reduced: 'Minimize animations and transitions',
		full: 'Keep animations even if the system asks for less'
	};

	/** On the sheet each choice is a square, and Reset shows only where a choice was made. */
	$: sheet = $style === 'sheet' && !$isPhone;
	/** What stands for each choice there: a flower open by day, an animal out at night. */
	const LIGHT: Partial<Record<Look, SpriteName>> = { day: 's_daisy', night: 'hedgehog', nord: 's_cornflower', system: 's_ring' };
	const lightOf = (value: string) => LIGHT[value as Look];
	const PLACES: Partial<Record<Drawings, SpriteName>> = { all: 's_cornflower', home: 'sprout' };
	const placeOf = (value: string) => PLACES[value as Drawings];
	const LIGHTS: Look[] = ['day', 'night', 'nord', 'own', 'system', 'high-contrast'];

	let showShortcuts = false;
</script>

<div class="oo-appearance">
	{#if shows('appearance-style')}
		<SettingsGroup
			id="appearance-style"
			title="Style"
			description="The look of the whole interface. Each style has its own day and night colours; the pages stay arranged the same."
			onReset={sheet && $style === 'sheet' ? undefined : resetStyle}
		>
			<OptionCards
				label="Style"
				options={STYLES.map((value) => ({ value, label: STYLE_LABELS[value], hint: STYLE_HINT[value] }))}
				value={$style}
				on:choose={(event) => chooseStyle(event.detail)}
				let:value
			>
				{#if sheet}<img class="oo-option-view" src={`/styles/${value}.png`} width="126" height="79" alt="" />{/if}
			</OptionCards>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-theme')}
		<SettingsGroup
			id="appearance-theme"
			title="Theme"
			description="The palette applies instantly across the whole interface. Match system follows your system's light or dark setting, with the night picked last, and its contrast setting."
			onReset={sheet && $palette === 'system' && $night === 'charcoal' ? undefined : resetTheme}
		>
			{#if sheet}
				<OptionCards
					label="Theme palette"
					options={LIGHTS.map((value) => ({ value, label: value === 'system' ? 'System' : $lookLabels[value] }))}
					value={$look}
					on:choose={(event) => choosePalette(LIGHTS.find((one) => one === event.detail) ?? 'system')}
					let:value
				>
					{@const drawing = lightOf(value)}
					{#if value === 'own'}<OwnSwatch />{:else if drawing}<Sprite name={drawing} scale={drawing === 'hedgehog' ? 1 : 2} />{:else}<span class="oo-option-contrast"></span>{/if}
				</OptionCards>
			{:else}
				<div class="oo-swatch-grid" role="radiogroup" aria-label="Theme palette">
					{#each LOOKS as p (p)}
						<button
							type="button"
							class="oo-swatch"
							class:oo-swatch-active={$look === p}
							role="radio"
							aria-checked={$look === p}
							on:click={() => choosePalette(p)}
						>
							<span class="oo-swatch-preview" aria-hidden="true">
								{#if p === 'system'}
									<span class="oo-swatch-half" data-oo-theme="day"><span class="oo-swatch-surface"></span><span class="oo-swatch-fg"></span></span>
									<span class="oo-swatch-half" data-oo-theme="night"><span class="oo-swatch-surface"></span><span class="oo-swatch-fg"></span></span>
								{:else if p === 'own'}
									<OwnSwatch />
								{:else}
									<span class="oo-swatch-half" data-oo-theme={p === 'nord' ? 'night' : p} data-oo-night={p === 'nord' ? 'nord' : 'charcoal'}><span class="oo-swatch-surface"></span><span class="oo-swatch-fg"></span></span>
								{/if}
							</span>
							<span class="oo-swatch-meta">
								<span class="oo-swatch-name">{$lookLabels[p]}</span>
								<span class="oo-swatch-mode">{PALETTE_HINT[p]}</span>
							</span>
						</button>
					{/each}
				</div>
			{/if}
			{#if $look === 'own' && $ownTheme}<OwnTheme theme={$ownTheme} />{/if}
		</SettingsGroup>
	{/if}

	{#if shows('appearance-accent')}
		<SettingsGroup
			id="appearance-accent"
			title="Accent"
			description="The colour of buttons, links and what is selected. Until you pick one: bark by day, moss by night. Nord, a theme of yours and high contrast keep their own."
			onReset={sheet && !$accentChosen ? undefined : forgetAccent}
		>
			<OptionCards
				label="Accent"
				options={ACCENTS.map((value) => ({ value, label: ACCENT_LABELS[value] }))}
				value={$accent}
				on:choose={(event) => chooseAccent(event.detail)}
				let:value
			>
				<span
					class="oo-accent-swatch"
					data-oo-accent={value}
					data-oo-theme={$shownPalette === 'day' ? 'day' : 'night'}
					aria-hidden="true"><span class="oo-accent-fill"></span><span class="oo-accent-tint"></span></span
				>
			</OptionCards>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-garden')}
		<SettingsGroup
			id="appearance-garden"
			title="Garden drawings"
			description="Where the plants and animals of the garden show, in the Sheet style."
			onReset={sheet && $drawings === 'all' ? undefined : resetGarden}
		>
			<OptionCards
				label="Garden drawings"
				options={DRAWINGS.map((value) => ({ value, label: DRAWINGS_LABELS[value], hint: DRAWINGS_HINT[value] }))}
				value={$drawings}
				on:choose={(event) => chooseDrawings(event.detail)}
				let:value
			>
				{@const drawing = placeOf(value)}
				{#if sheet && drawing}<Sprite name={drawing} />{/if}
			</OptionCards>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-componion')}
		<SettingsGroup
			id="appearance-componion"
			title="Componion"
			description="The little onion on Home and on the message field, and its garden."
			onReset={sheet && $componionShown ? undefined : resetComponion}
		>
			<OptionCards
				label="Componion"
				options={[{ value: 'on', label: 'Shown' }, { value: 'off', label: 'Hidden' }]}
				value={$componionShown ? 'on' : 'off'}
				on:choose={(event) => setComponionShown(event.detail === 'on')}
				let:value
			>
				{#if sheet && value === 'on'}<Sprite name="small" />{/if}
			</OptionCards>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-ended')}
		<SettingsGroup
			id="appearance-ended"
			title="When a long job ends"
			description="A long document, files being read, an agent's run. It names no chat and no file."
		>
			<Switch
				label="Notify me on this computer"
				description={$tellRefused ? 'This browser does not allow it: allow notifications for this page first.' : 'Only while the app is open and not in front of you.'}
				checked={$tellEnded}
				on:change={(event) => void setTellEnded(event.detail)}
			/>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-density')}
		<SettingsGroup
			id="appearance-density"
			title="Density"
			description="Controls spacing and control sizes throughout the app."
			onReset={sheet && $density === 'comfortable' ? undefined : resetDensity}
		>
			<OptionCards
				label="Interface density"
				options={DENSITIES.map((value) => ({ value, label: DENSITY_LABELS[value], hint: DENSITY_HINT[value] }))}
				value={$density}
				on:choose={(event) => chooseDensity(event.detail)}
			/>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-typography')}
		<SettingsGroup
			id="appearance-typography"
			title="Text size"
			description="Scales every text size across the app. Composes with density."
			onReset={sheet && $typeScale === 'default' ? undefined : resetTypeScale}
		>
			<OptionCards
				label="Text size"
				options={TYPE_SCALES.map((value) => ({ value, label: TYPE_SCALE_LABELS[value] }))}
				value={$typeScale}
				on:choose={(event) => chooseTypeScale(event.detail)}
			/>
			<p class="oo-type-preview">
				The quick brown fox jumps over the lazy dog.
			</p>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-motion')}
		<SettingsGroup
			id="appearance-motion"
			title="Motion"
			description="How much the interface animates."
			onReset={sheet && $motionPref === 'system' ? undefined : resetMotion}
		>
			<OptionCards
				label="Motion preference"
				options={MOTION_PREFS.map((value) => ({ value, label: MOTION_LABELS[value], hint: MOTION_HINT[value] }))}
				value={$motionPref}
				on:choose={(event) => chooseMotion(event.detail)}
			/>
		</SettingsGroup>
	{/if}

	{#if shows('appearance-file')}
		<SettingsGroup
			id="appearance-file"
			title="Keep this appearance"
			description="Every choice of this page and your own theme, in one file: to put back here, or on another device."
		>
			<AppearanceFile />
		</SettingsGroup>
	{/if}

	{#if shows('appearance-advanced')}
		<SettingsGroup
			id="appearance-advanced"
			title="Keyboard shortcuts"
			description="See and change the keyboard shortcuts."
		>
			<div class="oo-adv-actions">
				<Button variant="secondary" iconLeft="keyboard" on:click={() => (showShortcuts = true)}>
					Show the shortcuts
				</Button>
			</div>
		</SettingsGroup>
	{/if}
</div>

<Modal
	open={showShortcuts}
	variant="drawer-right"
	size="lg"
	title="Keyboard shortcuts"
	onClose={() => (showShortcuts = false)}
>
	{#if showShortcuts}
		<ShortcutSettings />
	{/if}
</Modal>

<style>
	.oo-accent-swatch {
		display: flex;
		overflow: hidden;
		width: 64px;
		height: 32px;
		border-radius: var(--oo-radius-full);
	}
	.oo-accent-fill {
		flex: 3;
		background-color: var(--oo-acc-mark);
	}
	.oo-accent-tint {
		flex: 2;
		background-color: var(--oo-bg-tint-1);
	}
	.oo-appearance {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
	}

	.oo-swatch-grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
		gap: var(--oo-space-3);
	}

	.oo-swatch {
		display: flex;
		align-items: center;
		gap: var(--oo-space-3);
		padding: var(--oo-space-2);
		border-radius: var(--oo-radius-md);
		border: 1.5px solid var(--oo-bd-subtle);
		background-color: var(--oo-bg-elevated);
		cursor: pointer;
		text-align: left;
		transition:
			border-color 0.12s ease,
			background-color 0.12s ease;
	}

	.oo-swatch:hover {
		border-color: var(--oo-bd-strong);
	}

	.oo-swatch-active {
		border-color: var(--oo-acc-ink);
		background-color: var(--oo-accent-bg);
	}

	.oo-swatch-preview {
		width: 44px;
		height: 32px;
		border-radius: var(--oo-radius-sm);
		border: 1px solid var(--oo-bd-default);
		flex-shrink: 0;
		overflow: hidden;
		display: flex;
	}

	.oo-swatch-half {
		position: relative;
		flex: 1;
		background-color: var(--oo-bg-base);
	}

	.oo-swatch-surface {
		position: absolute;
		left: 4px;
		top: 6px;
		right: 4px;
		height: 12px;
		border-radius: 2px;
		background-color: var(--oo-bg-surface);
	}

	.oo-swatch-fg {
		position: absolute;
		left: 4px;
		bottom: 6px;
		width: 10px;
		height: 4px;
		border-radius: 2px;
		background-color: var(--oo-fg-primary);
	}

	.oo-swatch-meta {
		display: flex;
		flex-direction: column;
		min-width: 0;
	}

	.oo-swatch-name {
		font-size: var(--oo-text-sm);
		font-weight: 500;
		color: var(--oo-fg-primary);
	}

	.oo-swatch-mode {
		font-size: var(--oo-text-2xs);
		color: var(--oo-fg-muted);
	}

	.oo-option-contrast {
		box-sizing: border-box;
		width: 90px;
		height: 60px;
		border: 1px solid var(--oo-fg-primary);
		border-left-width: 45px;
	}
	.oo-type-preview {
		margin: var(--oo-space-2) 0 0;
		padding: var(--oo-space-3);
		border-radius: var(--oo-radius-md);
		background-color: var(--oo-bg-elevated);
		border: 1px solid var(--oo-bd-subtle);
		font-size: var(--oo-text-base);
		color: var(--oo-fg-secondary);
	}

	.oo-adv-actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-2);
	}
</style>
