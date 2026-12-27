<!--
  PresetSelector.svelte -- the preset chip.

  Automatic comes first: the server detects a preset from the message. "No
  preset" turns that detection off. Any other row is a preset forced for the
  next messages.
-->
<script lang="ts">
	import ListboxChip from '$lib/ds/ListboxChip.svelte';
	import type { ListboxOption } from '$lib/ds/types';
	import { availablePresets, optionsLoading, selectedPreset, usePresets } from '$lib/stores/chatOptions';

	const AUTO = 'auto';
	const NONE = 'none';
	// A preset's own id is prefixed, so none can be taken for the two above.
	const OF = 'preset:';

	$: options = [
		{ value: AUTO, label: 'Automatic', description: 'Chosen from each message' },
		{ value: NONE, label: 'No preset' },
		...$availablePresets.map((preset) => ({
			value: OF + preset.id,
			label: preset.name,
			description: preset.description || undefined,
			group: 'Presets'
		}))
	] as ListboxOption[];
	$: value = $selectedPreset ? OF + $selectedPreset : $usePresets ? AUTO : NONE;
	$: shown = $selectedPreset
		? ($availablePresets.find((preset) => preset.id === $selectedPreset)?.name ?? $selectedPreset)
		: $usePresets
			? 'Preset'
			: 'No preset';

	function choose(event: CustomEvent<string>) {
		const picked = event.detail;
		usePresets.set(picked !== NONE);
		selectedPreset.set(picked.startsWith(OF) ? picked.slice(OF.length) : null);
	}
</script>

<ListboxChip
	label="Preset"
	{options}
	{value}
	{shown}
	note={value === AUTO ? 'auto' : undefined}
	disabled={$optionsLoading}
	on:change={choose}
/>
