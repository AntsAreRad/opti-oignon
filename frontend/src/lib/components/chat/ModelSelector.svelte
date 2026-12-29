<!--
  ModelSelector.svelte -- the model chip.

  Shows the model the next message goes to: the one chosen, or, while the
  choice is automatic, the one in effect with the word "auto". Its list
  holds Automatic first, then the installed models under their families,
  each with its size on disk and what this machine saw of it running: where
  its last load lay and the speed of its last reply. A model that cannot write an answer (an
  embedding model) is left out.
-->
<script lang="ts">
	import { writers } from '$lib/api/models';
	import { seenHere } from '$lib/models/words';
	import { automaticModel } from '$lib/projects/words';
	import type { ProjectInfo } from '$lib/types';
	import ListboxChip from '$lib/ds/ListboxChip.svelte';
	import type { ListboxOption } from '$lib/ds/types';
	import { availableModels, effectiveModel, optionsLoading, selectedModel, selectedPreset } from '$lib/stores/chatOptions';

	/** The project the next message is in, if any: it may name a model. */
	export let project: ProjectInfo | null = null;

	const AUTO = '';
	$: automatic = automaticModel(project, $selectedPreset, $availableModels, $effectiveModel);

	$: sorted = writers($availableModels).sort(
		(a, b) => (a.family || 'Other').localeCompare(b.family || 'Other') || a.name.localeCompare(b.name)
	);
	$: options = [
		{ value: AUTO, label: 'Automatic', description: automatic ? `Now ${automatic}` : undefined },
		...sorted.map((model) => ({
			value: model.name,
			label: model.name,
			description: seenHere(model),
			detail: model.size ? String(model.size) : undefined,
			group: model.family || 'Other'
		}))
	] as ListboxOption[];

	function choose(event: CustomEvent<string>) {
		selectedModel.set(event.detail === AUTO ? null : event.detail);
	}
</script>

<ListboxChip
	label="Model"
	{options}
	value={$selectedModel ?? AUTO}
	shown={$selectedModel ?? (automatic || 'Automatic')}
	note={!$selectedModel && automatic ? 'auto' : undefined}
	disabled={$optionsLoading}
	on:change={choose}
/>
