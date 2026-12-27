<!--
  ComposerOptions.svelte -- the four choices a message carries.

  Thinking and Web search are asked for, or left to the server, which the
  word "auto" says. Sandbox and Code start from the server's defaults and
  are sent on or off; one turned on turns the other off. An option the
  server cannot run is disabled and says so. A phone draws the names alone,
  so the four fit its width.
-->
<script lang="ts">
	import ToggleChip from '$lib/ds/ToggleChip.svelte';
	import { isOn } from '$lib/chat/composerChoices';
	import { pressMode, runModes, searchAvailable, thinkingEnabled, webSearchEnabled } from '$lib/stores/chatOptions';
	import { isPhone } from '$lib/stores/ui';
</script>

<div class="oo-composer-options" role="group" aria-label="Options for the next messages">
	<ToggleChip
		label="Thinking"
		icon={$isPhone ? undefined : 'bulb'}
		pressed={$thinkingEnabled}
		note={$thinkingEnabled ? undefined : 'auto'}
		on:change={(event) => thinkingEnabled.set(event.detail)}
	/>
	<ToggleChip
		label={$isPhone ? 'Web' : 'Web search'}
		rest={$isPhone ? ' search' : ''}
		icon={$isPhone ? undefined : 'globe'}
		pressed={$webSearchEnabled}
		note={!$searchAvailable ? 'not installed' : $webSearchEnabled ? undefined : 'auto'}
		disabled={!$searchAvailable}
		on:change={(event) => webSearchEnabled.set(event.detail)}
	/>
	<ToggleChip
		label="Sandbox"
		icon={$isPhone ? undefined : 'box'}
		pressed={isOn($runModes.sandbox)}
		note={$runModes.sandbox.available === false ? 'not installed' : undefined}
		disabled={$runModes.sandbox.available === false}
		on:change={() => pressMode('sandbox')}
	/>
	<ToggleChip
		label="Code"
		icon={$isPhone ? undefined : 'code'}
		pressed={isOn($runModes.coding)}
		note={$runModes.coding.available === false ? 'not installed' : undefined}
		disabled={$runModes.coding.available === false}
		on:change={() => pressMode('coding')}
	/>
</div>

<style>
	.oo-composer-options {
		display: flex;
		flex: 1;
		flex-wrap: wrap;
		align-items: center;
		min-width: 0;
	}
	.oo-composer-options :global(.oo-chip) {
		padding-inline: var(--oo-space-3) var(--oo-space-4);
	}
	/* On a phone the row is one line that scrolls. */
	@media (max-width: 767.98px) {
		.oo-composer-options {
			flex-wrap: nowrap;
			overflow-x: auto;
			/* Room for the focus ring, which the scroll would cut. */
			margin: -4px;
			padding: 4px;
			scrollbar-width: none;
		}
	}
</style>
