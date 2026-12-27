<!--
  PluginSettings.svelte -- a plugin's settings, one field for each its manifest declares. What is saved holds from the
  next answer on.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { Button, InlineError, Input, Select, Switch } from '$lib/ds';
	import { getPluginConfig, updatePluginConfig } from '$lib/api/plugins';
	import { parseApiError } from '$lib/api/errorHandler';
	import { settingFields, settingValues, type SettingField } from '$lib/plugins/words';

	export let name: string;

	let fields: SettingField[] = [];
	let saved: Record<string, unknown> = {};
	let said = '';
	let failure = '';
	let busy = false;

	onMount(async () => {
		try {
			const held = await getPluginConfig(name);
			saved = held.config;
			fields = settingFields(held.config_schema, saved);
		} catch (error) {
			failure = parseApiError(error, 'reading the settings').message;
		}
	});

	async function save() {
		said = '';
		failure = '';
		const read = settingValues(fields, saved);
		if ('wrong' in read) {
			failure = read.wrong;
			return;
		}
		busy = true;
		try {
			const answer = await updatePluginConfig(name, read.values);
			if (answer.success) {
				saved = read.values;
				said = 'Saved';
			} else failure = answer.error || 'The settings were not saved';
		} catch (error) {
			failure = parseApiError(error, 'saving the settings').message;
		} finally {
			busy = false;
		}
	}
</script>

{#if fields.length > 0}
	<form class="oo-plugin-settings" aria-label="Settings of {name}" on:submit|preventDefault={save}>
		{#each fields as field (field.key)}
			{#if field.kind === 'choice'}
				<Select label={field.name} hint={field.about} value={String(field.value)}
					options={field.options.map((value) => ({ value, label: value }))}
					on:change={(event) => (field.value = event.detail)} />
			{:else if field.kind === 'switch'}
				<Switch label={field.name} description={field.about} checked={field.value === true}
					on:change={(event) => (field.value = event.detail)} />
			{:else}
				<Input type={field.kind === 'number' ? 'number' : 'text'} label={field.name} hint={field.about} bind:value={field.value} />
			{/if}
		{/each}
		<div class="oo-plugin-settings-end">
			<Button variant="secondary" size="sm" type="submit" loading={busy}>Save</Button>
			<span role="status">{said}</span>
		</div>
	</form>
{/if}
<InlineError message={failure} />

<style>
	.oo-plugin-settings {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		max-width: 32rem;
	}
	.oo-plugin-settings-end {
		display: flex;
		align-items: center;
		gap: var(--oo-space-3);
		font-size: var(--oo-text-sm);
	}
</style>
