<!-- ProjectOutputs.svelte -- the files the chats of a project wrote, each to be downloaded. -->
<script lang="ts">
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import { downloadProjectOutput } from '$lib/api/projects';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { toastError } from '$lib/stores/notifications';
	import { isPhone } from '$lib/stores/ui';
	import type { ProjectDetailInfo } from '$lib/types';

	export let detail: ProjectDetailInfo;

	const now = new Date();
	const why = (error: unknown) =>
		httpRefusal(error)?.detail || (error instanceof Error ? error.message : 'no reason was given');

	async function downloadOutput(outputId: string, filename: string) {
		try {
			await downloadProjectOutput(detail.id, outputId, filename);
		} catch (error) {
			toastError(`${filename} was not downloaded: ${why(error)}`);
		}
	}
</script>

{#if detail.outputs.length === 0}
	<EmptyState icon="box" title="No outputs yet" description="Files a chat of this project writes are kept here." />
{:else}
	<ul class="oo-project-rows" role="list">
		{#each detail.outputs as output (output.id)}
			<li>
				<div class="oo-project-row">
					<span class="oo-project-name">{output.filename}</span>
					<span class="oo-project-meta">{output.description || whenOf(output, now)}</span>
				</div>
				<IconButton
					icon="download"
					label={`Download ${output.filename}`}
					size={$isPhone ? 'lg' : 'md'}
					on:click={() => downloadOutput(output.id, output.filename)}
				/>
			</li>
		{/each}
	</ul>
{/if}
