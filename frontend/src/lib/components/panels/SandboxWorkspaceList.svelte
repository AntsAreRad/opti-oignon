<!--
  SandboxWorkspaceList.svelte -- the sandbox's workspaces, one row each: its name (its label, or the chat that made
  it), whose it is, what it holds, when it last worked. Attach gives it to the open chat, whose tools then work in it;
  Stop ends the command that runs and keeps the files; Save and close keeps them and gives its place back; Delete asks
  first when it holds files.
-->
<script lang="ts">
	import { createEventDispatcher } from 'svelte';
	import { Button, ConfirmDialog } from '$lib/ds';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { isPhone } from '$lib/stores/ui';
	import { madeByChat, size, workspaceLine, workspaceName } from '$lib/sandbox/words';
	import type { SandboxSessionInfo } from '$lib/types';

	export let sessions: SandboxSessionInfo[] = [];
	export let activeConversationId: string | null = null;
	export let busyId: string | null = null;
	/** The chats' titles by their ids. */
	export let titles: ReadonlyMap<string, string> = new Map();

	const dispatch = createEventDispatcher<{
		stop: { sessionId: string };
		save: { sessionId: string };
		destroy: { sessionId: string };
		select: { sessionId: string };
		unbind: { sessionId: string; conversationId: string };
	}>();

	/** The workspace whose deletion waits for a yes. */
	let asked: SandboxSessionInfo | null = null;

	function remove(session: SandboxSessionInfo) {
		if (session.disk_use_bytes > 0) asked = session;
		else dispatch('destroy', { sessionId: session.session_id });
	}

	function confirmed() {
		if (asked) dispatch('destroy', { sessionId: asked.session_id });
		asked = null;
	}
</script>

<ul class="oo-workspaces" aria-label="Workspaces">
	{#each sessions as session, index (session.session_id)}
		{@const name = workspaceName(session, titles)}
		{@const busy = busyId === session.session_id}
		<li>
			<RowSquare number={index + 1} sprite="sprout" />
			<p class="oo-workspace-name">{name}</p>
			<p class="oo-workspace-line">
				{#if session.running}<strong>A command is running</strong>, {/if}{workspaceLine(session, activeConversationId, titles, Date.now() / 1000)}
			</p>
			<div class="oo-workspace-actions">
				<a href="/oo-code/{encodeURIComponent(session.session_id)}" aria-label="Look inside {name}">Look inside</a>
				{#if madeByChat(session)}
					<!-- It goes with its chat: there is nothing to attach or detach. -->
				{:else if activeConversationId !== null && session.bound_conversation_id === activeConversationId}
					<Button size="sm" variant="ghost" disabled={busy} ariaLabel="Detach {name} from this chat"
						on:click={() => dispatch('unbind', { sessionId: session.session_id, conversationId: session.bound_conversation_id ?? '' })}>Detach</Button>
				{:else if activeConversationId !== null && session.bound_conversation_id === null}
					<Button size="sm" variant="ghost" disabled={busy} ariaLabel="Attach {name} to this chat"
						on:click={() => dispatch('select', { sessionId: session.session_id })}>Attach to this chat</Button>
				{/if}
				{#if session.running}
					<Button size="sm" variant="ghost" disabled={busy} ariaLabel="Stop the command that runs in {name}"
						on:click={() => dispatch('stop', { sessionId: session.session_id })}>Stop</Button>
				{/if}
				{#if session.kept && !session.running && session.disk_use_bytes > 0}
					<Button size="sm" variant="ghost" disabled={busy} ariaLabel="Save and close {name}"
						on:click={() => dispatch('save', { sessionId: session.session_id })}>Save and close</Button>
				{/if}
				<Button size="sm" variant="ghost" disabled={busy} ariaLabel="Delete {name}" on:click={() => remove(session)}>Delete</Button>
			</div>
		</li>
	{/each}
</ul>

<ConfirmDialog
	open={asked !== null}
	title={asked ? `Delete ${workspaceName(asked, titles)}?` : 'Delete'}
	message={asked ? `Its files (${size(asked.disk_use_bytes)}) go with it. What you already applied to your folders stays.` : ''}
	confirmLabel="Delete"
	danger
	onConfirm={confirmed}
	onCancel={() => (asked = null)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	.oo-workspaces {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-workspaces li {
		padding: var(--oo-space-3) var(--oo-space-4);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
	}
	.oo-workspace-name,
	.oo-workspace-line {
		margin: 0;
		overflow-wrap: anywhere;
	}
	.oo-workspace-line {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-workspace-actions a {
		align-self: center;
		padding-inline: var(--oo-space-3);
		color: var(--oo-acc-ink);
		font-size: var(--oo-text-sm);
	}
	.oo-workspace-actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--oo-space-1);
		margin: var(--oo-space-1) 0 0 calc(-1 * var(--oo-space-3));
	}
</style>
