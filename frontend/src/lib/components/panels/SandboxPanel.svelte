<!--
  SandboxPanel.svelte -- the workspaces the tools of a chat work in: which there are, a new one, and, for the chosen
  one, files put in, its changes reviewed then written back to a folder, its limits and its network. Every step here is
  the reader's own; a model starts none of them.
-->
<script lang="ts">
	import { Button, IconButton, InlineError, Input, PanelHeader, Select } from '$lib/ds';
	import SandboxTray from '$lib/components/sheet/SandboxTray.svelte';
	import { style } from '$lib/stores/preferences';
	import SandboxWorkspaceList from './SandboxWorkspaceList.svelte';
	import SandboxSavedList from './SandboxSavedList.svelte';
	import SandboxUploadZone from './SandboxUploadZone.svelte';
	import SandboxHostExplorer from './SandboxHostExplorer.svelte';
	import SandboxDiffReview from './SandboxDiffReview.svelte';
	import SandboxSettingsStrip from './SandboxSettingsStrip.svelte';
	import {
		getSandboxStatus,
		createSandbox,
		listSessions,
		listSaved,
		openSaved,
		deleteSaved,
		saveWorkspace,
		destroySandbox,
		stopSandboxCommand,
		bindConversation,
		unbindConversation
	} from '$lib/api/sandbox';
	import type { SandboxSavedInfo, SandboxSessionInfo, SandboxStatusResponse } from '$lib/types';
	import { keptState, sandboxState, workspaceName } from '$lib/sandbox/words';
	import { activeConversationId, conversations } from '$lib/stores/conversations';
	import { workspaceBinding } from '$lib/stores/workspaceBinding';
	import { toastSuccess, toastError } from '$lib/stores/notifications';
	import { handleApiError, parseApiError } from '$lib/api/errorHandler';

	let status: SandboxStatusResponse | null = null;
	let sessions: SandboxSessionInfo[] = [];
	let saved: SandboxSavedInfo[] = [];
	let loading = false;
	let error: string | null = null;
	let liveMessage = '';
	$: sheet = $style === 'sheet';

	let newLabel = '';
	/** A number once one is typed. */
	let newTimeout: string | number = '';
	let creating = false;
	/** The one part that is open under the list. */
	let open: '' | 'new' | 'saved' | 'in' | 'review' | 'limits' = '';
	let busyId: string | null = null;

	// The copy-in target. Defaults to the workspace bound to
	// the active conversation, else the first workspace; the Select makes
	// the choice explicit. Upload and clone are user actions only.
	let copyTargetId = '';

	$: convId = $activeConversationId ? String($activeConversationId) : null;
	$: atCapacity =
		status !== null &&
		status.active_sessions >= status.max_sessions &&
		// A kept one at rest gives its place by itself.
		!sessions.some((one) => one.kept && !one.running && (!one.bound_conversation_id || one.bound_conversation_id === one.session_id));
	$: titles = new Map($conversations.map((one) => [String(one.id), one.title]));
	$: copyTargetOptions = sessions.map((s) => ({
		value: s.session_id,
		label: workspaceName(s, titles)
	}));
	$: if (copyTargetId && !sessions.some((s) => s.session_id === copyTargetId)) {
		copyTargetId = '';
	}
	$: if (!copyTargetId && sessions.length > 0) {
		const bound = sessions.find(
			(s) => convId !== null && s.bound_conversation_id === convId
		);
		copyTargetId = (bound ?? sessions[0]).session_id;
	}

	async function load() {
		loading = true;
		error = null;
		try {
			const [st, list, away] = await Promise.all([getSandboxStatus(), listSessions(), listSaved()]);
			status = st;
			sessions = list;
			saved = away;
		} catch (e) {
			error = parseApiError(e, 'loading the sandbox state').message;
		} finally {
			loading = false;
		}
	}

	async function handleCreate() {
		creating = true;
		try {
			const timeoutValue = String(newTimeout).trim() === '' ? null : Number(newTimeout);
			const created = await createSandbox({
				label: newLabel.trim(),
				timeout: timeoutValue !== null && Number.isFinite(timeoutValue) ? timeoutValue : null
			});
			liveMessage = `${created.label || 'The workspace'} is ready`;
			toastSuccess(liveMessage);
			newLabel = '';
			newTimeout = '';
			await load();
			copyTargetId = created.session_id;
			open = 'in';
		} catch (e) {
			handleApiError(e, 'creating the workspace');
		} finally {
			creating = false;
		}
	}

	async function handleStop(event: CustomEvent<{ sessionId: string }>) {
		const sessionId = event.detail.sessionId;
		busyId = sessionId;
		try {
			const result = await stopSandboxCommand(sessionId);
			liveMessage = result.stopped
				? 'The command is stopped, its files are kept'
				: 'Nothing was running';
			toastSuccess(liveMessage);
			await load();
		} catch (e) {
			handleApiError(e, 'stopping the command');
		} finally {
			busyId = null;
		}
	}

	/** One step on one workspace: said when it is done, and the lists read again either way. */
	async function step(id: string, doing: string, done: string, act: () => Promise<unknown>) {
		busyId = id;
		try {
			await act();
			liveMessage = done;
			toastSuccess(done);
		} catch (e) {
			handleApiError(e, doing);
		} finally {
			busyId = null;
		}
		await load();
	}

	const handleSave = (event: CustomEvent<{ sessionId: string }>) =>
		step(event.detail.sessionId, 'saving the workspace', 'The workspace is saved and closed', async () => {
			const chat = sessions.find((one) => one.session_id === event.detail.sessionId)?.bound_conversation_id;
			await saveWorkspace(event.detail.sessionId);
			if (chat) workspaceBinding.applyUnbound(chat);
		});

	const handleOpenSaved = (event: CustomEvent<{ vaultId: string }>) =>
		step(event.detail.vaultId, 'opening the workspace', 'The workspace is open again', async () => {
			const opened = await openSaved(event.detail.vaultId);
			const list = await listSessions();
			const chat = list.find((one) => one.session_id === opened.session_id)?.bound_conversation_id;
			if (chat && chat !== opened.session_id) workspaceBinding.applyBound(chat, opened.session_id);
		});

	const handleDeleteSaved = (event: CustomEvent<{ vaultId: string }>) =>
		step(event.detail.vaultId, 'deleting the workspace', 'The workspace is deleted', () => deleteSaved(event.detail.vaultId));

	async function handleDestroy(event: CustomEvent<{ sessionId: string }>) {
		const sessionId = event.detail.sessionId;
		busyId = sessionId;
		try {
			const chat = sessions.find((one) => one.session_id === sessionId)?.bound_conversation_id;
			await destroySandbox(sessionId);
			if (chat) workspaceBinding.applyUnbound(chat);
			liveMessage = 'The workspace is deleted';
			toastSuccess(liveMessage);
			await load();
		} catch (e) {
			handleApiError(e, 'deleting the workspace');
		} finally {
			busyId = null;
		}
	}

	async function handleSelect(event: CustomEvent<{ sessionId: string }>) {
		const sessionId = event.detail.sessionId;
		if (!convId) {
			toastError('Open a chat first');
			return;
		}
		busyId = sessionId;
		try {
			await bindConversation({ conversation_id: convId, session_id: sessionId });
			liveMessage = 'The tools of this chat now work in this workspace';
			toastSuccess(liveMessage);
			workspaceBinding.applyBound(convId, sessionId);
			await load();
		} catch (e) {
			// Surface the server detail (409: held by another conversation)
			// instead of the bare status line, and resync the stale list
			// that invited the doomed action.
			const parsed = handleApiError(e, 'attaching the workspace');
			if (parsed.status === 409) {
				await load();
			}
		} finally {
			busyId = null;
		}
	}

	async function handleUnbind(
		event: CustomEvent<{ sessionId: string; conversationId: string }>
	) {
		const { sessionId, conversationId } = event.detail;
		busyId = sessionId;
		try {
			await unbindConversation(conversationId);
			liveMessage = 'The workspace is detached';
			toastSuccess(liveMessage);
			workspaceBinding.applyUnbound(conversationId);
			await load();
		} catch (e) {
			handleApiError(e, 'detaching the workspace');
		} finally {
			busyId = null;
		}
	}

	function handleUploaded(
		event: CustomEvent<{ sessionId: string; count: number; bytes: number }>
	) {
		const { count } = event.detail;
		liveMessage = count === 1 ? '1 file is in the workspace' : `${count} files are in the workspace`;
		toastSuccess(liveMessage);
		void load();
	}

	function handleCloned(
		event: CustomEvent<{ sessionId: string; dest: string; files: number }>
	) {
		const { dest, files } = event.detail;
		liveMessage = `${files === 1 ? '1 file' : `${files} files`} copied into ${dest}`;
		toastSuccess(liveMessage);
		void load();
	}

	function handleApplied(
		event: CustomEvent<{ sessionId: string; applied: number; deleted: number }>
	) {
		const { applied, deleted } = event.detail;
		liveMessage = `Written to your folder: ${applied}. Deleted from it: ${deleted}.`;
		toastSuccess(liveMessage);
		void load();
	}

	// The settings strip targets the same explicit Select.
	$: copyTargetSession =
		sessions.find((s) => s.session_id === copyTargetId) ?? null;

	function handleNetworkChanged(
		event: CustomEvent<{ sessionId: string; enabled: boolean }>
	) {
		const { enabled } = event.detail;
		liveMessage = `The network is ${enabled ? 'on' : 'off'} in this workspace`;
		if (enabled) {
			toastSuccess(liveMessage);
		}
		void load();
	}

	const show = (part: typeof open) => () => (open = open === part ? '' : part);

	// The panel lives in the chat layout and survives navigation: the
	// workspace list must follow the active conversation instead of
	// freezing on its mount-time state (binding badges, Select/Unbind
	// availability and the copy-in target all derive from it).
	let loadedForConv: string | null | undefined;
	$: if (convId !== loadedForConv) {
		loadedForConv = convId;
		void load();
	}
</script>

<section class="oo-sandbox" aria-label="Sandbox">
	{#if !sheet}
		<PanelHeader title="Workspaces" description="Where the tools of a chat read, write and run. Nothing leaves one until you apply it.">
			<IconButton slot="actions" icon="refresh-cw" label="Refresh" disabled={loading} on:click={load} />
		</PanelHeader>
	{/if}
	<p class="sr-only" aria-live="polite">{liveMessage}</p>
	<InlineError message={error} />
	{#if status && !sheet}
		{@const state = sandboxState(status)}
		<p class="oo-sandbox-state" class:unsafe={!state.safe} role="status">{state.said}</p>
	{/if}

	{#if sessions.length > 0}
		<SandboxWorkspaceList {sessions} {titles} activeConversationId={convId} {busyId}
			on:stop={handleStop} on:destroy={handleDestroy} on:select={handleSelect} on:unbind={handleUnbind} on:save={handleSave} />
	{:else if status}
		<p class="oo-sandbox-note">{saved.length > 0 ? 'None is open.' : 'None yet.'} A chat with Sandbox on makes its own at its first tool.</p>
	{/if}

	{#if saved.length > 0}
		{#if !sheet}<PanelHeader level={4} title="Saved ({saved.length})" expanded={open === 'saved'} controls="oo-sandbox-saved" on:toggle={show('saved')} />{/if}
		{#if sheet || open === 'saved'}
			<div id="oo-sandbox-saved" class="oo-sandbox-part">
				{#if atCapacity}<p class="oo-sandbox-note">Every place is taken: save and close an open one first.</p>{/if}
				<SandboxSavedList {saved} {titles} {busyId} first={sessions.length + 1} full={atCapacity} on:open={handleOpenSaved} on:remove={handleDeleteSaved} />
			</div>
		{/if}
	{/if}
	{#if status && sheet}
		{@const state = sandboxState(status)}
		<div class="oo-sandbox-tray">
			<SandboxTray open={status.active_sessions} places={status.max_sessions} />
			<div>
				<p class="oo-sandbox-state" class:unsafe={!state.safe} role="status">{state.said}</p>
				<IconButton icon="refresh-cw" label="Refresh" disabled={loading} on:click={load} />
			</div>
		</div>
	{/if}
	{#if status}<p class="oo-sandbox-note">{keptState(status)}</p>{/if}

	<PanelHeader level={4} title="New workspace" expanded={open === 'new'} controls="oo-sandbox-new" on:toggle={show('new')} />
	{#if open === 'new'}
		<form id="oo-sandbox-new" class="oo-sandbox-part" on:submit|preventDefault={handleCreate}>
			<Input label="Name" placeholder="Optional" bind:value={newLabel} disabled={creating} />
			<Input type="number" label="Longest command, in seconds" bind:value={newTimeout} disabled={creating}
				placeholder={status?.command_timeout_default ? String(status.command_timeout_default) : 'Optional'} />
			<Button variant="secondary" size="sm" type="submit" loading={creating} disabled={atCapacity}>Create</Button>
			{#if atCapacity}<p class="oo-sandbox-note">That is the most open at once: save and close one first, or delete it.</p>{/if}
		</form>
	{/if}

	{#if sessions.length > 0}
		<Select label="Work on" options={copyTargetOptions} bind:value={copyTargetId} />

		<PanelHeader level={4} title="Put files in" expanded={open === 'in'} controls="oo-sandbox-in" on:toggle={show('in')} />
		{#if open === 'in'}
			<div id="oo-sandbox-in" class="oo-sandbox-part">
				<SandboxUploadZone sessionId={copyTargetId || null} on:uploaded={handleUploaded} />
				<SandboxHostExplorer sessionId={copyTargetId || null} on:cloned={handleCloned} />
			</div>
		{/if}

		<PanelHeader level={4} title="Review and apply its changes" expanded={open === 'review'} controls="oo-sandbox-review" on:toggle={show('review')} />
		{#if open === 'review'}
			<div id="oo-sandbox-review" class="oo-sandbox-part">
				{#key copyTargetId}<SandboxDiffReview sessionId={copyTargetId || null} on:applied={handleApplied} />{/key}
			</div>
		{/if}

		<PanelHeader level={4} title="Limits and network" expanded={open === 'limits'} controls="oo-sandbox-limits" on:toggle={show('limits')} />
		{#if open === 'limits'}
			<div id="oo-sandbox-limits" class="oo-sandbox-part">
				<SandboxSettingsStrip session={copyTargetSession} {status} on:networkChanged={handleNetworkChanged} />
			</div>
		{/if}
	{/if}
</section>

<style>
	.oo-sandbox,
	.oo-sandbox-part {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
	}
	.oo-sandbox {
		padding: var(--oo-space-4) 0;
	}
	/* In line with the headings' own margin. */
	.oo-sandbox > :global(:not(.oo-panel-header)) {
		margin-inline: var(--oo-space-4);
	}
	.oo-sandbox-tray > div:last-child {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-2);
		margin-top: var(--oo-space-3);
	}
	.oo-sandbox-part {
		align-items: stretch;
		padding-bottom: var(--oo-space-3);
	}
	.oo-sandbox-state,
	.oo-sandbox-note {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-sandbox-state.unsafe {
		color: var(--oo-warning);
	}
</style>
