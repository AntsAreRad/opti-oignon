<!--
  AgentPanel.svelte (Theme 3 / Odysseus Core)
  The agent panel for the sandboxed agent loop, built on the lib/ds
  primitives. It takes the task and starts the run, one at a time, on the
  model chosen and never under looser rules than the machine's, told how long
  it may think and, when the user names one, the method to follow; a run that
  only plans hands its plan back, to read and then have done, and one that
  stopped before its end can go on in a new chat, with the same files. It shows the
  live tool-call stream (consuming the loop's AgentEvents over $lib/api/agent), a
  round / step display that says how a run ended ($lib/agentStop), a cancel
  control, and the approval prompts (approve / deny) -- every call that acts
  outside the run in Bulbe, a network call carrying words the user did not
  type in Daily -- wired to the existing tool-call approval API, each showing
  every value the call would run with (ApprovalArguments). Streaming
  updates use aria-live regions. Design-system tokens only (--oo-*); lucide
  icons through Icon.
-->
<script lang="ts">
	import { onMount, onDestroy } from 'svelte';
	import { Button, Card, Checkbox, Icon, InlineError, Input, PanelHeader, Select } from '$lib/ds';
	import type { IconName } from '$lib/ds';
	import {
		connectAgentStream,
		cancelAgentRun,
		getAgentStatus,
		runAgent,
		getAgentHandover,
		getAgentPlan,
		getCodingSkills,
		getPendingApprovals,
		approveToolCall,
		denyToolCall,
		type AgentEvent,
		type AgentHandover,
		type AgentToolResult,
		type PendingApproval
	} from '$lib/api/agent';
	import type { ReconnectingWebSocket } from '$lib/api/client';
	import {
		THINKING, THINKING_DEFAULT, agentSteps, handoverText, methodHint, methodOptions, planDocuments, stepSentence, taskWith,
		type AgentStep, type CodingSkill
	} from '$lib/agentRun';
	import { endingReason, stopLabel, stopSentence } from '$lib/agentStop';
	import { toastSuccess, toastError } from '$lib/stores/notifications';
	import { parseApiError } from '$lib/api/errorHandler';
	import { availableModels, loadOptions, selectedModel } from '$lib/stores/chatOptions';
	import { activeConversationId, createConversationAfter } from '$lib/stores/conversations';
	import { workspaceBinding } from '$lib/stores/workspaceBinding';
	import {
		bindConversation, createSandbox, destroySandbox, getConversationBinding, getNotebook,
		takeBackNote, unbindConversation, type NotebookLine
	} from '$lib/api/sandbox';
	import { workspaceFor } from '$lib/sandbox/agentWorkspace';
	import PixelStrip from '$lib/components/pixel/PixelStrip.svelte';
	import { ONION_INKS, ONION_STRIP } from '$lib/pixel/onionFrames';
	import ApprovalArguments from '$lib/components/chat/ApprovalArguments.svelte';

	const MAX_EVENTS = 200;

	type ReadPlan = { task: string; plan: string };
	type StreamItem = { id: number; event: AgentEvent };

	let items: StreamItem[] = [];
	let pending: PendingApproval[] = [];
	let running = false;
	let currentRound = 0;
	let stopReason = '';
	const LOST = 'Lost the agent event stream; reconnecting.';
	let error: string | null = null;
	let busyApprovalId: string | null = null;
	let cancelling = false;
	/** Whether the user stopped this run: the model's last words may still end it. */
	let stoppedByUser = false;
	let nextId = 0;
	let gone = false;

	let task = '';
	let model = $selectedModel ?? '';
	let verify = false;
	let consult = true;
	let strict = false;
	let think = THINKING_DEFAULT;
	let skills: CodingSkill[] = [];
	let skill = '';
	let planOnly = false;
	/** The plan of this chat's last run, as the server keeps it. */
	let planned: ReadPlan | null = null;
	/** What this chat's last run left when it stopped before its end, as the server keeps it. */
	let left: AgentHandover | null = null;
	/** What the agent noted in this chat's workspace. */
	let notes: NotebookLine[] = [];
	/** What the person adds to the task before it goes on. */
	let added = '';
	/** The next start goes on from it. */
	let resuming = false;
	/** The plan the next start is to do. */
	let following: ReadPlan | null = null;
	/** The run answered or was stopped, and the server has not said it is over. */
	let settling = false;
	/** The run's own list of steps, as it last wrote it. */
	let steps: AgentStep[] = [];
	let starting = false;
	let refused = '';

	$: models = [
		{ value: '', label: 'The default model' },
		...$availableModels.filter((one) => one.writes_text !== false).map((one) => ({ value: one.name, label: one.name }))
	];
	$: void readPlan($activeConversationId);
	$: void readNotes($workspaceBinding.sessionId);
	$: unbound = !!$activeConversationId && $workspaceBinding.conversationId === $activeConversationId
		&& !$workspaceBinding.loading && !$workspaceBinding.sessionId;

	/** Has the plan that was read done, for the task it was made for. */
	function doPlan() {
		following = planned;
		void start();
	}

	/** Goes on, in a chat of its own, from where the last run stopped: the workspace goes there with what it left. */
	async function goOn() {
		const from = $activeConversationId;
		const taken = left;
		if (!from || !taken || starting || running || settling) return;
		starting = true;
		refused = '';
		try {
			const chat = await createConversationAfter(from);
			workspaceBinding.applyBound(chat, (await getConversationBinding(chat)).session_id ?? '');
			left = taken;
			following = { task: taskWith(taken.task, added), plan: '' };
			resuming = true;
		} catch (failure) {
			refused = parseApiError(failure, 'going on in a new chat').message;
		} finally {
			starting = false;
		}
		if (resuming) await start();
	}

	async function start() {
		const given = following;
		const resumed = resuming;
		following = null;
		resuming = false;
		const asked = given ? given.task : task.trim();
		if (starting || running || settling || !asked) return;
		const plan = !given && planOnly;
		starting = true;
		refused = '';
		const chat = $activeConversationId;
		let own = '';
		try {
			if (chat) {
				const { session, made } = await workspaceFor(chat, {
					held: getConversationBinding,
					make: () => createSandbox({ label: 'Agent', timeout: null }),
					tie: (conversation_id, session_id) => bindConversation({ conversation_id, session_id }),
					drop: destroySandbox
				});
				if (made) {
					own = session;
					workspaceBinding.applyBound(chat, session);
				}
			}
			items = [];
			steps = [];
			stopReason = '';
			stoppedByUser = false;
			currentRound = 0;
			await runAgent({
				task: asked,
				think,
				...(skill ? { skill } : {}),
				...(plan ? { plan } : {}),
				...(resumed ? { resume: true } : {}),
				...(given && !resumed ? { documents: planDocuments(given.plan) } : {}),
				...(model ? { model } : {}),
				...(strict ? { mode: 'bulbe' as const } : {}),
				...(chat ? { conversation_id: chat } : {}),
				verify,
				consult
			});
			// A short run may have ended before this answer came.
			if (!stopReason) running = true;
			if (resumed) added = '';
		} catch (failure) {
			const said = parseApiError(failure, 'starting the agent');
			refused = said.message;
			// The workspace made for a run the server refused goes with it; an answer that was lost may hide a run.
			if (chat && own && said.status >= 400) {
				await unbindConversation(chat)
					.then(() => workspaceBinding.applyUnbound(chat))
					.then(() => destroySandbox(own))
					.catch(() => {});
			}
		} finally {
			starting = false;
			void readPlan();
		}
	}

	/** Asks the server for this chat's plan; one of a chat left meanwhile is not shown. */
	async function readPlan(id: string | null = $activeConversationId) {
		const chat = id ?? '';
		try {
			const { plan } = await getAgentPlan(chat);
			if (chat === ($activeConversationId ?? '')) planned = plan;
			const { handover } = await getAgentHandover(chat);
			if (chat === ($activeConversationId ?? '')) left = handover;
		} catch {
			// The server did not answer: what is shown stays.
		}
	}

	/** Asks for the notebook of this chat's workspace; one that cannot be read shows none. */
	async function readNotes(id: string | null = $workspaceBinding.sessionId) {
		const found = id ? await getNotebook(id).catch(() => null) : null;
		if (id === $workspaceBinding.sessionId) notes = found?.lines ?? [];
	}

	async function takeBack(number: number) {
		const id = $workspaceBinding.sessionId;
		if (!id) return;
		try {
			const { lines } = await takeBackNote(id, number);
			if (id === $workspaceBinding.sessionId) notes = lines;
		} catch (failure) {
			toastError(parseApiError(failure, 'taking the note back').message);
		}
	}

	/** Waits for the server to say the run is over: a second pass, or a stop, may still be at work. */
	async function settle() {
		if (settling) return;
		settling = true;
		try {
			for (;;) {
				const status = await getAgentStatus().catch(() => null);
				if (gone || !status?.running) break;
				await new Promise((next) => setTimeout(next, 700));
			}
			await readPlan();
			await readNotes();
		} finally {
			settling = false;
		}
	}

	let socket: ReconnectingWebSocket | null = null;
	let pollTimer: ReturnType<typeof setInterval> | null = null;

	const KIND_ICON: Record<string, IconName> = {
		round_start: 'circle-dot',
		model_output: 'message-square',
		tool_result: 'wrench',
		done: 'check-circle',
		error: 'alert-triangle',
		aborted: 'alert-octagon',
		verifier_output: 'badge-check',
		teacher_guidance: 'bulb',
		teacher_draft: 'note',
		thought_ended: 'brain',
		compaction: 'activity',
		context_full: 'activity',
		forecast: 'circle-dot',
		reply_cut: 'activity',
		asked_again: 'message-square',
		call_unreadable: 'alert-triangle'
	};

	const KIND_NAME: Record<string, string> = {
		round_start: 'New round',
		model_output: 'Model',
		done: 'Done',
		error: 'Failed',
		aborted: 'Stopped',
		verifier_output: 'Check',
		teacher_guidance: 'Advice',
		teacher_draft: 'Skill drafted',
		thought_ended: 'Thought',
		compaction: 'Memory',
		context_full: 'Nearly full',
		forecast: 'Expected',
		reply_cut: 'Cut short',
		asked_again: 'Asked again',
		call_unreadable: 'Unreadable call'
	};

	const STEP_ICON: Record<string, IconName> = {
		in_progress: 'activity',
		completed: 'check-circle',
		cancelled: 'x'
	};

	const STEP_NAME: Record<string, string> = {
		pending: 'to do',
		in_progress: 'now',
		completed: 'done',
		cancelled: 'dropped'
	};

	const TOOL_ICON: Record<string, IconName> = {
		bash: 'terminal',
		view: 'eye',
		create_file: 'file-plus',
		str_replace: 'replace',
		web_search: 'search',
		manage_memory: 'brain'
	};

	function toolResult(event: AgentEvent): AgentToolResult | null {
		if (event.kind !== 'tool_result') return null;
		return event.data as unknown as AgentToolResult;
	}

	function iconFor(event: AgentEvent): IconName {
		const tr = toolResult(event);
		if (tr) return TOOL_ICON[tr.tool_name] ?? 'wrench';
		return KIND_ICON[event.kind] ?? 'activity';
	}

	function summary(event: AgentEvent): string {
		const tr = toolResult(event);
		if (tr) return tr.observation || tr.reason;
		if (event.kind === 'teacher_guidance') return String(event.data.reason ?? '');
		if (event.kind === 'model_output' || event.kind === 'verifier_output') {
			return String(event.data.content ?? '');
		}
		if (event.kind === 'error') return String(event.data.error ?? 'error');
		if (event.kind === 'aborted') return stopSentence(endingReason(event) ?? 'aborted');
		return stepSentence(event);
	}

	function label(event: AgentEvent): string {
		const tr = toolResult(event);
		if (tr) return tr.tool_name;
		return KIND_NAME[event.kind] ?? event.kind.replace(/_/g, ' ');
	}

	function pushEvent(event: AgentEvent) {
		// Said for whoever follows the run live: the list shows a call once it has ended.
		if (event.kind === 'tool_started' || event.kind === 'context') return;
		const listed = agentSteps(event);
		if (listed) {
			if (event.data.task === undefined && !settling) steps = listed;
			return;
		}
		const item = { id: nextId++, event };
		const next = [...items, item];
		items = next.length > MAX_EVENTS ? next.slice(next.length - MAX_EVENTS) : next;

		// A run's first round, wherever it was started from: the list of the one before is not its own.
		if (event.kind === 'round_start' && event.round === 1 && event.data.task === undefined) steps = [];
		const ended = endingReason(event);
		if (event.kind === 'round_start') {
			currentRound = event.round;
			running = true;
		} else if (ended) {
			running = false;
			stopReason = ended;
		}
		if (stoppedByUser && ended === 'done') stopReason = 'cancelled';
		if (ended) void settle();
	}

	async function refreshPending() {
		try {
			const res = await getPendingApprovals();
			pending = res.available ? res.pending : [];
		} catch {
			// transient; keep the last known list
		}
	}

	async function handleApprove(id: string) {
		if (busyApprovalId) return;
		busyApprovalId = id;
		try {
			await approveToolCall(id);
			pending = pending.filter((p) => p.approval_id !== id);
			toastSuccess('Tool call approved');
		} catch {
			toastError('Failed to approve tool call');
		} finally {
			busyApprovalId = null;
		}
	}

	async function handleDeny(id: string) {
		if (busyApprovalId) return;
		busyApprovalId = id;
		try {
			await denyToolCall(id);
			pending = pending.filter((p) => p.approval_id !== id);
			toastSuccess('Tool call denied');
		} catch {
			toastError('Failed to deny tool call');
		} finally {
			busyApprovalId = null;
		}
	}

	async function handleCancel() {
		if (cancelling) return;
		cancelling = true;
		try {
			const { cancelled } = await cancelAgentRun();
			if (cancelled) {
				stoppedByUser = true;
				running = false;
				stopReason = 'cancelled';
				void settle();
				toastSuccess('Agent run cancelled');
			} else {
				running = false;
				toastSuccess('No agent run was running');
			}
		} catch {
			toastError('Failed to cancel agent run');
		} finally {
			cancelling = false;
		}
	}

	onMount(() => {
		if ($availableModels.length === 0) void loadOptions();
		getCodingSkills()
			.then((found) => {
				skills = found.skills;
			})
			.catch(() => {});
		// A run started before this tab was opened goes on.
		getAgentStatus()
			.then((status) => {
				if (!status.running) return;
				running = true;
				currentRound = status.rounds;
			})
			.catch(() => {});
		socket = connectAgentStream(
			(event) => pushEvent(event),
			() => {
				error = LOST;
			}
		);
		// Back after a loss: what happened meanwhile is not sent again, so the server is asked where the run stands.
		socket.onopen = () => {
			if (error !== LOST) return;
			error = null;
			getAgentStatus()
				.then((status) => {
					if (status.running) currentRound = status.rounds;
					else if (running) {
						running = false;
						stopReason = 'lost';
					}
					void readPlan();
				})
				.catch(() => {});
		};
		refreshPending();
		pollTimer = setInterval(refreshPending, 2000);
	});

	onDestroy(() => {
		gone = true;
		if (socket) socket.close();
		if (pollTimer) clearInterval(pollTimer);
	});
</script>

<section class="agent-panel">
	<PanelHeader title="Agent" level={3} description="It works on a task alone, in the sandbox, and shows every step.">
		<span slot="actions" class="agent-round" role="status" aria-live="polite">
			{#if running}{currentRound > 0 ? `Round ${currentRound}` : 'Starting'}{:else if settling}Finishing{:else if stopReason}{stopLabel(stopReason)}{:else}Idle{/if}
		</span>
	</PanelHeader>

	{#if running || settling}
		<div class="agent-running">
			<PixelStrip strip={ONION_STRIP} inks={ONION_INKS} scale={2} moving={!cancelling} />
			<Button variant="danger" iconLeft="stop" loading={cancelling} on:click={handleCancel}>Stop the agent</Button>
		</div>
	{:else}
		<div aria-live="polite">
		{#if planned}
			<Card variant="raised" padding="md">
				<div class="agent-plan">
					<p class="agent-note">The plan for: {planned.task}</p>
					<!-- svelte-ignore a11y-no-noninteractive-tabindex -->
					<div class="agent-plan-text" role="region" aria-label="The plan" tabindex="0">{planned.plan}</div>
					<div><Button variant="primary" iconLeft="check" loading={starting} on:click={doPlan}>Do this plan</Button></div>
				</div>
			</Card>
		{/if}
		{#if notes.length > 0}
			<Card padding="md">
				<details>
					<summary>Its notebook: {notes.length} line{notes.length === 1 ? '' : 's'}</summary>
					<ul class="agent-notes">
						{#each notes as line (line.number)}
							<li class:struck={line.struck !== ''}>
								<span><strong>{line.kind}</strong>: {line.text}</span>
								<small>{line.struck || line.when}</small>
								{#if !line.struck}
									<Button size="sm" variant="ghost" disabled={running || settling}
										ariaLabel={`Take back line ${line.number}`} on:click={() => takeBack(line.number)}>Take back</Button>
								{/if}
							</li>
						{/each}
					</ul>
				</details>
			</Card>
		{/if}
		{#if left && !running && !settling}
			<Card variant="raised" padding="md">
				<div class="agent-plan">
					<p class="agent-note">Not finished: {left.task}</p>
					<p class="agent-note">{stopSentence(left.why)}</p>
					<!-- svelte-ignore a11y-no-noninteractive-tabindex -->
					<div class="agent-plan-text" role="region" aria-label="Where it stopped" tabindex="0">{handoverText(left)}</div>
					<Input type="textarea" label="Anything to add or correct" rows={2} bind:value={added} />
					<div><Button variant="primary" loading={starting} on:click={goOn}>Go on in a new chat</Button></div>
				</div>
			</Card>
		{/if}
		</div>
		<form class="agent-form" on:submit|preventDefault={start}>
			<Input
				type="textarea"
				label="Task"
				rows={4}
				bind:value={task}
				placeholder="Find why the import script skips the last line, fix it and show me the change."
			/>
			<Select label="Model" options={models} bind:value={model} />
			<Select label="Thinking before each reply" options={THINKING} bind:value={think} />
			<Select label="Method" options={methodOptions(skills)} hint={methodHint(skills, skill)} bind:value={skill} />
			<Checkbox label="Only plan: it reads, changes nothing, and tells me what it would do" bind:checked={planOnly} />
			<Checkbox label="Check the result with a second pass" bind:checked={verify} />
			<Checkbox label="Read the published skills that fit" bind:checked={consult} />
			<Checkbox label="Strictest rules, each outside call asks me" bind:checked={strict} />
			{#if unbound}
				<p class="agent-note">This chat has no workspace yet: Start gives it an empty one. Its files are in the Sandbox tab.</p>
			{/if}
			<InlineError message={refused} />
			<div><Button type="submit" variant="primary" loading={starting} disabled={!task.trim()}>Start</Button></div>
		</form>
	{/if}

	{#if error}
		<InlineError message={error} />
	{/if}

	{#if pending.length > 0}
		<div class="agent-approvals" aria-live="polite">
			<div class="agent-approvals-head">
				<Icon name="shield-alert" size="sm" />
				<span>Approvals required</span>
			</div>
			{#each pending as approval (approval.approval_id)}
				<Card variant="raised" padding="sm">
					<div class="approval-row">
						<div class="approval-info">
							<div class="approval-name">
								<Icon name={TOOL_ICON[approval.tool_name] ?? 'wrench'} size="sm" />
								<span>{approval.tool_name}</span>
								<span class="approval-risk approval-risk-{approval.risk_level}">
									{approval.risk_level}
								</span>
							</div>
							<ApprovalArguments request={approval} />
						</div>
						<div class="approval-actions">
							<Button
								variant="primary"
								size="sm"
								iconLeft="check"
								loading={busyApprovalId === approval.approval_id}
								on:click={() => handleApprove(approval.approval_id)}
							>
								Approve
							</Button>
							<Button
								variant="danger"
								size="sm"
								iconLeft="x"
								loading={busyApprovalId === approval.approval_id}
								on:click={() => handleDeny(approval.approval_id)}
							>
								Deny
							</Button>
						</div>
					</div>
				</Card>
			{/each}
		</div>
	{/if}

	{#if steps.length > 0}
		<Card variant="flat" padding="sm">
			<ol class="agent-steps" aria-label="The agent's own list of steps">
				{#each steps as step}
					<li class="agent-step agent-step-{step.status}">
						<Icon name={STEP_ICON[step.status] ?? 'circle-dot'} size="sm" />
						<span>{step.content}</span>
						<span class="agent-step-status">{step.status === 'in_progress' && !running ? 'left here' : (STEP_NAME[step.status] ?? step.status)}</span>
					</li>
				{/each}
			</ol>
		</Card>
	{/if}

	<div class="agent-stream" aria-live="polite" aria-label="Agent tool-call stream">
		{#each items as item (item.id)}
				<Card variant="flat" padding="sm">
					<div class="stream-row">
						<span class="stream-icon stream-kind-{item.event.kind}">
							<Icon name={iconFor(item.event)} size="sm" />
						</span>
						<div class="stream-body">
							<div class="stream-meta">
								<span class="stream-label">{label(item.event)}</span>
								<span class="stream-round">r{item.event.round}</span>
								{#if toolResult(item.event)}
									<span
										class="stream-status"
										class:stream-ok={toolResult(item.event)?.executed}
										class:stream-bad={!toolResult(item.event)?.executed}
									>
										{toolResult(item.event)?.executed ? 'ran' : 'refused'}
									</span>
								{/if}
							</div>
							{#if summary(item.event)}
								<p class="stream-text">{summary(item.event)}</p>
							{/if}
						</div>
					</div>
				</Card>
			{/each}
	</div>
</section>

<style>
	.agent-panel {
		padding: 0 var(--oo-space-5);
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
	}

	.agent-approvals,
	.agent-stream {
		padding-bottom: var(--oo-space-4);
	}

	.agent-form {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		padding-bottom: var(--oo-space-4);
	}

	.agent-running {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--oo-space-4);
		padding-bottom: var(--oo-space-4);
	}

	.agent-round {
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-muted);
		font-variant-numeric: tabular-nums;
	}

	.agent-approvals {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-2);
	}

	.agent-approvals-head {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		color: var(--oo-acc-ink);
		font-size: var(--oo-text-sm);
		font-weight: 600;
	}

	.approval-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}

	.approval-info {
		display: flex;
		flex: 1;
		flex-direction: column;
		gap: var(--oo-space-1);
		min-width: 0;
	}

	.approval-name {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		color: var(--oo-fg-primary);
		font-weight: 600;
		font-size: var(--oo-text-sm);
	}

	.approval-risk {
		font-size: var(--oo-text-xs);
		text-transform: uppercase;
		letter-spacing: 0.04em;
		border-radius: var(--oo-radius-full);
		padding: 0 var(--oo-space-2);
		background: var(--oo-bg-elevated);
		color: var(--oo-fg-tertiary);
	}

	.approval-risk-high {
		background: var(--oo-danger-bg);
		color: var(--oo-danger);
	}

	.approval-risk-medium {
		background: var(--oo-warning-bg);
		color: var(--oo-warning);
	}

	.approval-actions {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		flex-shrink: 0;
	}

	.agent-stream {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-2);
	}

	.stream-row {
		display: flex;
		align-items: flex-start;
		gap: var(--oo-space-2);
	}

	.stream-icon {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		flex-shrink: 0;
		color: var(--oo-fg-tertiary);
	}

	.stream-kind-error {
		color: var(--oo-danger);
	}

	.stream-kind-done {
		color: var(--oo-success);
	}

	.stream-body {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-1);
		min-width: 0;
	}

	.stream-meta {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
	}

	.stream-label {
		font-size: var(--oo-text-sm);
		font-weight: 600;
		color: var(--oo-fg-primary);
	}

	.stream-round {
		font-size: var(--oo-text-xs);
		color: var(--oo-fg-faint);
		font-variant-numeric: tabular-nums;
	}

	.agent-notes {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-2);
		margin: var(--oo-space-2) 0 0;
		padding: 0;
		list-style: none;
		max-height: 18rem;
		overflow-y: auto;
		font-size: var(--oo-text-sm);
		overflow-wrap: anywhere;
	}

	.agent-notes small {
		color: var(--oo-fg-faint);
	}

	.agent-notes .struck span {
		text-decoration: line-through;
		color: var(--oo-fg-faint);
	}

	.agent-plan {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
	}

	.agent-plan-text {
		margin: 0;
		max-height: 40vh;
		overflow-y: auto;
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-primary);
		line-height: 1.4;
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}

	.agent-steps {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-2);
		margin: 0;
		padding: 0;
		list-style: none;
	}

	.agent-step {
		display: flex;
		align-items: flex-start;
		gap: var(--oo-space-2);
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-secondary);
		overflow-wrap: anywhere;
	}

	.agent-step-in_progress {
		color: var(--oo-fg-primary);
		font-weight: 600;
	}

	.agent-step-status {
		margin-left: auto;
		flex-shrink: 0;
		font-size: var(--oo-text-xs);
		font-weight: 400;
		color: var(--oo-fg-tertiary);
	}

	.agent-note {
		margin: 0;
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-secondary);
	}
	.stream-status {
		font-size: var(--oo-text-xs);
		border-radius: var(--oo-radius-full);
		padding: 0 var(--oo-space-2);
		background: var(--oo-bg-elevated);
		color: var(--oo-fg-tertiary);
	}

	.stream-ok {
		background: var(--oo-success-bg);
		color: var(--oo-success);
	}

	.stream-bad {
		background: var(--oo-danger-bg);
		color: var(--oo-danger);
	}

	.stream-text {
		margin: 0;
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-secondary);
		line-height: 1.4;
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
</style>
