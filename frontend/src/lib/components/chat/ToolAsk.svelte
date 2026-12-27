<!--
  ToolAsk.svelte -- the question a reply waits on, in the thread where it is waited for.

  It shows the call whole (ApprovalArguments), then Allow and Deny, the drawer's own words. The question leaves
  when the server says the call was answered, here, in the approvals drawer or by its own delay, never on the click alone. Focus is not moved: a
  reader may be typing.
-->
<script lang="ts">
	import Button from '$lib/ds/Button.svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import ApprovalArguments from './ApprovalArguments.svelte';
	import { approveToolCall, denyToolCall } from '$lib/api/toolCallApproval';
	import type { PendingApproval } from '$lib/api/toolCallApproval';
	import { httpRefusal } from '$lib/switches/serverSwitch';
	import { askWords } from '$lib/chat/toolAsk';

	export let request: PendingApproval;

	const LATE = 'This was already answered, or its time ran out.';
	let answering: 'allow' | 'refuse' | null = null;
	let failed = '';
	let about = '';
	$: if (request.approval_id !== about) {
		about = request.approval_id;
		answering = null;
		failed = '';
	}

	async function answer(which: 'allow' | 'refuse') {
		if (answering) return;
		const id = request.approval_id;
		answering = which;
		failed = '';
		let taken = false;
		let said = 'Your answer did not reach the server. Try again.';
		try {
			taken = (await (which === 'allow' ? approveToolCall(id) : denyToolCall(id))).success;
			if (!taken) said = LATE;
		} catch (error) {
			if (httpRefusal(error)?.status === 404) said = LATE;
		}
		if (!taken && request.approval_id === id) {
			answering = null;
			failed = said;
		}
	}
</script>

<section class="oo-ask" aria-labelledby="oo-ask-title">
	<h2 id="oo-ask-title">{askWords(request.tool_name)}</h2>
	<ApprovalArguments request={request} />
	{#if failed}<InlineError message={failed} />{/if}
	<div>
		<Button variant="primary" shape="pill" loading={answering === 'allow'} disabled={answering !== null} on:click={() => answer('allow')}>Allow</Button>
		<Button variant="secondary" shape="pill" loading={answering === 'refuse'} disabled={answering !== null} on:click={() => answer('refuse')}>Deny</Button>
	</div>
	<p>Without an answer it is refused, and the reply goes on without it.</p>
</section>

<style>
	.oo-ask {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		padding: var(--oo-space-4);
		border: 1px solid var(--oo-edge);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-overlay);
	}
	h2 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-base);
		font-weight: 600;
	}
	.oo-ask > div {
		display: flex;
		gap: var(--oo-space-2);
	}
	p {
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
</style>
