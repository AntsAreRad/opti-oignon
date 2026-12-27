<!--
  MemoryPanel.svelte -- what the app remembers of the reader: the facts
  kept, one to add, those this chat holds, and the trash a deleted one waits
  in until it is erased for good.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { activeConversationId } from '$lib/stores/conversations';
	import { toastError, toastSuccess } from '$lib/stores/notifications';
	import {
		listFacts,
		createFact,
		deleteFact,
		clearAllFacts,
		extractFacts,
		listTrash,
		restoreFact,
		eraseFact,
		emptyTrash,
	} from '$lib/api/memory';
	import type { MemoryFact, MemoryTrashedFact } from '$lib/types';
	import { Button, ConfirmDialog, EmptyState, IconButton, InlineError, Input, PanelHeader, Select, TextButton } from '$lib/ds';
	import { parseApiError } from '$lib/api/errorHandler';
	import StopAllButton from '$lib/components/layout/StopAllButton.svelte';
	import { isPhone } from '$lib/stores/ui';
	import PendingWritesReview from './PendingWritesReview.svelte';

	let facts: MemoryFact[] = [];
	// The trash: a deleted fact waits there, restorable, until it is erased for good after trashDays.
	let trash: MemoryTrashedFact[] = [];
	let trashDays = 30;
	let showTrash = false;
	// What the erase dialog asks about: one fact, or the whole trash (null: the dialog is closed).
	let erasing: MemoryTrashedFact | 'all' | null = null;
	let erasingBusy = false;
	// The review section: the writes waiting for the user, reread after an extraction.
	let review: PendingWritesReview | undefined;
	let loading = false;
	let newFactText = '';
	let newFactCategory = 'context';
	let adding = false;
	let extracting = false;
	let clearConfirm = false;
	let clearing = false;
	let unread = '';

	const CATEGORIES = [
		{ value: 'context', label: 'Context' },
		{ value: 'preference', label: 'Preference' },
		{ value: 'technical', label: 'Technical' },
		{ value: 'project', label: 'Project' },
		{ value: 'personal', label: 'Personal' }
	];
	const kindOf = (kind: string) => CATEGORIES.find((one) => one.value === kind)?.label ?? kind;

	async function loadFacts() {
		loading = true;
		try {
			facts = await listFacts();
			unread = '';
		} catch (failure) {
			unread = parseApiError(failure, 'reading the facts').message;
		} finally {
			loading = false;
		}
	}

	async function handleAddFact() {
		if (!newFactText.trim() || adding) return;

		adding = true;
		try {
			const fact = await createFact({
				fact: newFactText.trim(),
				category: newFactCategory,
				source_conversation_id: $activeConversationId ?? '',
			});
			facts = [fact, ...facts];
			newFactText = '';
			toastSuccess('Fact added');
		} catch {
			toastError('Failed to add fact');
		} finally {
			adding = false;
		}
	}

	async function loadTrash() {
		try {
			const result = await listTrash();
			trash = result.facts;
			trashDays = result.days;
		} catch {
			trash = [];
		}
	}

	async function handleDelete(factId: string) {
		try {
			await deleteFact(factId);
			facts = facts.filter(f => f.id !== factId);
			toastSuccess(`Moved to the trash: erased for good in ${trashDays} days`);
			await loadTrash();
		} catch {
			toastError('Failed to delete fact');
		}
	}

	async function handleClearAll() {
		clearing = true;
		try {
			const result = await clearAllFacts();
			facts = [];
			clearConfirm = false;
			toastSuccess(`Moved ${result.count} facts to the trash: erased for good in ${trashDays} days`);
			await loadTrash();
		} catch {
			toastError('Failed to clear facts');
		} finally {
			clearing = false;
		}
	}

	async function handleRestore(factId: string) {
		try {
			await restoreFact(factId);
			trash = trash.filter(f => f.id !== factId);
			toastSuccess('Fact restored');
			await loadFacts();
		} catch {
			toastError('Failed to restore fact');
		}
	}

	async function handleErase() {
		const target = erasing;
		if (target === null) return;
		erasingBusy = true;
		try {
			if (target === 'all') {
				const result = await emptyTrash();
				trash = [];
				toastSuccess(`Erased ${result.erased} facts for good`);
			} else {
				await eraseFact(target.id);
				trash = trash.filter(f => f.id !== target.id);
				toastSuccess('Fact erased for good');
			}
			erasing = null;
		} catch {
			toastError(target === 'all' ? 'Failed to empty the trash' : 'Failed to erase fact');
		} finally {
			erasingBusy = false;
		}
	}

	function eraseLabel(dateStr: string): string {
		if (!dateStr) return 'erased soon';
		return `erased on ${new Date(dateStr).toLocaleDateString()}`;
	}

	async function handleExtract() {
		if (!$activeConversationId || extracting) return;

		extracting = true;
		try {
			const result = await extractFacts($activeConversationId);
			const proposed = result.facts_proposed ?? 0;
			toastSuccess(
				proposed > 0
					? `Extracted ${result.facts_added} facts; ${proposed} to review`
					: `Extracted ${result.facts_added} facts`,
			);
			await loadFacts();
			await review?.reload();
		} catch {
			toastError('Failed to extract facts');
		} finally {
			extracting = false;
		}
	}

	function timeAgo(dateStr: string): string {
		if (!dateStr) return '';
		const diff = Date.now() - new Date(dateStr).getTime();
		const mins = Math.floor(diff / 60000);
		if (mins < 1) return 'just now';
		if (mins < 60) return `${mins}m ago`;
		const hours = Math.floor(mins / 60);
		if (hours < 24) return `${hours}h ago`;
		const days = Math.floor(hours / 24);
		return `${days}d ago`;
	}

	onMount(() => {
		loadFacts();
		loadTrash();
	});
</script>

<div class="oo-memory">
	<PanelHeader title="Memory" level={3} description="Facts the model is given when they fit the question.">
		<svelte:fragment slot="actions">
			{#if $activeConversationId}
				<Button size="sm" loading={extracting} on:click={handleExtract}>Read this chat</Button>
			{/if}
		</svelte:fragment>
	</PanelHeader>
	<form class="oo-memory-add" on:submit|preventDefault={handleAddFact}>
		<Input label="Add a fact" bind:value={newFactText} placeholder="My garden is on clay, facing south" disabled={adding} />
		<div>
			<Select label="Kind" options={CATEGORIES} bind:value={newFactCategory} searchable={false} />
			<Button type="submit" loading={adding} disabled={!newFactText.trim()}>Add</Button>
		</div>
	</form>

	<!-- The facts, after the writes waiting for review -->
	<PendingWritesReview bind:this={review} on:decided={loadFacts} />
	{#if unread}
		<div class="oo-memory-part"><InlineError message={unread} onRetry={loadFacts} /></div>
	{:else if loading && facts.length === 0}
		<p class="oo-memory-part" role="status">Reading the facts</p>
	{:else if facts.length === 0}
		<EmptyState title="Nothing kept yet" description="Add a fact, or let the model read this chat for some." size="sm" />
	{:else}
		<ul>
			{#each facts as fact (fact.id)}
				<li>
					<div>
						<p class="oo-memory-fact">{fact.fact}</p>
						<p class="oo-memory-about">
							{kindOf(fact.category)}{#if fact.confidence < 1}, {(fact.confidence * 100).toFixed(0)}% sure{/if}{#if fact.created_at}, {timeAgo(
									fact.created_at
								)}{/if}
						</p>
					</div>
					<IconButton icon="trash" label="Move to the trash: {fact.fact}" on:click={() => handleDelete(fact.id)} />
				</li>
			{/each}
		</ul>
		<div class="oo-memory-part"><Button variant="ghost" size="sm" on:click={() => (clearConfirm = true)}>Move all to the trash</Button></div>
	{/if}

	<!-- The trash: deleted facts, restorable until they are erased for good -->
	{#if trash.length > 0}
		<div class="oo-memory-trash">
			<div class="oo-memory-line">
				<TextButton expanded={showTrash} controls="memory-trash" on:click={() => (showTrash = !showTrash)}>
					{showTrash ? 'Hide' : 'Show'} the trash ({trash.length})
				</TextButton>
				{#if showTrash}
					<Button variant="ghost" size="sm" on:click={() => (erasing = 'all')}>Empty the trash</Button>
				{/if}
			</div>
			<div id="memory-trash" hidden={!showTrash}>
				<p class="oo-memory-part">A deleted fact is erased for good after {trashDays} days.</p>
				<ul>
					{#each trash as fact (fact.id)}
						<li>
							<div>
								<p class="oo-memory-fact">{fact.fact}</p>
								<p class="oo-memory-about">{eraseLabel(fact.erase_at)}</p>
							</div>
							<Button variant="ghost" size="sm" on:click={() => handleRestore(fact.id)}>Restore</Button>
							<Button variant="danger" size="sm" on:click={() => (erasing = fact)}>Erase</Button>
						</li>
					{/each}
				</ul>
			</div>
		</div>
	{/if}
</div>

<ConfirmDialog
	open={clearConfirm}
	title="Move the {facts.length} facts to the trash?"
	message="They can be restored for {trashDays} days, then they are erased for good."
	confirmLabel="Move to the trash"
	cancelLabel="Keep"
	busy={clearing}
	onConfirm={handleClearAll}
	onCancel={() => (clearConfirm = false)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>
<ConfirmDialog
	open={erasing !== null}
	title={erasing === 'all' ? 'Empty the trash?' : 'Erase this fact for good?'}
	message={erasing === 'all'
		? `The ${trash.length} facts in the trash are erased for good: they cannot be restored.`
		: 'It is erased for good: it cannot be restored.'}
	confirmLabel="Erase"
	cancelLabel="Keep"
	danger
	busy={erasingBusy}
	onConfirm={handleErase}
	onCancel={() => (erasing = null)}
>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large={$isPhone} />
	</svelte:fragment>
</ConfirmDialog>

<style>
	ul,
	p {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li {
		display: flex;
		align-items: center;
		gap: var(--oo-space-1);
		padding: var(--oo-space-3) var(--oo-space-3) var(--oo-space-3) var(--oo-space-5);
	}
	li > div {
		flex: 1;
		min-width: 0;
	}
	.oo-memory-add {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-3);
		padding: var(--oo-space-2) var(--oo-space-5) var(--oo-space-5);
	}
	.oo-memory-add > div:last-child {
		display: flex;
		align-items: flex-end;
		justify-content: space-between;
		gap: var(--oo-space-3);
	}
	.oo-memory-fact {
		overflow-wrap: anywhere;
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-md);
		line-height: 1.45;
	}
	.oo-memory-about {
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
	}
	.oo-memory-part {
		padding: var(--oo-space-3) var(--oo-space-5);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-memory-trash {
		padding: var(--oo-space-2) 0;
	}
	.oo-memory-line {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: 0 var(--oo-space-3);
	}
</style>
