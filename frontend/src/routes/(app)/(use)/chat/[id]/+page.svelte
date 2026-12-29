<!--
  Chat view: messages + streaming + input.
  Handles WebSocket streaming, cancellation and retry.
  Passes chat options (model, preset, temperature) via chatOptions.
  Mobile responsive -- scroll FAB, tighter padding; the shell keeps the page
  clear of the safe areas.
  The thread is not a live region: StreamingStatus, mounted where the reply
  is written, holds the stream's one status region, its waiting line and a
  run's card.
  A long chat has its questions in the left margin (Outline).
-->
<script lang="ts">
	import { page } from '$app/stores';
	import { onMount, afterUpdate, tick } from 'svelte';
	import {
		activeConversation,
		messages,
		error,
		activeConversationId,
		messagesLoading
	} from '$lib/stores/conversations';
	import {
		isStreaming,
		streamingAsk,
		streamingContent,
		streamingDraft,
		streamingThinking,
		streamingModel,
		streamingError,
		streamingLoader,
		streamingConversation,
		sendMessage,
		retryLastMessage,
		cancelCurrentGeneration,
		isCodingStream
	} from '$lib/stores/chat';
	import { availableModels, effectiveModel, getChatOptions, selectedModel, selectedPreset } from '$lib/stores/chatOptions';
	import { automaticModel } from '$lib/projects/words';
	import { conversationProject } from '$lib/stores/projects';
	import { withAttachments, type ComposedMessage } from '$lib/chat/composed';
	import type { ChatOptions } from '$lib/chat/requestFields';
	import { below, follows } from '$lib/chat/follow';
	import { takeMessage } from '$lib/stores/pendingMessage';
	import { forkPoint } from '$lib/stores/forkPoint';
	import { panels } from '$lib/stores/panels';
	import { isPhone } from '$lib/stores/ui';
	import { scrollBehavior } from '$lib/motion';
	import { toastError } from '$lib/stores/notifications';
	import ChatMessage from '$lib/components/chat/ChatMessage.svelte';
	import Button from '$lib/ds/Button.svelte';
	import ChatInput from '$lib/components/chat/ChatInput.svelte';
	import InHand from '$lib/components/chat/InHand.svelte';
	import ComposerCompanion from '$lib/components/sheet/ComposerCompanion.svelte';
	import ToolAsk from '$lib/components/chat/ToolAsk.svelte';
	import CitingLine from '$lib/components/chat/CitingLine.svelte';
	import StreamingStatus from '$lib/components/chat/StreamingStatus.svelte';
	import ReplyBeetle from '$lib/components/sheet/ReplyBeetle.svelte';
	import MessageSkeleton from '$lib/components/chat/MessageSkeleton.svelte';
	import Outline from '$lib/components/chat/Outline.svelte';
	import ScrollToBottomFab from '$lib/components/chat/ScrollToBottomFab.svelte';
	import ErrorBoundary from '$lib/components/ui/ErrorBoundary.svelte';
	import CodingAgentProgress from '$lib/components/chat/CodingAgentProgress.svelte';

	let messagesContainer: HTMLDivElement;
	let thread: HTMLDivElement;
	let bottomSentinel: HTMLDivElement;
	let lastTop = 0;
	let shouldAutoScroll = true;
	let showScrollFab = false;

	// A message is picked in the thread only while the Branches tab asks for one.
	// On a phone the sheet covers the thread, so the choice goes on once it is shut.
	$: picking = $panels.inspector === 'branches' && ($panels.open === 'inspector' || $isPhone);
	$: if (!picking) forkPoint.set(null);

	// Active conversation ID (from route)
	$: convId = $page.params?.id ?? null;

	// Combined errors -> toast
	$: if ($streamingError) {
		toastError($streamingError);
	}
	$: if ($error) {
		toastError($error);
	}

	// Placeholder for current streaming message
	$: streamingPlaceholder = {
		id: null,
		role: 'assistant',
		content: '',
		timestamp: new Date().toISOString(),
		model: $streamingModel,
		token_estimate: 0,
	};

	// The reply being written is this chat's, or another's: its words, its question and its Stop show in its own chat.
	$: writing = $isStreaming && $streamingConversation === convId;
	$: words = $streamingContent || $streamingDraft;
	$: elsewhere = $isStreaming && !writing;

	// The loader of the stream this conversation started, and no other's.
	$: loader = convId !== null && $streamingConversation === convId ? $streamingLoader : null;

	function scrollToBottom() {
		if (bottomSentinel && shouldAutoScroll) {
			bottomSentinel.scrollIntoView({ behavior: scrollBehavior() });
		}
	}

	function handleScroll() {
		if (!messagesContainer) return;
		shouldAutoScroll = follows(shouldAutoScroll, lastTop, messagesContainer);
		lastTop = messagesContainer.scrollTop;
		// Show scroll-to-bottom FAB when scrolled up beyond 300px
		showScrollFab = !shouldAutoScroll && below(messagesContainer) > 300;
	}

	// FAB click handler -- scroll to bottom
	function handleScrollFabClick() {
		shouldAutoScroll = true;
		// The button goes away: the focus goes on in the thread.
		messagesContainer?.focus({ preventScroll: true });
		showScrollFab = false;
		scrollToBottom();
	}

	async function send(text: string, options: ChatOptions) {
		if (!convId) return;
		shouldAutoScroll = true;
		await sendMessage(convId, text, options);
		await tick();
		scrollToBottom();
	}

	async function handleSend(message: ComposedMessage): Promise<boolean> {
		await send(message.text, withAttachments(getChatOptions(), message));
		return true;
	}

	// The message Home started this chat with: taken once, when the chat is
	// the one on screen, its messages are read and no reply is being written.
	$: if (mounted && convId && $activeConversationId === convId && !$messagesLoading && !$isStreaming) {
		const first = takeMessage(convId);
		// After this update: what the page works out from a reply that starts inside it would stay as it was.
		if (first) void tick().then(() => send(first.text, first.options));
	}

	async function handleCancel() {
		if (!convId) return;
		await cancelCurrentGeneration(convId);
	}

	async function handleRetry() {
		if (!convId) return;
		shouldAutoScroll = true;
		await retryLastMessage(convId);
		await tick();
		scrollToBottom();
	}

	// The reply waits on an answer: its question is brought into view, wherever the reader was.
	let askedFor = '';
	$: asked = writing ? ($streamingAsk?.approval_id ?? '') : '';
	$: if (asked !== askedFor) {
		askedFor = asked;
		if (askedFor) {
			shouldAutoScroll = true;
			tick().then(scrollToBottom);
		}
	}

	// Follow the thread as messages arrive
	$: if ($messages) {
		tick().then(scrollToBottom);
	}

	let mounted = false;
	onMount(() => {
		mounted = true;
		scrollToBottom();
		// Follow the thread as it grows -- the words, the steps and what the loader says -- and as the room for it
		// changes: at once, since a smooth scroll begun again at each word never arrives.
		const sizes = new ResizeObserver(() => {
			if (shouldAutoScroll) messagesContainer.scrollTop = messagesContainer.scrollHeight;
		});
		sizes.observe(thread);
		sizes.observe(messagesContainer);
		return () => sizes.disconnect();
	});
</script>

<svelte:head>
	<title>{$activeConversation?.title || 'Chat'}</title>
</svelte:head>

<div class="h-full flex flex-col">
	<!-- The thread, with tighter padding on a phone -->
	<div
		bind:this={messagesContainer}
		on:scroll={handleScroll}
		class="oo-chat-scroll flex-1 overflow-y-auto px-2 sm:px-4 py-6 touch-scroll"
		role="region"
		tabindex="-1"
		aria-label="Chat messages"
	>
		<div bind:this={thread}>
		<ErrorBoundary fallbackMessage="Failed to render messages">
			{#if $messagesLoading}
				<div class="mx-auto max-w-[656px]">
					<MessageSkeleton count={3} />
				</div>
			{:else if $messages.length === 0 && !writing}
				<div class="mx-auto max-w-[656px] text-center py-12">
					<p class="text-sm text-surface-500">
						No messages yet. Start typing below.
					</p>
				</div>
			{:else}
				<div class="oo-thread">
					<!-- The saved messages -->
					{#each $messages as msg, i (msg.id ?? `${msg.role}-${msg.timestamp}-${i}`)}
						<div class="oo-thread-item" data-picked={picking && msg.id != null && msg.id === $forkPoint ? 'true' : undefined}>
							<ChatMessage
								message={msg}
								conversationId={convId ?? ''}
								isLast={i === $messages.length - 1}
								isRetrying={$isStreaming}
								chipModel={$selectedModel ?? (automaticModel($conversationProject, $selectedPreset, $availableModels, $effectiveModel) || null)}
								on:retry={handleRetry}
							/>
							{#if picking && msg.id != null}
								<Button
									variant="ghost"
									size="sm"
									iconLeft="branch"
									pressed={msg.id === $forkPoint}
									on:click={() => forkPoint.set(msg.id)}>Branch from here</Button
								>
							{/if}
						</div>
					{/each}

					<!-- The stream: its waiting line or its run, where the reply is written -->
					<StreamingStatus {loader} quiet={writing && $isCodingStream} />

					<!-- Currently streaming: show partial message -->
					{#if writing && (words || $streamingThinking)}
						<ChatMessage
							message={streamingPlaceholder}
							conversationId={convId ?? ''}
							isStreaming={true}
							streamContent={words}
							streamThinking={$streamingThinking}
							quietThinking={true}
						/>
					{/if}
					{#if writing}<CitingLine {loader} />{/if}
					{#if writing && !$isCodingStream}<ReplyBeetle {loader} />{/if}
					<!-- What the reply waits on comes last, under the words a step has already written: where the thread scrolls to -->
					{#if loader && writing && $streamingAsk}<ToolAsk request={$streamingAsk} />{/if}
					{#if writing && $isCodingStream}
						<CodingAgentProgress />
					{/if}
				</div>
			{/if}
		</ErrorBoundary>

		<!-- Where the thread scrolls to -->
		<div bind:this={bottomSentinel} />
		</div>
	</div>

	<!-- The composer, with tighter padding on a phone -->
	<div class="relative shrink-0 px-2 sm:px-4 pb-3 sm:pb-5 pt-2 oo-chat-foot">
		{#if messagesContainer && !$isPhone}<Outline messages={$messages} page={messagesContainer} />{/if}
		<ScrollToBottomFab visible={showScrollFab} onClick={handleScrollFabClick} />
		<div class="oo-chat-foot-in mx-auto max-w-[656px]">
			{#if elsewhere && $streamingConversation}
				<p class="oo-elsewhere">
					A reply is being written in <a href="/chat/{$streamingConversation}">another chat</a>. You can send when it ends.
				</p>
			{/if}
			<div class="oo-chat-over"><InHand /><ComposerCompanion {loader} /></div>
			<ChatInput isStreaming={writing} waiting={elsewhere} submit={handleSend} stop={handleCancel} />
		</div>
	</div>
</div>

<style>
	.oo-elsewhere {
		margin: 0 0 var(--oo-space-2);
		font-size: var(--oo-text-sm);
		color: var(--oo-fg-muted);
	}
	/* What the model has in hand, then the componion, both standing on the message field. */
	.oo-chat-over {
		display: flex;
		align-items: flex-end;
		justify-content: flex-end;
	}
	.oo-elsewhere a {
		color: var(--oo-acc-ink);
		text-decoration: underline;
	}
	.oo-thread {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-7);
		max-width: 656px;
		margin-inline: auto;
	}
	.oo-thread-item[data-picked='true'] {
		outline: 2px solid var(--oo-acc-mark);
		outline-offset: 8px;
		border-radius: var(--oo-radius-lg);
	}
</style>
