<!--
  Outline.svelte
  The questions of a long chat, low in the left margin of its page: the one
  being read stands out, and each leads to its place in the thread. It shows
  from five questions on, and only where the margin beside the messages has
  the room; the header's title and the thread itself lose nothing without it.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import TextButton from '$lib/ds/TextButton.svelte';
	import { outlineOf, readingAt } from '$lib/chat/outline';
	import { scrollBehavior } from '$lib/motion';
	import type { MessageItem } from '$lib/types';

	export let messages: MessageItem[] = [];
	/** What scrolls, and holds one `.oo-thread-item` a message. */
	export let page: HTMLElement;

	/** The narrowest margin that holds it, and the most it takes of a wide one. */
	const NARROWEST = 140;
	const WIDEST = 200;
	let margin = 0;
	let reading = 0;
	let list: HTMLElement;

	$: questions = outlineOf(messages);
	$: shown = questions.length > 0 && margin >= NARROWEST;
	$: if (page && messages) requestAnimationFrame(look);

	const items = () => page.querySelectorAll<HTMLElement>('.oo-thread-item');

	function look() {
		if (!page || questions.length === 0) return;
		const all = items();
		const from = page.getBoundingClientRect();
		// A reply's words, not the message, whose margin may hold who wrote it.
		margin = (page.querySelector('.oo-message[data-role="reply"] .oo-message-body')?.getBoundingClientRect().left ?? from.left) - from.left;
		const tops = questions.map(({ index }) => (all[index]?.getBoundingClientRect().top ?? Infinity) - from.top);
		const now = readingAt(tops, page.clientHeight / 3);
		if (now === reading) return;
		reading = now;
		// In a list longer than its room, the one being read is kept in sight.
		const row = list?.children[now] as HTMLElement | undefined;
		if (row) list.scrollTop = row.offsetTop - list.clientHeight / 2;
	}

	function goTo(index: number) {
		const item = items()[index];
		if (!item) return;
		item.tabIndex = -1;
		item.focus({ preventScroll: true });
		item.scrollIntoView({ behavior: scrollBehavior(), block: 'start' });
	}

	function wide(node: HTMLElement, room: number) {
		const update = (now: number) => (node.style.width = `${Math.min(now - 22, WIDEST)}px`);
		update(room);
		return { update };
	}

	onMount(() => {
		let asked = 0;
		const soon = () => {
			cancelAnimationFrame(asked);
			asked = requestAnimationFrame(look);
		};
		page.addEventListener('scroll', soon, { passive: true });
		const sizes = new ResizeObserver(soon);
		sizes.observe(page);
		return () => {
			cancelAnimationFrame(asked);
			page.removeEventListener('scroll', soon);
			sizes.disconnect();
		};
	});
</script>

{#if shown}
	<nav class="oo-outline" aria-label="Questions of this chat" use:wide={margin}>
		<ol bind:this={list}>
			{#each questions as question, n (question.index)}
				<li aria-current={n === reading ? 'true' : undefined}>
					<TextButton on:click={() => goTo(question.index)}>
						<span class="oo-outline-number" aria-hidden="true">{n + 1}</span>
						<span class="oo-outline-said">{question.said}</span>
					</TextButton>
				</li>
			{/each}
		</ol>
	</nav>
{/if}

<style>
	.oo-outline {
		position: absolute;
		bottom: 100%;
		left: 8px;
		padding-top: var(--oo-space-2);
		background-color: var(--oo-bg-surface);
	}
	ol {
		position: relative;
		max-height: 42vh;
		margin: 0;
		padding: 0;
		overflow-y: auto;
		list-style: none;
		overscroll-behavior: contain;
	}
	li {
		color: var(--oo-fg-muted);
	}
	li[aria-current] {
		color: var(--oo-fg-primary);
		font-weight: 600;
	}
	li :global(.oo-text-btn) {
		align-items: baseline;
		width: 100%;
		min-height: 28px;
		padding: var(--oo-space-1);
		font-size: var(--oo-text-xs);
		font-weight: inherit;
		text-align: left;
	}
	.oo-outline-number {
		flex: none;
		min-width: 16px;
		font-variant-numeric: tabular-nums;
	}
	.oo-outline-said {
		display: -webkit-box;
		overflow: hidden;
		overflow-wrap: anywhere;
		-webkit-box-orient: vertical;
		-webkit-line-clamp: 2;
		line-clamp: 2;
	}
</style>
