<!--
  OnionWords.svelte -- what each part of the onion is, and how full the open chat's context is. The words stand on
  the drawing, each beside its part; `listed`, they follow one another under it, as a phone shows them.
-->
<script lang="ts">
	import { placed } from '$lib/placed';
	import type { OnionState } from '$lib/api/memory';
	import type { ContextConversationInfo } from '$lib/types';

	export let onion: OnionState | null;
	export let chat: ContextConversationInfo | null | undefined;
	/** The open chat's title; null when no chat is open. */
	export let title: string | null;
	export let listed = false;

	$: full = Math.min(100, Math.round(chat?.usage_percent ?? 0));
	const counted = (count: number, one: string) => `${count.toLocaleString('en')} ${one}${count === 1 ? '' : 's'}`;
</script>

<div class="oo-onion-words" class:oo-onion-listed={listed}>
	<p class="oo-onion-skin"><b><i data-part="3"></i>The skin</b>{onion ? `${counted(onion.receipts.length, 'passage')} put away, found again when needed` : 'older messages, put away and found again when needed'}</p>
	<p class="oo-onion-layers"><b><i data-part="2"></i>The layers</b>the last messages, whole</p>
	<p class="oo-onion-heart"><b><i data-part="1"></i>The heart</b>{onion ? `${counted(onion.core.length, 'decision')}, kept word for word and always read` : 'decisions, kept word for word and always read'}</p>
	<div class="oo-onion-chat">
		{#if title && chat && chat.model_context_window > 0}
			<b>This chat</b>
			<p class="oo-onion-title">{title}</p>
			<div class="oo-onion-bar" role="img" aria-label="{full} percent of what the model reads at once"><span use:placed={{ width: `${full}%` }}></span></div>
			<p>{full} % of what {chat.model ?? 'the model'} reads at once. When it fills, the oldest go to the skin by themselves.</p>
		{:else}
			<b>No chat is open</b>
			<p>Open one, and this says how full its context is.</p>
		{/if}
	</div>
</div>

<style>
	.oo-onion-words p,
	.oo-onion-chat {
		position: absolute;
		margin: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-xs);
		pointer-events: none;
	}
	.oo-onion-words > p {
		right: 966px;
		width: 190px;
		text-align: end;
	}
	.oo-onion-words b {
		display: block;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-aside);
		font-size: 16px;
		font-style: var(--oo-font-slant, italic);
		font-weight: 400;
	}
	.oo-onion-words i {
		display: inline-block;
		width: 10px;
		height: 10px;
		margin-inline-end: var(--oo-space-2);
		border-radius: var(--oo-radius-sm);
	}
	.oo-onion-words i[data-part='1'] {
		background-color: var(--oo-part-1);
	}
	.oo-onion-words i[data-part='2'],
	.oo-onion-bar span {
		background-color: var(--oo-part-2);
	}
	.oo-onion-words i[data-part='3'] {
		background-color: var(--oo-part-3);
	}
	.oo-onion-skin {
		top: 24px;
	}
	.oo-onion-layers {
		top: 108px;
	}
	.oo-onion-heart {
		top: 178px;
	}
	.oo-onion-chat {
		top: 18px;
		left: 976px;
		width: 214px;
	}
	.oo-onion-chat p {
		position: static;
		margin-top: var(--oo-space-1);
	}
	.oo-onion-chat .oo-onion-title {
		overflow: hidden;
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-onion-bar {
		height: 12px;
		margin-top: var(--oo-space-2);
		overflow: hidden;
		border-radius: var(--oo-radius-full);
		background-color: var(--oo-bg-elevated);
	}
	.oo-onion-bar span {
		display: block;
		height: 100%;
	}
	.oo-onion-listed {
		display: grid;
		gap: var(--oo-space-3);
		padding: var(--oo-space-4);
	}
	.oo-onion-listed > :is(p, div) {
		position: static;
		width: auto;
		text-align: start;
	}
</style>
