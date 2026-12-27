<!--
  RecentChats.svelte -- on a phone's Home, the chats to go back to: the sidebar that lists them is not on screen
  there. The rows come from the conversations' one store, which this list asks for since no sidebar does; with none,
  nothing is drawn.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { recentChats } from '$lib/home/resume';
	import { conversations, loadConversations } from '$lib/stores/conversations';

	const now = new Date();
	$: chats = recentChats($conversations);

	onMount(() => {
		void loadConversations();
	});
</script>

{#if chats.length}
	<section aria-labelledby="oo-recent-chats">
		<div class="oo-recent-head">
			<h2 id="oo-recent-chats">Recent chats</h2>
			<a class="oo-recent-all" href="/chat">All chats</a>
		</div>
		<ul role="list">
			{#each chats as chat (chat.id)}
				<li>
					<a class="oo-recent-row" href={`/chat/${encodeURIComponent(chat.id)}`}>
						<span class="oo-recent-mark"><Icon name="chat" size="md" /></span>
						<span class="oo-recent-text">
							<span class="oo-recent-title">{chat.title?.trim() || 'Untitled chat'}</span>
							<span class="oo-recent-when">{whenOf(chat, now)}</span>
						</span>
					</a>
				</li>
			{/each}
		</ul>
	</section>
{/if}

<style>
	.oo-recent-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}
	h2 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: 19px;
		font-weight: 400;
		line-height: 26px;
	}
	.oo-recent-all {
		display: flex;
		align-items: center;
		min-height: 44px;
		padding-inline: var(--oo-space-3);
		color: var(--oo-acc-ink);
		font-weight: 500;
		text-decoration: none;
	}
	ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.oo-recent-row {
		display: flex;
		align-items: center;
		gap: var(--oo-space-4);
		min-height: 56px;
		color: var(--oo-fg-primary);
		text-decoration: none;
	}
	.oo-recent-mark {
		display: flex;
		flex: none;
		align-items: center;
		justify-content: center;
		width: 40px;
		height: 40px;
		border-radius: var(--oo-radius-full);
		background-color: var(--oo-bg-base);
		color: var(--oo-fg-secondary);
	}
	.oo-recent-text {
		display: flex;
		flex-direction: column;
		min-width: 0;
	}
	.oo-recent-title {
		overflow: hidden;
		line-height: 22px;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-recent-when {
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		font-variant-numeric: tabular-nums;
	}
</style>
