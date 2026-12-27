<!--
  ProjectChats.svelte -- the chats of a project, by their titles, each a link.

  A link is an id and a date: the titles come from the conversations' store, and one it does not hold is asked of the
  server. A chat deleted since says so, and can be taken off the project as any other.
-->
<script lang="ts">
	import EmptyState from '$lib/ds/EmptyState.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import RowSquare from '$lib/components/sheet/RowSquare.svelte';
	import { numberOf } from '$lib/garden/margin';
	import { whenOf } from '$lib/chat/chatsIndex';
	import { conversations, titleElsewhere } from '$lib/stores/conversations';
	import { toastError } from '$lib/stores/notifications';
	import { unlinkConversation } from '$lib/stores/projects';
	import { isPhone } from '$lib/stores/ui';

	export let projectId: string;
	export let links: { conversation_id: string; linked_at: string }[] = [];

	const now = new Date();
	/** Titles asked one by one; null for a chat that is not there any more. */
	let asked: Record<string, string | null | undefined> = {};
	const asking = new Set<string>();
	let busy: string | null = null;

	$: rows = links.map(({ conversation_id: id, linked_at }) => {
		const chat = $conversations.find((one) => one.id === id);
		const title = chat ? chat.title : asked[id];
		return {
			id,
			gone: title === null,
			title: title === null ? 'A deleted chat' : title === undefined ? (id in asked ? 'A chat whose title could not be read' : 'Reading the title...') : title.trim() || 'Untitled chat',
			made: chat?.created_at ?? linked_at,
			number: numberOf(id, $conversations),
			when: whenOf({ updated_at: chat?.updated_at ?? linked_at }, now)
		};
	});
	$: if (typeof window !== 'undefined') void ask(links.map((link) => link.conversation_id));

	async function ask(ids: string[]) {
		for (const id of ids) {
			if (asking.has(id) || $conversations.some((one) => one.id === id)) continue;
			asking.add(id);
			const title = await titleElsewhere(id);
			// Not read this time: asked again when the list next changes.
			if (title === undefined) asking.delete(id);
			asked = { ...asked, [id]: title };
		}
	}

	async function remove(id: string) {
		busy = id;
		try {
			await unlinkConversation(projectId, id);
		} catch {
			toastError('The chat is still in the project');
		} finally {
			busy = null;
		}
	}
</script>

{#if rows.length === 0}
	<EmptyState icon="chat" title="No chats yet" description="A chat started here reads the project's files and follows its instructions." />
{:else}
	<ul class="oo-project-rows" role="list">
		{#each rows as row (row.id)}
			<li>
				{#if row.gone}
					<span class="oo-project-row"><span class="oo-project-name" data-gone>{row.title}</span></span>
				{:else}
					<a class="oo-project-row" href={`/chat/${encodeURIComponent(row.id)}`}>
						<RowSquare id={row.id} made={row.made} number={row.number} />
						<span class="oo-project-name">{row.title}</span>
						<span class="oo-project-meta">{row.when}</span>
					</a>
				{/if}
				<IconButton
					icon="x"
					label={`Take "${row.title}" off the project`}
					size={$isPhone ? 'lg' : 'md'}
					disabled={busy === row.id}
					on:click={() => remove(row.id)}
				/>
			</li>
		{/each}
	</ul>
{/if}
