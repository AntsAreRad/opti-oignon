<!--
  RunningJobs.svelte
  What works for the reader now, in the sidebar under the recent chats: each
  job by its own name, where it is, and a stop of its own. A name leads to
  the page the job is seen on. Nothing is shown when nothing works, and the
  reply of the chat on screen keeps its Stop there. The list is the server's
  (lib/stores/running.ts); it is no live region: the reply's own status
  speaks where it is written.
-->
<script lang="ts">
	import { page } from '$app/stores';
	import IconButton from '$lib/ds/IconButton.svelte';
	import { elsewhere, lineOf, nameOf } from '$lib/running/words';
	import { running, stopJob } from '$lib/stores/running';

	/** In a phone's drawer: 44 px targets. */
	export let phone = false;
	/** A name was followed: the drawer closes. */
	export let left: () => void = () => {};

	$: jobs = elsewhere($running, $page.url?.pathname ?? '');
</script>

{#if jobs.length > 0}
	<section class="oo-running" aria-labelledby="oo-running-title">
		<h2 id="oo-running-title">Running</h2>
		<ul role="list">
			{#each jobs as job (`${job.kind} ${job.id}`)}
				<li data-phone={phone ? 'true' : undefined}>
					<span class="oo-running-text">
						{#if job.href}
							<a href={job.href} on:click={left}>{nameOf(job)}</a>
						{:else}
							<span>{nameOf(job)}</span>
						{/if}
						<span class="oo-running-line">{lineOf(job)}</span>
					</span>
					<IconButton
						icon="stop"
						size={phone ? 'lg' : 'md'}
						label={`Stop ${nameOf(job)}`}
						disabled={job.stopping}
						on:click={() => stopJob(job)}
					/>
				</li>
			{/each}
		</ul>
	</section>
{/if}

<style>
	h2 {
		margin: 0 0 var(--oo-space-1);
		padding: 0 var(--oo-space-4);
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
		font-weight: 500;
	}
	ul {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-1);
		margin: 0;
		padding: 0;
		list-style: none;
	}
	li {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		padding: 0 var(--oo-space-2) 0 var(--oo-space-4);
	}
	.oo-running-text {
		display: flex;
		flex: 1;
		flex-direction: column;
		min-width: 0;
		font-size: var(--oo-text-sm);
		line-height: var(--oo-leading-snug);
	}
	.oo-running-text > :first-child {
		overflow: hidden;
		color: var(--oo-fg-primary);
		text-decoration: none;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	a:hover {
		text-decoration: underline;
	}
	li[data-phone='true'] a {
		padding-top: var(--oo-space-3);
	}
	.oo-running-line {
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-xs);
	}
</style>
