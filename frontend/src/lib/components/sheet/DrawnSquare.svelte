<!--
  DrawnSquare.svelte -- a drawing of the season over its squares, in the
  Sheet style, and the way to the place it stands for (lib/garden/doors.ts).
  The square says its number and the place; the plant's or the animal's own
  name is written under it. The earthworm goes among the threads of the
  mycelium, the soil's own network.
-->
<script lang="ts">
	import { goto } from '$app/navigation';
	import { get } from 'svelte/store';
	import Sprite from './Sprite.svelte';
	import { doorOf } from '$lib/garden/doors';
	import type { Extra } from '$lib/garden/homeSheet';
	import { conversations } from '$lib/stores/conversations';
	import { dispatchPanel } from '$lib/stores/panels';

	export let extra: Extra;
	export let number: number | null = null;

	$: door = doorOf(extra.sprite);

	async function follow(event: MouseEvent): Promise<void> {
		if (!door?.then || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
		event.preventDefault();
		if (door.then === 'ask') {
			await goto(door.href);
			document.querySelector<HTMLTextAreaElement>('.oo-home-ask textarea')?.focus();
			return;
		}
		const last = get(conversations)[0];
		await goto(last ? `/chat/${encodeURIComponent(last.id)}` : door.href);
		if (last) dispatchPanel({ type: 'show', tab: 'pipelines' });
	}
</script>

{#if door}
	<a class="oo-drawn" href={door.href} on:click={follow}>
		<span class="oo-drawn-number"><span aria-hidden="true">{number ?? ''}</span> <span class="oo-drawn-to">{door.name}</span></span>
		{#if extra.sprite === 'worm'}<span class="oo-drawn-soil"><Sprite name="mycelium" /></span>{/if}
		<Sprite name={extra.sprite} scale={extra.scale} />
		{#if extra.label}<span class="oo-drawn-name" aria-hidden="true">{extra.label}</span>{/if}
	</a>
{:else}
	<span class="oo-drawn" aria-hidden="true">
		<span class="oo-drawn-number">{number ?? ''}</span>
		<Sprite name={extra.sprite} scale={extra.scale} />
		{#if extra.label}<span class="oo-drawn-name">{extra.label}</span>{/if}
	</span>
{/if}

<style>
	.oo-drawn {
		position: absolute;
		inset: 0 1px 1px 0;
		display: flex;
		align-items: center;
		justify-content: center;
		color: inherit;
		text-decoration: none;
	}
	a.oo-drawn:hover,
	a.oo-drawn:focus-visible {
		background-color: var(--oo-bg-tint-1);
	}
	a.oo-drawn:focus-visible {
		outline-offset: -2px;
	}
	.oo-drawn > :global(.oo-sprite) {
		position: relative;
	}
	.oo-drawn-soil {
		position: absolute;
		inset: auto 0 0;
		display: flex;
		justify-content: center;
		overflow: hidden;
	}
	.oo-drawn-number {
		position: absolute;
		top: 7px;
		left: 9px;
		display: flex;
		gap: 7px;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-2xs);
		line-height: 1.2;
	}
	.oo-drawn-to {
		color: var(--oo-fg-secondary);
	}
	a.oo-drawn:hover .oo-drawn-to {
		color: var(--oo-acc-ink);
		text-decoration: underline;
		text-underline-offset: 3px;
	}
	.oo-drawn-name {
		position: absolute;
		bottom: 7px;
		left: 10px;
		color: var(--oo-fg-secondary);
		font-family: var(--oo-font-aside);
		font-size: var(--oo-text-md);
		font-style: italic;
	}
</style>
