<!--
  ComposerCompanion.svelte -- the componion standing on the message field,
  in the Sheet style. It never speaks; at night it sleeps. A click on it opens
  the search, which the sidebar and the keyboard open too.
  There is one of it: while a pipeline runs it is at work in the thread, and
  while a plain reply is written it holds the pen here.
-->
<script lang="ts">
	import PictureButton from '$lib/ds/PictureButton.svelte';
	import Sprite from './Sprite.svelte';
	import Strip from './Strip.svelte';
	import { asleepAt } from '$lib/garden/specimens';
	import { stepped, strip } from '$lib/garden/strips';
	import { openPalette } from '$lib/stores/palette';
	import type { LoaderState } from '$lib/chat/progress';
	import { componionShown, drawings, style } from '$lib/stores/preferences';

	/** The reply being written in this chat, or null. */
	export let loader: LoaderState | null = null;

	const asleep = asleepAt(new Date());
	const WRITE = strip('pepin', 'write');
	$: open = loader !== null && loader.end === null;
	$: away = open && loader !== null && stepped(loader);
	$: writes = open && !away && loader !== null && (loader.writing || loader.drafting);
</script>

{#if $style === 'sheet' && $drawings === 'all' && $componionShown}
	<div class="oo-composer-companion" data-away={away ? 'true' : undefined}>
		{#if writes}
			<Strip played={WRITE} scale={1} />
		{:else}
			<PictureButton label="Search" popup="dialog" disabled={away} on:click={() => openPalette()}>
				<Sprite name={asleep ? 'small_asleep' : 'small'} />
			</PictureButton>
		{/if}
	</div>
{/if}

<style>
	.oo-composer-companion {
		position: relative;
		z-index: var(--oo-z-base);
		display: flex;
		align-items: flex-end;
		justify-content: flex-end;
		height: 52px;
		margin-bottom: -5px;
		padding-right: 34px;
		pointer-events: none;
		transition: opacity 200ms ease;
	}
	.oo-composer-companion[data-away] {
		opacity: 0;
	}
</style>
