<!--
  PhoneHeader.svelte
  The shell's header on a phone (under 768 px), outside the drawer. Three
  variants, one stop: whatever a page needs in front, Stop all is mounted
  here once, for every one of them, so it is one tap away on every page.

  `home` names the app and the machine's state, and its pill opens the space
  sheet. `chat` goes back to the chats and names the conversation, whose
  details open from its title and from More; its stop reads "Stop", to leave
  the title its room, and is still named Stop all. `page` holds the drawer's
  opener and the page's title.

  The count of the tool calls waiting on an approval appears beside the
  stop, in its compact form, so the two fit a narrow screen; the title gives
  way first. Every control is a 44 px target, the stop's confirmation and
  Resume included, and the header keeps clear of the notch.

  It sits above every layer that is not modal (a side panel, a menu, the
  page's own raised parts), so nothing but a dialog covers the stop.
-->
<script lang="ts">
	import { tick } from 'svelte';
	import { afterNavigate } from '$app/navigation';
	import Button from '$lib/ds/Button.svelte';
	import Icon from '$lib/ds/Icon.svelte';
	import IconButton from '$lib/ds/IconButton.svelte';
	import ChatMoreSheet from '$lib/components/chat/ChatMoreSheet.svelte';
	import ChatPhoneTitle from '$lib/components/chat/ChatPhoneTitle.svelte';
	import type { PhoneHeaderVariant } from '$lib/nav/phone';
	import { backendLine } from '$lib/stores/backendStatus';
	import StopAllButton from './StopAllButton.svelte';
	import ApprovalsPill from './ApprovalsPill.svelte';
	import SpaceSheet from './SpaceSheet.svelte';

	export let variant: PhoneHeaderVariant = 'page';
	/** The page's name. */
	export let title: string;
	/** Whether the drawer is open. */
	export let open: boolean;
	/** The id of the drawer the opener controls. */
	export let drawer: string;
	export let onToggle: () => void = () => {};

	/** Home's space sheet, or the conversation's details. */
	let sheet = false;
	const openSheet = () => (sheet = true);
	async function closeSheet() {
		sheet = false;
		await tick();
	}

	// A sheet belongs to the page it was opened on.
	afterNavigate(closeSheet);
</script>

<header class="oo-phone-header" data-variant={variant}>
	{#if variant === 'home'}
		<div class="oo-phone-brand">
			<span class="oo-phone-name"><Icon name="onion" size="md" /><span class="oo-phone-line">Opti-Oignon</span></span>
			<span class="oo-phone-machine">
				<span class="oo-phone-dot" data-health={$backendLine.health} aria-hidden="true"></span>
				<span class="oo-phone-line">{$backendLine.headline}</span>
			</span>
		</div>
		<Button variant="secondary" size="lg" shape="pill" iconRight="chevron-down" haspopup="dialog" expanded={sheet} on:click={openSheet}>
			<span class="oo-sr-only">{'Space: '}</span>Use<span class="oo-sr-only">. Switch to Workshop, or open Preferences</span>
		</Button>
	{:else if variant === 'chat'}
		<ChatPhoneTitle open={sheet} onOpen={openSheet} />
	{:else}
		<IconButton
			icon="panel-left"
			size="lg"
			label={open ? 'Close navigation' : 'Open navigation'}
			expanded={open}
			controls={drawer}
			on:click={onToggle}
		/>
		<span class="oo-phone-title">{title}</span>
	{/if}
	<ApprovalsPill compact large />
	<StopAllButton placement="header" short={variant === 'chat'} />
	{#if variant === 'chat'}
		<IconButton icon="more" size="lg" label="More: chat details, panels, space and preferences" haspopup="dialog" expanded={sheet} on:click={openSheet} />
	{/if}
</header>

{#if variant === 'home'}
	<SpaceSheet open={sheet} onClose={closeSheet} />
{:else if variant === 'chat'}
	<ChatMoreSheet open={sheet} onClose={closeSheet} />
{/if}

<style>
	.oo-phone-header {
		position: relative;
		z-index: calc(var(--oo-z-overlay) + 10);
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		min-height: 56px;
		padding: calc(var(--oo-space-2) + env(safe-area-inset-top, 0px)) calc(var(--oo-space-3) + env(safe-area-inset-right, 0px)) var(--oo-space-2) calc(var(--oo-space-2) + env(safe-area-inset-left, 0px));
		background-color: var(--oo-bg-base);
		color: var(--oo-fg-primary);
	}
	.oo-phone-header[data-variant='home'] {
		padding-left: calc(var(--oo-space-4) + env(safe-area-inset-left, 0px));
	}
	@media (max-width: 359.98px) {
		.oo-phone-header,
		.oo-phone-header[data-variant='home'] {
			gap: var(--oo-space-1);
			padding-right: calc(var(--oo-space-1) + env(safe-area-inset-right, 0px));
			padding-left: calc(var(--oo-space-1) + env(safe-area-inset-left, 0px));
		}
	}
	.oo-phone-header[data-variant='chat'] {
		gap: 2px;
		padding-right: calc(2px + env(safe-area-inset-right, 0px));
		padding-left: env(safe-area-inset-left, 0px);
	}
	.oo-phone-title {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-lg);
		font-weight: 600;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-phone-brand {
		display: flex;
		flex: 1;
		flex-direction: column;
		min-width: 0;
	}
	.oo-phone-name {
		display: flex;
		align-items: center;
		gap: var(--oo-space-2);
		min-width: 0;
		font-family: var(--oo-font-serif);
		font-size: 18px;
		font-weight: 600;
		line-height: 22px;
		white-space: nowrap;
	}
	.oo-phone-name :global(svg) {
		flex: none;
		color: var(--oo-acc-ink);
	}
	.oo-phone-machine {
		display: flex;
		align-items: center;
		gap: 6px;
		color: var(--oo-fg-secondary);
		font-size: 13px;
		line-height: 18px;
	}
	.oo-phone-line {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.oo-phone-dot {
		flex: none;
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background-color: var(--oo-fg-muted);
	}
	.oo-phone-dot[data-health='ok'] {
		background-color: var(--oo-success);
	}
	.oo-phone-dot[data-health='down'] {
		background-color: var(--oo-error);
	}
</style>
