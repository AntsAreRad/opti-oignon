<!--
  PhoneTabBar.svelte -- the bar at the foot of a phone's Use pages.

  Its tabs are given by the shell, from the destination table (lib/nav/phone.ts). The current one is said to assistive
  technology and drawn with a tint and a heavier name, never a colour alone. The bar floats over the page's ground;
  the shell keeps the page clear of it by `--oo-tabbar-h`.
-->
<script lang="ts">
	import Icon from '$lib/ds/Icon.svelte';
	import { activeState } from '$lib/nav/active';
	import type { Destination } from '$lib/nav/destinations';

	export let tabs: Destination[];
	export let pathname: string;

	$: hrefs = tabs.map((tab) => tab.href);
</script>

<nav class="oo-tabbar" aria-label="Main">
	<ul role="list">
		{#each tabs as tab (tab.id)}
			{@const state = activeState(pathname, tab.href, hrefs)}
			<li>
				<a href={tab.href} aria-current={state === 'active' ? 'page' : state === 'section' ? 'true' : undefined}>
					<span class="oo-tab-mark"><Icon name={tab.icon} size="md" /></span>
					<span>{tab.label}</span>
				</a>
			</li>
		{/each}
	</ul>
</nav>

<style>
	.oo-tabbar {
		position: absolute;
		right: calc(var(--oo-space-3) + env(safe-area-inset-right, 0px));
		bottom: calc(var(--oo-space-2) + env(safe-area-inset-bottom, 0px));
		left: calc(var(--oo-space-3) + env(safe-area-inset-left, 0px));
		z-index: var(--oo-z-elevated);
		border: 1px solid var(--oo-edge);
		border-radius: 32px;
		background-color: var(--oo-bg-base);
		box-shadow: var(--oo-shadow-sm);
	}
	ul {
		display: flex;
		margin: 0;
		padding: var(--oo-space-1) 6px;
		list-style: none;
	}
	li {
		flex: 1;
		min-width: 0;
	}
	a {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 3px;
		min-height: 60px;
		border-radius: 26px;
		color: var(--oo-fg-secondary);
		font-size: 12px;
		line-height: 16px;
		text-decoration: none;
	}
	.oo-tab-mark {
		display: flex;
		align-items: center;
		justify-content: center;
		width: 52px;
		height: 30px;
		border: 1px solid transparent;
		border-radius: var(--oo-radius-full);
	}
	a[aria-current] {
		color: var(--oo-fg-primary);
		font-weight: 600;
	}
	a[aria-current] .oo-tab-mark {
		border-color: var(--oo-edge);
		background-color: var(--oo-bg-tint-1);
		color: var(--oo-acc-ink);
	}
</style>
