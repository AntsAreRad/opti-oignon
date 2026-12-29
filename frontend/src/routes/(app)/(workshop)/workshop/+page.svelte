<!--
  Overview, the Workshop's home (/workshop; the old /health redirects here):
  the pages at a glance, the machine now and what is worth a look. Under a
  fold, the system's own state (module groups, warmup, benchmarks, alerts)
  and the cache.
-->
<script lang="ts">
	import { browser } from '$app/environment';
	import { page } from '$app/stores';
	import Overview from '$lib/components/workshop/Overview.svelte';
	import HealthDashboard from '$lib/components/health/HealthDashboard.svelte';
	import CacheManager from '$lib/components/health/CacheManager.svelte';

	let details = false;
	/** "See the details" leads to the fold, and opens it. */
	$: if (browser && $page.url.hash === '#details') details = true;
</script>

<svelte:head>
	<title>Overview</title>
</svelte:head>

<div class="oo-shop-page oo-status">
	<Overview />
	<details id="details" bind:open={details}>
		<summary>Details</summary>
		{#if details}
			<section><HealthDashboard /></section>
			<section>
				<h2>Cache</h2>
				<CacheManager />
			</section>
		{/if}
	</details>
</div>

<style>
	.oo-status {
		box-sizing: border-box;
		max-width: 1100px;
		margin: 0 auto;
		padding: var(--oo-space-6) var(--oo-space-5) var(--oo-space-9);
	}
	details {
		margin-top: var(--oo-space-6);
	}
	summary {
		padding: var(--oo-space-2) 0 var(--oo-space-4);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		cursor: pointer;
	}
	section + section {
		margin-top: var(--oo-space-7);
		padding-top: var(--oo-space-6);
		border-top: 1px solid var(--oo-bd-subtle);
	}
	h2 {
		margin: 0 0 var(--oo-space-4);
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-lg);
		font-weight: 500;
	}
</style>
