<!--
  System Status page, the Workshop's home (/workshop; the old /health
  redirects here).
  Composes the system status content (overview, module groups, warmup,
  benchmarks, alerts) with the cache management section, on the ds primitives
  and --oo-* tokens.
-->
<script lang="ts">
	import HealthDashboard from '$lib/components/health/HealthDashboard.svelte';
	import CacheManager from '$lib/components/health/CacheManager.svelte';
</script>

<svelte:head>
	<title>System status</title>
</svelte:head>

<div class="oo-shop-page oo-status">
	<header class="oo-shop-head">
		<h1>System status</h1>
		<p>What runs on this machine, and what it keeps ready.</p>
	</header>
	<section><HealthDashboard /></section>
	<section>
		<h2>Cache</h2>
		<CacheManager />
	</section>
</div>

<style>
	.oo-status {
		box-sizing: border-box;
		max-width: 800px;
		margin: 0 auto;
		padding: var(--oo-space-6) var(--oo-space-5) var(--oo-space-9);
	}
	header {
		margin-bottom: var(--oo-space-6);
	}
	h1 {
		margin: 0;
		color: var(--oo-fg-primary);
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-3xl);
		font-weight: 400;
		line-height: var(--oo-leading-tight);
	}
	p {
		margin: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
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
