<!--
  The Workshop's Verify page (/workshop/verify; the old /verify redirects here).
  The single verification surface, replacing the former /claims,
  /verify-citations and /verify-answer pages. Those three were the same
  operation -- checking claim/source pairs and returning a fail-secure
  supported / unsupported / uncertain verdict -- differing only in how the pairs
  are supplied. This page offers one tool with two input modes:
    - "cited": paste a produced answer with inline [n] markers plus its ordered
      sources; the pairs are extracted automatically (former CitationVerifier).
    - "pairs": enter claim/source pairs by hand; this also covers the single-pair
      case the former ClaimVerifier handled (former AnswerVerifier).
  The mode lives in the URL (?mode=cited|pairs) so back/forward and shared links
  land on the right mode. The verifier components are reused unchanged.
-->
<script lang="ts">
	import { page } from '$app/stores';
	import { goto } from '$app/navigation';
	import { Tabs } from '$lib/ds';
	import CitationVerifier from '$lib/components/panels/CitationVerifier.svelte';
	import AnswerVerifier from '$lib/components/panels/AnswerVerifier.svelte';

	type Mode = 'cited' | 'pairs';

	// The mode is driven by the URL query so navigation and shared links are
	// stable; anything other than "pairs" falls back to the default "cited".
	$: mode = ($page.url.searchParams.get('mode') === 'pairs' ? 'pairs' : 'cited') as Mode;

	const MODES = [
		{ id: 'cited', label: 'An answer with its sources' },
		{ id: 'pairs', label: 'Claims and their sources' }
	];

	function setMode(next: string): void {
		if (next === mode) return;
		const url = new URL($page.url);
		url.searchParams.set('mode', next);
		goto(url, { keepFocus: true, noScroll: true });
	}
</script>

<svelte:head>
	<title>Verification</title>
</svelte:head>

<section class="oo-shop-page verify-page">
	<header class="oo-shop-head verify-head">
		<h1 class="verify-title">Verification</h1>
		<p class="verify-sub">
			Does the source say what the answer claims? When the check cannot tell, it says uncertain, never supported.
		</p>
	</header>

	<Tabs value={mode} tabs={MODES} variant="underline" size="sm" on:change={(e) => setMode(e.detail)}>
		{#if mode === 'cited'}
			<CitationVerifier />
		{:else}
			<AnswerVerifier />
		{/if}
	</Tabs>
</section>

<style>
	.verify-page {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-4);
		max-width: 48rem;
		margin: 0 auto;
		padding: var(--oo-space-5);
	}

	.verify-head {
		display: flex;
		flex-direction: column;
		gap: var(--oo-space-1);
	}

	.verify-title {
		margin: 0;
		font-family: var(--oo-font-serif);
		font-size: var(--oo-text-3xl);
		font-weight: 400;
		line-height: var(--oo-leading-tight);
		color: var(--oo-fg-primary);
	}

	.verify-sub {
		margin: 0;
		color: var(--oo-fg-muted);
		font-size: var(--oo-text-sm);
	}
</style>
