<!--
  OnionMark.svelte -- the application's mark: an onion cut open, leaning a
  little, beside the name. Decorative: the name says it. Its colours are its
  own, read on the day's paper as on the night's ground.
-->
<script lang="ts">
	/** Its height, in pixels. */
	export let height = 40;
</script>

<img src="/onion.svg" alt="" {height} width={Math.round((height * 49) / 61)} class="oo-onion-mark" />

<style>
	.oo-onion-mark {
		display: block;
		flex: none;
	}
</style>
