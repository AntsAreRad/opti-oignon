<!--
  OnionMark.svelte -- the application's mark: an onion cut open, leaning a
  little, beside the name. Decorative: the name says it. It is drawn in lines
  alone, with no fill and no ground, in the ink of the text around it: dark
  by day, light by night.
-->
<script lang="ts">
	/** Its height, in pixels. */
	export let height = 40;
</script>

<svg viewBox="6 2 49 61" {height} width={Math.round((height * 49) / 61)} class="oo-onion-mark" aria-hidden="true">
	<g transform="rotate(14 32 38)" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
		<path d="M28.4 58c-.6 1.3-1.5 2-2.6 2.7M33.4 58.4v3M38.4 58c.6 1.2 1.3 1.7 2.1 2.1" />
		<path d="M31.6 14C30.8 10 29 6.6 25.5 3.5 30 5 32.5 7.5 33.5 11 34.5 8.5 36.5 6.5 39.5 5.5 36.7 8.3 35.4 11 34.9 14" />
		<path d="M29.4 14.4C28.2 20.4 24.7 22.6 17.6 26C6.6 31 4.1 43 11.6 50.5C14.4 53.3 17.9 55 21.8 55.9" />
		<path d="M33.4 15.13C32.47 21.64 29.21 23.96 22.24 27.22C12.01 31.87 9.69 43.03 16.66 50C21.31 54.66 27.82 56.05 33.4 56.05C38.98 56.05 45.49 54.66 50.14 50C57.12 43.03 54.79 31.87 44.56 27.22C37.59 23.96 34.33 21.64 33.4 15.13Z" />
		<g stroke-width="1.4">
			<path d="M33.4 23.66C32.74 28.28 30.43 29.93 25.48 32.24C18.22 35.54 16.57 43.46 21.52 48.41C24.82 51.71 29.44 52.7 33.4 52.7C37.36 52.7 41.98 51.71 45.28 48.41C50.23 43.46 48.58 35.54 41.32 32.24C36.37 29.93 34.06 28.28 33.4 23.66Z" />
			<path d="M33.4 32C32.99 34.87 31.56 35.9 28.49 37.33C23.99 39.37 22.97 44.28 26.04 47.35C28.08 49.4 30.95 50.01 33.4 50.01C35.85 50.01 38.72 49.4 40.76 47.35C43.83 44.28 42.81 39.37 38.31 37.33C35.24 35.9 33.81 34.87 33.4 32Z" />
			<path d="M33.4 39.6C33.2 41.2 32.4 41.8 31.2 42.4C29.4 43.3 29.1 45.2 30.4 46.4C31.2 47.1 32.4 47.3 33.4 47.3C34.4 47.3 35.6 47.1 36.4 46.4C37.7 45.2 37.4 43.3 35.6 42.4C34.4 41.8 33.6 41.2 33.4 39.6Z" />
		</g>
	</g>
</svg>

<style>
	.oo-onion-mark {
		display: block;
		flex: none;
	}
</style>
