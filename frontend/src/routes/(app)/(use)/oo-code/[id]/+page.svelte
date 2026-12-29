<!-- The inside of one workspace, read when the address names it. -->
<script lang="ts">
	import { page } from '$app/stores';
	import WorkspaceInside from '$lib/components/panels/WorkspaceInside.svelte';

	$: id = $page.params.id ?? '';
</script>

<svelte:head>
	<title>Workspace</title>
</svelte:head>

{#key id}<WorkspaceInside {id} />{/key}
