<!-- One long document of a project. -->
<script lang="ts">
	import { page } from '$app/stores';
	import LongDocument from '$lib/components/writing/LongDocument.svelte';

	$: project = $page.params.id ?? '';
	$: id = $page.params.document ?? '';
</script>

{#key id}<LongDocument {project} {id} />{/key}
