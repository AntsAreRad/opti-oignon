<!-- One project, read when the address names it. -->
<script lang="ts">
	import { page } from '$app/stores';
	import ProjectDetail from '$lib/components/panels/ProjectDetail.svelte';
	import { selectProject } from '$lib/stores/projects';

	$: id = $page.params.id ?? '';
	$: if (id) void selectProject(id);
</script>

<ProjectDetail {id} />
