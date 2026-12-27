<!--
  The Notes page, one for both its addresses: /notes, and /notes/<id> with that note open. The list stays where it is
  from one note to the next, so it is drawn here and not by the two routes, which only name the addresses.
-->
<script lang="ts">
	import { page } from '$app/stores';
	import NotesPanel from '$lib/components/panels/NotesPanel.svelte';
</script>

<NotesPanel id={$page.params?.id ?? null} />
<slot />
