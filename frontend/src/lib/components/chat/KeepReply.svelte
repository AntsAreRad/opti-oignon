<!--
  KeepReply.svelte -- keeps a finished reply elsewhere, from its actions: as a
  new note, or at the end of a long document of the chat's project. It says
  where it went, with the way there.
-->
<script lang="ts">
	import Menu from '$lib/ds/Menu.svelte';
	import { parseApiError } from '$lib/api/errorHandler';
	import { documentsNear, keepAsNote, keepInDocument } from '$lib/stores/keepReply';
	import { toastError } from '$lib/stores/notifications';
	import type { MenuItem } from '$lib/ds/types';

	export let reply: string;
	export let model: string | null | undefined = null;

	/** The reply is on its way: not kept twice meanwhile. */
	let going = false;

	$: items = [
		{ id: 'note', label: 'Keep as a note', icon: 'note', disabled: going },
		...$documentsNear.map((one) => ({ id: one.id, label: `Add to ${one.title}`, icon: 'plus', disabled: going }))
	] as MenuItem[];

	async function keep(event: CustomEvent<string>) {
		if (going) return;
		going = true;
		try {
			const line = $documentsNear.find((one) => one.id === event.detail);
			if (event.detail === 'note') await keepAsNote(reply, model);
			else if (line) await keepInDocument(reply, line);
		} catch (error) {
			toastError(parseApiError(error).message);
		} finally {
			going = false;
		}
	}
</script>

<Menu label="Keep the reply" icon="note" {items} placement="top-start" on:select={keep} />
