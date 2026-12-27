<!--
  SpaceSheet.svelte -- a phone's way between Use and Workshop, and to Preferences, from Home's header.

  A sheet makes the page under it inert, so it holds Stop all in its head.
-->
<script lang="ts">
	import Modal from '$lib/ds/Modal.svelte';
	import SpaceRows from './SpaceRows.svelte';
	import StopAllButton from './StopAllButton.svelte';

	export let open = false;
	/** Shuts the sheet; settles once it is shut. */
	export let onClose: () => Promise<void>;
</script>

<Modal {open} variant="drawer-bottom" title="Space" {onClose}>
	<svelte:fragment slot="actions">
		<StopAllButton placement="dialog-head" large />
	</svelte:fragment>
	<SpaceRows leave={onClose} />
</Modal>
