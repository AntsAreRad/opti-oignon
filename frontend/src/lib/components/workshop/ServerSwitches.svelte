<!--
  ServerSwitches.svelte -- the switches the server holds for everyone, on the
  Workshop's Models page.

  Each row shows the state the server confirmed, is disabled while that is
  unknown or changing, says in words how long a change lasts, and names what
  the server refused; a state that could not be read can be read again. The
  quick sandbox and the coding agent are only the defaults a message starts
  from: the composer's pills choose for each message. They exclude each
  other: turning one on turns the other off first, and stops there if the
  server keeps it on.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import InlineError from '$lib/ds/InlineError.svelte';
	import Switch from '$lib/ds/Switch.svelte';
	import { getCascadingStatus, updateCascadingConfig } from '$lib/api/cascading';
	import { getChatCodingStatus, setChatCoding } from '$lib/api/codingAgent';
	import { getHumanizerConfig, updateHumanizerConfig } from '$lib/api/humanizer';
	import { getQuickSandboxStatus, setQuickSandbox } from '$lib/api/sandbox';
	import { getSemCacheStatus, toggleSemCache } from '$lib/api/semanticCache';
	import { adoptDefault } from '$lib/stores/chatOptions';
	import { configEpoch } from '$lib/stores/configRefresh';
	import { SWITCH_ROWS, switchNote } from '$lib/switches/switchRows';
	import { createServerSwitch } from '$lib/switches/serverSwitch';

	let cacheAvailable = true;
	let sandboxAvailable = true;
	let codingAvailable = true;
	/** What the first change did, when the second one did not follow. */
	let exclusionNote: string | null = null;

	const cache = createServerSwitch({
		label: SWITCH_ROWS.cache.label,
		read: async () => {
			const status = await getSemCacheStatus();
			cacheAvailable = status.available;
			return status.enabled;
		},
		write: async () => (await toggleSemCache()).enabled
	});
	const cascading = createServerSwitch({
		label: SWITCH_ROWS.cascading.label,
		read: async () => (await getCascadingStatus()).enabled,
		write: async (next) => (await updateCascadingConfig({ enabled: next })).enabled
	});
	const humanizer = createServerSwitch({
		label: SWITCH_ROWS.humanizer.label,
		read: async () => (await getHumanizerConfig()).enabled,
		write: async (next) => (await updateHumanizerConfig({ enabled: next })).enabled
	});
	const sandbox = createServerSwitch({
		label: SWITCH_ROWS.sandbox.label,
		read: async () => {
			const status = await getQuickSandboxStatus();
			sandboxAvailable = status.available;
			return status.enabled;
		},
		write: async (next) => (await setQuickSandbox(next)).enabled,
		adopt: (value) => adoptDefault('sandbox', value),
		forget: () => adoptDefault('sandbox', null)
	});
	const coding = createServerSwitch({
		label: SWITCH_ROWS.coding.label,
		read: async () => {
			const status = await getChatCodingStatus();
			codingAvailable = status.available;
			return status.enabled;
		},
		write: async (next) => (await setChatCoding(next)).enabled,
		adopt: (value) => adoptDefault('coding', value),
		forget: () => adoptDefault('coding', null)
	});

	const loadAll = () => Promise.all([cache, cascading, humanizer, sandbox, coding].map((one) => one.load()));

	async function toggleExclusive(which: 'sandbox' | 'coding') {
		const [mine, other] = which === 'sandbox' ? [sandbox, coding] : [coding, sandbox];
		exclusionNote = null;
		let turnedOff = false;
		if (mine.current().value === false && other.current().value === true) {
			await other.toggle();
			if (other.current().value !== false) return;
			turnedOff = true;
		}
		await mine.toggle();
		if (turnedOff && mine.current().value !== true) {
			const [name, otherName] =
				which === 'sandbox'
					? [SWITCH_ROWS.sandbox.label, SWITCH_ROWS.coding.label]
					: [SWITCH_ROWS.coding.label, SWITCH_ROWS.sandbox.label];
			exclusionNote = `${otherName} was turned off first; ${name} did not turn on.`;
		}
	}

	// A preset applied or the configuration reloaded: the states are read again.
	let epochSeen = $configEpoch;
	$: if ($configEpoch !== epochSeen) {
		epochSeen = $configEpoch;
		void loadAll();
	}

	onMount(() => void loadAll());
</script>

<div class="oo-server-switches">
	<div>
		<Switch
			label={SWITCH_ROWS.cache.label}
			description={switchNote(SWITCH_ROWS.cache, cacheAvailable, $cache.value === null)}
			checked={$cache.value === true}
			disabled={!cacheAvailable || $cache.value === null || $cache.pending}
			on:change={() => cache.toggle()}
		/>
		<InlineError message={$cache.error} onRetry={$cache.value === null ? cache.load : undefined} retrying={$cache.pending} />
	</div>
	<div>
		<Switch
			label={SWITCH_ROWS.cascading.label}
			description={switchNote(SWITCH_ROWS.cascading, true, $cascading.value === null)}
			checked={$cascading.value === true}
			disabled={$cascading.value === null || $cascading.pending}
			on:change={() => cascading.toggle()}
		/>
		<InlineError message={$cascading.error} onRetry={$cascading.value === null ? cascading.load : undefined} retrying={$cascading.pending} />
	</div>
	<div>
		<Switch
			label={SWITCH_ROWS.humanizer.label}
			description={switchNote(SWITCH_ROWS.humanizer, true, $humanizer.value === null)}
			checked={$humanizer.value === true}
			disabled={$humanizer.value === null || $humanizer.pending}
			on:change={() => humanizer.toggle()}
		/>
		<InlineError message={$humanizer.error} onRetry={$humanizer.value === null ? humanizer.load : undefined} retrying={$humanizer.pending} />
	</div>
	<div>
		<Switch
			label={SWITCH_ROWS.sandbox.label}
			description={switchNote(SWITCH_ROWS.sandbox, sandboxAvailable, $sandbox.value === null)}
			checked={$sandbox.value === true}
			disabled={!sandboxAvailable || $sandbox.value === null || $sandbox.pending || $sandbox.pending || $coding.pending}
			on:change={() => toggleExclusive('sandbox')}
		/>
		<InlineError message={$sandbox.error} onRetry={$sandbox.value === null ? sandbox.load : undefined} retrying={$sandbox.pending} />
	</div>
	<div>
		<Switch
			label={SWITCH_ROWS.coding.label}
			description={switchNote(SWITCH_ROWS.coding, codingAvailable, $coding.value === null)}
			checked={$coding.value === true}
			disabled={!codingAvailable || $coding.value === null || $coding.pending || $sandbox.pending || $coding.pending}
			on:change={() => toggleExclusive('coding')}
		/>
		<InlineError message={$coding.error} onRetry={$coding.value === null ? coding.load : undefined} retrying={$coding.pending} />
	</div>
	<InlineError message={exclusionNote} />
</div>

<style>
	.oo-server-switches {
		display: grid;
		gap: var(--oo-space-5);
	}
</style>
