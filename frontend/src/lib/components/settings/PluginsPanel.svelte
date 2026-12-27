<!--
  PluginsPanel.svelte -- Plugin Management UI.

  Shows installed plugins with enable/disable toggles, plugin details
  (version, author, hooks, permissions), install from directory,
  plugin config editor and uninstall. The marketplace is its own group on
  the Extensions page.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import {
		listPlugins,
		uninstallPlugin,
		installPlugin,
	} from '$lib/api/plugins';
	import { toastSuccess, toastError } from '$lib/stores/notifications';
	import TextButton from '$lib/ds/TextButton.svelte';
	import PluginSettings from '$lib/components/plugins/PluginSettings.svelte';
	import PluginSwitch from '$lib/components/plugins/PluginSwitch.svelte';
	import { permissionWords } from '$lib/plugins/words';
	import { refreshCommands } from '$lib/stores/plugins';
	import type {
		PluginInfo,
	} from '$lib/types';

	// State
	let plugins: PluginInfo[] = [];
	let loading = true;
	let error = '';
	/** Why no plugin can start on this machine. */
	let blocked = '';

	// Install form
	let showInstallForm = false;
	let installDir = '';
	let installAutoEnable = true;
	let installing = false;

	// Detail / config panel
	let selectedPlugin: PluginInfo | null = null;

	// Confirm uninstall
	let confirmUninstall: string | null = null;

	async function load() {
		loading = true;
		error = '';
		try {
			const resp = await listPlugins();
			plugins = resp.plugins;
			blocked = resp.blocked;
			void refreshCommands();
		} catch (e) {
			error = e instanceof Error ? e.message : 'Failed to load plugins';
		} finally {
			loading = false;
		}
	}

	async function handleInstall() {
		if (!installDir.trim()) return;
		installing = true;
		try {
			const resp = await installPlugin(installDir.trim(), installAutoEnable);
			if (resp.success) {
				toastSuccess(resp.message);
				installDir = '';
				showInstallForm = false;
				await load();
			} else {
				toastError(resp.error || 'Installation failed');
			}
		} catch (e) {
			toastError(e instanceof Error ? e.message : 'Installation failed');
		} finally {
			installing = false;
		}
	}

	async function handleUninstall(name: string) {
		try {
			const resp = await uninstallPlugin(name);
			if (resp.success) {
				toastSuccess(`Plugin "${name}" uninstalled`);
				if (selectedPlugin?.name === name) {
					selectedPlugin = null;
				}
				confirmUninstall = null;
				await load();
			} else {
				toastError(resp.error || 'Uninstall failed');
			}
		} catch (e) {
			toastError(e instanceof Error ? e.message : 'Uninstall failed');
		}
	}

	function openDetails(plugin: PluginInfo) {
		selectedPlugin = plugin;
	}

	function closeDetails() {
		selectedPlugin = null;
	}

	function stateColor(state: string): string {
		switch (state) {
			case 'enabled': return 'var(--oo-success)';
			case 'disabled': return 'var(--oo-fg-muted)';
			default: return 'var(--oo-fg-secondary)';
		}
	}

	function formatTimestamp(ts: number): string {
		if (!ts) return 'N/A';
		return new Date(ts * 1000).toLocaleDateString(undefined, {
			year: 'numeric', month: 'short', day: 'numeric',
		});
	}

	onMount(load);
</script>

<div class="space-y-4">
	<!-- Header -->
	<div class="flex items-center justify-between">
		<div>
			<p class="text-xs mt-0.5" style="color: var(--oo-fg-muted);">
				A plugin acts on your chats while it is on.
				{#if !loading}
					{plugins.length} installed, {plugins.filter(p => p.state === 'enabled').length} enabled.
				{/if}
			</p>
		</div>
		<button
			on:click={() => { showInstallForm = !showInstallForm; }}
			class="px-3 py-1.5 rounded-lg text-sm font-medium"
			style="background-color: var(--oo-acc-600); color: var(--oo-acc-50);"
		>
			{showInstallForm ? 'Cancel' : 'Install Plugin'}
		</button>
	</div>

	<!-- Install form -->
	{#if showInstallForm}
		<div class="rounded-lg p-4 space-y-3"
			style="background-color: var(--oo-bg-elevated); border: 1px solid var(--oo-bd-subtle);">
			<p class="text-sm font-medium" style="color: var(--oo-fg-primary);">Install from directory</p>
			<div class="flex gap-2">
				<input
					type="text"
					bind:value={installDir}
					placeholder="/path/to/plugin/directory"
					class="flex-1 px-3 py-2 rounded-lg text-sm font-mono"
					style="background-color: var(--oo-input-bg); border: 1px solid var(--oo-input-bd); color: var(--oo-fg-primary);"
				/>
				<button
					on:click={handleInstall}
					disabled={installing || !installDir.trim()}
					class="px-4 py-2 rounded-lg text-sm font-medium disabled:opacity-50 shrink-0"
					style="background-color: var(--oo-acc-600); color: var(--oo-acc-50);"
				>
					{installing ? 'Installing...' : 'Install'}
				</button>
			</div>
			<label class="flex items-center gap-2 text-xs" style="color: var(--oo-fg-secondary);">
				<input type="checkbox" bind:checked={installAutoEnable} />
				Auto-enable after install
			</label>
		</div>
	{/if}

	{#if blocked}
		<div class="oo-plugins-blocked" role="status">
			<p><strong>No plugin can start on this machine now.</strong> Each one runs in an isolation of its own, which is missing here.</p>
			<details><summary>What the machine says</summary><p>{blocked}</p></details>
		</div>
	{/if}

	<!-- Loading / Error -->
	{#if loading}
		<div class="py-8 text-center text-sm" style="color: var(--oo-fg-muted);">
			Loading plugins...
		</div>
	{:else if error}
		<div class="py-4 px-4 rounded-lg text-sm"
			style="background-color: var(--oo-error-bg); color: var(--oo-error); border: 1px solid var(--oo-error-bd);">
			{error}
		</div>
	{:else if plugins.length === 0}
		<div class="py-8 text-center text-sm" style="color: var(--oo-fg-muted);">
			No plugins installed. Click "Install Plugin" to add one.
		</div>
	{:else}
		<!-- Plugin list -->
		<div class="space-y-2">
			{#each plugins as plugin (plugin.name)}
				<div
					class="rounded-lg overflow-hidden transition-colors"
					style="border: 1px solid var(--oo-bd-subtle); background-color: var(--oo-bg-elevated);"
				>
					<div class="px-4 py-3">
						<PluginSwitch {plugin} on:changed={load} />
						<p class="oo-plugin-about">{plugin.description}</p>
						<TextButton
							expanded={selectedPlugin?.name === plugin.name}
							on:click={() => (selectedPlugin?.name === plugin.name ? closeDetails() : openDetails(plugin))}
						>{selectedPlugin?.name === plugin.name ? 'Hide the settings' : 'Settings and permissions'}<span class="sr-only">{` of ${plugin.name}`}</span></TextButton>
					</div>

					<!-- Detail panel (expanded) -->
					{#if selectedPlugin?.name === plugin.name}
						<div class="px-4 pb-4 space-y-3" style="border-top: 1px solid var(--oo-bd-subtle);">
							<!-- Metadata -->
							<div class="grid grid-cols-2 gap-x-6 gap-y-1 pt-3 text-xs">
								<div>
									<span style="color: var(--oo-fg-muted);">Author:</span>
									<span style="color: var(--oo-fg-secondary);">{plugin.author}</span>
								</div>
								<div>
									<span style="color: var(--oo-fg-muted);">State:</span>
									<span style="color: {stateColor(plugin.state)};">{plugin.state}</span>
								</div>
								<div>
									<span style="color: var(--oo-fg-muted);">Installed:</span>
									<span style="color: var(--oo-fg-secondary);">{formatTimestamp(plugin.installed_at)}</span>
								</div>
								<div>
									<span style="color: var(--oo-fg-muted);">Updated:</span>
									<span style="color: var(--oo-fg-secondary);">{formatTimestamp(plugin.updated_at)}</span>
								</div>
							</div>

							{#if plugin.commands.length > 0}
								<div>
									<span class="text-xs font-medium" style="color: var(--oo-fg-muted);">Commands, typed in a message:</span>
									<ul class="oo-plugin-commands">
										{#each plugin.commands as one (one.usage)}
											<li><code>{one.usage}</code> {one.about}</li>
										{/each}
									</ul>
								</div>
							{/if}

							<!-- Permissions -->
							{#if plugin.permissions.length > 0}
								<div>
									<span class="text-xs font-medium" style="color: var(--oo-fg-muted);">Permissions:</span>
									<div class="flex flex-wrap gap-1 mt-1">
										{#each plugin.permissions as perm}
											<span class="text-xs px-2 py-0.5 rounded-full"
												style="background-color: var(--oo-warning-bg); color: var(--oo-warning);
													border: 1px solid var(--oo-warning-bd);">
												{permissionWords(perm)}
											</span>
										{/each}
									</div>
								</div>
							{/if}

							<!-- Dependencies -->
							{#if plugin.dependencies.length > 0}
								<div>
									<span class="text-xs font-medium" style="color: var(--oo-fg-muted);">Dependencies:</span>
									<span class="text-xs ml-1" style="color: var(--oo-fg-secondary);">
										{plugin.dependencies.join(', ')}
									</span>
								</div>
							{/if}

							<PluginSettings name={plugin.name} />

							<!-- Uninstall -->
							<div class="pt-2" style="border-top: 1px solid var(--oo-bd-subtle);">
								{#if confirmUninstall === plugin.name}
									<div class="flex items-center gap-2">
										<span class="text-xs" style="color: var(--oo-error);">
											Permanently remove this plugin?
										</span>
										<button
											on:click={() => handleUninstall(plugin.name)}
											class="px-3 py-1 rounded-lg text-xs font-medium"
											style="background-color: var(--oo-error-bg); color: var(--oo-error);
												border: 1px solid var(--oo-error-bd);"
										>
											Confirm
										</button>
										<button
											on:click={() => { confirmUninstall = null; }}
											class="px-3 py-1 rounded-lg text-xs"
											style="color: var(--oo-fg-muted); border: 1px solid var(--oo-bd-subtle);"
										>
											Cancel
										</button>
									</div>
								{:else}
									<button
										on:click={() => { confirmUninstall = plugin.name; }}
										class="text-xs px-3 py-1 rounded-lg"
										style="color: var(--oo-error); border: 1px solid var(--oo-error-bd);"
									>
										Uninstall
									</button>
								{/if}
							</div>
						</div>
					{/if}
				</div>
			{/each}
		</div>
	{/if}
</div>

<style>
	.oo-plugin-about {
		margin: var(--oo-space-1) 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
	}
	.oo-plugin-commands {
		margin: var(--oo-space-1) 0 0;
		padding: 0;
		color: var(--oo-fg-secondary);
		font-size: var(--oo-text-sm);
		list-style: none;
	}
	.oo-plugin-commands code {
		color: var(--oo-fg-primary);
	}
	.oo-plugins-blocked {
		padding: var(--oo-space-3) var(--oo-space-4);
		border-radius: var(--oo-radius-lg);
		background-color: var(--oo-bg-elevated);
		color: var(--oo-fg-primary);
		font-size: var(--oo-text-sm);
	}
	.oo-plugins-blocked p {
		margin: 0;
		overflow-wrap: anywhere;
	}
</style>
