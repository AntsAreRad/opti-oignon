/**
 * The commands the enabled plugins take, for the composer, and the switch that turns a plugin on or off: one for every
 * panel, so that the composer knows of it at once.
 */
import { get, writable } from 'svelte/store';
import { beforeSignOut } from '$lib/stores/signOut';
import { disablePlugin, enablePlugin, listPluginCommands } from '$lib/api/plugins';
import { parseApiError } from '$lib/api/errorHandler';
import { startFailure, type PluginCommand } from '$lib/plugins/words';
import type { PluginInfo } from '$lib/types';

export const pluginCommands = writable<PluginCommand[]>([]);

let asked = false;
/** Whether the server said which commands there are. */
let known = false;

/** Ask the server again; what was known stays when it does not answer. */
export async function refreshCommands(): Promise<void> {
	asked = true;
	try {
		pluginCommands.set(await listPluginCommands());
		known = true;
	} catch {
		asked = false;
	}
}

/** Ask once, when the first composer needs them. */
export function wantCommands(): void {
	if (!asked) void refreshCommands();
}

/** Whether the commands are known, asked for again when they are not. */
export async function commandsKnown(): Promise<boolean> {
	if (!known) await refreshCommands();
	return known;
}

/** Turn a plugin on or off: null when it is done, else why it is not. */
export async function switchPlugin(plugin: PluginInfo): Promise<{ said: string; detail: string } | null> {
	const off = plugin.state === 'enabled';
	try {
		const answer = await (off ? disablePlugin(plugin.name) : enablePlugin(plugin.name));
		if (answer.success) {
			await refreshCommands();
			return null;
		}
		return off ? { said: `${plugin.name} is still on`, detail: answer.error ?? '' } : startFailure(plugin.name, answer.error ?? '');
	} catch (error) {
		return { said: parseApiError(error, off ? 'turning the plugin off' : 'turning the plugin on').message, detail: '' };
	}
}

beforeSignOut({
	settle: async () => true,
	drop: () => {
		asked = false;
		known = false;
		if (get(pluginCommands).length > 0) pluginCommands.set([]);
	}
});
