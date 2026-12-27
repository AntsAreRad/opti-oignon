/**
 * What the plugins are, in plain words: what each one does, when it acts, and why none can start.
 *
 * Pure and dependency-free: the panels call it, and it runs under Node as it is.
 */

/** One command a plugin takes, as its manifest declares it. */
export interface PluginCommand {
	command: string;
	usage: string;
	about: string;
	plugin?: string;
}

interface Described {
	hooks: readonly string[];
	permissions: readonly string[];
	commands?: readonly PluginCommand[];
}

/** When a plugin acts, in one line. */
export function whenItActs(plugin: Described): string {
	const says: string[] = [];
	if (plugin.hooks.includes('pre_inference')) says.push('reads each question before the model');
	if (plugin.hooks.includes('post_inference')) says.push('works on each answer');
	const words = [...new Set((plugin.commands ?? []).map((one) => one.command))];
	if (words.length > 0) says.push(`answers ${words.join(', ')}`);
	const line = says.join(', ');
	return line ? line[0].toUpperCase() + line.slice(1) : '';
}

const PERMISSIONS: Record<string, string> = {
	inference_content: 'Reads your questions and the answers',
	network_outbound: 'Reaches the internet',
	conversation_read: 'Asks to read conversations',
	conversation_write: 'Asks to change conversations',
	model_config_read: 'Asks to read the model settings',
	model_config_write: 'Asks to change the model settings',
	tool_register: 'Adds commands',
	pipeline_register: 'Adds pipeline steps',
	ui_panel_register: 'Adds a panel',
	filesystem_plugin_dir: 'Keeps files in its own folder',
	filesystem_read: 'Reads its own folder',
	filesystem_write: 'Writes in its own folder'
};

/** What a permission lets a plugin do; one the page does not know, by its name. */
export function permissionWords(permission: string): string {
	return PERMISSIONS[permission] ?? permission;
}

/** Why a plugin the user had on is off: its new version asks for more than they allowed. */
export function asksMore(permissions: readonly string[]): string {
	return `Off since its update, which asks for more: ${permissions.map(permissionWords).join(', ')}. Turn it on to allow it.`;
}

/** A failure to start in one sentence, and the machine's own words when there is more to read. */
export function startFailure(name: string, raw: string): { said: string; detail: string } {
	const detail = raw.trim();
	if (/bubblewrap|bwrap/i.test(detail)) {
		return { said: `${name} did not start: plugins run inside bubblewrap, and it does not work on this machine.`, detail };
	}
	const line = detail.split('\n')[0];
	return { said: `${name} did not start${line ? `: ${line}` : ''}`, detail: line === detail ? '' : detail };
}

/** The commands a text being typed may become: none once the words after a command are being written. */
export function suggested(text: string, commands: readonly PluginCommand[]): PluginCommand[] {
	const typed = text.trimStart().toLowerCase();
	if (!typed.startsWith('/') || typed.includes('\n')) return [];
	const exact = commands.filter((one) => fixed(one.usage).toLowerCase().startsWith(typed.trimEnd()));
	return typed.length > 1 && exact.some((one) => fixed(one.usage).toLowerCase() === typed) && exact.length === 1 ? [] : exact;
}

/** The part of a usage that is typed as it is: `/note delete <number>` gives `/note delete`. */
export function fixed(usage: string): string {
	return usage.split('<')[0].trimEnd();
}

/** What choosing a usage writes: ready to send, or with a space where its words go. */
export function written(usage: string): string {
	return usage.includes('<') ? `${fixed(usage)} ` : usage;
}

/** One setting a plugin declares, as the page draws it; `json` is one no field here fits. */
export interface SettingField {
	key: string;
	kind: 'choice' | 'switch' | 'number' | 'text' | 'json';
	name: string;
	about: string;
	options: string[];
	/** A string, a number or a boolean, by its kind. */
	// eslint-disable-next-line @typescript-eslint/no-explicit-any
	value: any;
}

/** A plugin's settings from what its manifest declares and what is saved, the declared default where nothing is. */
export function settingFields(schema: Record<string, unknown>, saved: Record<string, unknown>): SettingField[] {
	return Object.entries(schema).map(([key, raw]) => {
		const said = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
		const options = Array.isArray(said.enum) ? said.enum.map(String) : [];
		const kind = options.length > 0 ? 'choice'
			: said.type === 'boolean' ? 'switch'
			: said.type === 'integer' || said.type === 'number' ? 'number'
			: said.type === 'string' ? 'text' : 'json';
		const name = key.replaceAll('_', ' ');
		const value = Object.hasOwn(saved, key) ? saved[key] : said.default;
		return {
			key, kind, options, name: name[0].toUpperCase() + name.slice(1),
			about: typeof said.description === 'string' ? said.description.trim() : '',
			value: kind === 'json' ? JSON.stringify(value ?? null) : (value ?? (kind === 'switch' ? false : ''))
		};
	});
}

/** The settings to save, or what is wrong with one of them. A setting the page does not know stays as it was. */
export function settingValues(fields: readonly SettingField[], saved: Record<string, unknown>): { values: Record<string, unknown> } | { wrong: string } {
	const values = { ...saved };
	for (const field of fields) {
		if (field.kind === 'number') {
			const number = Number(field.value);
			if (String(field.value).trim() === '' || !Number.isFinite(number)) return { wrong: `${field.name}: a number is needed` };
			values[field.key] = number;
		} else if (field.kind === 'json') {
			try {
				values[field.key] = JSON.parse(String(field.value));
			} catch {
				return { wrong: `${field.name}: this is not valid JSON` };
			}
		} else values[field.key] = field.value;
	}
	return { values };
}

/** Whether a message may be a command: a slash and one word, not `/code`, which the chat keeps, nor a path. */
export function looksLikeCommand(text: string): boolean {
	const word = text.trim().split(/\s/)[0].toLowerCase();
	return word !== '/code' && /^\/[a-z][a-z0-9-]*$/.test(word);
}
