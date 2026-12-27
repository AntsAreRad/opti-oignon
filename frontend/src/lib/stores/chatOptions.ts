/**
 * Svelte stores for the composer's choices (model, preset, temperature and
 * the per-message options), and the model and preset lists they choose from.
 *
 * The chat store reads them when a message is sent: getChatOptions() turns
 * them into request fields through lib/chat/requestFields.ts, which builds
 * only fields of the server's ChatRequest.
 *
 * The quick sandbox and the coding agent start from the server's defaults,
 * read here and changed in the Workshop; the composer's pills choose for the
 * messages sent from this tab, and never write the server's default.
 */

import { writable, get } from 'svelte/store';
import type { ModelInfo, PresetInfo } from '$lib/types';
import { listModels, getEffectiveModel } from '$lib/api/models';
import { listPresets } from '$lib/api/presets';
import { getQuickSandboxStatus } from '$lib/api/sandbox';
import { getChatCodingStatus } from '$lib/api/codingAgent';
import { getSearchConfig } from '$lib/api/search';
import { chatOptions, type ChatOptions } from '$lib/chat/requestFields';
import { press, sent, UNKNOWN_MODES, type RunMode, type RunModes } from '$lib/chat/composerChoices';

// -- The user's choices --

const MODEL_KEY = 'oo-chat-model';

function rememberedModel(): string | null {
	try {
		return localStorage.getItem(MODEL_KEY) || null;
	} catch {
		return null;
	}
}

/** Manually selected model (null = automatic), kept in this browser: a reload does not hand the chat to another. */
export const selectedModel = writable<string | null>(rememberedModel());

selectedModel.subscribe((model) => {
	try {
		if (model) localStorage.setItem(MODEL_KEY, model);
		else localStorage.removeItem(MODEL_KEY);
	} catch {
		// A browser may refuse its storage: the choice then lasts as long as the page.
	}
});

/** Manually selected preset (null = automatic). */
export const selectedPreset = writable<string | null>(null);

/** Temperature (null = the preset's or the model's). */
export const temperature = writable<number | null>(null);

/** Whether presets are detected automatically. */
export const usePresets = writable<boolean>(true);

/** Thinking forced on for the next messages. */
export const thinkingEnabled = writable<boolean>(false);

/** Web search forced on for the next messages. */
export const webSearchEnabled = writable<boolean>(false);

/** Whether the server can search the web; true until it says otherwise. */
export const searchAvailable = writable<boolean>(true);

/** The quick sandbox and the coding agent: the server's defaults and the choices made here. */
export const runModes = writable<RunModes>(UNKNOWN_MODES);

/** Selected execution pipeline. null = auto. */
export const selectedExecPipeline = writable<string | null>(null);

// -- Lists --

/** The available models (loaded once). */
export const availableModels = writable<ModelInfo[]>([]);

/** The available presets (loaded once). */
export const availablePresets = writable<PresetInfo[]>([]);

/** The model in effect now. */
export const effectiveModel = writable<string>('');

/** Source of the effective model (auto_router, preset, forced, etc.). */
export const effectiveModelSource = writable<string>('');

/** The lists are loading. */
export const optionsLoading = writable<boolean>(false);

// -- Actions --

/** Load models and presets from the API. Called once on mount. */
export async function loadOptions(): Promise<void> {
	optionsLoading.set(true);
	try {
		const [modelsResp, presets, effective] = await Promise.allSettled([
			listModels(),
			listPresets(),
			getEffectiveModel(),
		]);

		if (modelsResp.status === 'fulfilled') {
			const models = modelsResp.value.models;
			availableModels.set(models);
			// A model removed since: the choice goes back to automatic. An empty list is an engine that did not answer.
			const chosen = get(selectedModel);
			if (chosen && models.length > 0 && !models.some((model) => model.name === chosen)) selectedModel.set(null);
		}
		if (presets.status === 'fulfilled') {
			availablePresets.set(presets.value);
		}
		if (effective.status === 'fulfilled') {
			effectiveModel.set(effective.value.model);
			effectiveModelSource.set(effective.value.source);
		}
	} finally {
		optionsLoading.set(false);
	}
}

/** Takes a server default as the server confirmed it; null when it is no longer known. */
export function adoptDefault(which: RunMode, fallback: boolean | null, available?: boolean): void {
	runModes.update((modes) => ({
		...modes,
		[which]: { ...modes[which], fallback, available: available ?? modes[which].available },
	}));
}

/** Reads what the composer's pills start from. A default that cannot be read stays unknown. */
export async function loadComposerDefaults(): Promise<void> {
	const [sandbox, coding, search] = await Promise.allSettled([
		getQuickSandboxStatus(),
		getChatCodingStatus(),
		getSearchConfig(),
	]);
	if (sandbox.status === 'fulfilled') adoptDefault('sandbox', sandbox.value.enabled, sandbox.value.available);
	else adoptDefault('sandbox', null);
	if (coding.status === 'fulfilled') adoptDefault('coding', coding.value.enabled, coding.value.available);
	else adoptDefault('coding', null);
	if (search.status === 'fulfilled') {
		const available = search.value.ddgs_available ?? true;
		searchAvailable.set(available);
		if (!available) webSearchEnabled.set(false);
	}
}

/** Presses the Sandbox or the Code pill. */
export function pressMode(which: RunMode): void {
	runModes.update((modes) => press(modes, which));
}

/**
 * Reset the user's choices. The server-wide defaults are the server's and
 * are not touched here.
 */
export function resetOptions(): void {
	selectedModel.set(null);
	selectedPreset.set(null);
	temperature.set(null);
	usePresets.set(true);
	thinkingEnabled.set(false);
	webSearchEnabled.set(false);
	runModes.update((modes) => ({
		sandbox: { ...modes.sandbox, choice: null },
		coding: { ...modes.coding, choice: null },
	}));
	selectedExecPipeline.set(null);
}

/** The options the next message sends: request fields, each only when chosen. */
export function getChatOptions(): ChatOptions {
	return chatOptions({
		model: get(selectedModel),
		preset: get(selectedPreset),
		temperature: get(temperature),
		usePresets: get(usePresets),
		think: get(thinkingEnabled),
		webSearch: get(webSearchEnabled),
		quickSandbox: sent(get(runModes).sandbox),
		chatCoding: sent(get(runModes).coding),
		execPipeline: get(selectedExecPipeline),
	});
}
