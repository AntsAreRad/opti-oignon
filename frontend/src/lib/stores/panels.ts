/**
 * The panel open beside the conversation (Inspector or Automate), its tab
 * and its width. The rules live in lib/chat/panelState.ts.
 */

import { writable, type Readable } from 'svelte/store';
import { CLOSED, reducePanels, type PanelAction, type PanelState } from '$lib/chat/panelState';

const state = writable<PanelState>({ ...CLOSED });

/** Which panel is open, and the tab each one is on. */
export const panels: Readable<PanelState> = { subscribe: state.subscribe };

/** Applies one action to the panels. */
export function dispatchPanel(action: PanelAction): void {
	state.update((current) => reducePanels(current, action));
}

/** The panel's width in pixels, on a desktop. */
export const panelWidth = writable<number>(428);

export const PANEL_MIN_WIDTH = 320;
export const PANEL_MAX_WIDTH = 800;

/** Sets the width, kept between its bounds. */
export function setPanelWidth(width: number): void {
	panelWidth.set(Math.max(PANEL_MIN_WIDTH, Math.min(PANEL_MAX_WIDTH, width)));
}
