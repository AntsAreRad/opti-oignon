/**
 * The two panels beside a conversation, and which tab each one shows.
 *
 * The Inspector looks at the conversation (what it made, what it holds, its
 * context, its branches); Automate acts beside it (pipelines, an agent run,
 * the sandbox, plugins). One of them is open at a time, each keeps the tab
 * it was left on, and leaving the conversation closes whichever is open.
 *
 * Pure and dependency-free: the panels store holds the state and calls this
 * reducer, and it runs under Node as it is.
 */

export type PanelName = 'inspector' | 'automate';

export const INSPECTOR_TABS = ['artifacts', 'code', 'memory', 'context', 'branches'] as const;
export const AUTOMATE_TABS = ['pipelines', 'runs', 'agent', 'sandbox', 'plugins'] as const;

export type InspectorTab = (typeof INSPECTOR_TABS)[number];
export type AutomateTab = (typeof AUTOMATE_TABS)[number];

export interface PanelState {
	open: PanelName | null;
	inspector: InspectorTab;
	automate: AutomateTab;
}

export type PanelAction =
	/** The header's button: opens the panel, or closes it when it is the one open. */
	| { type: 'toggle'; panel: PanelName }
	/** Opens the panel that holds the tab, on that tab. */
	| { type: 'show'; tab: InspectorTab | AutomateTab }
	/** The close button, or Escape. */
	| { type: 'close' }
	/** The conversation was left. */
	| { type: 'leave' };

export const CLOSED: PanelState = { open: null, inspector: 'artifacts', automate: 'pipelines' };

/** The panel that holds a tab. */
export function panelOf(tab: string): PanelName | null {
	if ((INSPECTOR_TABS as readonly string[]).includes(tab)) return 'inspector';
	if ((AUTOMATE_TABS as readonly string[]).includes(tab)) return 'automate';
	return null;
}

export function reducePanels(state: PanelState, action: PanelAction): PanelState {
	switch (action.type) {
		case 'toggle':
			return { ...state, open: state.open === action.panel ? null : action.panel };
		case 'show': {
			const panel = panelOf(action.tab);
			if (panel === 'inspector') return { ...state, open: panel, inspector: action.tab as InspectorTab };
			if (panel === 'automate') return { ...state, open: panel, automate: action.tab as AutomateTab };
			return state;
		}
		case 'close':
			return state.open === null ? state : { ...state, open: null };
		case 'leave':
			return { ...CLOSED };
	}
}
