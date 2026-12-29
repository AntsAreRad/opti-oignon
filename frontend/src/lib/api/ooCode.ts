/** How `oo code` starts, and opening it in a terminal of this PC. */
import { apiGet, apiPost, apiPut } from './client';

export interface OoCodeChoices {
	/** Empty: the application's choice. */
	model: string;
	/** Empty: as the model does by itself. */
	think: '' | 'off' | 'low' | 'medium' | 'high';
	/** A command that must pass after each task; empty for none. */
	check: string;
	verify: boolean;
	colours: 'nord' | 'terminal';
}

/** The choices, and whether this page can open a terminal: it is on the PC itself, which has one. */
export const readOoCode = () => apiGet<OoCodeChoices & { opens: boolean }>('/api/oo-code');

/** Changes some of the choices; the others stay. */
export const chooseOoCode = (some: Partial<OoCodeChoices>) => apiPut<OoCodeChoices>('/api/oo-code', some);

export const openOoCode = (folder: string) => apiPost<{ opened: string }>('/api/oo-code/open', { folder });
