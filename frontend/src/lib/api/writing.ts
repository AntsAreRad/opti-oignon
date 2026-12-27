/** A project's long documents: kept, changed from the revision that was read, written a section at a time. */
import { apiDelete, apiGet, apiGetBlob, apiPost } from './client';

/** What a sentence stands on: a source sentence, one no longer in its file, one that says otherwise, the person's
 *  word that it needs none, the model's, or nothing. */
export type SentenceState = 'sourced' | 'lost' | 'differs' | 'own' | 'link' | 'bare';

export interface SourceSentence {
	file: string;
	first: number;
	last: number;
	page: string;
	/** The complete sentence, as the file has it. */
	said: string;
	lost: boolean;
}

export interface WrittenSentence {
	text: string;
	supports: SourceSentence[];
	own: boolean | 'link';
	differs: { kind: string; statement: string; sentence: string }[];
}

export interface PlannedSection {
	title: string;
	goal: string;
	points: string[];
	words: number;
	needs: string[];
	children: string[];
	blocks: string[];
}

export type Operation = { op: string } & Record<string, unknown>;

export interface SectionReport extends Partial<Record<SentenceState, number>> {
	/** Why nothing was written; '' when it was. */
	said: string;
	refused?: number;
	/** Sentences shown in the source's own words. */
	quoted?: number;
	/** The questions of the plan that no sentence of the files answers. */
	silent?: string[];
	/** The words of those questions that no file of the project holds. */
	absent?: string[];
	/** The questions another paragraph answers already with the only sentences found. */
	again?: string[];
	/** The questions whose passages hold no complete sentence that can be read. */
	blank?: string[];
	left_out?: number;
	/** The answer ended at its limit. */
	cut?: boolean;
}

export interface WritingJob {
	kind: 'plan' | 'write';
	state: 'running' | 'done' | 'stopped' | 'failed';
	section: string;
	done: number;
	total: number;
	reports: Record<string, SectionReport>;
	operations: Operation[];
	said: string;
	/** The project's files that are not indexed: the search does not read them. */
	unread: number;
}

export interface LongDocumentLine {
	id: string;
	project_id: string;
	title: string;
	revision: number;
	created_at: string;
	updated_at: string;
	undo: boolean;
	redo: boolean;
}

export interface LongDocument extends LongDocumentLine {
	document: {
		title: string;
		brief: string;
		roots: string[];
		sections: Record<string, PlannedSection>;
		blocks: Record<string, { sentences: WrittenSentence[] }>;
	};
	numbers: Record<string, string>;
	/** The sections with none inside, in the order they need each other. */
	order: string[];
	counts: Record<SentenceState, number>;
	states: Record<string, SentenceState[]>;
	job: WritingJob | null;
}

export interface SourcesFound {
	checked: number;
	/** How many are not in the files now, whenever they left. */
	gone: number;
	/** The files no longer in the project. */
	absent: string[];
	moved: number;
	lost: number;
	found: number;
	unread: string[];
	sections: string[];
	above: string[];
}

/** Two sentences of the document that say one thing two ways, each by its paragraph and its place in it. */
export interface Clash {
	here: [string, number];
	there: [string, number];
	differs: { kind: string; statement: string; sentence: string }[];
}

const at = (project: string, id = '', rest = '') =>
	`/api/projects/${encodeURIComponent(project)}/documents${id ? `/${encodeURIComponent(id)}` : ''}${rest}`;

export const listLongDocuments = (project: string) => apiGet<LongDocumentLine[]>(at(project));
export const createLongDocument = (project: string, title: string, brief: string) =>
	apiPost<LongDocument>(at(project), { title, brief });
export const readLongDocument = (project: string, id: string) => apiGet<LongDocument>(at(project, id));
export const readWritingJob = (project: string, id: string) =>
	apiGet<{ revision: number; job: WritingJob | null }>(at(project, id, '/job'));
export const deleteLongDocument = (project: string, id: string) =>
	apiDelete<{ status: string; failed: string[] }>(at(project, id));
export const changeLongDocument = (project: string, id: string, revision: number, operations: Operation[]) =>
	apiPost<LongDocument>(at(project, id, '/change'), { revision, operations });
export const changeParagraph = (project: string, id: string, revision: number, block: string, text: string) =>
	apiPost<LongDocument>(at(project, id, '/text'), { revision, block, text });
export const addParagraph = (project: string, id: string, revision: number, section: string, text: string) =>
	apiPost<LongDocument>(at(project, id, '/text'), { revision, section, text });
export const changeOwn = (project: string, id: string, revision: number, block: string, place: number, own: boolean) =>
	apiPost<LongDocument>(at(project, id, '/own'), { revision, block, at: place, own });
export const undoLongDocument = (project: string, id: string, revision: number, redo = false) =>
	apiPost<LongDocument>(at(project, id, '/undo'), { revision, redo });
export const askPlan = (project: string, id: string, model: string) =>
	apiPost<{ job: WritingJob }>(at(project, id, '/plan'), { model });
export const writeSections = (project: string, id: string, model: string, section?: string) =>
	apiPost<{ job: WritingJob }>(at(project, id, '/write'), { model, section: section ?? null });
export const stopWriting = (project: string, id: string) =>
	apiPost<{ stopping: boolean }>(at(project, id, '/stop'));
export const checkSources = (project: string, id: string) =>
	apiPost<LongDocument & { found: SourcesFound }>(at(project, id, '/sources'));
export const readClashes = (project: string, id: string) =>
	apiGet<{ revision: number; clashes: Clash[]; whole: boolean }>(at(project, id, '/clashes'));
export const longDocumentPage = (project: string, id: string) => apiGetBlob(at(project, id, '/page'));
