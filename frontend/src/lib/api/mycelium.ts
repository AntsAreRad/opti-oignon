/** The index as the Memory page draws it: which corpora there are, and the files of one with their links. */
import { apiGet } from './client';

export interface Corpus {
	corpus: string;
	name: string;
	kind: 'project' | 'folder' | 'corpus';
	/** False when its store could not be read: nothing else is said of it then. */
	read: boolean;
	files?: number;
	passages?: number;
	links?: number;
}

/** A file of the index, or a folder of it when there are too many files to draw. */
export interface IndexKnot {
	id: number;
	source: string;
	path: string;
	passages: number;
	/** A folder's files; a file has none. */
	files?: number;
	lines?: number;
	/** The file's own last change, in seconds. */
	changed?: number;
	said?: string;
}

export interface Growth {
	knots: IndexKnot[];
	/** From, to, and how many places name it, by the knots' places in the list. */
	links: [number, number, number][];
	files: number;
	passages: number;
	/** Files with no knot: a folder too wide to draw whole. */
	left: number;
}

export const listCorpora = () => apiGet<Corpus[]>('/api/mycelium');

export const readGrowth = (corpus: string, under = '') =>
	apiGet<Growth>(`/api/mycelium/${encodeURIComponent(corpus)}${under ? `?under=${encodeURIComponent(under)}` : ''}`);

/** The files closest in meaning to one of them, by the index's own vectors. */
export const readNear = (corpus: string, file: number) =>
	apiGet<{ id: number; path: string }[]>(`/api/mycelium/${encodeURIComponent(corpus)}/near/${file}`);
