/**
 * The inside of a workspace, said from what the server lists: its files as a tree, what changed since they were put
 * in, and the commands that ran. Pure and dependency-free: it runs under Node as it is.
 */

export interface FileOf {
	path: string;
	size: number;
}

export interface Change {
	path: string;
	kind: 'added' | 'modified' | 'deleted';
}

export interface Ran {
	timestamp: number;
	command: string;
	return_code: number | null;
	blocked: boolean;
	timed_out: boolean;
}

export interface Row {
	path: string;
	name: string;
	depth: number;
	folder: boolean;
	mark: '' | 'new' | 'changed';
}

/** What one tree shows at once: a cloned project may hold tens of thousands of files. */
export const MOST_ROWS = 2000;

/** The rows of the tree: folders first, each closed until its path is in `open`. */
export function treeOf(files: readonly FileOf[], changes: readonly Change[], open: ReadonlySet<string>): Row[] {
	const marks = new Map(changes.map((one) => [one.path, one.kind === 'added' ? 'new' : 'changed'] as const));
	interface Folder {
		folders: Map<string, Folder>;
		files: string[];
	}
	const top: Folder = { folders: new Map(), files: [] };
	for (const file of files) {
		const parts = file.path.split('/');
		let at = top;
		for (const part of parts.slice(0, -1)) {
			let next = at.folders.get(part);
			if (!next) at.folders.set(part, (next = { folders: new Map(), files: [] }));
			at = next;
		}
		at.files.push(parts[parts.length - 1]);
	}
	const rows: Row[] = [];
	const sorted = (names: Iterable<string>) => [...names].sort((a, b) => a.localeCompare(b, 'en'));
	const walk = (folder: Folder, before: string, depth: number) => {
		for (const name of sorted(folder.folders.keys())) {
			const path = before + name;
			rows.push({ path, name, depth, folder: true, mark: '' });
			if (open.has(path)) walk(folder.folders.get(name)!, `${path}/`, depth + 1);
		}
		for (const name of sorted(folder.files)) {
			rows.push({ path: before + name, name, depth, folder: false, mark: marks.get(before + name) ?? '' });
		}
	};
	walk(top, '', 0);
	return rows;
}

/** The folders a path is in, so that it can be shown. */
export function foldersOf(path: string): string[] {
	const parts = path.split('/').slice(0, -1);
	return parts.map((_, index) => parts.slice(0, index + 1).join('/'));
}

/** The folders open at first: the ones that hold a change, or every one of a small workspace. */
export function openAtFirst(files: readonly FileOf[], changes: readonly Change[]): Set<string> {
	const shown = files.length <= 40 ? files : changes.filter((one) => one.kind !== 'deleted').slice(0, 40);
	return new Set(shown.flatMap((one) => foldersOf(one.path)));
}

/** The commands that ran since the workspace was opened, the last first, each with how it ended. */
export function doneIn(entries: readonly Ran[], since: number, most = 8): { command: string; ended: string; at: number }[] {
	return entries
		.filter((one) => one.timestamp >= since)
		.slice(-most)
		.reverse()
		.map((one) => ({
			command: one.command.split('\n')[0],
			at: one.timestamp,
			ended: one.blocked ? 'refused' : one.timed_out ? 'stopped, too long' : one.return_code === 0 ? 'worked'
				: one.return_code === null ? 'did not end' : `failed (${one.return_code})`
		}));
}

/**
 * Why a file read here cannot be written here, or nothing. The server gives text with its line ends made one kind, and
 * long files cut: either would be lost by writing back what was read.
 */
export function whyNotWritten(read: { content: string; size: number; truncated: boolean; is_binary: boolean }): string {
	if (read.is_binary) return 'It is not text.';
	if (read.truncated) return 'It is too long to be changed here: only its start is shown.';
	if (new TextEncoder().encode(read.content).length !== read.size) return 'Its line ends are of another kind, and would be lost.';
	return '';
}
