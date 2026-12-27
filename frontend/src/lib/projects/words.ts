/** What the Projects pages say of a project, a file and its chats. Pure. */
import type { ModelInfo, ProjectInfo } from '$lib/types';

export type ProjectSort = 'updated' | 'name' | 'created';

export const isStarred = (project: ProjectInfo) => Boolean(project.settings?.starred);
export const isArchived = (project: ProjectInfo) => Boolean(project.settings?.archived);

/** The projects as listed: the archived ones only when asked for, the starred first, then in the order chosen. */
export function listed(projects: readonly ProjectInfo[], sort: ProjectSort, archived: boolean): ProjectInfo[] {
	const key = sort === 'created' ? 'created_at' : 'updated_at';
	return projects
		.filter((project) => archived || !isArchived(project))
		.sort(
			(a, b) =>
				Number(isStarred(b)) - Number(isStarred(a)) ||
				(sort === 'name' ? a.name.localeCompare(b.name) : (b[key] || '').localeCompare(a[key] || ''))
		);
}

export const counted = (count: number, one: string) => `${count} ${one}${count === 1 ? '' : 's'}`;

/** Whether a file added to the project is made searchable at once: yes, unless its settings say no. */
export const indexesFiles = (settings: Record<string, unknown> | undefined) => settings?.auto_index !== false;

/** The model a turn goes to while its own choice is automatic: the one its project names when it is installed and no
 *  preset is chosen, as the server decides; else the one in effect. */
export function automaticModel(
	project: ProjectInfo | null | undefined,
	preset: string | null,
	installed: readonly ModelInfo[],
	effective: string | null
): string {
	const wished = project?.settings?.default_model;
	const named = !preset && typeof wished === 'string' && installed.some((model) => model.name === wished);
	return named ? wished : (effective ?? '');
}
