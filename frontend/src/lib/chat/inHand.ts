/** "In hand": what a next message goes with, in one line, from what the server counted before it is written. Pure. */
import type { ContextInHand } from '$lib/types';

const counted = (files: number) => (files === 1 ? '1 file' : `${files} files`);

/** The line, without its first words; null when there is only the chat, and nothing to say of it. */
export function inHand(now: ContextInHand | null | undefined): string | null {
	if (!now) return null;
	const project = now.project.trim();
	const held = ['this chat'];
	if (project && now.instructions) held.push(`the instructions of ${project}`);
	if (project && now.files > 0) held.push(`${counted(now.files)} ${now.instructions ? 'of it' : `of ${project}`} to look in`);
	const long = now.whole === false ? ' The chat is longer than the model reads at once: some of its oldest messages may be left out.' : '';
	if (held.length === 1 && !long) return null;
	return `${held.join(', ')}.${long}`;
}
