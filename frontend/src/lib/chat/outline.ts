/** The outline of a long chat: the reader's questions, each by its first line, and the one being read. Pure. */

/** A chat has an outline from this many questions on. */
export const FROM = 5;
const LONGEST = 90;

export interface Question {
	/** Its place among the messages of the chat. */
	index: number;
	said: string;
}

/** The first line of a question that says something, cut at a word. */
function firstLine(content: string): string {
	const line = content.split('\n').find((one) => /[\p{L}\p{N}]/u.test(one))?.trim().replace(/\s+/g, ' ') ?? '';
	if (line.length <= LONGEST) return line;
	const cut = line.slice(0, LONGEST);
	const space = cut.lastIndexOf(' ');
	return `${cut.slice(0, space > LONGEST / 2 ? space : LONGEST).replace(/[\uD800-\uDBFF]$/, '')}...`;
}

/** The questions of a chat; none when it is too short to need an outline. */
export function outlineOf(messages: readonly { role: string; content?: string | null }[]): Question[] {
	const out: Question[] = [];
	messages.forEach((one, index) => {
		if (one.role === 'user') out.push({ index, said: firstLine(one.content ?? '') || 'A file' });
	});
	return out.length >= FROM ? out : [];
}

/** Which of the questions is being read: the last one whose top has passed `line`; the first above them all. */
export function readingAt(tops: readonly number[], line: number): number {
	return Math.max(0, tops.findLastIndex((top) => top <= line));
}
