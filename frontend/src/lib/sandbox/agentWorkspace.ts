/**
 * The workspace an agent's run works in. The server takes only one tied to
 * the chat, and refuses every file and command of a run whose chat has none:
 * the user's Start ties a new, empty one to it then. Pure: the calls are
 * handed in.
 */

/** The three calls it needs, and the one that takes back what it made. */
export interface WorkspaceCalls {
	held(chat: string): Promise<{ session_id: string | null }>;
	make(): Promise<{ session_id: string }>;
	tie(chat: string, session: string): Promise<unknown>;
	drop(session: string): Promise<unknown>;
}

/** The chat's workspace, and whether it was made now. What fails is thrown, and leaves no workspace behind. */
export async function workspaceFor(
	chat: string,
	calls: WorkspaceCalls
): Promise<{ session: string; made: boolean }> {
	const { session_id: held } = await calls.held(chat);
	if (held) return { session: held, made: false };
	const { session_id: session } = await calls.make();
	try {
		await calls.tie(chat, session);
	} catch (failure) {
		await calls.drop(session).catch(() => {});
		throw failure;
	}
	return { session, made: true };
}
