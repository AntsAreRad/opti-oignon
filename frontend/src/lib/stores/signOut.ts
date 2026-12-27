/**
 * What must be settled before a sign-out, handed in by whoever holds it: work not saved yet is sent while the session
 * still stands, and nothing of one reader stays in the tab for the next.
 */
interface Held {
	/** Sends what is not saved; false when some could not be. */
	settle: () => Promise<boolean>;
	/** Lets go of everything that is the reader's own. */
	drop: () => void;
}

const holders: Held[] = [];

export function beforeSignOut(held: Held): void {
	holders.push(held);
}

export async function settled(): Promise<boolean> {
	return (await Promise.all(holders.map((one) => one.settle()))).every(Boolean);
}

export function dropAll(): void {
	holders.forEach((one) => one.drop());
}
