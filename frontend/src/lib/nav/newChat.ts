/**
 * New chat: Home, with its composer focused. Nothing is created here: the conversation is created when its first
 * message is sent. The sidebar, the shortcut and the palette's command all come through this.
 */
import { goto } from '$app/navigation';
import { DESTINATIONS, spaceHome } from './destinations';

/** Asks the composer on screen to take the focus. */
export const FOCUS_COMPOSER = 'opti-focus-composer';

export async function newChat(): Promise<void> {
	await goto(spaceHome('use', DESTINATIONS));
	window.dispatchEvent(new CustomEvent(FOCUS_COMPOSER));
}
