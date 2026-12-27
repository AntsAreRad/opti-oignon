/**
 * Where each drawing of the garden leads. A drawing always leads to the same
 * place, and the place suits what it does in a garden: the worm lives in the
 * soil among the mycelium's threads (Knowledge), a mushroom is the part of
 * that mycelium that shows (Memory), the ladybird clears the leaves (Verify),
 * the bee comes from outside (Network), the rings of a trunk are work done
 * over the years (Projects), apples are stored for the winter (Backup), the
 * hedgehog keeps watch at night (Security), a daisy opens by day and shuts at
 * night (Preferences), and every other plant is a specimen, as each chat has
 * one (Chats).
 */
import { DESTINATIONS } from '$lib/nav/destinations';
import type { SpriteName } from './sprites';

/**
 * A place of the app, or one of the three that are not a page of their own:
 * what is remembered, a new chat, and the last chat's pipelines.
 */
type Leads = 'chats' | 'projects' | 'preferences' | 'status' | 'knowledge' | 'verify' | 'network' | 'security' | 'backup' | 'memory' | 'ask' | 'pipelines';

export const DOORS: Partial<Record<SpriteName, Leads>> = {
	worm: 'knowledge',
	ladybird: 'verify',
	bumblebee: 'network',
	mushroom: 'memory',
	hedgehog: 'security',
	robin: 'status',
	s_ring: 'projects',
	apple: 'backup',
	s_apple: 'backup',
	daisy: 'preferences',
	s_daisy: 'preferences',
	seeds: 'ask',
	sprout: 'ask',
	ants: 'pipelines',
	leafbud: 'chats',
	hazel: 'chats',
	cornflower: 'chats',
	knapweed: 'chats',
	redclover: 'chats',
	s_clover: 'chats'
};

export interface Door {
	name: string;
	href: string;
	/** What a click does besides going there. */
	then: 'ask' | 'pipelines' | null;
}

export function doorOf(sprite: SpriteName): Door | null {
	const to = DOORS[sprite];
	if (!to) return null;
	if (to === 'memory') return { name: 'Memory', href: '/preferences?s=memory', then: null };
	if (to === 'ask') return { name: 'New chat', href: '/', then: 'ask' };
	if (to === 'pipelines') return { name: 'Pipelines', href: '/chat', then: 'pipelines' };
	const place = DESTINATIONS.find((one) => one.id === to);
	return place ? { name: place.label, href: place.href, then: null } : null;
}
