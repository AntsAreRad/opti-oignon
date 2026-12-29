/**
 * The garden's drawings the app serves (static/garden): one pixel in the
 * file for one drawn pixel, the same size by day and by night. By night
 * nothing is drawn around them: the black beasts and seeds are a little
 * lighter themselves.
 */
export const SPRITES = {
	allium: [72, 130],
	ants: [39, 36],
	apple: [90, 78],
	beetle: [94, 59],
	bugloss: [47, 102],
	bumblebee: [65, 53],
	cornflower: [47, 99],
	daisy: [47, 101],
	feather: [25, 82],
	hazel: [89, 77],
	hedgehog: [91, 52],
	knapweed: [44, 96],
	ladybird: [43, 27],
	leafbud: [42, 93],
	m_apple: [14, 13],
	m_bee: [14, 11],
	m_beetle: [15, 13],
	m_bud: [14, 14],
	m_daisy: [14, 14],
	m_feather: [14, 14],
	m_flower: [14, 13],
	m_ladybird: [14, 12],
	m_mushroom: [14, 14],
	m_onion: [14, 14],
	m_seed: [14, 11],
	m_worm: [14, 11],
	mushroom: [98, 91],
	mycelium: [140, 72],
	pepin: [93, 149],
	pepin_asleep: [93, 149],
	plot: [571, 225],
	redclover: [77, 90],
	ring: [69, 67],
	robin: [94, 71],
	s_apple: [39, 44],
	s_beetle: [49, 28],
	s_bud: [26, 47],
	s_clover: [39, 48],
	s_cornflower: [47, 47],
	s_daisy: [47, 47],
	s_knapweed: [38, 47],
	s_ring: [45, 45],
	seeds: [31, 27],
	small: [17, 26],
	small_asleep: [17, 26],
	sprout: [25, 29],
	whiteclover: [82, 83],
	worm: [67, 31]
} as const;

export type SpriteName = keyof typeof SPRITES;

/** Where a drawing is served, for the palette on screen. */
export function spriteSource(name: SpriteName, dark: boolean): string {
	return `/garden/${dark ? 'night' : 'day'}/${name}.png`;
}
