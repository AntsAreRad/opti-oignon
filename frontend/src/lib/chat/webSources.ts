/**
 * The pages an answer's web search gave it, as the server keeps them with the answer (`web_sources`): the number the
 * answer cites, the title, the address. Pure; anything outside that shape is left out, and never throws.
 */
import type { WebSource } from '$lib/types';

/** A page as the list shows it: `label` is its title, or its site when it has none. */
export interface SourceRow {
	n: number;
	label: string;
	site: string;
	url: string;
}

/** The site an address names; null for anything but an `http` or `https` address. */
export function siteOf(url: unknown): string | null {
	if (typeof url !== 'string') return null;
	try {
		const parsed = new URL(url);
		if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
		return parsed.hostname.replace(/^www\./, '') || null;
	} catch {
		return null;
	}
}

export function sourceRows(value: unknown): SourceRow[] {
	if (!Array.isArray(value)) return [];
	const rows: SourceRow[] = [];
	const seen = new Set<number>();
	for (const entry of value as (Partial<WebSource> | null)[]) {
		const n = entry?.n;
		const site = siteOf(entry?.url);
		if (typeof n !== 'number' || !Number.isInteger(n) || n < 1 || seen.has(n) || site === null) continue;
		seen.add(n);
		const title = typeof entry?.title === 'string' ? entry.title.trim() : '';
		rows.push({ n, label: title || site, site, url: entry?.url as string });
	}
	return rows;
}
