/**
 * Whether the thread follows what is written at its foot.
 *
 * It does until the reader goes up, and again once they are back near the
 * foot. Text that arrives faster than the page scrolls leaves the foot
 * further down for a moment: that is not the reader leaving.
 */

/** How far from the foot still counts as being there, in pixels. */
export const NEAR_FOOT = 100;

export interface Place {
	scrollTop: number;
	scrollHeight: number;
	clientHeight: number;
}

/** How much of the thread is under what is shown, in pixels. */
export function below(place: Place): number {
	return place.scrollHeight - place.scrollTop - place.clientHeight;
}

/** Whether the thread follows after a scroll to `now`, from `lastTop`, when it did (`was`) or not. */
export function follows(was: boolean, lastTop: number, now: Place): boolean {
	return below(now) < NEAR_FOOT || (was && now.scrollTop >= lastTop);
}
