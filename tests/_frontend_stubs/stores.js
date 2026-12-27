// Stand-in for $app/stores when a component is compiled for the server by
// tests/_frontend.ssr(). Each store honours the Svelte store contract by hand
// (subscribe calls back at once and returns an unsubscribe), so the stub has
// no dependency to resolve.

// The page's path is "/", or the one the component under test wrote in
// globalThis.__ooPath: whoever writes it takes it back.

function readable(value) {
	return {
		subscribe(run) {
			run(value);
			return () => {};
		}
	};
}

export const page = {
	subscribe(run) {
		run({
			url: new URL(`http://localhost${globalThis.__ooPath ?? '/'}`),
			params: {},
			route: { id: null },
			status: 200,
			error: null,
			data: {},
			form: null,
			state: {}
		});
		return () => {};
	}
};

export const navigating = readable(null);

export const updated = { ...readable(false), check: async () => false };

export function getStores() {
	return { page, navigating, updated };
}
