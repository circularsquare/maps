(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
(globalThis as { document?: unknown }).document ??= { baseURI: "http://localhost/", documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {}, createElement: () => ({ style: {} }) };
(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};
// a second takes 5 ms here
export const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = ((f: () => void, ms = 0) => realTimeout(f, ms / 200)) as typeof setTimeout;
export const within = <T>(p: Promise<T>, ms: number) => Promise.race([p, new Promise<null>((r) => realTimeout(() => r(null), ms))]);
