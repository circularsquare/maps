export {};

(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { window?: unknown }).window ??= { location, setTimeout, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};
