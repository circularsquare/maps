import { loadApp } from '../lib.mjs';

// The cache imports fare defaults, which initialize the city view from the URL.
globalThis.location ??= new URL('http://localhost/');
export const demandCache = await loadApp('src/workers/demandCache.ts');
