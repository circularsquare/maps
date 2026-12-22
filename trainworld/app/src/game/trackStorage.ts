// T-4126: in the track build (game/trackBuild.ts) localStorage and sessionStorage are views of the page's own under
// "track:", so its settings, last slot and sign-in never mix with the main build's on the same origin.
// T-5215: in the beta channel, only beta-specific slot, keep-state, update-banner and score-game keys are prefixed with
// the beta series' name; UI settings (trainworld-ui) and account auth/device (noritetsu.auth.v1, trainworld.device.v1) stay
// shared with the main game.
// Imported first by main.ts, before any module reads storage.

import { BETA_BUILD, BETA_CHANNEL, TRACK_BUILD } from "./trackBuild";

const TRACK_PREFIX = "track:";
const BETA_PREFIX = `${BETA_CHANNEL}:`;
const BETA_SCOPED_KEYS = new Set([
  "anitabuilder-save-slot",
  "anitabuilder-keep",
  "trainworld-update-dismissed",
  "trainworld.score-games.v1",
]);

function prefixed(s: Storage, prefix: string): Storage {
  const own = (): string[] => {
    const keys: string[] = [];
    for (let i = 0; i < s.length; i++) { const k = s.key(i); if (k?.startsWith(prefix)) keys.push(k.slice(prefix.length)); }
    return keys;
  };
  return {
    get length() { return own().length; },
    key: (i: number) => own()[i] ?? null,
    getItem: (k: string) => s.getItem(prefix + k),
    setItem: (k: string, v: string) => s.setItem(prefix + k, v),
    removeItem: (k: string) => s.removeItem(prefix + k),
    clear: () => { for (const k of own()) s.removeItem(prefix + k); },
  };
}

function betaScoped(s: Storage): Storage {
  const mapKey = (k: string) => (BETA_SCOPED_KEYS.has(k) ? BETA_PREFIX + k : k);
  const visible = (): string[] => {
    const keys: string[] = [];
    for (let i = 0; i < s.length; i++) {
      const k = s.key(i);
      if (!k || BETA_SCOPED_KEYS.has(k)) continue;
      keys.push(k.startsWith(BETA_PREFIX) && BETA_SCOPED_KEYS.has(k.slice(BETA_PREFIX.length)) ? k.slice(BETA_PREFIX.length) : k);
    }
    return keys;
  };
  return {
    get length() { return visible().length; },
    key: (i: number) => visible()[i] ?? null,
    getItem: (k: string) => s.getItem(mapKey(k)),
    setItem: (k: string, v: string) => s.setItem(mapKey(k), v),
    removeItem: (k: string) => s.removeItem(mapKey(k)),
    clear: () => { for (const k of visible()) s.removeItem(mapKey(k)); },
  };
}

if (typeof window !== "undefined") {
  if (TRACK_BUILD) {
    for (const name of ["localStorage", "sessionStorage"] as const) {
      try {
        const real = window[name];
        Object.defineProperty(window, name, { value: prefixed(real, TRACK_PREFIX), configurable: true });
      } catch { /* storage blocked: the page runs without it either way */ }
    }
    document.title = "track: " + document.title; // i18n-ignore: 8800 only
  } else if (BETA_BUILD) {
    try {
      const real = window.localStorage;
      Object.defineProperty(window, "localStorage", { value: betaScoped(real), configurable: true });
    } catch { /* storage blocked: the page runs without it either way */ }
    document.title = document.title + " (beta)"; // i18n-ignore: tab title
  }
}
