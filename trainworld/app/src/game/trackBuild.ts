import { NEXT_CHANGES } from "./trackSpecs";

declare const __TW_BETA__: boolean | undefined;
export type Channel = "live" | "beta" | "next";

export function channelFor(host: string, search: string, dev: boolean, beta: boolean): Channel {
  if (dev || /^(localhost|127\.0\.0\.1)$/.test(host)) {
    const q = new URLSearchParams(search);
    if (q.get("channel") === "next") return "next";
    if (q.get("channel") === "beta" || q.get("beta") === "" || q.get("beta") === "1") return "beta";
  }
  return beta ? "beta" : "live";
}

// Workers see their own script URL and learn the page's channel in their first message.
export let channel: Channel = "live";
export function nextRules(): boolean { return channel === "next"; }
export function isBetaChannel(): boolean { return channel === "beta"; }
export function setChannel(value: Channel): void {
  if (channel !== value) {
    channel = value;
    if (nextRules()) for (const [row, changes] of NEXT_CHANGES) Object.assign(row, changes);
  }
}

const betaBuild = (typeof __TW_BETA__ !== "undefined" && __TW_BETA__)
  || (typeof document !== "undefined" && document.querySelector?.<HTMLMetaElement>('meta[name="tw-channel"]')?.content === "beta");
if (typeof window !== "undefined") setChannel(channelFor(location.hostname, location.search, Boolean(import.meta.env?.DEV), betaBuild));
export const BETA_BUILD = isBetaChannel();

/** The main game's page, for the beta's links back to it: the folder above on the live site, the same page without the
 * preview switch when previewing. Only a beta page links to another channel. */
export function otherChannelHref(): string {
  if (betaBuild) return "../";
  const u = new URL(location.href);
  u.searchParams.delete("channel");
  u.searchParams.delete("beta");
  return u.href;
}
/** The beta series this code publishes as: it names the beta's saves database, its localStorage prefix and its games on
 * the account. tools/deploy.py refuses a beta whose newest update is of another series. */
export const BETA_CHANNEL = "beta-0.6";
/** The beta series the main game has taken in: its saves are moved into the main database (saveFile.ts
 * `betaSavesMoved`) and its account games are the main game's. */
export const MERGED_BETA = "beta";

/** The main game's saves database. */
export const MAIN_SAVE_DB = "anitabuilder";
export const MERGED_BETA_DB = `anitabuilder-${MERGED_BETA}`;
const BETA_SAVE_DB = `anitabuilder-${BETA_CHANNEL}`;
/** The active saves database name for this thread. */
export function saveDb(): string { return nextRules() ? "anitabuilder-next" : isBetaChannel() ? BETA_SAVE_DB : MAIN_SAVE_DB; }
/** Main-thread saves database name (static). */
export const SAVE_DB = saveDb();
/** The other channels' saves databases, which share this one's storage quota and account; none for next. */
export function otherSaveDbs(): string[] { return nextRules() ? [] : [MAIN_SAVE_DB, MERGED_BETA_DB, BETA_SAVE_DB].filter((name) => name !== saveDb()); }
