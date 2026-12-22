// T-4126: the track branch's build that 8800 serves beside the main one (tools/ops/snaptrack.py builds it with
// TW_CHANNEL=track; http://localhost:8800/trainworld/?track opens it). Both are on one origin, so the track build keeps
// its saves, settings and locks under names of its own and has no account: a game it saves never reaches the main
// build's saves list or the player's account.
//
// T-5215: the beta channel (/trainsworld/beta/, TW_CHANNEL=beta or <meta name="tw-channel" content="beta"> from
// deploy.py). It keeps its own saves DB and prefixes only slot/update/score-game keys while sharing UI settings and
// account auth with the main game. T-7482: each beta series has a name of its own (`BETA_CHANNEL`), so a series that has
// been released is taken into the main game's saves (`MERGED_BETA`) while the next one's stay apart.
//
// T-5340: on localhost and dev servers, where there is no /beta/ folder or beta.json, the URL previews either side:
// ?beta (or ?channel=beta) runs this build as the beta channel, ?beta=optin shows live 0.4's opt-in row.

declare const __TW_TRACK__: boolean | undefined;
declare const __TW_BETA__: boolean | undefined;
export const TRACK_BUILD = typeof __TW_TRACK__ !== "undefined" && __TW_TRACK__ === true;

const metaChannel = typeof document !== "undefined" ? document.querySelector?.<HTMLMetaElement>('meta[name="tw-channel"]')?.content : undefined;
// in a worker `location` is the worker script's, so this reads nothing there and the page passes beta on in init
const previewQuery = !TRACK_BUILD && typeof location !== "undefined"
  && (Boolean(import.meta.env?.DEV) || /^(localhost|127\.0\.0\.1)$/.test(location.hostname)) ? new URLSearchParams(location.search) : null;
const previewBeta = previewQuery != null && (previewQuery.get("channel") === "beta" || previewQuery.get("beta") === "" || previewQuery.get("beta") === "1");
let betaChannel = !TRACK_BUILD && ((typeof __TW_BETA__ !== "undefined" && __TW_BETA__ === true) || metaChannel === "beta" || previewBeta);

/** True on the main thread when this page is running the beta channel. */
export const BETA_BUILD = betaChannel;
/** T-5340: ?beta=optin on localhost, which shows live 0.4's beta opt-in row without beta.json or a past dismissal. */
export const PREVIEW_OPTIN = !BETA_BUILD && previewQuery?.get("beta") === "optin";

/** The page this one's channel switches to from its links: the beta folder or back up to 0.4 on the live site, the
 * same page with the preview switch flipped when previewing. */
export function otherChannelHref(): string {
  if (!previewBeta && !PREVIEW_OPTIN) return BETA_BUILD ? "../" : "beta/";
  const u = new URL(location.href);
  u.searchParams.delete("channel");
  u.searchParams.delete("beta");
  if (!BETA_BUILD) u.searchParams.set("beta", "1");
  return u.href;
}
/** True on either thread; workers update this via `setBetaChannel` on init when the page detected beta at runtime. */
export function isBetaChannel(): boolean { return betaChannel; }
export function setBetaChannel(on: boolean): void { if (!TRACK_BUILD) betaChannel = on; }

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
export function saveDb(): string { return TRACK_BUILD ? "anitabuilder-track" : betaChannel ? BETA_SAVE_DB : MAIN_SAVE_DB; }
/** Main-thread saves database name (static). */
export const SAVE_DB = saveDb();
/** The other channels' saves databases, which share this one's storage quota and account; none for the track build. */
export function otherSaveDbs(): string[] { return TRACK_BUILD ? [] : [MAIN_SAVE_DB, MERGED_BETA_DB, BETA_SAVE_DB].filter((name) => name !== saveDb()); }
