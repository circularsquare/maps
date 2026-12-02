// T-4126: the track branch's build that 8800 serves beside the main one (tools/ops/snaptrack.py builds it with
// TW_CHANNEL=track; http://localhost:8800/trainworld/?track opens it). Both are on one origin, so the track build keeps
// its saves, settings and locks under names of its own and has no account: a game it saves never reaches the main
// build's saves list or the player's account.
//
// T-5215: the 0.5 beta channel (/trainsworld/beta/, TW_CHANNEL=beta or <meta name="tw-channel" content="beta"> from
// deploy.py, or ?channel=beta in dev). It keeps its own saves DB ("anitabuilder-beta") and prefixes only slot/update/
// score-game keys while sharing UI settings and account auth with 0.4.

declare const __TW_TRACK__: boolean | undefined;
declare const __TW_BETA__: boolean | undefined;
export const TRACK_BUILD = typeof __TW_TRACK__ !== "undefined" && __TW_TRACK__ === true;

const metaChannel = typeof document !== "undefined" ? document.querySelector<HTMLMetaElement>('meta[name="tw-channel"]')?.content : undefined;
const devQueryBeta = typeof location !== "undefined" && Boolean(import.meta.env?.DEV) && new URLSearchParams(location.search).get("channel") === "beta";
let betaChannel = !TRACK_BUILD && ((typeof __TW_BETA__ !== "undefined" && __TW_BETA__ === true) || metaChannel === "beta" || devQueryBeta);

/** True on the main thread when this page is running the beta channel. */
export const BETA_BUILD = betaChannel;
/** True on either thread; workers update this via `setBetaChannel` on init when the page detected beta at runtime. */
export function isBetaChannel(): boolean { return betaChannel; }
export function setBetaChannel(on: boolean): void { if (!TRACK_BUILD) betaChannel = on; }

/** The main build's saves database, which the track/beta builds only read. */
export const MAIN_SAVE_DB = "anitabuilder";
/** The beta channel's saves database, kept readable by live builds later so beta saves are never stranded. */
export const BETA_SAVE_DB = "anitabuilder-beta";
/** The active saves database name for this thread. */
export function saveDb(): string { return TRACK_BUILD ? "anitabuilder-track" : betaChannel ? BETA_SAVE_DB : MAIN_SAVE_DB; }
/** Main-thread saves database name (static). */
export const SAVE_DB = saveDb();
/** The other channel's saves database for on-demand cloning: 0.4 in beta, beta in live (when present), none in track. */
export const OTHER_SAVE_DB: string | null = TRACK_BUILD ? null : BETA_BUILD ? MAIN_SAVE_DB : BETA_SAVE_DB;
