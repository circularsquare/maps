// Which game this page is: anything that reports where it came from (diagnostics, feedback, crash and play pings)
// reads it here. Main thread only: a worker learns beta from the page (trackBuild.ts).
import { BETA_BUILD, TRACK_BUILD } from "./trackBuild";

declare const __TW_BUILD__: string | undefined;
declare const __TW_VERSION__: string | undefined;

/** the build stamp, set by vite.config.ts at each build and each dev-server start */
export const BUILD = typeof __TW_BUILD__ === "string" ? __TW_BUILD__ : "dev";
/** the build's commit count, shown on the start menu; "dev" on a dev server. The release name is release.ts' */
export const VERSION = typeof __TW_VERSION__ === "string" ? __TW_VERSION__ : "dev";
export const CHANNEL: "live" | "beta" | "track" = TRACK_BUILD ? "track" : BETA_BUILD ? "beta" : "live";
