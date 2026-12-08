// T-5799: the game release a save was made in ("v0.4.7.2"), shown on the saves menu's cards and versions.

import { UPDATES } from "../ui/updates";

/** The release this build is: the newest entry in updates.ts, the same one tools/deploy.py publishes it as. A build
 * before the next entry is added (a dev or beta build) reads as the last published release. */
export const RUNNING_RELEASE = UPDATES[0]?.version ?? "dev";

/** The first release whose saves record their own release (`SlotSummary.release`). */
const FIRST_STAMPED = "v0.5";

const parts = (r: unknown): number[] | null => typeof r === "string" && /^v\d+(\.\d+)*$/.test(r) ? r.slice(1).split(".").map(Number) : null;

/** Below 0 when `a` is the older release, above 0 when newer, 0 when the same; null when either is not a release
 * name. Compared number by number, so v0.4.7.10 is newer than v0.4.7.2. */
export function compareRelease(a: string, b: string): number | null {
  const x = parts(a), y = parts(b);
  if (!x || !y) return null;
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const d = (x[i] ?? 0) - (y[i] ?? 0);
    if (d) return d;
  }
  return 0;
}

const isStamped = (u: { version: string }) => (compareRelease(u.version, FIRST_STAMPED) ?? 0) >= 0;
/** Releases before stamping, newest first: a record without a release was written by one of these. */
const UNSTAMPED = UPDATES.filter((u) => !isStamped(u)).map((u) => ({ version: u.version, at: Date.parse(u.at) }));
/** When the first stamping release was published: an unstamped record from then on (an account backup, which carries
 * no facts) may be from any release, so it reads none. */
const STAMPED_AT = Math.min(...UPDATES.filter(isStamped).map((u) => Date.parse(u.at)));

/** The release a save was made in: the one it records, else (a record from before stamping) the newest release
 * published by `at`; undefined before the first release and from the first stamping one on. */
export function releaseOf(release: unknown, at: number): string | undefined {
  if (typeof release === "string" && release) return release;
  return at < STAMPED_AT ? UNSTAMPED.find((u) => u.at <= at)?.version : undefined;
}
