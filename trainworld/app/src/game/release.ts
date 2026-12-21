// T-5799: the game release a save was made in ("v0.4.7.2"), shown in Saved games and Community.

import { releaseSeries, visibleUpdates, type Update } from "../ui/updates";

/** The release this build is: the newest entry its channel sees in updates.ts (a beta entry on the beta), the same
 * one tools/deploy.py publishes it as. A build before the next entry is added (a dev or beta build) reads as the last
 * published release. A function, since the clock worker learns its channel at init. */
export const runningRelease = (): string => visibleUpdates()[0]?.version ?? "dev";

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

/** The release a save was made in: the one it records, else (a record from before stamping) the newest release
 * published by `at`; undefined before the first release and from the first stamping one on. Once the first stamping
 * release is published, an unstamped record from then on (an account backup, which carries no facts) may be from any
 * release, so it reads none. */
export function releaseOf(release: unknown, at: number): string | undefined {
  if (typeof release === "string" && release) return release;
  const updates = visibleUpdates();
  const stampedAt = Math.min(...updates.filter(isStamped).map((u) => Date.parse(u.at)));
  return at < stampedAt ? unstampedReleaseAt(updates, at) : undefined;
}

function unstampedReleaseAt(updates: Update[], at: number) {
  return updates.find((u) => !isStamped(u) && Date.parse(u.at) <= at)?.version;
}

// Beta builds cannot share, so even during the beta an unstamped share came from an earlier series.
export function shareRelease(row: { release?: string; at: number }): string | undefined {
  if (parts(row.release)) return row.release;
  const version = unstampedReleaseAt(visibleUpdates(), row.at * 1000);
  return version && releaseSeries(version);
}
