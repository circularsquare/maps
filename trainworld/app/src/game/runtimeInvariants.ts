// T-5477: the track model's runtime invariants (sim/src/track/invariants.rs), broken ones gathered here from the clock
// worker (workers/clockInvariants.ts) for the red pill (ui/InvariantPill.tsx). Never on in a published build unless the
// address asks (`?invariants=1`): players never see it.

import { EARTH_R } from "./frame";
import { signal } from "@preact/signals";
import type { InvariantBreak } from "../workers/protocolState";
import { BUILD, CHANNEL, VERSION } from "./buildInfo";
import { clockTroubles } from "./diagnosticsExport";
import { localExtras } from "./localExtras";

export const INVARIANTS_ON = localExtras() || new URLSearchParams(globalThis.location?.search).get("invariants") === "1";

interface Row {
  inv: string;
  cause: string;
  opening: boolean;
  count: number;
  examples: InvariantBreak[];
}

const seen = new Set<string>();
export const invariantBreaks = signal<readonly Row[]>([]);

function place(b: InvariantBreak) {
  // Different joins can share a location, so use the pieces and run when available.
  const join = b.detail.match(/pieces \d+ -> \d+, run \d+/);
  if (join) return join[0];
  if (!b.at) return b.node == null ? b.detail : "n" + b.node;
  const [lng, lat] = b.at, rad = Math.PI / 180;
  const y = Math.round(lat * rad * EARTH_R);
  return y + "," + Math.round(lng * rad * EARTH_R * Math.cos(y / EARTH_R));
}

export function noteInvariants(breaks: readonly InvariantBreak[]) {
  const rows = invariantBreaks.peek().slice();
  let changed = false;
  for (const b of breaks) {
    const cause = b.cause ?? "", opening = !!b.opening;
    const key = [b.inv, cause, b.line, place(b)].join("|");
    if (seen.has(key)) continue;
    seen.add(key);
    changed = true;
    let row = rows.find(r => r.inv === b.inv && r.cause === cause && r.opening === opening);
    if (!row) {
      row = { inv: b.inv, cause, opening, count: 0, examples: [] };
      rows.push(row);
    }
    row.count++;
    row.examples.push(b);
    row.examples.sort((a, b) => (b.size?.value ?? 0) - (a.size?.value ?? 0));
    if (row.examples.length > 20) row.examples.pop();
  }
  if (changed) invariantBreaks.value = rows.sort((a, b) => Number(a.opening) - Number(b.opening));
}

export function dismissInvariants() {
  invariantBreaks.value = [];
}

export function clearInvariants() {
  seen.clear();
  dismissInvariants();
}

export function invariantRows() {
  return invariantBreaks.peek().map(({ examples, ...row }) => ({ ...row, worst: examples[0] }));
}

/** what Copy puts on the clipboard: the breaks with the build they came from and the worker's last troubles */
export function invariantsReport(): string {
  return JSON.stringify({
    task: "T-5477",
    build: BUILD,
    version: VERSION,
    channel: CHANNEL,
    url: location.href,
    at: new Date().toISOString(),
    breaks: invariantBreaks.peek(),
    clockTroubles: clockTroubles(),
  }, null, 2);
}
