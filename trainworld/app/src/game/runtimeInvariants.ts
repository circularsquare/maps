// T-5477: the track model's runtime invariants (sim/src/track/invariants.rs), broken ones gathered here from the clock
// worker (workers/clockInvariants.ts) for the red pill (ui/InvariantPill.tsx). Never on in a published build unless the
// address asks (`?invariants=1`): players never see it.

import { signal } from "@preact/signals";
import type { InvariantBreak } from "../workers/protocolState";
import { clockTroubles } from "./diagnosticsExport";

declare const __TW_BUILD__: string | undefined;
declare const __TW_VERSION__: string | undefined;

export const INVARIANTS_ON = import.meta.env.DEV || location.port === "8800" || new URLSearchParams(location.search).get("invariants") === "1";

/** a break and how many times the worker has reported it (the idle sweep reports it again every lap) */
export interface SeenBreak extends InvariantBreak { count: number }
/** most kept, so a network broken everywhere still fits a copy */
const KEEP = 200;

const keyOf = (b: InvariantBreak) => `${b.inv}|${b.line}|${b.node}|${b.detail}`;
const seen = new Map<string, SeenBreak>();
const dismissed = new Set<string>();
/** the breaks shown: reported and not dismissed, first reported first */
export const invariantBreaks = signal<readonly SeenBreak[]>([]);

export function noteInvariants(breaks: readonly InvariantBreak[]) {
  for (const b of breaks) {
    const k = keyOf(b);
    const s = seen.get(k);
    if (s) s.count++;
    else if (seen.size < KEEP) seen.set(k, { ...b, count: 1 });
  }
  show();
}

function show() {
  invariantBreaks.value = [...seen].filter(([k]) => !dismissed.has(k)).map(([, b]) => ({ ...b }));
}

/** the breaks shown hidden until a new one comes */
export function dismissInvariants() {
  for (const b of invariantBreaks.peek()) dismissed.add(keyOf(b));
  show();
}

/** what Copy puts on the clipboard: the breaks with the build they came from and the worker's last troubles */
export function invariantsReport(): string {
  return JSON.stringify({
    task: "T-5477",
    build: typeof __TW_BUILD__ === "string" ? __TW_BUILD__ : "dev",
    version: typeof __TW_VERSION__ === "string" ? __TW_VERSION__ : "dev",
    url: location.href,
    at: new Date().toISOString(),
    breaks: invariantBreaks.peek(),
    clockTroubles: clockTroubles(),
  }, null, 2);
}
