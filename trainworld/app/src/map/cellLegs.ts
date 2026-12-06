// Held per-cell local trip legs for the viewed zone's current demand solve, shared by the station
// tool ("trips within 1 km") and the trip tool (snapping off zero-demand cells).

import { effect } from "@preact/signals";
import { activeCity, worldFrameEpoch } from "../game/cities";
import { cellModes, cityCells, demandView } from "../game/demand";
import { tool } from "../game/ui";

export type CellLegs = { key: string; xy: Float32Array; legs: Float32Array };

const needsLegs = (t: string) => t === "station" || t === "trip";

let held: CellLegs | null = null;
let asked = "";
let nextSeq = 0;
let heldSeq = 0;
let onReady: (() => void) | null = null;

// Drop held cells when the viewed zone or world frame changes (their coordinates are another set).
effect(() => { activeCity.value; worldFrameEpoch.value; held = null; asked = ""; });

export const heldLegs = (): CellLegs | null => held;

export function onLegsReady(fn: () => void) {
  onReady = fn;
}

/** Ask for the legs of the demand shown, unless held or asked already. An answer for an earlier
 * solve of the same zone is kept while nothing newer is held, and a failed ask retries 2 s later
 * while a tool that reads legs is active. */
export function askLegs() {
  const dv = demandView.peek();
  if (!dv || !needsLegs(tool.peek())) return;
  const scope = `${activeCity.peek()}:${worldFrameEpoch.peek()}`;
  const key = `${dv.version}:${dv.round}:${dv.day}:${scope}`;
  if (asked === key) return;
  asked = key;
  const seq = ++nextSeq;
  void Promise.all([cityCells(), cellModes("all")]).catch(() => [null, null] as const).then(([cells, m]) => {
    if (!cells || !m) {
      setTimeout(() => {
        if (asked !== key) return;
        asked = "";
        askLegs();
      }, 2000);
      return;
    }
    if (seq <= heldSeq || `${activeCity.peek()}:${worldFrameEpoch.peek()}` !== scope) return;
    const legs = new Float32Array(cells.n);
    for (const a of [m.homeRail, m.homeWalk, m.homeDrive, m.workRail, m.workWalk, m.workDrive, m.homeNone, m.workNone])
      for (let i = 0; i < Math.min(a.length, cells.n); i++) legs[i] += a[i];
    held = { key, xy: cells.xy, legs };
    heldSeq = seq;
    onReady?.();
  });
}
