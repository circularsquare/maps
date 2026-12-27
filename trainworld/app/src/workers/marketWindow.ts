// T-1735: a market window put onto a period's figures (docs/demand-runtime.md "The market's pairs in a window").
// No WASM, so a Node test runs it.

import { CRUSH_SCALE, FARE_SCALE, LOAD_SCALE, stepOf } from "./exactSum";
import type { PartSum } from "./demandWorkerState";

/** What is counted on the riders of a route node's stretch */
interface OnRiders { seg: PartSum; loadOfCrush: PartSum; fareX: PartSum; baseX: PartSum }
/** A period's sums over the whole network's route nodes, the riders by purpose in `parts` (`purposeParts`) */
export interface WindowSums extends OnRiders {
  board: PartSum; alight: PartSum;
  parts: { keys: string[]; seg: PartSum; board: PartSum; alight: PartSum; lean?: PartSum };
}

/** The share of `was` riders left at `now`: all of them where there were none, or where a window adds some (the added
 * riders bring nothing until the whole solve) */
const shareLeft = (was: number, now: number) => (was > 0 ? Math.min(1, Math.max(0, now / was)) : 1);

/**
 * `delta` (`marketBlocks`' blocks: a window's pairs' new loads less their old) added to `to`, in place. A window knows
 * its riders alone, so whatever is counted on the market's riders (its own figures, `market`, and its lean) keeps the
 * share of those riders the window leaves: left whole, it would be shared out over the few still on an emptied line.
 */
export function applyWindow(to: WindowSums, market: OnRiders, delta: readonly Float32Array[]) {
  const N = to.seg.length, [all, com, ...ev] = delta, { parts } = to;
  // (exact sums stay in whole steps, so split workers' parts still add up exactly)
  const whole = to.seg instanceof Float64Array;
  const term = (x: number, scale = LOAD_SCALE) => (whole ? stepOf(x, scale) : x);
  for (let k = 0; k < N; k++) {
    const gone = 1 - shareLeft(market.seg[k], market.seg[k] + term(all[k]));
    if (!gone) continue;
    to.loadOfCrush[k] -= term(market.loadOfCrush[k] * gone, CRUSH_SCALE);
    to.fareX[k] -= term(market.fareX[k] * gone, FARE_SCALE);
    to.baseX[k] -= term(market.baseX[k] * gone, FARE_SCALE);
  }
  // each held at 0 or more: a window's old loads can pass a node's own
  [to.seg, to.board, to.alight].forEach((v, b) => { for (let k = 0; k < N; k++) v[k] = Math.max(0, v[k] + term(all[b * N + k])); });
  const last = parts.keys.length - 1, kinds = Math.min(ev.length, last - 1), { lean } = parts;
  if (parts.keys[last] !== "longer") return;
  // the commutes to work, each everyday purpose to its own, the rest to the longer trips, as `purposeParts`
  [parts.seg, parts.board, parts.alight].forEach((v, b) => {
    for (let k = 0; k < N; k++) {
      let rest = term(all[b * N + k]);
      if (com) { const x = term(com[b * N + k]); v[k] = Math.max(0, v[k] + x); rest -= x; }
      for (let i = 0; i < kinds; i++) { const j = (1 + i) * N + k, x = term(ev[i][b * N + k]); v[j] = Math.max(0, v[j] + x); rest -= x; }
      const at = last * N + k, was = v[at];
      v[at] = Math.max(0, was + rest);
      if (lean) for (const j of [b * N + k, (3 + b) * N + k, (6 + b) * N + k]) lean[j] = term(lean[j] * shareLeft(was, v[at]));
    }
  });
}
