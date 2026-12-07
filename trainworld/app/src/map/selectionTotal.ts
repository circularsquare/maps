// A Total selection: its Homes answer and its Destinations answer as one. A local trip with
// both ends in the selection is in both, so Destinations adds only the others, by the legs the demand
// model counted inside it (`Flows.inside`). The regional market's trips are added as they are.

import type { FarEnd, Flows, PurposeTrips } from "../game/demand";
import type { PurposeFilter, PurposeKey } from "../game/purposes";
import { ROW_PURPOSES, rowModes } from "./purposeRows";

const FAR = ["farRail", "farWalk", "farDrive", "farNone"] as const;
const ALL = ["rail", "walk", "drive", "none"] as const;
const CUT = ["cutRail", "cutWalk", "cutDrive", "cutNone"] as const;

type Modes = [number, number, number, number];

/** A purpose one end has no trips of. */
const EMPTY: FarEnd = {
  rail: 0, walk: 0, drive: 0, none: 0, cells: new Uint32Array(0), farRail: new Float32Array(0), farWalk: new Float32Array(0),
  farDrive: new Float32Array(0), farNone: new Float32Array(0), cutRail: 0, cutWalk: 0, cutDrive: 0, cutNone: 0, inside: [0, 0, 0, 0],
};

const endOf = (f: Flows, purpose: PurposeFilter): FarEnd => (purpose === "all" ? f : f.byPurpose?.get(purpose) ?? EMPTY);

/** The legs by mode in both `h` and `w`. Never more than either has (a far end's rail is spread over
 * places, so it adds up only nearly to the near end's), so Total is never under a part. */
const inBoth = (h: FarEnd, w: FarEnd): Modes => ALL.map((k, m) => Math.max(0, Math.min(w.inside[m], h[k], w[k]))) as Modes;

/** `w` without its `shared` legs: its far cells outside the selection `chosen`, and its cut less the
 * part of `shared` in cells too small to be listed. */
function rest(w: FarEnd, shared: Modes, chosen: Set<number>): FarEnd {
  const slots = Array.from(w.cells.keys());
  const keep = slots.filter((k) => !chosen.has(w.cells[k])), inside = slots.filter((k) => chosen.has(w.cells[k]));
  const out = { ...w, cells: Uint32Array.from(keep, (k) => w.cells[k]) };
  for (let m = 0; m < 4; m++) {
    const listed = inside.reduce((sum, k) => sum + w[FAR[m]][k], 0);
    out[FAR[m]] = Float32Array.from(keep, (k) => w[FAR[m]][k]);
    out[CUT[m]] = Math.max(0, w[CUT[m]] - Math.max(0, shared[m] - listed));
    out[ALL[m]] = w[ALL[m]] - shared[m];
  }
  return out;
}

/** Two far ends as one, cells merged. */
function mergeFar(a: FarEnd, b: FarEnd): FarEnd {
  const at = new Map<number, number>(), cells: number[] = [];
  for (const f of [a, b]) for (const c of f.cells) if (!at.has(c)) (at.set(c, cells.length), cells.push(c));
  const far = FAR.map(() => new Float32Array(cells.length));
  for (const f of [a, b]) for (let m = 0; m < 4; m++) for (let k = 0; k < f.cells.length; k++) far[m][at.get(f.cells[k])!] += f[FAR[m]][k];
  return {
    rail: a.rail + b.rail, walk: a.walk + b.walk, drive: a.drive + b.drive, none: a.none + b.none,
    cells: Uint32Array.from(cells), farRail: far[0], farWalk: far[1], farDrive: far[2], farNone: far[3],
    cutRail: a.cutRail + b.cutRail, cutWalk: a.cutWalk + b.cutWalk, cutDrive: a.cutDrive + b.cutDrive, cutNone: a.cutNone + b.cutNone,
    inside: a.inside,
  };
}

/** The Destinations' rows for the timing charts, each mode cut as its purpose's legs were. */
function restRows(h: Flows, w: Flows): PurposeTrips[] {
  return w.purposes.map((p) => {
    // a row of no purpose finds none, so nothing of it is shared
    const key = ROW_PURPOSES.find(([, names]) => names.includes(p.name))?.[0] as PurposeKey;
    const part = endOf(w, key);
    const had = rowModes(ALL.map((k) => part[k])), shared = rowModes(inBoth(endOf(h, key), part));
    const share = had.map((v, m) => (v > 0 ? 1 - shared[m] / v : 1));
    return { name: p.name, outward: p.outward.map((v, m) => v.map((x) => x * share[m])), returning: p.returning.map((v, m) => v.map((x) => x * share[m])) };
  });
}

/** The legs of `purpose` in both ends by rail, walking, driving and no route: what comes off the sum of
 * a Total selection's two ends. */
export type Shared = (purpose: PurposeFilter) => Modes;

/** The selection `cells`' Total from its Homes answer `h` and its Destinations answer `w`: the far
 * end, and what the two ends share. */
export function totalFlows(h: Flows, w: Flows, cells: ArrayLike<number>): { f: Flows; shared: Shared } {
  const chosen = new Set(Array.from(cells));
  const shared: Shared = (purpose) => inBoth(endOf(h, purpose), endOf(w, purpose));
  const total = (purpose: PurposeFilter) => mergeFar(endOf(h, purpose), rest(endOf(w, purpose), shared(purpose), chosen));
  const keys = new Set([...(h.byPurpose?.keys() ?? []), ...(w.byPurpose?.keys() ?? [])]);
  const byPurpose = new Map(Array.from(keys, (k) => [k, total(k)]));
  // the timing charts sum rows of one name (ui/inspector/PurposeBreakdown.tsx)
  const f: Flows = { ...total("all"), version: h.version, end: h.end, purposes: [...h.purposes, ...restRows(h, w)], byPurpose };
  return { f, shared };
}
