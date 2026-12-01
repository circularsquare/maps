// Commuter bubbles (T-097, SPEC 8), Anita's view: where commuters live (or
// work), as bubbles sized by people and coloured by how they travel, aggregated to H3 parents by
// zoom. A click on a bubble, or a long press and a drag over several, selects them (a
// `commuters` selection, so Escape and an empty click clear it): the map then shows the selected
// bubbles outlined and where those people work (or live) as bubbles, and the inspector lists them.
//
// Data is asked for, not pushed: `cellModes()` when the demand result changes (a solve's first
// estimate and its refined result, not the crowding rounds between), `flows(end, cells)` when the
// selection or the demand result changes. Whole-city aggregation runs in
// workers/commuters.worker.ts; the selection's few thousand cells are summed here. The bubbles
// show each new result as soon as it lands (T-906).

import { t } from "../i18n";
import { tPlace } from "../i18n/places";
import { computed, effect, signal } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { activeCity, cityById, getWorldFrame, viewedZone, worldFrameEpoch, type CityId } from "../game/cities";
import { lngLatToPack } from "../game/coords";
import { nearbyZones } from "../game/zones";
import { cellModes, cityCells, demandAskTurn, demandUpdating, demandView, flows, legsKey, type CellModes, type CityCells, type DemandView, type FarEnd, type Flows, type PurposeTrips } from "../game/demand";
import { count, wholeDistance } from "../game/format";
import { BUBBLE_ALPHA, bubbleSchemeKey, purposeColour3, purposeSchemeOn, setBubbleColours, setBubbleShade } from "../game/palette";
import { dealFlows } from "../game/farChunks";
import { GROUP_SAMPLE_SIDE, openFarTrip, tripOpenedFrom, type TripPlaces } from "../game/trip";
import { compass, stationNameNear } from "../game/places";
import { PURPOSE_CLASS, type PurposeFilter } from "../game/purposes";
import { tripWords } from "../ui/inspector/tripText";
import type { BubbleEnd, CommutersOneWay, Selection } from "../game/types";
import { display, purposeFilter, selection, mapShade, selectMode, shownDayPhrase, tool } from "../game/ui";
import { world } from "../game/world";
import { BUBBLE_DENSITY, DISC, RES_AREA_M2, type BubbleLevel, type Bubbles, type FromCommuters, type Moved, type Ready, type Summed, type ToCommuters } from "../workers/commutersProtocol";
import { aggregate, applyFold, discs, foldedInto, foldSmall, recolour, type Groups } from "./bubbles";
import { cityOverview, farAreaPerTrip, interBox, setNearPoint } from "./intercityView";
import { loadFailure, zoneFailures } from "../game/loading";
import { anchorVersion } from "./anchorVersion";
import { logShare, modeBar, purposeLines, type PurposeSplit } from "./modeBar";
import { addFinder, discAt, pointerAt, type Pointer } from "./demandHover";
import { bubbleLevel, LINE, type DemandOverlay } from "./demandOverlay";
import { anchor, anchorShift, kAtY, toLocal, type Anchor } from "./geo";
import { purposeRows, ROW_PURPOSES } from "./purposeRows";


export interface Place {
  name: string;
  riders: number;
}
/** A bubble selection as the inspector shows it. `far` is null while its far end is being asked for. */
/** `totals`: the selection's trip legs by train, walking, driving and no route (T-2215) */
export const commuterPick = signal<{ sel: Selection; totals: [number, number, number, number]; purposes?: PurposeTrips[]; far: { totals: [number, number, number, number]; places: Place[] } | null;
  /** the map's purpose filter the totals and far end count (T-158) */
  purpose?: PurposeFilter;
  /** the selection's centre, longitude and latitude (T-323) */
  at?: [number, number] } | null>(null);

/** T-1493: the focused zone's own bubbles are drawn */
const focusShown = signal(false);
/** T-1493: Homes or Destinations is on over a zone with figures whose bubbles are not drawn yet
 * (being asked for or built): the status tag says it is loading, as it does for the figures. */
export const bubblesWaiting = computed(() => display.value.commuters && !cityOverview.value && selection.value?.kind !== "commuters"
  && viewedZone.value !== null && viewedZone.value === activeCity.value && !focusShown.value && !!demandView.value
  && !loadFailure.value && !zoneFailures.value.has(activeCity.value));
/** T-1216, T-2523: a bubble selection whose far end is still to come; never where demand or the zone failed to
 * load, which leaves the answer never coming */
export const farWaiting = computed(() => {
  const sel = selection.value, pick = commuterPick.value;
  const failed = !!loadFailure.value || zoneFailures.value.has(activeCity.value);
  return sel?.kind === "commuters" && !failed && (pick?.sel !== sel || !pick.far);
});
const RETRY_MS = 1000, RETRY_MAX_MS = 8000;
/** T-2271: a bubble hover's mode bar is a quarter of the tag wide at 10 trips or fewer, the whole
 * tag at 100,000 or more, log scaled between */
const BAR_FLOOR = 0.25, BAR_LO = 10, BAR_HI = 100_000;

const STUB_ALPHA = 0.8;
/** Total's legs per cell, summed once per result (T-1903) */
const bothSums = new WeakMap<CellModes, Float32Array[]>();
/** One end's trip legs per cell: rail, walking, driving, no route (T-2215). */
const endModes = (m: CellModes, end: BubbleEnd): Float32Array[] => {
  if (end === "home") return [m.homeRail, m.homeWalk, m.homeDrive, m.homeNone];
  if (end === "work") return [m.workRail, m.workWalk, m.workDrive, m.workNone];
  let s = bothSums.get(m);
  if (!s) {
    s = ([[m.homeRail, m.workRail], [m.homeWalk, m.workWalk], [m.homeDrive, m.workDrive], [m.homeNone, m.workNone]] as const).map(([a, b]) => {
      const o = new Float32Array(a.length);
      for (let i = 0; i < a.length; i++) o[i] = a[i] + b[i];
      return o;
    });
    bothSums.set(m, s);
  }
  return s;
};
/** One end's trips per cell, all modes together. */
const endTotal = (m: CellModes, end: BubbleEnd): Float32Array => {
  const [a, b, c, d] = endModes(m, end);
  const o = new Float32Array(a.length);
  for (let i = 0; i < o.length; i++) o[i] = a[i] + b[i] + c[i] + d[i];
  return o;
};

/** The far end of a selection at `end`: Total's far end is both ends too. */
const otherEnd = (end: BubbleEnd): BubbleEnd => (end === "home" ? "work" : end === "work" ? "home" : "both");

/** Two directions' far ends as one (T-1903: a Total selection's), cells merged. */
function mergeFar(a: FarEnd, b: FarEnd): FarEnd {
  const at = new Map<number, number>(), cells: number[] = [];
  for (const f of [a, b]) for (const c of f.cells) if (!at.has(c)) (at.set(c, cells.length), cells.push(c));
  const n = cells.length, rail = new Float32Array(n), walk = new Float32Array(n), drive = new Float32Array(n), none = new Float32Array(n);
  for (const f of [a, b]) for (let k = 0; k < f.cells.length; k++) {
    const i = at.get(f.cells[k])!;
    (rail[i] += f.farRail[k]), (walk[i] += f.farWalk[k]), (drive[i] += f.farDrive[k]), (none[i] += f.farNone[k]);
  }
  return { rail: a.rail + b.rail, walk: a.walk + b.walk, drive: a.drive + b.drive, none: a.none + b.none, cells: Uint32Array.from(cells), farRail: rail, farWalk: walk, farDrive: drive, farNone: none,
    cutRail: a.cutRail + b.cutRail, cutWalk: a.cutWalk + b.cutWalk, cutDrive: a.cutDrive + b.cutDrive, cutNone: a.cutNone + b.cutNone };
}
function mergeFlows(h: Flows, w: Flows): Flows {
  let byPurpose: Flows["byPurpose"];
  if (h.byPurpose || w.byPurpose) {
    byPurpose = new Map();
    for (const k of new Set([...(h.byPurpose?.keys() ?? []), ...(w.byPurpose?.keys() ?? [])])) {
      const x = h.byPurpose?.get(k), y = w.byPurpose?.get(k);
      byPurpose.set(k, x && y ? mergeFar(x, y) : (x ?? y)!);
    }
  }
  // the timing charts sum rows of one name (ui/inspector/PurposeBreakdown.tsx)
  return { ...mergeFar(h, w), version: h.version, end: h.end, purposes: [...h.purposes, ...w.purposes], byPurpose };
}
/** The discs (`DISC` floats each) whose centres are in the box between two pointers: their indices. */
const discsIn = (discs: Float32Array, a: Anchor, p0: Pointer, p1: Pointer): number[] => {
  const [x0, y0] = toLocal(p0.lng, p0.lat, a), [x1, y1] = toLocal(p1.lng, p1.lat, a);
  const out: number[] = [];
  for (let i = 0; i < discs.length / DISC; i++) {
    const x = discs[i * DISC], y = discs[i * DISC + 1];
    if (x >= Math.min(x0, x1) && x <= Math.max(x0, x1) && y >= Math.min(y0, y1) && y <= Math.max(y0, y1)) out.push(i);
  }
  return out;
};
/** T-865: a group of bubbles is named by the station nearest its centre within this, m. */
const GROUP_NAME_M = 3000;

/** One stub per far disc (`LINE` floats, relative to `farA`), pointing at the selection's centre:
 * its discs' centres weighted by area. A single selected disc's edge stops the stub. */
function linesToward(near: Float32Array | null, nearA: Anchor, far: Float32Array, farA: Anchor): Float32Array | null {
  if (!near || !near.length) return null;
  let sx = 0, sy = 0, sw = 0;
  for (let i = 0; i < near.length; i += DISC) {
    const w = near[i + 2] ** 2;
    (sx += near[i] * w), (sy += near[i + 1] * w), (sw += w);
  }
  if (!(sw > 0)) return null;
  const [dx, dy] = anchorShift(nearA, farA);
  const tx = sx / sw + dx, ty = sy / sw + dy, tr = near.length === DISC ? near[2] : 0;
  const n = far.length / DISC, out = new Float32Array(n * LINE);
  for (let i = 0; i < n; i++) out.set([far[i * DISC], far[i * DISC + 1], far[i * DISC + 2], tx, ty, tr, 1, STUB_ALPHA, far[i * DISC + 3], far[i * DISC + 4], far[i * DISC + 5]], i * LINE);
  return out;
}

/** A selection's far end under the purpose filter (T-158); null: none of that purpose. */
function farOf(f: Flows, purpose: PurposeFilter): FarEnd | null {
  return purpose === "all" ? f : f.byPurpose?.get(purpose) ?? null;
}

type PurposeSplitArrays = { work: Float32Array; other: Float32Array; errands: Float32Array };

/** T-2892: `fe`'s trips per far cell, in `fe`'s order, for work and school, the rest, and errands and leisure.
 * `f` is the far end as dealt, so every purpose's cells line up with `fe`'s (game/farChunks.ts). */
function farPurposes(f: Flows, fe: FarEnd, purpose: PurposeFilter) {
  const n = fe.cells.length, work = new Float32Array(n), errands = new Float32Array(n), other = new Float32Array(n);
  const total = Float32Array.from({ length: n }, (_, k) => fe.farRail[k] + fe.farWalk[k] + fe.farDrive[k] + fe.farNone[k]);
  if (purpose === "all") {
    const at = new Map<number, number>();
    fe.cells.forEach((c, k) => at.set(c, k));
    const add = (part: FarEnd | undefined, into: Float32Array) => {
      if (part) part.cells.forEach((c, k) => { const i = at.get(c); if (i !== undefined) into[i] += part.farRail[k] + part.farWalk[k] + part.farDrive[k] + part.farNone[k]; });
    };
    add(f.byPurpose?.get("work"), work);
    add(f.byPurpose?.get("school"), work);
    add(f.byPurpose?.get("shopping"), errands);
    add(f.byPurpose?.get("social"), errands);
  } else if (PURPOSE_CLASS[purpose] === "work") work.set(total);
  else if (PURPOSE_CLASS[purpose] === "errands") errands.set(total);
  for (let k = 0; k < n; k++) other[k] = Math.max(0, total[k] - work[k] - errands[k]);
  return { work, other, errands };
}

/** T-2892: paint `d`, the discs of `g`, by purpose; `p` is the same trips summed as work (`train`), the
 * rest (`walk`), and errands and leisure (`drive`). A group `p` lacks keeps its colour. */
function tintByPurpose(d: Float32Array, g: Groups, p: Groups) {
  const at = new Map<number, number>();
  p.group.forEach((q, j) => at.set(q, j));
  g.group.forEach((q, i) => {
    const j = at.get(q);
    if (j === undefined) return;
    const c = purposeColour3(p.train[j], p.walk[j], p.drive[j]);
    (d[i * DISC + 3] = c[0] / 255), (d[i * DISC + 4] = c[1] / 255), (d[i * DISC + 5] = c[2] / 255);
  });
}


export const commuterStats = { nearbyMs: 0, nearbyBuilds: 0, nearbyShown: {} as Record<string, number>, cellsMs: 0, workerMs: 0, roundTripMs: 0, builds: 0, uploadMs: 0, selectMs: 0, flowsMs: 0, farMs: 0, farCells: 0, sumMs: 0,
  /** T-285: performance.now() when a selection's far end was asked for, its answer came, the
   * bubble worker's sums came and the far end was handed to the overlay */
  pickAt: 0, flowsAt: 0, summedAt: 0, farAt: 0,
  /** T-2756, dev server: the last focus change's kept legs against the result shown */
  kept: "",
  /** ?debug=1 (T-317): the city's bubbles on show, with the anchor their positions are relative to */
  probe: null as null | (() => { anchor: Anchor; totals: [number, number, number, number]; ms: number; levels: { discs: Float32Array; group: Uint32Array; purp: boolean; legs: Float32Array; fold: Uint32Array | null; shade: boolean; purpLegs: Float32Array | null }[] } | null),
  farProbe: null as null | (() => { anchor: Anchor; discs: Float32Array; near: Float32Array | null; group: Uint32Array; train: Float32Array; walk: Float32Array; drive: Float32Array } | null) };


export function startCommuterView(map: MlMap, view: DemandOverlay) {
  let focusSeen = activeCity.peek(), focusEpoch = 0, frameSeen = worldFrameEpoch.peek();
  let city: Ready | null = null;
  let worker: Worker | null = null;
  let workerReady: Promise<boolean> | null = null;
  /** each cell's world metres (the trip explorer's points, T-208) */
  let cellsWorld: Float32Array | null = null;
  /** a far end as drawn: grouped into at least `FAR_CHUNK` trips a bubble (T-909) */
  const dealtOf = (f: Flows, purpose: PurposeFilter) => (cellsWorld ? dealFlows(f, purpose, cellsWorld) : f);
  let nextId = 1;
  /** replies of every bubble worker (the focused zone's and the nearby zones'), by message id */
  const pending = new Map<number, (b: any) => void>();
  // Positions are measured from the draw anchor (map/geo.ts, T-317). A worker is told the anchor in
  // force with its cells and again whenever it has changed (`sync`, before anything is asked of it),
  // and every answer says which anchor it is relative to. Its cells come back each time (`Moved`),
  // for the selection's discs made here.
  const readies = new WeakMap<Worker, Ready>();
  const told = new WeakMap<Worker, number>();
  const sync = (w: Worker) => {
    const a = anchor();
    if (told.get(w) === a.version) return;
    told.set(w, a.version);
    const id = nextId++;
    pending.set(id, (m: Moved) => {
      const r = readies.get(w);
      // the cells are updated in place: the focused zone's and a nearby zone's both hold the one object
      if (!r || m.anchor.version < r.anchor.version) return;
      r.cellX = m.cellX;
      r.cellY = m.cellY;
      r.anchor = m.anchor;
      if (w === worker) drawPick();
    });
    const msg: ToCommuters = { kind: "anchor", id, anchor: a };
    w.postMessage(msg);
  };
  /** A bubble worker for one zone's cells: the focused zone's, or a nearby zone's (T-276). */
  const spawn = (cells: CityCells): { worker: Worker; ready: Promise<Ready> } => {
    const w = new Worker(new URL("../workers/commuters.worker.ts", import.meta.url), { type: "module" });
    const ready = new Promise<Ready>((done) => {
      w.onmessage = (e: MessageEvent<FromCommuters>) => {
        const m = e.data;
        if (m.kind === "ready") {
          readies.set(w, m);
          done(m);
        } else {
          pending.get(m.id)?.(m);
          pending.delete(m.id);
        }
      };
    });
    const f = getWorldFrame();
    const a = anchor();
    const msg: ToCommuters = { kind: "cells", xy: cells.xy.slice(), h3: cells.h3.slice(), frame: { kind: f.kind, lon: f.lon, lat: f.lat }, anchor: a };
    told.set(w, a.version);
    w.postMessage(msg, [msg.xy.buffer, msg.h3.buffer]);
    return { worker: w, ready };
  };
  const startWorker = (): Promise<boolean> =>
    (workerReady ??= (async () => {
      const epoch = focusEpoch;
      const cells = await cityCells();
      if (epoch !== focusEpoch) return false;
      if (!cells) {
        workerReady = null;
        return false;
      }
      const s = spawn(cells);
      worker = s.worker;
      cellsWorld = cells.xy;
      const ready = await s.ready;
      if (epoch !== focusEpoch) return false;
      city = ready;
      commuterStats.cellsMs = ready.ms;
      return true;
    })());

  // ---- the city's bubbles ----
  /** `src`: the solve the legs came from (`legsKey`, T-2508) */
  type ZoneShown = { dv: DemandView; end: BubbleEnd; purpose: PurposeFilter; bubbles: Bubbles; modes: CellModes; src: string };
  /** A zone's legs per cell for one result and purpose, and each end's bubbles built from them
   * (T-1904: kept per end, so Homes, Destinations and Total switch without a worker round trip) */
  type Built = { dv: DemandView; purpose: PurposeFilter; modes: CellModes; ends: Map<BubbleEnd, Promise<Bubbles>>; done: Map<BubbleEnd, Bubbles> };
  const newBuilt = (dv: DemandView, purpose: PurposeFilter, modes: CellModes): Built => ({ dv, purpose, modes, ends: new Map(), done: new Map() });
  /** `b`'s bubbles of one end, built in worker `w` once per draw anchor */
  function endBubbles(b: Built, end: BubbleEnd, w: Worker): Promise<Bubbles> {
    const p = b.ends.get(end);
    if (p) return p.then((r) => (r.anchor.version === anchor().version ? r : (b.ends.get(end) === p && (b.ends.delete(end), b.done.delete(end)), endBubbles(b, end, w))));
    const t0 = performance.now();
    const q = buildOn(w, end, endCells(b.modes, end)).then((r) => {
      if (b.ends.get(end) === q) b.done.set(end, r);
      if (w !== worker) return r; // a nearby zone's (its own counts below)
      commuterStats.workerMs = r.ms;
      commuterStats.roundTripMs = performance.now() - t0;
      commuterStats.builds++;
      return r;
    });
    b.ends.set(end, q);
    return q;
  }
  /** T-1904: while the result on show is a final one (no estimate, which the next round replaces), the
   * ends not on show are built too, one after another */
  const ENDS: BubbleEnd[] = ["home", "work", "both"];
  function buildRest(b: Built, w: Worker, live: () => boolean) {
    void (async () => {
      for (const e of ENDS) {
        if (!live() || !demandView.peek()?.final) return;
        if (!b.ends.has(e)) await endBubbles(b, e, w);
      }
    })();
  }
  /** whether bubbles already shown are the ones the current result, end and purpose would build */
  // (T-2508: while updating, a view of the same version may carry the zone's figures of another solve: a game load's
  // focus pool or an edit's local result put into the result shown before)
  const isCurrent = (s: ZoneShown, dv: DemandView, end: BubbleEnd, purpose: PurposeFilter, updating: boolean, zone?: CityId) =>
    s.dv.version === dv.version && s.dv.day === dv.day && s.end === end && s.purpose === purpose && (s.dv === dv || (updating && s.src === legsKey(zone))) && s.bubbles.anchor.version === anchor().version;
  let shown: ZoneShown | null = null;
  let built: Built | null = null;
  /** T-2756: zones focused before, newest last: their legs and bubbles of a final result, and the solve the legs came from */
  const keptBuilt = new Map<CityId, { built: Built; src: string }>();
  const KEPT_ZONES = 6;
  commuterStats.probe = () => (shown ? { anchor: shown.bubbles.anchor, totals: shown.bubbles.totals, ms: shown.bubbles.ms, levels: shown.bubbles.levels.map((l) => ({ discs: l.discs, group: l.group, purp: !!l.purp, legs: l.train.map((v, i) => v + l.walk[i] + l.drive[i] + l.none[i]), fold: l.fold ?? null,
    shade: !!l.shade, purpLegs: l.purp ? l.purp.work.map((v, i) => v + l.purp!.other[i] + l.purp!.errands[i]) : null })) } : null);
  let wanted = 0;
  // T-1493: an ask that ended without bubbles, and is still the newest, is made again after a wait
  // that doubles up to RETRY_MAX_MS, so the zone in view's bubbles always arrive
  const retry = signal(0);
  let tries = 0, retryTimer = 0;
  const again = (ask: number) => {
    if (ask !== wanted || retryTimer) return;
    retryTimer = window.setTimeout(() => {
      retryTimer = 0;
      if (ask !== wanted || shown) return;
      tries++;
      retry.value++;
    }, Math.min(RETRY_MAX_MS, RETRY_MS * 2 ** tries));
  };

  // ---- nearby zones' bubbles (T-276, docs/zones.md 6) ----
  // Up to three zones beside the focused one (game/zones.ts `nearbyZones`) show their bubbles too,
  // with the same look, end, purpose filter and day, so a zone line is not a cliff. Each has a
  // bubble worker of its own, built as the focused zone's are, and nothing else: no selection,
  // far end or inspector. A click on one focuses
  // its zone, which takes over its worker and bubbles.
  /** The worker builds the mode mix; bubbles are painted in the chosen scheme here (T-804). */
  const painted = (b: Bubbles): Bubbles => {
    const key = bubbleSchemeKey() + (purposeSchemeOn() && b.levels[0]?.purp ? "+p" : "");
    if ((b.coloured ?? "mode") !== key) {
      recolour(b.levels);
      b.coloured = key;
    }
    return b;
  };
  const zones = new Map<CityId, { worker: Worker | null; city: Ready | null; cellsWorld: Float32Array | null; start?: Promise<boolean> | null; ask: number; shown: ZoneShown | null; built: Built | null }>();
  const dropZone = (id: CityId) => {
    zones.get(id)?.worker?.terminate();
    zones.delete(id);
    view.setNearbyBubbles(id, null);
  };

  effect(() => {
    const focus = activeCity.value, frameNow = worldFrameEpoch.value;
    if (focus !== focusSeen || frameNow !== frameSeen) {
      // T-276: across a zone line the new focus's bubbles are usually built already as a nearby
      // zone's, and the old focus's become a nearby zone's: their workers and bubbles change hands
      const sameFrame = frameNow === frameSeen;
      if (!sameFrame) for (const id of [...zones.keys()]) dropZone(id);
      const adopted = zones.get(focus);
      if (adopted) {
        zones.delete(focus);
        view.setNearbyBubbles(focus, null);
      }
      const old = focusSeen, was = shown;
      // T-2756: the zone left keeps its final legs and bubbles for a return
      if (sameFrame && was && built && built.dv === was.dv && was.dv.final) {
        keptBuilt.delete(old);
        keptBuilt.set(old, { built, src: was.src });
        while (keptBuilt.size > KEPT_ZONES) keptBuilt.delete(keptBuilt.keys().next().value!);
      } else if (!sameFrame) keptBuilt.clear();
      if (sameFrame && worker && city && cellsWorld && !zones.has(old)) {
        const keep = was ? { dv: was.dv, end: was.end, purpose: was.purpose, bubbles: was.bubbles, modes: was.modes, src: was.src } : null;
        zones.set(old, { worker, city, cellsWorld, start: Promise.resolve(true), ask: 0, shown: keep, built });
        if (keep) view.setNearbyBubbles(old, painted(keep.bubbles).levels.map((l) => l.discs), keep.bubbles.anchor);
      } else worker?.terminate();
      focusSeen = focus; frameSeen = frameNow; focusEpoch++; wanted++;
      worker = null; workerReady = null; city = null; cellsWorld = null;
      shown = built = null;
      focusShown.value = false;
      near = far = null; nearDiscs = farDiscs = null; farCells = null;
      view.setBubbles([]); view.setDiscs("near", null); view.setDiscs("far", null); view.setLines("far", null);
      if (adopted?.worker && adopted.city && adopted.cellsWorld) {
        worker = adopted.worker; city = adopted.city; cellsWorld = adopted.cellsWorld;
        workerReady = Promise.resolve(true);
        const a = adopted.shown;
        if (a) {
          if (adopted.built?.modes === a.modes) built = adopted.built;
          else {
            built = newBuilt(a.dv, a.purpose, a.modes);
            built.ends.set(a.end, Promise.resolve(a.bubbles));
            built.done.set(a.end, a.bubbles);
          }
          showBubbles(a);
        }
      } else {
        adopted?.worker?.terminate();
        // T-2756: a return to a zone whose legs are kept for the result shown takes them, so its bubbles need no worker's
        // answer (after a memory restart those come only once the whole game is solved again: minutes on a big game)
        const k = keptBuilt.get(focus), dv = demandView.peek();
        if (import.meta.env.DEV) commuterStats.kept = k ? `${k.built.dv.version}/${k.built.dv.day}/${k.src} now ${dv?.version}/${dv?.day}/${legsKey(focus)}` : `none of ${[...keptBuilt.keys()]}`; // i18n-ignore
        if (k && dv && k.built.dv.day === dv.day && k.built.purpose === purposeFilter.peek()) {
          if (k.built.dv.version === dv.version && k.src === legsKey(focus)) {
            built = newBuilt(dv, k.built.purpose, k.built.modes);
            for (const [e, b] of k.built.done) { built.ends.set(e, Promise.resolve(b)); built.done.set(e, b); }
          }
          else if (!cityOverview.peek()) {
            // of an earlier result: shown while the result shown's are asked for, as a nearby zone's stay (T-1533); the
            // zone's cells are kept too (demandClient `cityCells`), so this asks the pool nothing
            const old = newBuilt(k.built.dv, k.built.purpose, k.built.modes), end = display.peek().commuterEnd, epoch = focusEpoch;
            for (const [e, b] of k.built.done) { old.ends.set(e, Promise.resolve(b)); old.done.set(e, b); }
            void (async () => {
              if (!(await startWorker()) || epoch !== focusEpoch || shown || !worker || cityOverview.peek()) return;
              const b = await endBubbles(old, end, worker);
              if (epoch !== focusEpoch || shown || display.peek().commuterEnd !== end || purposeFilter.peek() !== old.purpose || cityOverview.peek()) return;
              showBubbles({ dv: old.dv, end, purpose: old.purpose, bubbles: b, modes: old.modes, src: k.src });
            })();
          }
        }
      }
      commuterPick.value = null;
      if (selection.peek()?.kind === "commuters") selection.value = null;
    }
    anchorVersion.value; // the bubbles are measured from the draw anchor (T-317): again when it moves
    const d = display.value;
    const dv = demandView.value;
    const updating = demandUpdating.value;
    const sel = selection.value;
    const overview = cityOverview.value;
    // the city's bubbles give way to a selection's own, and to the one bubble per city zoomed far
    // out (T-186)
    view.setBubblesVisible(d.commuters && sel?.kind !== "commuters" && !overview);
    // one purpose's legs only under the map's purpose filter (T-158)
    const purpose = purposeFilter.value;
    if (shown && shown.purpose !== purpose) {
      // another purpose's bubbles would mislead while this one's are asked for: none meanwhile
      shown = null;
      focusShown.value = false;
      view.setBubbles([]);
      drawPick();
    }
    // T-879: do not spawn bubble workers or recolour hidden local bubbles while the city overview is on show
    if (!d.commuters || !dv || overview) return;
    const end = d.commuterEnd;
    // a solve's first estimate, and its refined result once the crowding rounds are done
    const settled = !!dv?.final;
    if (shown && isCurrent(shown, dv, end, purpose, updating)) {
      // T-1904: the other ends, once the figures on show are final
      if (settled && built && built.dv === shown.dv && worker) {
        const entry = built, w = worker, epoch = focusEpoch;
        buildRest(entry, w, () => built === entry && worker === w && epoch === focusEpoch);
      }
      return;
    }
    // T-1904: a switch to an end already built for the result on show takes it at once, also while a
    // newer result's legs are on their way (which then replace it as they would the other end's)
    if (shown && shown.end !== end) tries = 0; // a pick starts its retries at the shortest pause
    const stand = shown && shown.end !== end && built?.purpose === purpose && built.dv === shown.dv ? built.done.get(end) : undefined;
    if (stand && stand.anchor.version === anchor().version) showBubbles({ dv: built!.dv, end, purpose, bubbles: stand, modes: built!.modes, src: shown!.src });
    retry.value; // T-1493: asked again after an answer that did not come
    demandAskTurn.value; // (T-4501: a bare copy opened for a zone reached since the solve shown)
    const ask = ++wanted, epoch = focusEpoch;
    // T-1533: an answer overtaken by a newer ask still shows while the zone has no bubbles at all, so
    // estimates landing faster than bubbles are built do not keep the zone bare until the last one
    const overtaken = () => ask !== wanted && (!!shown || epoch !== focusEpoch || purposeFilter.peek() !== purpose);
    void (async () => {
      const src = legsKey();
      const same = built?.dv === dv && built.purpose === purpose;
      let modes = same ? built!.modes : null;
      if (!modes) {
        if (!(await startWorker())) return again(ask);
        modes = await cellModes(purpose);
        // null: the workers moved on (the next demandView asks again and the last bubbles stay), or
        // the zone is not in the result yet, or a worker was replaced meanwhile: asked again soon
        if (!modes) return again(ask);
        if (overtaken()) return;
        // the same legs (a result whose zone kept its figures) keep the ends already built
        built = built?.modes === modes && built.purpose === purpose ? { ...built, dv } : newBuilt(dv, purpose, modes);
      }
      const entry = built!;
      if (!(await startWorker())) return again(ask);
      // T-1544: the focus can move between the worker being ready and this, in the same task (a
      // loaded game's first state moves the draw anchor, then fits the camera): its worker is gone
      if (epoch !== focusEpoch || !worker || cityOverview.peek()) return;
      const w = worker;
      const b = await endBubbles(entry, end, w);
      if (overtaken() || display.peek().commuterEnd !== end || cityOverview.peek()) return;
      showBubbles({ dv, end, purpose, bubbles: b, modes, src });
      if (selection.peek()?.kind === "commuters") refreshPick();
      buildRest(entry, w, () => built === entry && worker === w && epoch === focusEpoch);
    })();
  });

  /** One end's legs per cell (rail, walking, driving, no route), copies to transfer to a worker. */
  const endCells = (m: CellModes, end: BubbleEnd) => endModes(m, end).map((a) => a.slice());
  /** Bubbles of one end from legs per cell (`endCells`; transferred), in worker `w`. */
  const buildOn = (w: Worker, end: BubbleEnd, cells: Float32Array[], unsmoothed = false, fold = true) => {
    const id = nextId++;
    sync(w);
    return new Promise<Bubbles>((done) => {
      pending.set(id, done);
      const msg: ToCommuters = { kind: "build", id, end, train: cells[0], walk: cells[1], drive: cells[2], none: cells[3], unsmoothed, fold };
      w.postMessage(msg, [msg.train.buffer, msg.walk.buffer, msg.drive.buffer, msg.none.buffer]);
    });
  };

  // a nearby zone's bubbles, rebuilt when the result, the end, the purpose filter or the day changes
  effect(() => {
    const ids = nearbyZones.value;
    const focus = activeCity.value;
    const d = display.value;
    const dv = demandView.value;
    const updating = demandUpdating.value;
    const settled = !!dv?.final;
    const purpose = purposeFilter.value;
    anchorVersion.value; // again at a new draw anchor (T-317)
    demandAskTurn.value; // (T-4501: as the zone in view's)
    const overview = cityOverview.value;
    // the focused zone's own entry is left for the focus change to take over (above)
    for (const id of [...zones.keys()]) if (!ids.includes(id) && id !== focus) dropZone(id);
    if (!d.commuters || !dv || overview) return;
    const end = d.commuterEnd;
    for (const id of ids) {
      if (id === focus) continue;
      let z = zones.get(id);
      if (!z) zones.set(id, (z = { worker: null, city: null, cellsWorld: null, ask: 0, shown: null, built: null }));
      const s = z.shown;
      if (s && isCurrent(s, dv, end, purpose, updating, id)) {
        const b = z.built, w = z.worker, entry = z;
        if (settled && b && b.dv === s.dv && w) buildRest(b, w, () => zones.get(id) === entry && entry.built === b && entry.worker === w);
        continue;
      }
      // another purpose's or end's bubbles would mislead: none meanwhile (a new result keeps the last)
      // (T-1904: an end already built for the result on show stands in at once)
      if (s && (s.purpose !== purpose || s.end !== end)) {
        const st = s.purpose === purpose && z.built?.dv === s.dv ? z.built.done.get(end) : undefined;
        if (st && st.anchor.version === anchor().version) {
          z.shown = { ...s, end, bubbles: st };
          view.setNearbyBubbles(id, painted(st).levels.map((l) => l.discs), st.anchor);
          ensurePurp();
        } else {
          z.shown = null;
          view.setNearbyBubbles(id, null);
        }
      }
      const entry = z, ask = ++entry.ask;
      const live = () => zones.get(id) === entry && entry.ask === ask;
      void (async () => {
        const t0 = performance.now();
        // its pack may still be loading (workers/demandClient.ts opens nearby zones); one worker a zone
        entry.start ??= (async () => {
          const cells = await cityCells(id);
          if (!cells || zones.get(id) !== entry) return (entry.start = null), false;
          const sp = spawn(cells);
          entry.worker = sp.worker;
          entry.cellsWorld = cells.xy;
          entry.city = await sp.ready;
          return true;
        })();
        if (!(await entry.start) || !live() || !entry.city) return;
        const src = legsKey(id);
        let kept = entry.built?.dv === dv && entry.built.purpose === purpose ? entry.built : null;
        if (!kept) {
          // null: the zone is not in the solve shown yet (opened since); the next result asks again
          const modes = await cellModes(purpose, id);
          if (!modes || !live() || !entry.worker) return;
          kept = entry.built = newBuilt(dv, purpose, modes);
        }
        const w = entry.worker, mine = kept;
        if (!w) return;
        const b = await endBubbles(mine, end, w);
        if (!live()) return;
        const modes = mine.modes;
        buildRest(mine, w, () => zones.get(id) === entry && entry.built === mine && entry.worker === w);
        entry.shown = { dv, end, purpose, bubbles: b, modes, src };
        view.setNearbyBubbles(id, painted(b).levels.map((l) => l.discs), b.anchor);
        ensurePurp();
        commuterStats.nearbyMs = performance.now() - t0;
        commuterStats.nearbyBuilds++;
        commuterStats.nearbyShown[id] = performance.now();
      })();
    }
  });
  // a new draw anchor goes to every worker at once, so their cells are measured from it for the
  // selection's discs even while no bubbles are being built
  effect(() => {
    anchorVersion.value;
    if (worker) sync(worker);
    for (const z of zones.values()) if (z.worker) sync(z.worker);
  });
  const showBubbles = (s: NonNullable<typeof shown>) => {
    shown = s;
    focusShown.value = true;
    tries = 0;
    view.setBubbles(painted(s.bubbles).levels.map((l) => l.discs), s.bubbles.anchor);
    commuterStats.uploadMs = view.uploadMs;
    ensurePurp();
  };

  // ---- colour by purpose (T-2886) ----
  // Only while the setting is on: the purposes' legs are asked for, one more build is made in the bubble worker
  // with work, the rest and errands and leisure as its three channels, and each disc takes its figures by group.
  // Bubbles keep their look until those are in. Turned off, every bubble drops them.
  const purpInflight = new WeakMap<Bubbles, Promise<boolean>>();
  /** the per-cell figures behind each bubbles' `purp`, for the selection's near discs (T-2892) */
  const cellPurp = new WeakMap<Bubbles, { end: BubbleEnd; work: Float32Array; other: Float32Array; errands: Float32Array }>();
  const attachPurp = (b: Bubbles, end: BubbleEnd, purpose: PurposeFilter, all: CellModes, w: Worker, zone?: CityId): Promise<boolean> => {
    const had = purpInflight.get(b);
    if (had) return had;
    if (b.levels[0]?.purp) return Promise.resolve(false);
    const run = (async () => {
      const total = endTotal(all, end);
      const n = total.length;
      let work: Float32Array = new Float32Array(n);
      const errands = new Float32Array(n);
      const cls = PURPOSE_CLASS[purpose];
      if (purpose === "all") {
        const [mw, mc, ms, ml] = await Promise.all([cellModes("work", zone), cellModes("school", zone), cellModes("shopping", zone), cellModes("social", zone)]);
        if (!mw || !mc || !ms || !ml) return false;
        work = endTotal(mw, end);
        const c = endTotal(mc, end), s = endTotal(ms, end), l = endTotal(ml, end);
        for (let i = 0; i < n; i++) (work[i] += c[i]), (errands[i] = s[i] + l[i]);
      } else if (cls === "work") work.set(total);
      else if (cls === "errands") errands.set(total);
      const other = new Float32Array(n);
      for (let i = 0; i < n; i++) other[i] = Math.max(0, total[i] - work[i] - errands[i]);
      const perCell = { end, work: work.slice(), other: other.slice(), errands: errands.slice() }; // `buildOn` hands its arrays to the worker
      const pb = await buildOn(w, end, [work, other, errands, new Float32Array(n)], true, false);
      if (!purposeSchemeOn() || pb.anchor.version !== b.anchor.version || pb.levels.length !== b.levels.length) return false;
      cellPurp.set(b, perCell);
      b.levels.forEach((l, li) => {
        // T-3505: the groups the bubbles fold, folded the same way
        const q = applyFold(pb.levels[li], l.fold), at = new Map<number, number>();
        q.group.forEach((g, j) => at.set(g, j));
        const take = (src: { train: Float32Array; walk: Float32Array; drive: Float32Array }) => {
          const o = { work: new Float32Array(l.group.length), other: new Float32Array(l.group.length), errands: new Float32Array(l.group.length) };
          l.group.forEach((g, i) => {
            const j = at.get(g);
            if (j === undefined) return;
            o.work[i] = src.train[j];
            o.other[i] = src.walk[j];
            o.errands[i] = src.drive[j];
          });
          return o;
        };
        l.purp = take(q);
      });
      return true;
    })().catch(() => false).finally(() => purpInflight.delete(b));
    purpInflight.set(b, run);
    return run;
  };
  const ensurePurp = () => {
    if (!purposeSchemeOn()) return;
    const done = (ok: boolean) => ok && purposeSchemeOn() && repaint();
    if (shown && worker) void attachPurp(shown.bubbles, shown.end, shown.purpose, shown.modes, worker).then(done);
    for (const [id, z] of zones) if (z.shown && z.worker) void attachPurp(z.shown.bubbles, z.shown.end, z.shown.purpose, z.shown.modes, z.worker, id).then(done);
    if (shown) ensureFarPurp();
  };
  const dropPurp = () => {
    const bubbles = new Set<Bubbles>();
    const add = (x: { built?: Built | null; shown?: { bubbles: Bubbles } | null }) => {
      if (x.shown) bubbles.add(x.shown.bubbles);
      for (const b of x.built?.done.values() ?? []) bubbles.add(b);
    };
    add({ built, shown });
    for (const z of zones.values()) add(z);
    for (const k of keptBuilt.values()) add({ built: k.built });
    for (const b of bubbles) {
      cellPurp.delete(b);
      for (const l of b.levels) delete l.purp;
    }
  };

  // the size slider in the settings pane scales every commuter bubble on the GPU (T-099)
  effect(() => view.setBubbleSize(display.value.bubbleSize));
  effect(() => view.setBubbleOpacity(display.value.bubbleOpacity));
  // T-936: with a bubble selected, every bubble full opacity and 2 px larger
  effect(() => view.setSelecting(selection.value?.kind === "commuters" || selection.value?.kind === "city", selection.value?.kind === "commuters"));
  effect(() => view.setBubbleDetail(display.value.bubbleDetail));
  // a new colour scheme (T-804): the bubbles on show are painted again without a rebuild
  const colourKey = computed(() => `${display.value.bubbleColours}${display.value.rampFrom}${display.value.rampTo}`);
  effect(() => {
    colourKey.value;
    const d = display.peek();
    setBubbleShade(mapShade.value);
    setBubbleColours(d.bubbleColours, d.rampFrom, d.rampTo);
    if (!purposeSchemeOn()) dropPurp();
    repaint();
    ensurePurp();
  });
  function repaint() {
    for (const [id, z] of zones) if (z.shown) view.setNearbyBubbles(id, painted(z.shown.bubbles).levels.map((l) => l.discs), z.shown.bubbles.anchor);
    if (!shown) return false;
    view.setBubbles(painted(shown.bubbles).levels.map((l) => l.discs), shown.bubbles.anchor);
    drawPick();
    return true;
  }

  // ---- hover ----
  // T-2271: the bar's width says the count's size too, on a log scale, never under a quarter
  // T-2908: `purp`, the bubble's trips by purpose where its colour is by purpose; without it the bar is by mode, as the colour is
  const bubbleTag = (end: BubbleEnd, tr: number, w: number, d: number, u: number, purp: PurposeSplit | null, ...rest: string[]) => {
    const width = BAR_FLOOR + (1 - BAR_FLOOR) * logShare(tr + w + d + u, BAR_LO, BAR_HI);
    const split = purp && purp.work + purp.other + purp.errands > 0 ? purposeLines(purp, width) : [modeBar(tr, w, d, u, width)];
    return [t("commuterView.bubble", { end, count: count(tr + w + d + u), words: tripWords(purposeFilter.peek()), when: shownDayPhrase.peek() }), ...split, ...rest];
  };
  /** disc `i` of a bubble level's figures by purpose, under the Purpose scheme */
  const levelPurp = (L: { purp?: PurposeSplitArrays }, i: number): PurposeSplit | null =>
    purposeSchemeOn() && L.purp ? { work: L.purp.work[i], other: L.purp.other[i], errands: L.purp.errands[i] } : null;
  /** group `g.group[i]`'s figures in `p`, summed as `tintByPurpose` takes them */
  const groupPurp = (g: Groups, i: number, p: Groups | null): PurposeSplit | null => {
    if (!p || !purposeSchemeOn()) return null;
    const j = p.group.indexOf(g.group[i]);
    return j < 0 ? null : { work: p.train[j], other: p.walk[j], errands: p.drive[j] };
  };
  addFinder(10, (p) => {
    if (!shown || !display.peek().commuters || cityOverview.peek()) return null;
    const sel = selection.peek();
    if (sel?.kind === "commuters") {
      let i = discAt(nearDiscs, p, nearAnchor, view.bubbleSize);
      if (i >= 0 && near) return bubbleTag(sel.end, near.train[i], near.walk[i], near.drive[i], near.none[i], groupPurp(near, i, nearByPurpose));
      i = discAt(farDiscs, p, farAnchor, view.bubbleSize);
      if (i >= 0 && far) return bubbleTag(otherEnd(sel.end), far.train[i], far.walk[i], far.drive[i], far.none[i], groupPurp(far, i, farByPurpose), t("commuterView.exploreTrip"));
      return null;
    }
    const L = shown.bubbles.levels[bubbleLevel(map.getZoom())];
    const i = discAt(L.discs, p, shown.bubbles.anchor, view.bubbleSize);
    if (i < 0) return null;
    return bubbleTag(shown.end, L.train[i], L.walk[i], L.drive[i], L.none[i], levelPurp(L, i), ...cityHint());
  });
  /** T-885: with a city selected, a bubble in another place opens the trips between them. */
  const cityHint = (): string[] => {
    const sel = selection.peek();
    if (sel?.kind !== "city") return [];
    const c = cityById(sel.city);
    return c.place === cityById(activeCity.peek()).place ? [] : [t("commuterView.exploreWith", { name: tPlace(c.id, c.name) })];
  };
  /** A nearby zone's bubble under the point (T-276): drawn under the focused zone's, shown with them. */
  const nearbyAt = (p: Pointer): { id: CityId; s: ZoneShown; i: number } | null => {
    const sel = selection.peek()?.kind;
    if (!display.peek().commuters || cityOverview.peek() || sel === "commuters") return null;
    const level = bubbleLevel(map.getZoom());
    for (const [id, z] of zones) {
      if (!z.shown || id === activeCity.peek()) continue;
      const i = discAt(z.shown.bubbles.levels[level].discs, p, z.shown.bubbles.anchor, view.bubbleSize);
      if (i >= 0) return { id, s: z.shown, i };
    }
    return null;
  };
  addFinder(9, (p) => {
    const hit = nearbyAt(p);
    if (!hit) return null;
    const L = hit.s.bubbles.levels[bubbleLevel(map.getZoom())], i = hit.i;
    return bubbleTag(hit.s.end, L.train[i], L.walk[i], L.drive[i], L.none[i], levelPurp(L, i), ...cityHint());
  });

  // ---- selecting bubbles ----
  /** The city's bubbles at the zoom on screen whose disc contains (or, for a box, whose centre is
   * in) the given area: their groups. */
  const groupsAt = (p: Pointer): number[] => {
    if (!shown) return [];
    const L = shown.bubbles.levels[bubbleLevel(map.getZoom())];
    const i = discAt(L.discs, p, shown.bubbles.anchor, view.bubbleSize);
    return i < 0 ? [] : [L.group[i]];
  };
  const foldedMemo = new WeakMap<BubbleLevel, Map<number, number[]>>();
  const foldedOf = (L: BubbleLevel): Map<number, number[]> => {
    let m = foldedMemo.get(L);
    if (!m) foldedMemo.set(L, (m = foldedInto(L.fold)));
    return m;
  };
  const groupsIn = (p0: Pointer, p1: Pointer): number[] => {
    if (!shown) return [];
    const L = shown.bubbles.levels[bubbleLevel(map.getZoom())];
    return discsIn(L.discs, shown.bubbles.anchor, p0, p1).map((i) => L.group[i]);
  };
  const selectGroups = (groups: number[], add: boolean): Extract<Selection, { kind: "commuters" }> | null => {
    if (!shown || !city || !groups.length) return null;
    const level = bubbleLevel(map.getZoom());
    const g = city.levels[level];
    const cells = new Set<number>();
    const cur = selection.peek();
    if (add && cur?.kind === "commuters" && cur.end === shown.end) for (const c of cur.cells) cells.add(c);
    // T-3505: a bubble's cells and those of the groups under a trip a day folded into it
    const folded = foldedOf(shown.bubbles.levels[level]);
    for (const q0 of groups) for (const q of [q0, ...(folded.get(q0) ?? [])]) for (let k = g.off[q]; k < g.off[q + 1]; k++) cells.add(g.members[k]);
    const prevAreas = add && cur?.kind === "commuters" ? cur.areas : 0;
    return { kind: "commuters", end: shown.end, cells: [...cells], areas: prevAreas + groups.length };
  };

  /**
   * The trip explorer for a selection and one of its far-end bubbles (T-208): from the selection's
   * busiest cell (most legs at its own end, under the purpose filter) to the far bubble's busiest
   * cell for this selection (most of its trips with the selection), homes to destinations whichever
   * end is selected. One cell a side because the explorer reads one place pair; the busiest is
   * where most of the trips the bubbles count start or end, where a bubble's drawn centre (their
   * weighted mean) can fall in a park or the water with nobody.
   */
  const farTrip = (sel: Extract<Selection, { kind: "commuters" }>, idx: number[]): Selection | null => {
    const fe = lastFlows?.sel === sel && shown ? farOf(dealtOf(lastFlows.f, shown.purpose), shown.purpose) : null;
    if (!fe || !far || !city || !cellsWorld || !shown || !idx.length || idx.some((i) => i >= far!.group.length)) return null;
    const g = city.levels[bubbleLevel(map.getZoom())];
    const qs = new Set(idx.map((i) => far!.group[i]));
    const end = pairEnd(sel, (f) => {
      const e = farOf(f, shown!.purpose);
      let n = 0;
      if (e) for (let k = 0; k < e.cells.length; k++) if (qs.has(g.groupOf[e.cells[k]])) n += e.farRail[k] + e.farWalk[k] + e.farDrive[k] + e.farNone[k];
      return n;
    });
    // each end's bubbles at the zoom on screen: their trips, and their busiest cell
    type Side = Map<number, { n: number; best: number; bestN: number }>;
    const tally = (side: Side, q: number, c: number, n: number) => {
      const s = side.get(q) ?? { n: 0, best: -1, bestN: 0 };
      s.n += n;
      if (n > s.bestN) (s.bestN = n), (s.best = c);
      side.set(q, s);
    };
    const farSide: Side = new Map(), nearSide: Side = new Map();
    for (let k = 0; k < fe.cells.length; k++) {
      const c = fe.cells[k], q = g.groupOf[c];
      if (qs.has(q)) tally(farSide, q, c, fe.farRail[k] + fe.farWalk[k] + fe.farDrive[k] + fe.farNone[k]);
    }
    const m = shown.modes;
    const [mt, mw, md, mu] = endModes(m, end);
    for (const c of sel.cells) tally(nearSide, g.groupOf[c], c, mt[c] + mw[c] + md[c] + mu[c]);
    const busiest = (side: Side) => [...side.values()].filter((s) => s.best >= 0).sort((a, b) => b.n - a.n);
    const farB = busiest(farSide), nearB = busiest(nearSide);
    const bestOf = (b: ReturnType<typeof busiest>) => b.reduce((x, s) => (s.bestN > x.bestN ? s : x), b[0]);
    if (!farB.length || !nearB.length) return null;
    const to = bestOf(farB).best, own = bestOf(nearB).best;
    const xy = cellsWorld;
    const at = (c: number): [number, number] => [xy[c * 2], xy[c * 2 + 1]];
    const pairOf = (n: number, f: number): { from: [number, number]; to: [number, number] } => (end === "home" ? { from: at(n), to: at(f) } : { from: at(f), to: at(n) });
    const trip: Selection = { kind: "trip", ...pairOf(own, to) };
    // T-586: the explorer counts the trips between the selection and every cell of the far bubbles,
    // as their hovers do
    const farCells: number[] = [];
    for (const q of qs) for (let k = g.off[q]; k < g.off[q + 1]; k++) farCells.push(g.members[k]);
    const places: TripPlaces = { end, near: Uint32Array.from(sel.cells), far: Uint32Array.from(farCells) };
    // T-865: several bubbles at an end: the busiest few a side, each to each, weighted by the near
    // bubble's trip legs times the far bubble's trips with the selection
    if (nearB.length > 1 || farB.length > 1) {
      /** the station nearest the trip-weighted centre of `cells`, if near enough to name them by */
      const centre = (cells: Iterable<number>, weight: (c: number) => number) => {
        let sx = 0, sy = 0, sw = 0;
        for (const c of cells) {
          const w = weight(c);
          (sx += xy[c * 2] * w), (sy += xy[c * 2 + 1] * w), (sw += w);
        }
        return sw > 0 ? stationNameNear(sx / sw, sy / sw, GROUP_NAME_M) : "";
      };
      const farN = new Map<number, number>();
      for (let k = 0; k < fe.cells.length; k++) if (qs.has(g.groupOf[fe.cells[k]])) farN.set(fe.cells[k], fe.farRail[k] + fe.farWalk[k] + fe.farDrive[k] + fe.farNone[k]);
      const samples = nearB.slice(0, GROUP_SAMPLE_SIDE).flatMap((a) => farB.slice(0, GROUP_SAMPLE_SIDE).map((b) => ({ ...pairOf(a.best, b.best), w: a.n * b.n })));
      places.group = {
        near: nearB.length, far: farB.length, samples,
        nearName: centre(sel.cells, (c) => mt[c] + mw[c] + md[c] + mu[c]),
        farName: centre(farN.keys(), (c) => farN.get(c) ?? 0),
      };
    }
    tripOpenedFrom.value = { trip, from: sel, places };
    return trip;
  };

  /** A click in the select tool: a bubble selection, or undefined to let the network have it. */
  const click = (px: number, py: number, add: boolean): Selection | undefined => {
    if (!display.peek().commuters || !shown || cityOverview.peek()) return undefined;
    const p = pointerAt(map, px, py);
    const sel = selection.peek();
    // A selection replaces the city's bubbles. Its near/far discs remain above the network,
    // but clicking them must not select an invisible city bubble underneath.
    if (sel?.kind === "commuters") {
      if (discAt(nearDiscs, p, nearAnchor, view.bubbleSize) >= 0) return sel;
      // a far-end bubble opens the trip explorer for the pair (T-208)
      const i = discAt(farDiscs, p, farAnchor, view.bubbleSize);
      return i >= 0 ? farTrip(sel, [i]) ?? sel : undefined;
    }
    const s = selectGroups(groupsAt(p), add && sel?.kind !== "city");
    if (s) return cityTrip(s) ?? s;
    // a nearby zone's bubble (T-276): its zone takes the focus, with this worker and these bubbles
    // (the focus change above), and the bubble is selected as one of the focused zone's
    const hit = nearbyAt(p);
    if (!hit) return undefined;
    activeCity.value = hit.id;
    const n = activeCity.peek() === hit.id && focusSeen === hit.id ? selectGroups(groupsAt(p), false) : null;
    return n ? cityTrip(n) ?? n : undefined;
  };

  /** T-885: with a city selected (zoomed in, under the local bubbles), bubbles picked in another
   * place open the trip explorer between them and that city; null otherwise. */
  const cityTrip = (s: Extract<Selection, { kind: "commuters" }>): Selection | null => {
    const sel = selection.peek();
    if (sel?.kind !== "city") return null;
    const c = cityById(sel.city), own = cityById(activeCity.peek());
    const one = oneEnd(s);
    const near = nearPoint(one);
    if (c.place === own.place || !near) return null;
    const p = lngLatToPack(c.center[0], c.center[1]);
    return openFarTrip(one, sel, near, [p.x, p.y], { place: c.place, gid: -1 });
  };
  /** T-1903: a Total selection as homes or destinations, whichever end has more of its trip legs,
   * for the market's trip explorer, which counts one way */
  const oneEnd = (s: Extract<Selection, { kind: "commuters" }>): CommutersOneWay => {
    if (s.end !== "both") return { ...s, end: s.end };
    let n = 0;
    if (shown) {
      const [ht, hw, hd] = endModes(shown.modes, "home"), [wt, ww, wd] = endModes(shown.modes, "work");
      for (const c of s.cells) n += ht[c] + hw[c] + hd[c] - wt[c] - ww[c] - wd[c];
    }
    return { ...s, end: n >= 0 ? "home" : "work" };
  };
  /** T-1903: a Total selection opens a far bubble's trips one way, homes or destinations, whichever
   * has more of the pair's trips (`n` counts them in one direction's answer) */
  const pairEnd = (sel: Extract<Selection, { kind: "commuters" }>, n: (f: Flows) => number): "home" | "work" => {
    if (sel.end !== "both") return sel.end;
    const p = lastFlows?.sel === sel ? lastFlows.parts : undefined;
    return p && n(p.work) > n(p.home) ? "work" : "home";
  };

  /** T-865: the far-end discs whose centres are in a box: their indices. */
  const farIn = (p0: Pointer, p1: Pointer): number[] => {
    return farDiscs ? discsIn(farDiscs, farAnchor, p0, p1) : [];
  };

  // A box: after a long press on a bubble, or at once with Shift held (T-865). On a city bubble or
  // a selected one it selects the bubbles whose centres are in it; with Shift and a selection,
  // started anywhere else, it takes the far-end bubbles in it and opens the trip explorer for them.
  const box = document.createElement("div");
  box.className = "demand-box";
  box.style.display = "none";
  map.getContainer().appendChild(box);
  // `ring`: armed by a long press
  let press: { x: number; y: number; timer: number; on: boolean; add: boolean; far: boolean; ring: boolean } | null = null;
  const LONG_MS = 300, STILL_PX = 6, RING_PX = 16;
  const canvas = map.getCanvasContainer();
  const rel = (e: MouseEvent) => {
    const r = map.getContainer().getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top] as const;
  };
  const boxOn = (p: NonNullable<typeof press>) => {
    p.on = true;
    map.dragPan.disable();
    map.getCanvas().style.cursor = "crosshair";
    box.style.display = "";
    // a long press arms with a ring at the pointer (T-908), until the drag draws the box
    const r = p.ring ? RING_PX / 2 : 0;
    box.classList.toggle("armed", p.ring);
    Object.assign(box.style, { left: p.x - r + "px", top: p.y - r + "px", width: 2 * r + "px", height: 2 * r + "px" });
  };
  const boxOff = () => {
    box.style.display = "none";
    box.classList.remove("armed");
    map.dragPan.enable();
    map.getCanvas().style.cursor = "";
  };
  // T-885: a selected city's view (zoomed out, no local bubbles) takes a Shift box over its other cities
  // T-4330: the Select tool's Demand bubbles mode draws the box at once, as Shift does
  const bubblePick = () => tool.peek() === "blueprint" && selectMode.peek() === "demand";
  const boxes = () => (tool.peek() === "select" || bubblePick()) && display.peek().commuters && ((!!shown && !cityOverview.peek()) || selection.peek()?.kind === "city");
  // MapLibre's own Shift-drag zoom (main.ts keeps it on in the select tool) is off from before its
  // handlers see the press (they listen on the canvas container too, registered first) until the
  // button is up
  let zoomOff = false;
  map.getContainer().addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !e.shiftKey || !canvas.contains(e.target as Node) || !boxes()) return;
    map.boxZoom.disable();
    zoomOff = true;
  }, true);
  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !boxes()) return;
    const [x, y] = rel(e);
    const sel = selection.peek();
    const at = pointerAt(map, x, y);
    const onNear = cityOverview.peek() ? false : sel?.kind === "commuters" ? discAt(nearDiscs, at, nearAnchor, view.bubbleSize) >= 0 : groupsAt(at).length > 0;
    const farBox = e.shiftKey && (sel?.kind === "commuters" || (sel?.kind === "city" && cityOverview.peek())) && !onNear;
    if (cityOverview.peek() && !farBox) return;
    // Without Shift a box starts only on a visible city or selected bubble: a long press on a
    // train, station, empty map or a far disc keeps its ordinary interaction.
    const now = e.shiftKey || bubblePick();
    if (!onNear && !now) return;
    const p = { x, y, on: false, add: e.shiftKey, far: farBox, timer: 0, ring: !now };
    press = p;
    if (now) boxOn(p);
    else p.timer = window.setTimeout(() => boxOn(p), LONG_MS);
  });
  // Escape drops a box being drawn and nothing changes (before main.ts's Escape clears the selection)
  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !press) return;
    clearTimeout(press.timer);
    if (press.on) boxOff();
    press = null;
    e.stopImmediatePropagation();
  }, true);
  // While a long press waits, MapLibre does not see the pointer's small moves (its drag pan listens
  // on the document, capture phase, and would start after 3 px, T-908); past STILL_PX the press is
  // a pan, and MapLibre's first move carries the whole distance from the press.
  window.addEventListener("mousemove", (e) => {
    const p = press;
    if (!p || p.on) return;
    const [x, y] = rel(e);
    if (Math.hypot(x - p.x, y - p.y) > STILL_PX) {
      clearTimeout(p.timer);
      press = null;
    } else e.stopPropagation();
  }, true);
  window.addEventListener("mousemove", (e) => {
    const p = press;
    if (!p?.on) return;
    const [x, y] = rel(e);
    if (box.classList.contains("armed") && Math.hypot(x - p.x, y - p.y) <= STILL_PX) return;
    box.classList.remove("armed");
    Object.assign(box.style, { left: Math.min(x, p.x) + "px", top: Math.min(y, p.y) + "px", width: Math.abs(x - p.x) + "px", height: Math.abs(y - p.y) + "px" });
  });
  window.addEventListener("mouseup", (e) => {
    if (zoomOff && tool.peek() === "select") map.boxZoom.enable();
    zoomOff = false;
    const p = press;
    press = null;
    if (!p) return;
    clearTimeout(p.timer);
    if (!p.on) return;
    boxOff();
    const [x, y] = rel(e);
    if (Math.hypot(x - p.x, y - p.y) <= STILL_PX) return; // a press in place: the click decides
    const p0 = pointerAt(map, p.x, p.y), p1 = pointerAt(map, x, y);
    const sel = selection.peek();
    if (p.far) {
      // the inter-region bubbles in the box, else the local far ones (T-881; the two models' trips
      // are not added together, and a box reaching past the zone's edge is aimed at the others)
      const t = interBox(p.x, p.y, x, y) ?? (sel?.kind === "commuters" ? farTrip(sel, farIn(p0, p1)) : null);
      if (t) selection.value = t;
      return;
    }
    const s = selectGroups(groupsIn(p0, p1), p.add);
    if (s) selection.value = cityTrip(s) ?? s;
  });

  // ---- the selection on the map and in the inspector ----
  let near: Groups | null = null, far: Groups | null = null;
  let nearDiscs: Float32Array | null = null, farDiscs: Float32Array | null = null;
  /** the anchors the near and far discs are relative to (T-317) */
  let nearAnchor: Anchor = anchor(), farAnchor: Anchor = anchor();
  /** the far end summed into every level (in the worker: up to ~80k cells), relative to `farAnchor` */
  let farCells: Groups[] | null = null;
  let flowAsk = 0, farTries = 0;
  let lastFlowKey: unknown = null;
  /** the selection's last far-end answer, every purpose in it (T-158) */
  let lastFlows: { sel: Selection; dv: DemandView | null; f: Flows; parts?: { home: Flows; work: Flows } } | null = null;
  /** what `farCells` was summed from */
  let farSource: { f: Flows; purpose: PurposeFilter } | null = null;
  /** T-2892: `of`, a `farCells`, summed again by purpose; only under the Purpose scheme */
  let farPurp: { of: Groups[]; levels: Groups[] } | null = null;
  /** the near and far discs' trips by purpose as drawn, for their hover (T-2908); null: they are in mode colours */
  let nearByPurpose: Groups | null = null, farByPurpose: Groups | null = null;
  let farPurpAsked: Groups[] | null = null;
  function ensureFarPurp() {
    const of = farCells;
    if (!purposeSchemeOn() || !of || !farSource || !worker || farPurp?.of === of || farPurpAsked === of) return;
    const fe = farOf(farSource.f, farSource.purpose);
    if (!fe) return;
    farPurpAsked = of;
    const split = farPurposes(farSource.f, fe, farSource.purpose);
    const id = nextId++;
    pending.set(id, (m: Summed) => {
      if (farPurpAsked === of) farPurpAsked = null;
      if (of !== farCells || !purposeSchemeOn()) return;
      farPurp = { of, levels: m.levels };
      drawPick();
    });
    const msg: ToCommuters = { kind: "sum", id, cells: fe.cells, train: split.work, walk: split.other, drive: split.errands };
    worker.postMessage(msg);
  }

  /** Near and far discs at the level on screen. */
  const drawPick = () => {
    const sel = selection.peek();
    if (!city || !shown || sel?.kind !== "commuters") {
      farAreaPerTrip.value = 0;
      near = far = nearDiscs = farDiscs = null;
      view.setDiscs("near", null);
      view.setDiscs("far", null);
      view.setLines("far", null);
      return;
    }
    const level = bubbleLevel(map.getZoom());
    const g = city.levels[level];
    const m = shown.modes;
    const [mt, mw, md, mu] = endModes(m, sel.end);
    const t = Float32Array.from(sel.cells, (c) => mt[c]), w = Float32Array.from(sel.cells, (c) => mw[c]), d = Float32Array.from(sel.cells, (c) => md[c]), u = Float32Array.from(sel.cells, (c) => mu[c]);
    // T-3505: folded as the city's bubbles are, among the selection's own
    const nf = foldSmall(aggregate(g, city.cellX, city.cellY, sel.cells, t, w, d, u));
    near = nf.groups;
    nearAnchor = city.anchor;
    nearDiscs = discs(near, 1 / BUBBLE_DENSITY[sel.end], BUBBLE_ALPHA, 2, nearAnchor);
    const nearPurp = purposeSchemeOn() ? cellPurp.get(shown.bubbles) : undefined;
    nearByPurpose = null;
    if (nearPurp && nearPurp.end === sel.end) {
      const of = (a: Float32Array) => Float32Array.from(sel.cells, (c) => a[c]);
      nearByPurpose = applyFold(aggregate(g, city.cellX, city.cellY, sel.cells, of(nearPurp.work), of(nearPurp.other), of(nearPurp.errands)), nf.fold);
      tintByPurpose(nearDiscs, near, nearByPurpose);
    }
    view.setDiscs("near", nearDiscs, nearAnchor);
    if (farCells) {
      far = farCells[level];
      // sized among themselves: the biggest about the area of a bubble's hexagon
      let max = 0;
      for (let i = 0; i < far.group.length; i++) max = Math.max(max, far.train[i] + far.walk[i] + far.drive[i] + far.none[i]);
      const perTrip = max > 0 ? (0.6 * RES_AREA_M2[level]) / max : 0;
      farDiscs = discs(far, perTrip, BUBBLE_ALPHA, 0, farAnchor);
      farByPurpose = purposeSchemeOn() && farPurp?.of === farCells ? farPurp.levels[level] : null;
      if (farByPurpose) tintByPurpose(farDiscs, far, farByPurpose);
      view.setDiscs("far", farDiscs, farAnchor);
      farAreaPerTrip.value = perTrip;
    } else {
      farAreaPerTrip.value = 0;
      far = farDiscs = null;
      view.setDiscs("far", null);
    }
    view.setLines("far", farDiscs ? linesToward(nearDiscs, nearAnchor, farDiscs, farAnchor) : null, farAnchor);
  };
  view.onLevel = () => drawPick();
  // ?debug=1 (T-586's check): the selection's far-end bubbles as drawn, with the anchor
  commuterStats.farProbe = () => (far && farDiscs ? { anchor: farAnchor, discs: farDiscs, near: nearDiscs, group: far.group, train: far.train, walk: far.walk, drive: far.drive, none: far.none } : null);

  /** The far end's places, named by the station nearest them. */
  const places = (fc: Groups[], A: Anchor): Place[] => {
    if (!city) return [];
    const a = fc[2]; // resolution 7, about 5 km²: places a player knows
    const st = (world.peek()?.save.stations ?? []).map((s) => ({ name: s.name, at: toLocal(s.lng, s.lat, A) }));
    const sel = selection.peek();
    // everything in the units of `A`, the anchor the far end was summed at
    const [sx, sy] = anchorShift(city.anchor, A);
    let cx = 0, cy = 0, n = 0;
    if (sel?.kind === "commuters") for (const c of sel.cells.slice(0, 2000)) (cx += city.cellX[c] + sx), (cy += city.cellY[c] + sy), n++;
    cx /= n || 1;
    cy /= n || 1;
    const byName = new Map<string, number>();
    // every area, not the biggest few: a row totals all the areas named for it (T-465)
    for (let i = 0; i < a.group.length; i++) {
      const tot = a.train[i] + a.walk[i] + a.drive[i] + a.none[i];
      if (tot <= 0) continue;
      let best = Infinity, name = "";
      for (const s of st) {
        const dd = Math.hypot(s.at[0] - a.x[i], s.at[1] - a.y[i]);
        if (dd < best) (best = dd), (name = s.name);
      }
      const k = kAtY(a.y[i], A);
      if (best > 3000 * k) name = `${wholeDistance(Math.hypot(a.x[i] - cx, a.y[i] - cy) / k)} ${compass(a.x[i] - cx, -(a.y[i] - cy))}`;
      byName.set(name, (byName.get(name) ?? 0) + tot);
    }
    return [...byName].map(([name, riders]) => ({ name, riders })).sort((p, q) => q.riders - p.riders);
  };

  /** T-3510: the selection's purpose rows with its trips with other places (map/purposeRows.ts); its
   * local rows alone when every purpose's legs cannot be had for one result after a few tries; null
   * while a solve is under way, when a purpose's regional part may lag all purposes' (each is kept
   * apart while the workers are busy) and the difference would show as inter-city trips: the rows
   * on show stay, and the result's final asks again (`refreshPick`) */
  const regionalRows = async (sel: Extract<Selection, { kind: "commuters" }>, f: Flows): Promise<PurposeTrips[] | null> => {
    for (let tries = 0; tries < 5; tries++) {
      if (!demandView.peek()?.final || demandUpdating.peek()) return null;
      const [all, ...ms] = await Promise.all([cellModes("all"), ...ROW_PURPOSES.map(([k]) => cellModes(k))]);
      if (selection.peek() !== sel) return f.purposes;
      if (all && ms.every((m) => m && m.version === all.version && m.day === all.day)) {
        const by = new Map(ROW_PURPOSES.map(([k], i) => [k, ms[i]!]));
        return purposeRows(f.purposes, sel.cells, (m) => endModes(m, sel.end), all, by, all.day);
      }
      await new Promise((done) => setTimeout(done, 1500));
    }
    return f.purposes;
  };

  const refreshPick = () => {
    const sel = selection.peek();
    if (sel?.kind !== "commuters" || !shown) return;
    const t0 = performance.now();
    const m = shown.modes;
    const [mt, mw, md, mu] = endModes(m, sel.end);
    const totals: [number, number, number, number] = [0, 0, 0, 0];
    for (const c of sel.cells) (totals[0] += mt[c]), (totals[1] += mw[c]), (totals[2] += md[c]), (totals[3] += mu[c]);
    // T-323: the selection's centre (longitude, latitude), its cells weighted by their trip legs, for
    // the panel's closest stations
    let at: [number, number] | undefined;
    if (cellsWorld) {
      let sx = 0, sy = 0, sw = 0;
      for (const c of sel.cells) {
        const wt = mt[c] + mw[c] + md[c];
        sx += cellsWorld[c * 2] * wt; sy += cellsWorld[c * 2 + 1] * wt; sw += wt;
      }
      if (sw > 0) at = getWorldFrame().toLonLat(sx / sw, sy / sw);
    }
    const prev = commuterPick.peek();
    const purpose = shown.purpose;
    const keepFar = prev?.sel === sel && prev.purpose === purpose ? prev.far : null;
    commuterPick.value = { sel, totals, far: keepFar, purposes: prev?.sel === sel ? prev.purposes : undefined, purpose, at };
    drawPick();
    commuterStats.selectMs = performance.now() - t0;
    // the far end: asked again when the selection or the demand result changes, and summed
    // again for another purpose filter from the answer in hand (T-158)
    const dv = demandView.peek();
    const key = [sel, dv, purpose, anchor().version]; // the far end is summed again at a new draw anchor (T-317)
    if ((lastFlowKey as unknown[] | null)?.every((v, i) => v === key[i])) return;
    lastFlowKey = key;
    if (prev?.sel !== sel) farTries = 0;
    const ask = ++flowAsk;
    const t1 = performance.now();
    commuterStats.pickAt = t1;
    const both = async (cells: Uint32Array) => {
      const [h, w] = await Promise.all([flows("home", cells), flows("work", cells)]);
      return h && w ? { f: mergeFlows(h, w), parts: { home: h, work: w } } : null;
    };
    const answer = lastFlows?.sel === sel && lastFlows.dv === dv ? Promise.resolve({ f: lastFlows.f, parts: lastFlows.parts })
      : sel.end === "both" ? both(Uint32Array.from(sel.cells)) : flows(sel.end, Uint32Array.from(sel.cells)).then((f) => (f ? { f, parts: undefined } : null));
    void answer.then(async (got) => {
      if (ask !== flowAsk || selection.peek() !== sel || !worker) return;
      // null: the workers moved on, or (T-2523) hold no solve of the result shown yet (a cached result's, until
      // its fresh solve is sent): while a solve runs it is asked again soon, else at the next demand result
      if (!got) {
        if (demandUpdating.peek()) window.setTimeout(() => { if (ask === flowAsk && selection.peek() === sel) { lastFlowKey = null; refreshPick(); } }, Math.min(RETRY_MAX_MS, RETRY_MS * 2 ** farTries++));
        return;
      }
      farTries = 0;
      const f = got.f;
      lastFlows = { sel, dv, f, parts: got.parts };
      commuterStats.flowsAt = performance.now();
      commuterStats.flowsMs = commuterStats.flowsAt - t1;
      const fe = farOf(dealtOf(f, purpose), purpose);
      commuterStats.farCells = fe?.cells.length ?? 0;
      const ft: [number, number, number, number] = fe ? [fe.rail - fe.cutRail, fe.walk - fe.cutWalk, fe.drive - fe.cutDrive, fe.none - fe.cutNone] : [0, 0, 0, 0];
      // summed into the bubble levels in the worker, not here
      const id = nextId++;
      const summed = await new Promise<Summed>((done) => {
        pending.set(id, done);
        const none = new Float32Array(0);
        const msg: ToCommuters = { kind: "sum", id, cells: fe?.cells ?? new Uint32Array(0), train: fe?.farRail ?? none, walk: fe?.farWalk ?? none, drive: fe?.farDrive ?? none, none: fe?.farNone ?? none };
        sync(worker!);
        worker!.postMessage(msg);
      });
      if (ask !== flowAsk || selection.peek() !== sel) return;
      const t2 = performance.now();
      commuterStats.summedAt = t2;
      farCells = summed.levels;
      farSource = { f: dealtOf(f, purpose), purpose };
      farAnchor = summed.anchor;
      // T-3510: the purpose rows with the trips with other places come after the far end (the rows
      // already shown for this selection stay meanwhile)
      const shownRows = commuterPick.peek()?.sel === sel ? commuterPick.peek()?.purposes : undefined;
      commuterPick.value = { sel, totals, purposes: shownRows, far: { totals: ft, places: places(farCells, farAnchor) }, purpose, at };
      void regionalRows(sel, f).then((rows) => {
        const cur = commuterPick.peek();
        if (ask !== flowAsk || selection.peek() !== sel || cur?.sel !== sel || (!rows && cur.purposes)) return;
        commuterPick.value = { ...cur, purposes: rows ?? f.purposes };
      });
      drawPick();
      ensureFarPurp();
      commuterStats.farAt = performance.now();
      commuterStats.farMs = commuterStats.farAt - t2;
      commuterStats.sumMs = summed.ms;
    });
  };
  effect(() => {
    const sel = selection.value;
    demandView.value;
    anchorVersion.value;
    if (sel?.kind !== "commuters") {
      flowAsk++;
      farCells = null;
      lastFlowKey = null;
      lastFlows = null;
      commuterPick.value = null;
      drawPick();
      return;
    }
    if (commuterPick.peek()?.sel !== sel) {
      farCells = null;
      lastFlowKey = null;
    }
    refreshPick();
  });
  // T-1216: the selected bubbles' loading mark, until their far end is drawn (the inspector's spinner
  // covers the longer trips)
  effect(() => view.setLoading(farWaiting.value));
  // a new end in the settings drops a selection of the other end
  effect(() => {
    const d = display.value;
    const sel = selection.peek();
    if (sel?.kind === "commuters" && (!d.commuters || sel.end !== d.commuterEnd)) selection.value = null;
  });

  /** T-866: a bubble selection's busiest cell (as `farTrip` takes its own end), world metres. */
  const nearPoint = (sel: Extract<Selection, { kind: "commuters" }>): [number, number] | null => {
    if (!shown || !cellsWorld) return null;
    const m = shown.modes;
    const [mt, mw, md] = endModes(m, sel.end);
    let own = -1, ownN = -1;
    for (const c of sel.cells) {
      const n = mt[c] + mw[c] + md[c];
      if (n > ownN) (ownN = n), (own = c);
    }
    return own < 0 ? null : [cellsWorld[own * 2], cellsWorld[own * 2 + 1]];
  };

  setNearPoint(nearPoint);
  return { click };
}
