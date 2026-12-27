// The demand views the network renderer draws itself (T-084, SPEC 8): line width by riders and
// trains filled by how full they are. Built on the main thread from the
// network now drawn, the world and the demand result, whenever one of them, the period in force
// or a display setting changes: one pass over the line stroke segments and train samples (a few ms on New York's real network, notes/T-084.md), never per frame.
//
// Lines sharing track are drawn side by side (T-1799), each band its own line's width, so a trunk's
// ribbon is their sum; folded back over each other zoomed out (renderer.ts).

import { backLoadAt, backLoads, figuresFit } from "../game/lineRuns";
import { lineLoadsFor, type DemandView } from "../game/demand";
import { loadFailure, tripsOff } from "../game/loading";
import type { PurposeFilter } from "../game/purposes";
import type { LineInput, LineStats, WorldView } from "../game/types";
import type { NetworkBuffers } from "./networkTypes";
import type { NetworkLayers } from "./renderer";
import { LINE_VIEW_WIDTH } from "./bandConstants";
import { placesOn } from "./linePlace";
import { widthsOn, type LineWidths } from "./trafficHold";
import { trafficBands, type TrafficBands, type TrafficBandsCache } from "./trafficBands";
import { checkPatches, freshly, freshNow, PerRecord, sameBuilt } from "../game/worldDiff";
import { backBaseOf, strokeSpans } from "./networkEval";
import { rowKey } from "./trainSlots";
import { stepSince, timed } from "../game/stepTimes";
import { sameBytes, sameNumbers } from "../same";

/**
 * Line width (T-227, Anita: "the scaling should be linear. the most used line should be a fixed
 * width like 3x what it is now and the least used lines should be like 0.5x normal width"): riders
 * a day on a stretch, both directions together, as a straight share of the network's busiest
 * stretch-day (`busiest`: of the day shown and the other kind of day, the purpose shown), from
 * `W_MIN` of the normal line width for none to `W_MAX` (3 times T-084's 2.2) for the busiest. The
 * whole day, not the hour on the clock (T-274, Anita: "lets show demand for the whole day rather
 * than the current hour"), so widths agree with the riders a day in the panels and the hover, and
 * do not change as the periods pass; the platforms and trains show the hour.
 */
export const W_MIN = 0.5, W_MAX = 6.6;
/** T-1799 stage 2: the Traffic view's widths drawn at 85% of the width before T-1821, since lines
 * sharing track now sit side by side and a trunk is their sum (Anita, 2026-10-29: "adjust default
 * line width down a tad") */
export const TRAFFIC_WIDTH = 0.85 / LINE_VIEW_WIDTH;
export function widthFor(ridersPerDay: number, busiest: number): number {
  return W_MIN + (W_MAX - W_MIN) * (busiest > 0 ? Math.min(1, Math.max(0, ridersPerDay) / busiest) : 0);
}

/** A train's fill when its line runs and train loads are shown but demand has no figures for it
 * yet (T-324); -1 is no gauge at all (train loads off, or the line not running). */
export const PENDING = -2;

/** A line's riders a day on each stop-to-stop stretch of run 0, both directions, every period (the purpose filter's
 * purpose only), with the stops they are of; null when `dv` has none that can be put on stops. */
function stretchDay(dv: DemandView | null, l: LineInput, st: LineStats | undefined, purpose: PurposeFilter): { stops: readonly string[]; riders: Float32Array } | null {
  const d = dv?.lines.get(l.id);
  if (!d) return null;
  // (demand can name another station of a split or a pair where the line stops, so the line's own list goes first)
  const own = figuresFit(d.loads, l.stops.length, st?.backRun?.length, d);
  if (!own && d.backCount !== undefined) return null;
  const stops = own ? l.stops : d.stops, back = own ? st?.backRun : undefined;
  const all = stops && lineLoadsFor(dv, l.id, purpose, stops, undefined, back?.length);
  if (!all?.length) return null;
  const riders = new Float32Array(stops!.length - 1);
  for (const shown of all) {
    const projected = backLoads(shown, stops!, back);
    for (let k = 0; k < riders.length; k++) riders[k] += shown[k] + backLoadAt(shown, stops!, back, k, projected);
  }
  return { stops: stops!, riders };
}

/** Of a running line whose figures fit its stops: its stretch count. A line edited since is not here: the boarding account
 * has not run its trains yet. */
type LineNums = { stretches: number };
/** T-4284, T-4314: each line's numbers kept while what they are made from is the same (its row, its demand figures, the
 * period): an edit or a trips landing makes again only the lines that changed */
const numsKept = new PerRecord<string, LineNums | null>();

function lineNumbers(w: WorldView, dv: DemandView | null, period: number) {
  const out = new Map<number, LineNums>();
  if (!dv) return out;
  numsKept.trim(w.save.lines.length);
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    const dm = dv.lines.get(l.id);
    const v = numsKept.get(l.id, [l, st, dm, period], (): LineNums | null => {
      const n = l.stops.length, loads = dm?.loads[period];
      if (st?.status !== "running" || !loads || !figuresFit([loads], n, st.backRun?.length, dm)) return null;
      return { stretches: n - 1 };
    });
    if (v) out.set(l.num, v);
  }
  return out;
}

/** Traffic's width of every line that has had figures, rail, bus (T-2274) and ferry alike: by line number, each stretch as a
 * share of a rail line's width in the Line view. `busiest`: the stretch they are measured against, riders a day both
 * directions together, of every line and every kind of day (T-227, T-274). */
export interface RidersWidths { busiest: number; widths: ReadonlyMap<number, LineWidths> }
/** The same on the stops the lines have now (`widthsNow`), each stretch of run 0 */
export interface DrawnWidths { busiest: number; widths: Map<number, Float32Array> }
/** Of a line that never had figures, and of a stretch no trains run on yet */
export const PLAIN_WIDTH = TRAFFIC_WIDTH, FADED_WIDTH = TRAFFIC_WIDTH * W_MIN;

/** Avoid a new layout for every round. Only wider coverage can improve an estimate before the final. */
export function widthDays(held: (DemandView | null)[], days: (DemandView | null)[], armed: boolean, updating: boolean) {
  if (armed || !days.some(Boolean)) return [];
  const estimated = (views: typeof days) => views.some((v) => v?.final === false);
  if (!held.length || (!updating && !estimated(days))) return days;
  if (estimated(held) && days.some((v, i) => (v?.lines.size ?? 0) > (held[i]?.lines.size ?? 0))) return days;
  return held;
}

/** The widths of the trips `days`, as the day `shown`. A line they have nothing for keeps the width it
 * had in `last` (the same day and purpose), but not a stopped bus or ferry: its route is drawn as wide as if it ran. */
export function ridersWidths(w: WorldView, days: readonly (DemandView | null)[], shown: number, purpose: PurposeFilter, last: RidersWidths | null): RidersWidths {
  let busiest = 0;
  const of = new Map<number, NonNullable<ReturnType<typeof stretchDay>>>();
  for (const l of w.save.lines) days.forEach((dv, day) => {
    const v = stretchDay(dv, l, w.lineStats[l.id], purpose);
    if (!v) return;
    for (const riders of v.riders) busiest = Math.max(busiest, riders);
    if (day === shown) of.set(l.num, v);
  });
  const widths = new Map<number, LineWidths>();
  for (const { id, num } of w.save.lines) {
    const v = of.get(num), had = last?.widths.get(num), st = w.lineStats[id];
    if (v) widths.set(num, { stops: v.stops, own: v.riders.map((riders) => TRAFFIC_WIDTH * widthFor(riders, busiest)) });
    else if (had && !(st?.bus && st.status !== "running")) widths.set(num, had);
  }
  return { busiest, widths };
}

const nowKept = new PerRecord<number, Float32Array | null>();
let lastNow: DrawnWidths | null = null;
/** `riders` on the stops of `w`'s lines; the same object while nothing in it changed. */
export function widthsNow(w: WorldView, { busiest, widths }: RidersWidths): DrawnWidths {
  const out = new Map<number, Float32Array>();
  nowKept.trim(w.save.lines.length);
  for (const l of w.save.lines) {
    const had = widths.get(l.num), own = had && nowKept.get(l.num, [l, had], () => widthsOn(had, l.stops));
    if (own) out.set(l.num, own);
  }
  const was = lastNow;
  if (was?.busiest === busiest && was.widths.size === out.size && Array.from(out).every(([num, own]) => was.widths.get(num) === own)) return was;
  return (lastNow = { busiest, widths: out });
}

/** T-4314: whether two lines' train fill-visibility state matches (so a trips landing keeps rows whose state did not change) */
function sameFill(a: LineNums | undefined, b: LineNums | undefined): boolean {
  if (a === b) return true;
  return !!a === !!b && a?.stretches === b?.stretches;
}

/** T-4314: work counters for the trains' fill pass (last call and totals) */
export const fillWork = { calls: 0, patched: 0, whole: 0, lastRows: 0, lastSamples: 0, rows: 0, samples: 0 };
/** T-4153: work counters for the Traffic view's widths and bands */
export const trafficWork = { calls: 0, kept: 0, patched: 0, whole: 0 };

/** the last layers built: their network, line numbers, per-row fill and pending lines, and the period (T-4284, T-4314) */
let lastLayers: { net: NetworkBuffers; nums: Map<number, LineNums>; fill: Map<number, Float32Array>; period: number; pending: Set<number> } | null = null;
/** T-4153: the last Traffic view's widths, bands and per-line segment spans */
let lastTraffic: { net: NetworkBuffers; busiest: number; widths: Map<number, Float32Array>; lineWidth: Float32Array; bands: TrafficBands | null; lineSpans: Map<number, number[]>; bandsCache: TrafficBandsCache | null } | null = null;
let plainArr: Float32Array | null = null;
const plainWidths = (n: number) => (plainArr?.length === n ? plainArr : (plainArr = new Float32Array(n).fill(1)));

const pushSpan = (m: Map<number, number[]>, col: number, a: number, b: number) => {
  let sp = m.get(col);
  if (!sp) m.set(col, [a, b]);
  else if (sp[sp.length - 1] === a) sp[sp.length - 1] = b;
  else sp.push(a, b);
};

function fillTrafficRange(lineWidth: Float32Array, L: NetworkBuffers["lines"], stretchOf: ArrayLike<number> | undefined, widths: Map<number, Float32Array>, a: number, b: number, spans?: Map<number, number[]>) {
  if (!stretchOf) {
    lineWidth.fill(PLAIN_WIDTH, a, b);
    if (spans) {
      for (let i = a; i < b; ) {
        const col = L.colour[i];
        let j = i + 1;
        while (j < b && L.colour[j] === col) j++;
        pushSpan(spans, col, i, j);
        i = j;
      }
    }
    return;
  }
  // (T-6060: a line's width per stretch, so it changes at stations, not where a piece of track ends)
  for (let i = a; i < b; ) {
    const col = L.colour[i], st = stretchOf[i];
    let j = i + 1;
    while (j < b && L.colour[j] === col && stretchOf[j] === st) j++;
    const own = widths.get(col);
    lineWidth.fill(own ? own[st] ?? FADED_WIDTH : PLAIN_WIDTH, i, j);
    if (spans) pushSpan(spans, col, i, j);
    i = j;
  }
}

/** Build the renderer's layers for `net`. `riders`: Traffic's widths, null while the lines are plain. */
export function buildLayers(net: NetworkBuffers, w: WorldView, dv: DemandView | null, period: number, riders: DrawnWidths | null): NetworkLayers {
  const L = net.lines;
  const nSeg = L.count;
  const fresh = freshNow();
  let t = import.meta.env.DEV ? performance.now() : 0;
  const nums = lineNumbers(w, dv, period);
  t = stepSince("layers.nums", t);
  if (import.meta.env.DEV && checkPatches() && timed("dev.check.nums", () => !sameBuilt(nums, freshly(() => lineNumbers(w, dv, period))))) console.error("T-4284 check: the demand layers' line numbers kept per line differ from a whole build");
  const stretchOf = L.stretch;
  const T = net.lineTable, base = backBaseOf(T, net.meta);

  // widths per stroke segment and Traffic bands (T-227, T-274, T-1799 stage 2; T-4153 incremental on edits)
  let lineWidth: Float32Array;
  let bands: TrafficBands | null = null;
  if (!riders) {
    lineWidth = plainWidths(nSeg);
    t = stepSince("layers.runs", t);
    t = stepSince("layers.widths", t);
    t = stepSince("layers.bands", t);
  } else {
    trafficWork.calls++;
    const { busiest, widths } = riders;
    const wt = !fresh && lastTraffic && lastTraffic.busiest === busiest && (lastTraffic.net === net || (!!net.patch && lastTraffic.net.serial !== undefined && lastTraffic.net.serial === net.patch.base)) ? lastTraffic : null;
    let widthMoved: Set<number> | null = null;
    if (wt) {
      widthMoved = new Set<number>();
      for (const [num, own] of widths) if (!sameBytes(wt.widths.get(num), own)) widthMoved.add(num);
      for (const num of wt.widths.keys()) if (!widths.has(num)) widthMoved.add(num);
    }
    t = stepSince("layers.runs", t);
    if (wt && wt.net === net && widthMoved!.size === 0) {
      lineWidth = wt.lineWidth;
      bands = wt.bands;
      trafficWork.kept++;
      t = stepSince("layers.widths", t);
      t = stepSince("layers.bands", t);
    } else if (wt) {
      const sameNet = wt.net === net;
      lineWidth = new Float32Array(nSeg);
      let lineSpans: Map<number, number[]>;
      if (sameNet) {
        lineWidth.set(wt.lineWidth);
        lineSpans = wt.lineSpans;
      } else {
        lineSpans = new Map<number, number[]>();
        const runs = net.patch!.lines;
        for (let r = 0; r < runs.length; r += 3) {
          const st = runs[r], cnt = runs[r + 1], old = runs[r + 2];
          if (old >= 0) {
            lineWidth.set(wt.lineWidth.subarray(old, old + cnt), st);
            const oldEnd = old + cnt;
            for (const [col, sp] of wt.lineSpans) {
              for (let k = 0; k < sp.length; k += 2) {
                const lo = Math.max(sp[k], old), hi = Math.min(sp[k + 1], oldEnd);
                if (lo < hi) pushSpan(lineSpans, col, st + (lo - old), st + (hi - old));
              }
            }
          } else {
            fillTrafficRange(lineWidth, L, stretchOf, widths, st, st + cnt, lineSpans);
          }
        }
      }
      for (const col of widthMoved!) {
        const sp = lineSpans.get(col);
        if (!sp) continue;
        for (let k = 0; k < sp.length; k += 2) fillTrafficRange(lineWidth, L, stretchOf, widths, sp[k], sp[k + 1]);
      }
      t = stepSince("layers.widths", t);
      const outCache = { cache: null as TrafficBandsCache | null };
      if (!placesOn) bands = trafficBands(L, lineWidth, net, strokeSpans(net), net.corridor, {
        was: wt.bandsCache,
        runs: sameNet ? null : net.patch!.lines,
        lanesMoved: sameNet ? null : new Set(net.patch!.lanes),
        stretchesMoved: sameNet ? null : new Set(net.patch!.stretches),
        lineTable: T,
        backBase: base,
        strokeBase: net.sampleStrokeBase,
        lineSpans,
        out: outCache,
      });
      t = stepSince("layers.bands", t);
      trafficWork.patched++;
      if (checkPatches()) timed("dev.check.traffic", () => {
        const wWhole = new Float32Array(nSeg);
        fillTrafficRange(wWhole, L, stretchOf, widths, 0, nSeg);
        if (!sameBytes(lineWidth, wWhole)) console.error("T-4153 check: the Traffic view's patched lineWidth differs from a whole build");
        const bWhole = placesOn ? null : trafficBands(L, wWhole, net, strokeSpans(net), net.corridor);
        const bad = (!bands !== !bWhole) || (!!bands && !!bWhole && (!sameBytes(bands.seg, bWhole.seg) || !sameBytes(bands.sample, bWhole.sample) || !sameNumbers(bands.pick, bWhole.pick)));
        if (bad) console.error("T-4153 check: the Traffic view's patched bands differ from a whole build");
      });
      if (!fresh) lastTraffic = { net, busiest, widths, lineWidth, bands, lineSpans, bandsCache: outCache.cache };
    } else {
      lineWidth = new Float32Array(nSeg);
      const lineSpans = new Map<number, number[]>();
      fillTrafficRange(lineWidth, L, stretchOf, widths, 0, nSeg, lineSpans);
      t = stepSince("layers.widths", t);
      const outCache = { cache: null as TrafficBandsCache | null };
      if (!placesOn) bands = trafficBands(L, lineWidth, net, strokeSpans(net), net.corridor, {
        was: null,
        runs: null,
        lanesMoved: null,
        stretchesMoved: null,
        lineTable: T,
        backBase: base,
        strokeBase: net.sampleStrokeBase,
        lineSpans,
        out: outCache,
      });
      t = stepSince("layers.bands", t);
      trafficWork.whole++;
      if (!fresh) lastTraffic = { net, busiest, widths, lineWidth, bands, lineSpans, bandsCache: outCache.cache };
    }
  }

  // the trains: gauges per sample, kept per line table row (`rowKey`, T-4314); PENDING for a running line demand has no
  // figures for yet (T-324: drawn striped, never like a full train)
  const strokeOf = net.sampleStroke;
  const pending = new Set<number>();
  if (!loadFailure.peek() && !tripsOff.peek()) for (const l of w.save.lines) if (w.lineStats[l.id]?.status === "running" && l.stops.length >= 2 && !nums.has(l.num)) pending.add(l.num);
  // (a sample's stroke is its line's own, its slot's base added: T-4153)
  const strokeBase = net.sampleStrokeBase;
  const fillRow = (r: number, first: number, c: number): Float32Array => {
    const out = new Float32Array(c * 2).fill(-1);
    if (!strokeOf || !stretchOf) return out;
    const base = strokeBase?.[r] ?? 0;
    let lastLine = -1;
    let v: ReturnType<typeof nums.get>;
    for (let j = 0; j < c; j++) {
      const rel: number = strokeOf[first + j];
      if (rel < 0) continue;
      const i: number = rel + base;
      if (L.colour[i] !== lastLine) {
        lastLine = L.colour[i];
        v = nums.get(lastLine);
      }
      if (!v) {
        if (pending.has(lastLine)) out[j * 2] = out[j * 2 + 1] = PENDING;
        continue;
      }
      const s = stretchOf[i];
      out[j * 2] = out[j * 2 + 1] = s >= 0 && s < v.stretches ? 0 : -1;
    }
    return out;
  };
  // T-4284, T-4314: each line table row keeps its own `Float32Array` while its stretches (`patch.stretches`), gauges and
  // pending mark stay; unchanged rows are neither allocated nor copied (edits: their lines; trips landing: lines whose gauges moved)
  const was = !fresh && lastLayers && lastLayers.period === period && (lastLayers.net === net || (!!net.patch && lastLayers.net.serial === net.patch.base)) ? lastLayers : null;
  let fill = new Map<number, Float32Array>();
  let fillChanged: NetworkLayers["fillChanged"];
  let rowsTouched = 0, samplesTouched = 0;
  if (was && strokeOf && stretchOf) {
    const keys = new Set<number>();
    const P = was.net.lineTable, pBase = backBaseOf(P, was.net.meta);
    const moved = was.net === net ? null : new Set(net.patch!.stretches);
    for (let r = 0; r * 4 + 1 < T.length; r++) {
      const first = T[r * 4], c = T[r * 4 + 1];
      if (!(c > 0)) continue;
      const key = rowKey(r, base), line = key >> 1;
      const pr = key & 1 ? (pBase > 0 ? pBase + line : -1) : line;
      const prev = was.fill.get(key);
      const same = !!prev && pr >= 0 && pr * 4 + 1 < P.length && P[pr * 4 + 1] === c && !moved?.has(line) && sameFill(was.nums.get(line), nums.get(line)) && was.pending.has(line) === pending.has(line);
      if (same) fill.set(key, prev);
      else { fill.set(key, fillRow(r, first, c)); keys.add(key); rowsTouched++; samplesTouched += c; }
    }
    if (keys.size === 0 && fill.size === was.fill.size) fill = was.fill;
    fillChanged = { from: was.fill, keys };
    fillWork.patched++;
  } else {
    for (let r = 0; r * 4 + 1 < T.length; r++) {
      const first = T[r * 4], c = T[r * 4 + 1];
      if (!(c > 0)) continue;
      fill.set(rowKey(r, base), fillRow(r, first, c));
      rowsTouched++;
      samplesTouched += c;
    }
    fillWork.whole++;
  }
  fillWork.calls++;
  fillWork.lastRows = rowsTouched;
  fillWork.lastSamples = samplesTouched;
  fillWork.rows += rowsTouched;
  fillWork.samples += samplesTouched;
  if (was && checkPatches()) timed("dev.check.fill", () => {
    const whole = new Map<number, Float32Array>();
    for (let r = 0; r * 4 + 1 < T.length; r++) {
      const first = T[r * 4], c = T[r * 4 + 1];
      if (c > 0) whole.set(rowKey(r, base), fillRow(r, first, c));
    }
    let bad = whole.size !== fill.size;
    if (!bad) for (const [k, a] of whole) { const b = fill.get(k); if (!b || !sameBytes(a, b)) { bad = true; break; } }
    if (bad) console.error("T-4314 check: the trains' fill kept per line row differs from a whole build");
  });
  // (T-4153: each train sample's stroke, its slot's base added, is a segment of its own line)
  if (strokeOf && checkPatches()) timed("dev.check.strokes", () => {
    let bad = 0;
    for (let r = 0; r * 4 + 1 < T.length; r++) {
      const first = T[r * 4], c = T[r * 4 + 1], line = rowKey(r, base) >> 1, b = strokeBase?.[r] ?? 0;
      for (let j = 0; j < c; j++) {
        const rel = strokeOf[first + j];
        if (rel >= 0 && L.colour[rel + b] !== line) bad++;
      }
    }
    if (bad) console.error(`T-4153 check: ${bad} train samples' strokes are another line's segments`);
  });
  if (!fresh) lastLayers = { net, nums, fill, period, pending };
  stepSince("layers.fill", t);

  return { lineWidth, fill, traffic: !!riders, bands, plain: !riders, fillChanged };
}
