// T-1965: trains are drawn from their own line's timetable, so a faster train would be drawn
// through a slower one ahead of it on the same track. The guard holds such a train back on screen:
// each frame, for the trains in or near the view on lines that share track with another line, a
// train may come no closer than a small gap behind the back of the train ahead on its track, nor
// onto a merge another train is on. Held trains are drawn late in their own run (`lag`, game
// seconds, per trip of the renderer's buffer), so they keep their stops and speeds, and once clear
// they make the lag up at LAG_DECAY, and at once in a stand of their own timetable once free: one held
// behind a train standing out a timetabled wait would else stand its own copy of it too. Lengths are the trains' own: zoomed out, where a train is drawn
// longer, lines sharing track are drawn side by side (T-1799). Display only: run times, boarding and
// demand go by the timetable (notes/T-1965.md says what is a lie).
//
// T-1966: trains also wait for each other at flat crossings and at junction moves that cross (the
// track model's own conflicts, `TrackApi.guard_conflicts`). There the rule is by time, not by where
// trains are drawn in a frame: each train's time over the conflict point comes from its timetable
// (its lag included), and one reaching the point while a train on a crossing route is over it, or
// is due over it first, stands short of it until that train has cleared. Only zoomed in (the
// renderer's `CONFLICT_ZOOM`), where two trains at a crossing read apart; further out they are drawn
// through each other. The timetable already carries the average wait (track-and-service.md 6.2);
// this only draws one. T-3032: a tram yields to a train there: a train never waits for a tram, and a
// tram waits for any train whose time over the crossing overlaps its own.
//
// T-2233: at a station with passing tracks a train that stops is drawn on the outer track and one that
// does not on the running track beside it, so there neither holds the other: the one place order on a
// track may change. A faster line stopping there stops on the running track beside it (T-2248).
//
// T-3202: on two-way single track (the capacity's single-track sections, `TrackApi.guard_singles`)
// trains of opposite directions take the stretch between passing points in turn, at every zoom: a
// train due onto it while one coming the other way is on it, or is due on it first, stands at its stop
// until that one has reached its own. The timetable already charges the stretch's wait as delay; this
// only draws where it is spent. The two meet at a station, drawn there as on two tracks
// (terminalBays.ts `singleSplitEnds`, its track split there, T-3212, and `terminalEnds` for a line's ends). `?perfOff=singleWait` turns it off.

import { PASS_OUTER, PASS_STRIDE, TRAM_MARK, arriveS, carsOf, profileS, trainFrame, trainFrameInto, type NetworkBuffers } from "./network";
import { BAY_STRIDE, TURNBACK_M, bayP } from "./terminalBays";

/** T-2980: the place a trip leaving a dead end starts from, as arriving trains number them (its own
 * code counts from its own run, whose other track is theirs), -1 none. */
const leftFrom = (v: number) => (v < 4 ? -1 : v - (v % 4) + 1 - (v % 4));
import { perfOff } from "../perfFlags";
import type { EditTouched } from "../workers/protocol";
import { META_PER_LINE, profileLine, profileRun } from "./profiles";

/** Room left between a held train's front and the back of the train ahead, m. */
export const GUARD_GAP_M = 30;
/** A held train makes up its lag at this many seconds a game second: drawn up to 30% faster than
 * its timetable until it is back on it. */
export const LAG_DECAY = 0.3;
/** No train is held further behind its timetable than this, s: past it the timetable is too far
 * from what can be drawn (a pattern the following loss does not foresee) and it is let through. */
const LAG_MAX = 1200;
/** T-3264: the lag of a dropped trip, past any trip's length: drawn, picked and tagged nowhere. A train
 * the guard would hold later than LAG_MAX is dropped rather than drawn through the train it waits for,
 * with its later trips already due; it comes back on time at its first departure not yet due. */
export const LAG_DROPPED = 1e9;
/** A clock step longer than this (a load, a jump of the clock) starts every train on its timetable. */
const JUMP_S = 900;
/** Trains this far outside the view, CSS px, are guarded too, so one coming in is already in place. */
const VIEW_MARGIN_PX = 150;
/** A train waiting at a conflict stands with its front this far short of it, m (sim `HOLD_MARGIN_M`). */
export const CONFLICT_BEFORE_M = 20;
/** A train holds a conflict until its back is this far past it, m. */
const CONFLICT_AFTER_M = 10;
/** The longest one wait at a conflict, s: past it the train is let over (drawn through whatever is
 * there), so a jam drawn on screen cannot grow without end. */
export const CONFLICT_WAIT_MAX = 240;
/** How far past the hold point a train may stand and still be short of it, m: a held train is
 * drawn there, and one further on last frame is over the conflict. */
const HOLD_TOL_M = 1;
/** path entries of one move in one key: in * MOVE_KEY + out */
const MOVE_KEY = 2 ** 26;
/** A train stopping at a passing station is on its outer track, out of the way, once its back is
 * this share of the outer track's lead short of the platform (drawn 90% of the way out), until its
 * front is past the lead. */
const PASS_IN = 0.2;
/** T-3202: a stop this near either end of a single-track stretch, m, is where a train waits for it and
 * where it is clear of it (a dead end's train stands mid-platform, a hold short of the stretch) */
const SINGLE_STOP_M = 300;
/** T-3202: a train goes onto a single-track stretch this long after one coming the other way has
 * reached its stop, game s */
const SINGLE_AFTER_S = 5;

/** a network's single-track stretches by edge, and each stretch's first edge (`TrainGuard.readSingles`) */
interface SingleMaps { of: Map<number, number>; ref: number[] }

/** two number lists with the same words (a missing list is an empty one) */
function sameNums(a: ArrayLike<number> | undefined, b: ArrayLike<number> | undefined): boolean {
  const la = a?.length ?? 0;
  if (la !== (b?.length ?? 0)) return false;
  for (let i = 0; i < la; i++) if (a![i] !== b![i]) return false;
  return true;
}

/** What the guard needs of the frame: the time and the view. */
export interface GuardFrame {
  /** game seconds, absolute */
  time: number;
  /** the trip buffer's epoch */
  epoch: number;
  trips: Float32Array;
  /** per trip, when it stops being drawn - epoch (T-206) */
  ends: Float32Array | null;
  /** per trip, the departure - epoch its train takes next, NaN none (T-245) */
  nexts: Float32Array | null;
  /** per trip, BAY_STRIDE numbers: where it stands at its ends (T-2980, `assignBays`), or null */
  bays?: Float32Array | null;
  /** CSS px of a point (local units; the answer may be reused by the next call), null to guard every
   * train wherever it is */
  project: ((x: number, y: number) => readonly [number, number]) | null;
  /** the view, CSS px */
  w: number;
  h: number;
  /** zoomed in far enough for trains to wait at conflicts (renderer `CONFLICT_ZOOM`) */
  close?: boolean;
}

export class TrainGuard {
  /** per trip of the buffer: game seconds it is drawn behind its timetable */
  lag = new Float32Array(0);
  /** per trip: its lag was taken from the train ahead (held behind it), so a stand of its own timetable's can take it back */
  private gapped = new Uint8Array(0);
  /** per trip: its offset along its run as last drawn, NaN when not guarded last frame */
  private prevS = new Float64Array(0);
  /** per trip: the conflict it is waiting at (-1 none) and since when (game s - epoch) */
  private waitRes = new Int32Array(0);
  private waitFrom = new Float64Array(0);
  /** conflicts were guarded last frame */
  private waiting = false;
  private trips: Float32Array | null = null;
  private epoch = NaN;
  private net: NetworkBuffers | null = null;
  /** lines worth guarding: sharing a track (an edge in one direction) with another line; with
   * conflicts, also those passing a flat crossing or a crossing junction move */
  private guardedTrack = new Uint8Array(0);
  private guardedAll = new Uint8Array(0);
  private guarded = new Uint8Array(0);
  /** the two above from the network alone, before `placeLines` adds to them, and the places they were added for */
  private trackBase = new Uint8Array(0);
  private allBase = new Uint8Array(0);
  private baysFor: Float32Array | null = null;
  /** per edge: its flat crossings, (crossing, metres... as a share of the edge from node a) pairs */
  private crossOn = new Map<number, number[]>();
  /** per move through a junction (in entry * MOVE_KEY + out entry): its index */
  private moveIdx = new Map<number, number>();
  /** per move: its conflict (flat crossings first, then junction nodes) */
  private moveRes: number[] = [];
  /** crossing move pairs, both ways: a * moves + b */
  private movePairs = new Set<number>();
  private nCross = 0;
  /** per profile and conflict offset: the trip times its front reaches the hold point and its back
   * clears (`tauKey`), for the phase tables it was worked out on */
  private tauCache = new Map<number, number>();
  private tauPhases: Float32Array | null = null;
  /** T-3202, per line: its two-way single-track stretches, 4 numbers each: stretch, where it starts and
   * ends along run 0 (m), and which way run 0 runs over it (0 or 1, by the stretch's first edge) */
  private singleOn = new Map<number, number[]>();
  /** per profile and stretch start: the trip times it leaves its stop onto the stretch and reaches
   * its stop past it (`singleSpan`) */
  private singleCache = new Map<number, number>();
  private singlePhases: Float32Array | null = null;
  /** per profile and hold point: where it stands by its timetable just past it (`standNear`) */
  private standCache = new Map<number, number>();
  private standPhases: Float32Array | null = null;
  /** the last frame: trains standing for single track; since the last `resetCounts`, trains let on
   * at LAG_MAX (checks) */
  singleHeld = 0;
  singleLetOn = 0;
  /** since the last `resetCounts`: trips dropped at LAG_MAX (checks) */
  droppedCount = 0;
  /** this frame: trips held past LAG_MAX, dropped at the end of `update` */
  private drop = new Set<number>();  /** the game time of the last update: the lags hold for the frame drawn at it */
  lastTime = NaN;
  /** the next trip of each line, found by its run and departure: (line * 2 + run) * 1e7 + round(dep * 100)
   * (a line with an even number of trains sends one from each end at once, T-3202) */
  private nextIndex = new Map<number, number>();
  /** how many trips were guarded the last frame (checks) */
  guardedCount = 0;
  heldCount = 0;
  /** the last frame: trips standing at a conflict, and the longest of their waits so far, s (checks) */
  conflictHeld = 0;
  conflictWaitMax = 0;
  /** since the last `resetCounts`: the longest wait at a conflict, s, waits ended, and trains let
   * over at CONFLICT_WAIT_MAX (checks) */
  conflictLongest = 0;
  conflictWaits = 0;
  conflictWaitSum = 0;
  conflictLetThrough = 0;
  /** per line: its run 0 samples' box (x0, y0, x1, y1, local units), for guarded lines */
  private boxes: Float32Array | null = null;
  /** per line, this frame: 1 its box is in or near the view, 0 not, 2 not looked at yet */
  private seen = new Uint8Array(0);
  /** T-4370: `update`'s working arrays, kept from frame to frame: made anew each frame they were most of what the page
   * allocated while trains ran, garbage Safari collects late (a phone's tab is killed at a fixed size) */
  private scratch = { cand: [] as number[], cs: [] as number[], half: [] as number[], tauOf: [] as number[], sNew: [] as number[], keys: [] as number[], lists: [] as number[][], outs: [] as number[][], order: [] as number[], fr: [] as number[], frame: { geo: 0, gr: 0, d: 0 } };
  /** each track's registrations this frame (`push`), for the network `regsNet` */
  private regs = new Map<number, number[]>();
  private regsNet: NetworkBuffers | null = null;
  /** checks: when an array, each hold for a place at a line's end is noted in it (T-2980) */
  placeLog: unknown[] | null = null;
  /** checks: when an array, each train let over at CONFLICT_WAIT_MAX is noted in it */
  log: unknown[] | null = null;
  /** T-2233, per line: the passing stations where it stands on the outer track (offset along run 0,
   * half the platform, node, the leads before and after, as `NetworkBuffers.passing`), and those it is
   * on the running track at, running through or stopping beside a slower line (T-2248), each with its
   * offset along run 0 */
  private passStops = new Map<number, number[]>();
  private passThrough = new Map<number, Map<number, number>>();
  /** since the last `resetCounts`: train pairs found beside each other at a passing station, summed
   * over frames (checks) */
  passedBy = 0;
  /** trains also wait for each other at flat crossings and crossing junction moves (T-1966) */
  crossings = !perfOff("crossWait");
  /** trains of opposite directions take two-way single track in turn (T-3202); set before the network
   * is read, since it also guards the lines on single track */
  singles = !perfOff("singleWait");
  /** the trips standing at their stop for single track this frame */
  private singleWait = new Set<number>();

  resetCounts() {
    this.conflictLongest = 0;
    this.conflictWaits = 0;
    this.conflictWaitSum = 0;
    this.conflictLetThrough = 0;
    this.passedBy = 0;
    this.singleLetOn = 0;
    this.droppedCount = 0;
  }

  /** T-4460: what the last `setNetwork` kept besides the flags and boxes: per edge the lines on it, one entry for each
   * path entry over it (a line's own entries and its return run's both count), and the stretches' lookup */
  private kept: { edgeLines: Map<number, number[]>; lines: number; base: number; singleMaps: SingleMaps | null } | null = null;
  /** checks: the last `setNetwork` patched the last network's state by the lines that changed */
  lastPatched = false;

  /**
   * The state a network's lines give the guard. Given the edit's `touched` (and a network posted as changes to the last
   * one), only the lines whose path entries, cars or samples changed are read again, and the lines sharing an edge with
   * one of them; else the whole network (T-4460).
   */
  setNetwork(n: NetworkBuffers, touched?: EditTouched | null) {
    if (n === this.net) return;
    const was = this.net, kept = this.kept;
    this.net = n;
    this.kept = null;
    this.lastPatched = false;
    this.tauCache.clear();
    this.singleCache.clear();
    const T = n.pathTable, E = n.pathEntry;
    const lines = (n.lineTable.length / 4) | 0;
    // a row of the path table past the lines is a return run's own way back, its line's (T-3250)
    const base = n.meta.length / META_PER_LINE, lineOf = (l: number) => (base > 0 && l >= base ? l - base : l);
    const cars = (ln: number) => n.lineCars?.[ln] ?? 8;
    const patch = !!(kept && was && touched && !touched.all && n.patch && was.serial !== undefined && n.patch.base === was.serial && T && E && was.pathTable && was.pathEntry &&
      was.pathTable.length === T.length && kept.lines === lines && kept.base === base && this.boxes && this.boxes.length === lines * 4 && (base <= 0 || lines <= 2 * base) &&
      this.trackBase.length === lines && this.allBase.length === lines);
    if (!(patch && sameNums(n.passing, was!.passing))) {
      this.passStops.clear();
      this.passThrough.clear();
      const P = n.passing;
      if (P) for (let k = 0; k + PASS_STRIDE <= P.length; k += PASS_STRIDE) {
        const line = P[k];
        if (P[k + 4] === PASS_OUTER) {
          const at = [P[k + 1], P[k + 2], P[k + 3], P[k + 5], P[k + 6]];
          const v = this.passStops.get(line);
          if (v) v.push(...at);
          else this.passStops.set(line, at);
        } else {
          const v = this.passThrough.get(line);
          if (v) v.set(P[k + 3], P[k + 1]);
          else this.passThrough.set(line, new Map([[P[k + 3], P[k + 1]]]));
        }
      }
    }
    this.moveRes = [];
    this.movePairs.clear();
    this.baysFor = null;
    if (!T || !E) {
      this.crossOn.clear();
      this.moveIdx.clear();
      this.singleOn.clear();
      this.boxes = null;
      this.guardedTrack = new Uint8Array(lines);
      this.guardedAll = new Uint8Array(lines);
      this.guarded = this.guardedTrack;
      return;
    }
    /** a line's rows: its own and its return run's */
    const rowsOf = (ln: number) => {
      const rows: number[] = [];
      if (base <= 0 || ln < base) rows.push(ln);
      if (base > 0 && ln + base < lines) rows.push(ln + base);
      return rows.filter((r) => r < lines && 2 * r + 1 < T.length);
    };
    const edgeLines = patch ? kept!.edgeLines : new Map<number, number[]>();
    const dirty = new Set<number>(), boxDirty = new Set<number>(), singleDirty = new Set<number>();
    let singleMaps = patch ? kept!.singleMaps : null;
    if (patch) {
      const T0 = was!.pathTable!, E0 = was!.pathEntry!, touchedEdges = new Set<number>();
      // the rows whose path entries differ, exactly (what an edit changes of a line's path is not always in `touched`)
      for (let r = 0; r < lines && 2 * r + 1 < T.length; r++) {
        const f = T[2 * r], c = T[2 * r + 1], f0 = T0[2 * r], c0 = T0[2 * r + 1];
        let same = c === c0;
        for (let i = 0; same && i < c; i++) same = E[f + i] === E0[f0 + i];
        if (same) continue;
        const ln = lineOf(r);
        for (let i = 0; i < c0; i++) {
          const edge = E0[f0 + i] >> 1, list = edgeLines.get(edge);
          touchedEdges.add(edge);
          const at = list ? list.indexOf(ln) : -1;
          if (at >= 0) list!.splice(at, 1);
          if (list && !list.length) edgeLines.delete(edge);
        }
        for (let i = 0; i < c; i++) {
          const edge = E[f + i] >> 1, list = edgeLines.get(edge);
          touchedEdges.add(edge);
          if (list) list.push(ln);
          else edgeLines.set(edge, [ln]);
        }
        dirty.add(ln);
        boxDirty.add(ln);
        singleDirty.add(ln);
      }
      const onEdge = (edge: number) => { for (const ln of edgeLines.get(edge) ?? []) dirty.add(ln); };
      for (const e of touchedEdges) onEdge(e);
      for (let r = 0; r < lines; r++) if ((cars(r) < 1) !== ((was!.lineCars?.[r] ?? 8) < 1)) (dirty.add(lineOf(r)), boxDirty.add(lineOf(r)));
      for (const id of touched!.paths) if (id >= 0 && id < lines) (boxDirty.add(id), singleDirty.add(id));
      // the flat crossings and junction moves by edge: a line is read again where one appeared or went
      if (!sameNums(n.conflicts, was!.conflicts)) {
        const oc = this.crossOn, om = this.moveIdx;
        this.crossOn = new Map();
        this.moveIdx = new Map();
        this.readConflicts(n.conflicts);
        for (const e of oc.keys()) if (!this.crossOn.has(e)) onEdge(e);
        for (const e of this.crossOn.keys()) if (!oc.has(e)) onEdge(e);
        const onMove = (key: number) => { const p = Math.floor(key / MOVE_KEY); onEdge(p >> 1); onEdge((key - p * MOVE_KEY) >> 1); };
        for (const m of om.keys()) if (!this.moveIdx.has(m)) onMove(m);
        for (const m of this.moveIdx.keys()) if (!om.has(m)) onMove(m);
      } else {
        // (the same lists, but the moves' numbers are this network's)
        this.crossOn = new Map();
        this.moveIdx = new Map();
        this.readConflicts(n.conflicts);
      }
      if (this.singles) {
        if (!sameNums(n.singles, was!.singles)) {
          const os = this.singleOn;
          this.singleOn = new Map();
          singleMaps = this.readSingles(n.singles, lines);
          for (const l of os.keys()) if (!this.singleOn.has(l)) dirty.add(lineOf(l));
          for (const l of this.singleOn.keys()) if (!os.has(l)) dirty.add(lineOf(l));
        } else if (singleMaps) {
          for (const ln of singleDirty) for (const r of rowsOf(ln)) {
            const out = this.singleRow(r, singleMaps);
            if (!!out !== this.singleOn.has(r)) dirty.add(ln);
            if (out) this.singleOn.set(r, out);
            else this.singleOn.delete(r);
          }
        }
      }
      this.guardedTrack = this.trackBase.slice();
      this.guardedAll = this.allBase.slice();
    } else {
      for (let r = 0; r < lines && 2 * r + 1 < T.length; r++) {
        const f = T[2 * r], c = T[2 * r + 1], ln = lineOf(r);
        for (let k = f; k < f + c; k++) {
          const edge = E[k] >> 1, list = edgeLines.get(edge);
          if (list) list.push(ln);
          else edgeLines.set(edge, [ln]);
        }
      }
      this.crossOn = new Map();
      this.moveIdx = new Map();
      this.readConflicts(n.conflicts);
      this.singleOn = new Map();
      if (this.singles) singleMaps = this.readSingles(n.singles, lines);
      this.guardedTrack = new Uint8Array(lines);
      this.guardedAll = new Uint8Array(lines);
      for (let ln = 0; ln < lines; ln++) dirty.add(ln);
            this.boxes = new Float32Array(lines * 4);
    }
    this.guarded = this.guardedTrack;
    // a line is guarded when another shares an edge with it (a bus runs on roads, and is not), or it has a place at
    // a crossing, or a single-track stretch
    for (const ln of dirty) {
      this.guardedTrack[ln] = this.guardedAll[ln] = 0;
      if (cars(ln) < 1) continue;
      for (const r of rowsOf(ln)) {
        const f = T[2 * r], c = T[2 * r + 1];
        for (let k = f; k < f + c; k++) {
          const edge = E[k] >> 1;
          if (edgeLines.get(edge)?.some((o) => o !== ln)) { this.guardedTrack[ln] = this.guardedAll[ln] = 1; break; }
          if (this.crossOn.has(edge) || (k + 1 < f + c && (this.moveIdx.has(E[k] * MOVE_KEY + E[k + 1]) || this.moveIdx.has((E[k + 1] ^ 1) * MOVE_KEY + (E[k] ^ 1))))) this.guardedAll[ln] = 1;
        }
        if (this.singleOn.has(r)) this.guardedTrack[ln] = this.guardedAll[ln] = 1;
      }
    }
    this.trackBase = this.guardedTrack.slice();
    this.allBase = this.guardedAll.slice();
    // (every rail line's: one with places at its ends is guarded too, `placeLines`)
    const box = this.boxes!, S = n.samples;
    const own = (l: number) => {
      box.fill(0, l * 4, l * 4 + 4);
      if (cars(l) < 1) return false;
      const first = n.lineTable[l * 4], count = n.lineTable[l * 4 + 1];
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let k = first; k < first + count; k++) {
        const x = S[k * 2], y = S[k * 2 + 1];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
      box[l * 4] = x0; box[l * 4 + 1] = y0; box[l * 4 + 2] = x1; box[l * 4 + 3] = y1;
      return count > 0;
    };
    // (a return run's own way back widens its line's box)
    const widen = (ln: number, row: number) => {
      const r = row * 4;
      box[ln * 4] = Math.min(box[r], box[ln * 4]); box[ln * 4 + 1] = Math.min(box[r + 1], box[ln * 4 + 1]);
      box[ln * 4 + 2] = Math.max(box[r + 2], box[ln * 4 + 2]); box[ln * 4 + 3] = Math.max(box[r + 3], box[ln * 4 + 3]);
    };
    if (patch) {
      for (const ln of boxDirty) {
        own(ln);
        if (base > 0 && ln + base < lines && own(ln + base)) widen(ln, ln + base);
      }
    } else for (let l = 0; l < lines; l++) if (own(l) && lineOf(l) !== l) widen(lineOf(l), l);
    this.kept = { edgeLines, lines, base, singleMaps };
    this.lastPatched = patch;
  }

  /**
   * Checks (`?patch=check`): the state `setNetwork` patched against one made whole from the same network: what differs, else
   * null.
   */
  checkWhole(): string | null {
    const n = this.net;
    if (!n || !this.kept) return null;
    const g = new TrainGuard();
    g.singles = this.singles;
    g.setNetwork(n);
    const bad: string[] = [];
    const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.prototype.every.call(a, (v: number, i: number) => v === b[i] || (v !== v && b[i] !== b[i]));
    if (!same(this.trackBase, g.trackBase)) bad.push("guarded");
    if (!same(this.allBase, g.allBase)) bad.push("guarded with crossings");
    if (!same(this.boxes ?? [], g.boxes ?? [])) bad.push("boxes");
    const sameMap = <V,>(a: Map<number, V>, b: Map<number, V>) => a.size === b.size && [...a].every(([k, v]) => JSON.stringify(v instanceof Map ? [...v] : v) === JSON.stringify(b.get(k) instanceof Map ? [...(b.get(k) as unknown as Map<number, number>)] : b.get(k)));
    if (!sameMap(this.singleOn, g.singleOn)) bad.push("single-track stretches");
    if (!sameMap(this.passStops, g.passStops) || !sameMap(this.passThrough, g.passThrough)) bad.push("passing stations");
    const sorted = (m: Map<number, number[]>) => JSON.stringify([...m].map(([k, v]) => [k, v.slice().sort((x, y) => x - y)]).sort((x, y) => (x[0] as number) - (y[0] as number)));
    if (sorted(this.kept.edgeLines) !== sorted(g.kept!.edgeLines)) bad.push("lines on edges");
    if (this.crossOn.size !== g.crossOn.size || this.moveIdx.size !== g.moveIdx.size) bad.push("conflicts");
    return bad.length ? bad.join(", ") : null;
  }

  /** T-3202, `ClockState.singles`: each line's runs over two-way single-track stretches (T-4460: by row, `singleRow`). */
  private readSingles(c: Float64Array | undefined, lines: number): SingleMaps | null {
    const n = this.net!, T = n.pathTable!, PF = n.pathFrom, PL = n.pathLen;
    if (!c || !c[0] || !PF || !PL) return null;
    // per edge: its stretch; per stretch: its first edge, which sets the way a run goes over it
    const of = new Map<number, number>(), ref: number[] = [];
    for (let s = 0, k = 1; s < c[0]; s++) {
      const m = c[k++];
      ref.push(c[k]);
      for (let j = 0; j < m; j++) of.set(c[k + j], s);
      k += m;
    }
    const maps = { of, ref };
    for (let l = 0; l < lines && 2 * l + 1 < T.length; l++) {
      const out = this.singleRow(l, maps);
      if (out) this.singleOn.set(l, out);
    }
    return maps;
  }

  /** the stretches a row's run goes over: stretch, where it starts and ends along the run (m), and the way it goes */
  private singleRow(l: number, { of, ref }: SingleMaps): number[] | undefined {
    const n = this.net!, T = n.pathTable!, E = n.pathEntry!, PF = n.pathFrom, PL = n.pathLen;
    if (!PF || !PL || 2 * l + 1 >= T.length) return undefined;
    const f = T[2 * l], cnt = T[2 * l + 1];
    const out: number[] = [];
    for (let k = f; k < f + cnt; ) {
      const s = of.get(E[k] >> 1);
      if (s === undefined) { k++; continue; }
      // the entries of this pass over it
      let j = k, way = -1;
      while (j < f + cnt && of.get(E[j] >> 1) === s) {
        if (E[j] >> 1 === ref[s]) way = E[j] & 1;
        j++;
      }
      if (way >= 0) out.push(s, PF[k], PF[j - 1] + PL[j - 1], way);
      k = j;
    }
    return out.length ? out : undefined;
  }

  /** `ClockState.conflicts`: the flat crossings by edge, and the junction moves with their pairs. */
  private readConflicts(c: Float64Array | undefined) {
    this.nCross = 0;
    if (!c || !c.length) return;
    let k = 0;
    const nx = c[k++];
    for (let x = 0; x < nx; x++, k += 4) {
      for (const [e, at] of [[c[k], c[k + 1]], [c[k + 2], c[k + 3]]]) {
        const v = this.crossOn.get(e);
        if (v) v.push(x, at);
        else this.crossOn.set(e, [x, at]);
      }
    }
    this.nCross = nx;
    const np = c[k++] ?? 0;
    const nodeRes = new Map<number, number>();
    const pairs: number[] = [];
    const move = (node: number, p: number, q: number) => {
      const key = p * MOVE_KEY + q;
      let m = this.moveIdx.get(key);
      if (m === undefined) {
        m = this.moveRes.length;
        this.moveIdx.set(key, m);
        let r = nodeRes.get(node);
        if (r === undefined) nodeRes.set(node, (r = nx + nodeRes.size));
        this.moveRes.push(r);
      }
      return m;
    };
    for (let j = 0; j < np; j++, k += 5) pairs.push(move(c[k], c[k + 1], c[k + 2]), move(c[k], c[k + 3], c[k + 4]));
    const M = this.moveRes.length;
    for (let j = 0; j < pairs.length; j += 2) {
      this.movePairs.add(pairs[j] * M + pairs[j + 1]);
      this.movePairs.add(pairs[j + 1] * M + pairs[j]);
    }
  }

  /**
   * T-2986: a line with places at its ends (`assignBays`) is guarded even alone on its track, so a
   * train due at a place still taken waits for it (a dead end without a terminal has one place, and a
   * stand longer than the headway would otherwise draw two trains on it).
   */
  private placeLines(f: GuardFrame): boolean {
    const B = f.bays ?? null;
    if (B === this.baysFor || this.trackBase.length !== this.guardedTrack.length) return false;
    this.baysFor = B;
    this.guardedTrack.set(this.trackBase);
    this.guardedAll.set(this.allBase);
    if (!B) return true;
    const lines = this.guardedTrack.length, cars = this.net?.lineCars;
    for (let i = 0; i < f.trips.length / 2; i++) {
      if (B[i * BAY_STRIDE + 2] < 4) continue;
      const l = profileLine(f.trips[i * 2]);
      if (l < lines && (cars?.[l] ?? 8) >= 1) this.guardedTrack[l] = this.guardedAll[l] = 1;
    }
    return true;
  }

  /** The trip buffer changed: each trip keeps its lag and last place by its profile and departure. */
  private remap(f: GuardFrame) {
    const n = f.trips.length / 2;
    const lag = new Float32Array(n), prevS = new Float64Array(n).fill(NaN);
    const waitRes = new Int32Array(n).fill(-1), waitFrom = new Float64Array(n), gapped = new Uint8Array(n);
    const old = this.trips;
    if (old && this.lag.length) {
      const was = new Map<string, number>();
      for (let i = 0; i < this.lag.length; i++) if (this.lag[i] > 0 || !Number.isNaN(this.prevS[i])) was.set(`${old[i * 2]}|${Math.round((old[i * 2 + 1] + this.epoch) * 100)}`, i);
      if (was.size) for (let i = 0; i < n; i++) {
        const j = was.get(`${f.trips[i * 2]}|${Math.round((f.trips[i * 2 + 1] + f.epoch) * 100)}`);
        if (j !== undefined) {
          lag[i] = this.lag[j];
          prevS[i] = this.prevS[j];
          waitRes[i] = this.waitRes[j];
          gapped[i] = this.gapped[j];
          waitFrom[i] = this.waitFrom[j] + this.epoch - f.epoch;
        }
      }
    }
    this.lag = lag;
    this.prevS = prevS;
    this.waitRes = waitRes;
    this.waitFrom = waitFrom;
    this.gapped = gapped;
    this.trips = f.trips;
    this.epoch = f.epoch;
    this.nextIndex.clear();
    for (let i = 0; i < n; i++) {
      const line = profileLine(f.trips[i * 2]);
      if (this.guardedAll[line]) this.nextIndex.set((line * 2 + profileRun(f.trips[i * 2])) * 1e7 + Math.round(f.trips[i * 2 + 1] * 100), i);
    }
  }

  /**
   * Work out every guarded trip's lag for the frame; true when `lag` changed. Candidates are the
   * trips of guarded lines drawn in or near the view.
   */
  update(f: GuardFrame): boolean {
    const n = this.net;
    if (!n || !n.pathTable || !n.pathEntry || !n.pathFrom || !n.pathLen) return false;
    const conflicts = this.crossings && f.close !== false;
    this.guarded = conflicts ? this.guardedAll : this.guardedTrack;
    const placed = this.placeLines(f);
    if (placed || f.trips !== this.trips || f.epoch !== this.epoch) this.remap(f);
    if (!conflicts && this.waiting) { this.waitRes.fill(-1); this.waiting = false; }
    this.waiting = conflicts;
    const dt = f.time - this.lastTime;
    this.lastTime = f.time;
    const lag = this.lag, prevS = this.prevS;
    let changed = false;
    if (!(dt >= 0 && dt <= JUMP_S)) {
      // a jump of the clock: everyone back on their timetable
      for (let i = 0; i < lag.length; i++) if (lag[i]) { lag[i] = 0; changed = true; }
      prevS.fill(NaN);
      this.waitRes.fill(-1);
    }
    const decay = dt >= 0 && dt <= JUMP_S ? LAG_DECAY * dt : 0;
    const uTime = f.time - f.epoch;
    const T = n.pathTable, E = n.pathEntry, PF = n.pathFrom, PL = n.pathLen, meta = n.meta;
    // the candidates: trip, offset along its run now, half its length
    const sc = this.scratch;
    const cand = sc.cand, cs = sc.cs, half = sc.half, tauOf = sc.tauOf;
    cand.length = cs.length = half.length = tauOf.length = 0;
    const nTrips = f.trips.length / 2;
    const lo = -VIEW_MARGIN_PX, hiX = f.w + VIEW_MARGIN_PX, hiY = f.h + VIEW_MARGIN_PX;
    // a guarded line whose box is off the view has no train to look at (1 in view, 0 off, 2 not
    // worked out yet this frame)
    const seen = this.seen.length === this.guarded.length ? this.seen.fill(2) : (this.seen = new Uint8Array(this.guarded.length).fill(2));
    const box = this.boxes;
    for (let i = 0; i < nTrips; i++) {
      const p = f.trips[i * 2], line = profileLine(p);
      const l0 = lag[i];
      if (l0 >= LAG_DROPPED) { prevS[i] = NaN; continue; }
      const li = l0 > decay ? l0 - decay : 0;
      if (!li) this.gapped[i] = 0;
      if (this.guarded[line] && seen[line] === 2) {
        seen[line] = 1;
        if (f.project && box) {
          let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
          for (let k = 0; k < 4; k++) {
            const q = f.project(box[line * 4 + (k & 1 ? 2 : 0)], box[line * 4 + (k & 2 ? 3 : 1)]);
            x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
          }
          // (a corner behind the camera projects to nonsense: kept)
          if (Number.isFinite(x0 + x1 + y0 + y1) && (x1 < lo || x0 > hiX || y1 < lo || y0 > hiY)) seen[line] = 0;
        }
      }
      if (!this.guarded[line] || !seen[line]) {
        if (l0) { lag[i] = li; changed = true; }
        prevS[i] = NaN;
        continue;
      }
      const dep = f.trips[i * 2 + 1];
      const tau = uTime - dep - li;
      const end = f.ends ? f.ends[i] : -Infinity;
      if (meta[p * 4 + 1] < 0.5 || tau < 0 || (tau > meta[p * 4 + 2] && uTime > end)) {
        if (l0 !== li) { lag[i] = li; changed = true; }
        prevS[i] = NaN;
        continue;
      }
      const s = profileS(n, p, tau);
      // (a line on single track in view has all its trains looked at: the one coming the other way
      // onto a stretch in view is often far out of it, T-3202)
      const { geo, d } = trainFrameInto(n, p, s, sc.frame);
      if (f.project && !(this.singles && (this.singleOn.has(line) || this.singleOn.has(geo)))) {
        // the nearest sample of the row it is drawn along is near enough for the view
        const first = n.lineTable[geo * 4], count = n.lineTable[geo * 4 + 1], step = n.lineTable[geo * 4 + 3];
        const si = first + Math.max(0, Math.min(count - 1, Math.round(d / step)));
        const q = f.project(n.samples[si * 2], n.samples[si * 2 + 1]);
        const px = q[0], py = q[1];
        if (!(px >= lo && px <= hiX && py >= lo && py <= hiY)) {
          if (l0 !== li) { lag[i] = li; changed = true; }
          prevS[i] = NaN;
          continue;
        }
      }
      cand.push(i);
      cs.push(s);
      half.push(Math.min(Math.max(1, carsOf(n.lineCars?.[line] ?? 8)) * 20, meta[p * 4 + 3]) / 2);
      tauOf.push(tau);
      if (l0 !== li) { lag[i] = li; changed = true; }
    }
    this.guardedCount = cand.length;
    this.heldCount = 0;
    this.conflictHeld = 0;
    this.conflictWaitMax = 0;
    if (cand.length < 2) {
      if (cand.length) prevS[cand[0]] = cs[0];
      return changed;
    }
    this.singleWait.clear();
    this.drop.clear();
    if (this.singles && this.singleOn.size && this.holdOnSingles(f, cand, cs, half, tauOf)) changed = true;
    if (conflicts && (this.crossOn.size || this.moveRes.length)) {
      if (this.holdAtConflicts(f, cand, cs, half, tauOf)) changed = true;
    }
    const gapM = GUARD_GAP_M;
    // Each candidate's place on every track (an edge in its direction of travel) from its back
    // (where it was or is, the further back) to just past its front: the coordinate on a track is
    // from the edge's first node in the direction of travel, so a candidate's coordinate there is
    // its offset along its run plus `off`.
    if (this.regsNet !== n) { this.regs.clear(); sc.keys.length = 0; this.regsNet = n; }
    const regs = this.regs, keys = sc.keys;
    for (const key of keys) regs.get(key)!.length = 0;
    keys.length = 0;
    const sNew = sc.sNew;
    sNew.length = 0;
    for (let c = 0; c < cs.length; c++) sNew.push(cs[c]);
    for (let c = 0; c < cand.length; c++) {
      // (a return run on its own way back takes that way's entries, as a run 0, T-3250)
      const i = cand[c], p = f.trips[i * 2], line = profileLine(p), { geo, gr: run } = trainFrameInto(n, p, 0, sc.frame);
      // on a line here for its conflicts alone (it shares no track), a train standing out its turn
      // at the end of its run holds no one: the next one, late from a wait, would queue behind it
      // there and pass its lateness on to the one after, and so on (lags to the 20-minute cap)
      if (!this.guardedTrack[line] && tauOf[c] >= meta[p * 4 + 2]) continue;
      // T-2980: nor one standing at an end with two places: it is on its own platform or siding,
      // and a train due at its place waits for it below
      if (f.bays && f.bays[i * BAY_STRIDE + 2] >= 0 && tauOf[c] >= arriveS(n, p)) continue;
      const L = meta[p * 4 + 3], first = T[geo * 2], count = T[geo * 2 + 1];
      const was = prevS[i];
      const a = Math.min(cs[c], Number.isNaN(was) ? cs[c] : was) - half[c], b = cs[c] + half[c] + gapM + 10;
      // the entries in run 0's offsets [d0, d1]
      const d0 = run === 0 ? a : L - b, d1 = run === 0 ? b : L - a;
      let k = upper(PF, first, first + count, d0) - 1;
      if (k < first) k = first;
      for (; k < first + count && PF[k] <= d1; k++) {
        const len = PL[k];
        if (PF[k] + len < d0) continue;
        const key = run === 0 ? E[k] : E[k] ^ 1;
        // where the entry starts along this run
        const start = run === 0 ? PF[k] : L - PF[k] - len;
        push(regs, keys, key, c, -start, len);
      }
    }
    // order each track's candidates by where their fronts were (no overtaking on screen), then hold
    // each behind the backs of those ahead that are on it and have not cleared it
    const lists = sc.lists, order = sc.order, fr = sc.fr;
    lists.length = 0;
    for (const key of keys) {
      const v = regs.get(key)!;
      if (v.length < 2 * REG) continue;
      const m = v.length / REG;
      order.length = fr.length = 0;
      for (let j = 0; j < m; j++) {
        order.push(j);
        const c = v[j * REG], was = prevS[cand[c]];
        fr.push((Number.isNaN(was) ? cs[c] : Math.min(was, cs[c])) + v[j * REG + 1] + half[c]);
      }
      sortFr = fr;
      sortV = v;
      order.sort(byFront);
      const out = sc.outs[lists.length] ??= [];
      out.length = 0;
      for (const j of order) for (let q = 0; q < REG; q++) out.push(v[j * REG + q]);
      lists.push(out);
    }
    // where a train on it has its back, clamped to the track's start; Infinity when it holds no one
    const holds = (c: number, off: number, zone: number) => {
      const back = sNew[c] + off - half[c];
      return back < zone && back + 2 * half[c] > 0 ? Math.max(back, 0) : Infinity;
    };
    // T-2233: the passing station each candidate stands at on its outer track (-1 none), and a pair
    // where one is there and the other runs through it, so is beside it
    const outer = this.passStops.size ? this.outerAt(f, cand, cs, half) : null;
    const beside = (a: number, b: number) => {
      const p = f.trips[cand[a] * 2], q = f.trips[cand[b] * 2];
      return (outer![a] >= 0 && !!this.passThrough.get(profileLine(q))?.has(outer![a])) || (outer![b] >= 0 && !!this.passThrough.get(profileLine(p))?.has(outer![b]));
    };
    if (outer && this.waitForPassing(f, cand, cs, outer, tauOf, uTime)) changed = true;
    const besideIn = outer ? lists.map((v) => {
      for (let j = 0; j < v.length; j += REG) if (outer[v[j]] >= 0) return true;
      return false;
    }) : null;
    for (let pass = 0; pass < 6; pass++) {
      let moved = false;
      lists.forEach((v, li) => {
        let m = Infinity;
        for (let j = 0; j < v.length; j += REG) {
          const c = v[j], off = v[j + 1], zone = v[j + 2];
          let mc = m;
          if (besideIn?.[li]) {
            // each train ahead holds it unless the two are beside each other
            mc = Infinity;
            for (let q = 0; q < j; q += REG) {
              if (beside(c, v[q])) { if (pass === 0) this.passedBy++; continue; }
              mc = Math.min(mc, holds(v[q], v[q + 1], v[q + 2]));
            }
          }
          if (mc < Infinity) {
            const cap = mc - gapM - off - half[c];
            if (sNew[c] > cap + 1e-6) {
              sNew[c] = cap;
              moved = true;
            }
          }
          m = Math.min(m, holds(c, off, zone));
        }
      });
      if (!moved) break;
    }
    if (f.bays) this.holdForPlaces(f, cand, cs, half, tauOf, sNew);
    // a held candidate's lag: the time in its run when it was at its new place
    for (let c = 0; c < cand.length; c++) {
      const i = cand[c], p = f.trips[i * 2];
      if (sNew[c] < cs[c] - 1e-3) {
        const tau = timeAt(n, p, Math.max(0, sNew[c]), tauOf[c]);
        const l = this.capLag(i, uTime - f.trips[i * 2 + 1] - tau);
        if (l > lag[i]) { lag[i] = l; changed = true; }
        this.gapped[i] = 1;
        this.heldCount++;
      } else if (this.gapped[i] && lag[i] > 0 && this.waitRes[i] < 0 && !this.singleWait.has(i) && !(outer && outer[c] >= 0)) {
        // free again, and standing in a stop its own timetable has (a hold at a merge, charged to it
        // already): the wait it stood behind the train ahead was this one, so it leaves when its
        // timetable says, the stand shortened by the lag. Where it stands is the same.
        const l = uTime - f.trips[i * 2 + 1] - timeAt(n, p, cs[c], uTime - f.trips[i * 2 + 1]);
        if (l < lag[i] - 0.5) { lag[i] = Math.max(0, l); changed = true; }
      }
      prevS[i] = sNew[c] < cs[c] - 1e-3 ? profileS(n, p, uTime - f.trips[i * 2 + 1] - lag[i]) : cs[c];
      // still running when its train is due out again: its next trip leaves that much later
      if (lag[i] > 0 && f.ends && f.nexts && !this.drop.has(i)) {
        const dep = f.trips[i * 2 + 1], arrive = dep + meta[p * 4 + 2] + lag[i];
        // and on down its train's trips not started yet, which carry nothing themselves: else a trip
        // after the next would leave on time and draw the train twice (T-3264)
        let at = i, end = arrive;
        for (let k = 0; k < 8 && end > f.ends[at]; k++) {
          const j = this.nextOf(f, at), want = end - f.nexts[at];
          if (j === undefined || !(lag[j] < Math.min(LAG_MAX, want))) break;
          lag[j] = this.capLag(j, want);
          changed = true;
          if (lag[j] >= LAG_MAX) break;
          at = j;
          end = f.trips[j * 2 + 1] + meta[f.trips[j * 2] * 4 + 2] + lag[j];
        }
      }
    }
    for (const i of this.drop) { this.dropTrain(f, i, uTime); changed = true; }
    return changed;
  }

  /** A lag `l` for trip `i`, at most LAG_MAX; one past it marks the trip to be dropped (T-3264). */
  private capLag(i: number, l: number): number {
    if (l <= LAG_MAX) return l;
    this.drop.add(i);
    return LAG_MAX;
  }

  /** The trip trip `i`'s train takes next (`nexts`; the other run, but for a loop), undefined none. */
  private nextOf(f: GuardFrame, i: number): number | undefined {
    const next = f.nexts?.[i];
    if (next === undefined || !Number.isFinite(next)) return undefined;
    const p = f.trips[i * 2];
    const at = (run: number) => this.nextIndex.get((profileLine(p) * 2 + run) * 1e7 + Math.round(next * 100));
    return at(1 - profileRun(p)) ?? at(profileRun(p));
  }

  /** T-3264: trip `i` is dropped, and so are its train's next trips already due (`uTime`, game s -
   * epoch); the first not yet due leaves on time. */
  private dropTrain(f: GuardFrame, i: number, uTime: number) {
    const lag = this.lag;
    this.droppedCount++;
    for (let j: number | undefined = i, k = 0; j !== undefined && k < 64; j = this.nextOf(f, j), k++) {
      if (k > 0 && lag[j] >= LAG_DROPPED) break;
      this.prevS[j] = NaN;
      this.waitRes[j] = -1;
      if (k > 0 && f.trips[j * 2 + 1] > uTime) { lag[j] = 0; break; }
      lag[j] = LAG_DROPPED;
    }
  }

  /**
   * T-2980: a train due at a place at the end of its run (`assignBays`: a dead end's platform, a
   * terminal's siding) that another train still holds (standing there, or leaving from it and not yet
   * off the platform) stands short of the crossover until it is free. Caps `sNew`.
   */
  private holdForPlaces(f: GuardFrame, cand: number[], cs: number[], half: number[], tauOf: number[], sNew: number[]) {
    const B = f.bays!, n = this.net!, meta = n.meta, prevS = this.prevS;
    // each candidate standing at its last stop (its turnaround inside its trip, T-2980): by its
    // timetable and lag, and drawn there last frame too. T-3231: a train held short of the crossover
    // a few seconds out is due there by its decayed lag one long frame later, and would go in unheld.
    const stand = cand.map((i, k) => {
      const p = f.trips[i * 2], a = arriveS(n, p);
      if (tauOf[k] < a) return false;
      return Number.isNaN(prevS[i]) || prevS[i] >= profileS(n, p, a) - 2;
    });
    const leaving = (x: number) => {
      const ox = cand[x] * BAY_STRIDE;
      return B[ox] >= 4 && cs[x] - half[x] < Math.max(bayP(B[ox + 1]), 2 * half[x] + 5);
    };
    const taken = new Set<number>();
    for (let c = 0; c < cand.length; c++) {
      const o = cand[c] * BAY_STRIDE;
      // (by one on its way in too: the nearest takes it first, below)
      if (B[o + 2] >= 4) taken.add(B[o + 2]);
      if (leaving(c)) taken.add(leftFrom(B[o]));
    }    if (!taken.size) return;
    const toEnd = (c: number) => meta[f.trips[cand[c] * 2] * 4 + 3] - (Number.isNaN(prevS[cand[c]]) ? cs[c] : prevS[cand[c]]);
    // T-3231: per place, the trains past their hold point on the way in (`going`) and those waiting at
    // it (`queued`), as drawn this frame. Nearest first, so the one ahead is placed when the next is
    // looked at: the following rule ran before this, behind where the one ahead would be unheld.
    const going = new Map<number, number[]>(), queued = new Map<number, number[]>();
    const add = (m: Map<number, number[]>, k: number, c: number) => {
      const v = m.get(k);
      if (v) v.push(c);
      else m.set(k, [c]);
    };
    const order = cand.map((_, c) => c).sort((a, b) => toEnd(a) - toEnd(b) || a - b);
    for (const c of order) {
      const i = cand[c], p = f.trips[i * 2], o = i * BAY_STRIDE, place = B[o + 2];
      if (place < 4 || !taken.has(place) || stand[c]) continue;
      const L = meta[p * 4 + 3], plat = Math.max(bayP(B[o + 3]), 2 * half[c] + 5), short = L - plat - TURNBACK_M - GUARD_GAP_M - half[c];
      // (where its timetable has it stand for the place further on, its front short of the platform, it
      // waits there: held short of that, it would carry the timetable's whole wait as lag)
      const st = this.standNear(n, p, short, L - plat - half[c]), hold = Number.isNaN(st) ? short : st;
      // standing there itself, or leaving from it, is not taking it from itself; nor is one standing
      // to leave over single track until this one is in (T-3202), which would wait for it for ever.
      // One standing there or on its way in ahead of this one holds it short of the crossover, or,
      // where this one is past that already, its train length and the gap behind its back: the
      // following rule leaves out a train standing at an end, and the two would stand on one platform.
      // One waiting at the hold point ahead of it only keeps it that far behind
      let other = false, behind = Infinity;
      const ahead = (x: number, holds: boolean) => {
        if (holds) other = true;
        const q = f.trips[cand[x] * 2];
        behind = Math.min(behind, L - (meta[q * 4 + 3] - sNew[x] + half[x]) - GUARD_GAP_M - half[c]);
      };
      for (let x = 0; x < cand.length; x++) {
        if (x === c || this.singleWait.has(cand[x])) continue;
        if (B[cand[x] * BAY_STRIDE + 2] === place && stand[x]) ahead(x, true);
        else if (leftFrom(B[cand[x] * BAY_STRIDE]) === place && leaving(x)) other = true;
      }
      for (const x of going.get(place) ?? []) ahead(x, true);      for (const x of queued.get(place) ?? []) ahead(x, false);
      const was = Number.isNaN(prevS[i]) ? cs[c] : prevS[i];
      // already over the crossover: it goes on, behind the one ahead
      const cap = other && was <= hold + 1 ? Math.min(hold, behind) : behind;
      if (sNew[c] > cap) {
        if (this.placeLog && this.placeLog.length < 40) this.placeLog.push({ t: f.time, i, place, s: +cs[c].toFixed(0), L: meta[p * 4 + 3], lag: this.lag[i], cap: +cap.toFixed(0), who: cand.map((j, x) => [j, B[j * BAY_STRIDE], B[j * BAY_STRIDE + 2], stand[x] ? 1 : 0, +(cs[x] - half[x]).toFixed(0), +tauOf[x].toFixed(0), +this.lag[j].toFixed(0), f.trips[j * 2]]).filter((w) => leftFrom(w[1] as number) === place || w[2] === place) });
        sNew[c] = Math.max(0, cap);
      }
      if (sNew[c] > hold + HOLD_TOL_M) add(going, place, c);
      else if (sNew[c] >= hold - HOLD_TOL_M) add(queued, place, c);
    }
  }

  /** T-3231: the furthest offset in (`from`, `to`] along its run where profile `p` stands still by its
   * timetable before its last stop (the capacity's hold for a place at its end), NaN none. */
  private standNear(n: NetworkBuffers, p: number, from: number, to: number): number {
    if (this.standPhases !== n.phases) { this.standCache.clear(); this.standPhases = n.phases; }
    const key = p * 2 ** 27 + Math.round(from * 2);
    const had = this.standCache.get(key);
    if (had !== undefined) return had;
    const ph = n.phases, first = n.meta[p * 4], count = n.meta[p * 4 + 1];
    let out = NaN;
    // (the last phase brakes to the last stop and stays)
    for (let k = first; k + 1 < first + count; k++) {
      const t0 = ph[k * 4], v = ph[k * 4 + 2], acc = ph[k * 4 + 3], t1 = ph[(k + 1) * 4];
      let s = ph[k * 4 + 1];
      if (v !== 0 || acc !== 0) {
        if (!(acc < 0) || t0 + v / -acc >= t1 - 1e-3) continue;
        s += (v * v) / (2 * -acc);
      }
      if (s > from && s <= to) out = s;
    }
    this.standCache.set(key, out);
    return out;
  }

  /**
   * T-1966: the waits at conflicts. Each candidate whose body is over a conflict, or whose front
   * reached its hold point this frame, has its time there from its timetable and lag: [A, B], from
   * its front at the hold point to its back clear. One already over it holds it until B. The rest
   * go in the order of their A: one goes at A when no train on a crossing route holds the point
   * then, else at the end of that train's B, standing at the hold point meanwhile (its lag grows),
   * and a later train on a crossing route waits behind its turn too, so no one waits for ever.
   * Updates `cs` and `tauOf` of those it holds; true when a lag changed.
   */
  private holdAtConflicts(f: GuardFrame, cand: number[], cs: number[], half: number[], tauOf: number[]): boolean {
    const n = this.net!, T = n.pathTable!, E = n.pathEntry!, PF = n.pathFrom!, PL = n.pathLen!, meta = n.meta;
    const lag = this.lag, prevS = this.prevS, waitRes = this.waitRes, waitFrom = this.waitFrom;
    if (this.tauPhases !== n.phases) { this.tauCache.clear(); this.tauPhases = n.phases; }
    const uTime = f.time - f.epoch;
    // per candidate: on a tram line (T-3032), which yields to trains at a flat crossing
    const tram = cand.map((i) => ((n.lineCars?.[profileLine(f.trips[i * 2])] ?? 8) % 1) === TRAM_MARK);
    // per conflict: candidate, its route there (the edge at a crossing, the move at a junction), its
    // offset along its run
    const regs = new Map<number, number[]>();
    const reg = (res: number, c: number, route: number, sx: number) => {
      const v = regs.get(res);
      if (v) v.push(c, route, sx);
      else regs.set(res, [c, route, sx]);
    };
    for (let c = 0; c < cand.length; c++) {
      const i = cand[c], p = f.trips[i * 2], { geo, gr: run } = trainFrame(n, p, 0);
      const L = meta[p * 4 + 3], first = T[geo * 2], count = T[geo * 2 + 1];
      const was = prevS[i], s = cs[c], h = half[c];
      // a conflict at sx concerns it from its front at the hold point (sx - h - before) to its back
      // clear (sx + h + after), since where it was last frame; and one whose hold point it reaches
      // before its back clears one it is at (so it does not go over that one only to stop on it)
      const a = Math.min(s, Number.isNaN(was) ? s : was) - h - CONFLICT_AFTER_M;
      const b = s + 3 * h + 2 * CONFLICT_BEFORE_M + CONFLICT_AFTER_M + 1;
      const d0 = run === 0 ? a : L - b, d1 = run === 0 ? b : L - a;
      let k = upper(PF, first, first + count, d0) - 1;
      if (k < first) k = first;
      for (; k < first + count && PF[k] <= d1; k++) {
        const len = PL[k];
        if (PF[k] + len < d0) continue;
        const ent = E[k];
        const start = run === 0 ? PF[k] : L - PF[k] - len;
        const xs = this.crossOn.get(ent >> 1);
        if (xs) for (let q = 0; q < xs.length; q += 2) {
          const fromA = xs[q + 1] * len, along = ((run === 0 ? ent : ent ^ 1) & 1) === 0 ? fromA : len - fromA;
          const sx = start + along;
          if (sx > a && sx <= b) reg(xs[q], c, ent >> 1, sx);
        }
        // the node at the end of this entry along run 0
        if (k + 1 < first + count) {
          const sx = run === 0 ? PF[k + 1] : L - PF[k + 1];
          if (sx > a && sx <= b) {
            const m = this.moveIdx.get(run === 0 ? E[k] * MOVE_KEY + E[k + 1] : (E[k + 1] ^ 1) * MOVE_KEY + (E[k] ^ 1));
            if (m !== undefined) reg(this.moveRes[m], c, m, sx);
          }
        }
      }
    }
    // candidate `c`'s time over the conflict at `sx` along its run, game s - epoch: its front at the
    // hold point to its back clear, or to the end of its stand at the run's end when still over it
    // then (it is drawn standing there until `ends`)
    const span = (c: number, sx: number): [number, number] => {
      const i = cand[c], p = f.trips[i * 2], [tIn, tOut] = this.tauAt(n, p, sx, half[c]);
      const base = f.trips[i * 2 + 1] + lag[i];
      return [base + tIn, f.ends && tOut >= meta[p * 4 + 2] - 1e-3 ? Math.max(base + tOut, f.ends[i]) : base + tOut];
    };
    let changed = false;
    const M = this.moveRes.length;
    const grants: number[] = []; // candidate, route, A, B
    const asks: number[] = []; // index into v, A
    // per candidate this frame: the first conflict it has to wait at, and when it reaches it
    const mustWait = new Map<number, [number, number]>();
    // candidates already over a conflict: they take their turn first at the next, so none is made
    // to stop over one for a train that reached the next after it
    const over = new Set<number>();
    // over the conflict at `sx` already (or past its hold point) last frame, or from the start of its
    // run (its train stood there before it, the last trip's end). One first looked at this frame
    // (come into view, zoomed in to, after a clock jump) takes its turn by its timetable like the
    // rest, so two found over one point are parted.
    const overIt = (c: number, sx: number) => prevS[cand[c]] > sx - half[c] - CONFLICT_BEFORE_M + 2 * HOLD_TOL_M || this.tauAt(n, f.trips[cand[c] * 2], sx, half[c])[0] === 0;
    for (const v of regs.values()) for (let j = 0; j < v.length; j += 3) if (overIt(v[j], v[j + 2])) over.add(v[j]);
    // again while a pass held someone: one held at a conflict ahead stands longer over one behind
    // it, and the trains at that one see it so
    for (let pass = 0, moved = true; moved && pass < 3; pass++) {
      moved = false;
      this.conflictHeld = 0;
      this.conflictWaitMax = 0;
      for (const [res, v] of regs) {
        if (v.length < 6) continue;
        const crossing = res < this.nCross;
        const conflict = (x: number, y: number) => (crossing ? x !== y : this.movePairs.has(x * M + y));
        let any = false;
        for (let j = 3; j < v.length && !any; j += 3) for (let q = 0; q < j && !any; q += 3) any = conflict(v[j + 1], v[q + 1]);
        if (!any) continue;
        grants.length = 0;
        asks.length = 0;
        for (let j = 0; j < v.length; j += 3) {
          const c = v[j], sx = v[j + 2], i = cand[c];
          const [A, B] = span(c, sx);
          if (overIt(c, sx)) {
            // it keeps it until its back is clear
            grants.push(c, v[j + 1], -Infinity, B);
            if (waitRes[i] === res) waitRes[i] = -1;
          } else asks.push(j, A);
        }
        if (!asks.length) continue;
        const order = Array.from({ length: asks.length / 2 }, (_, q) => q);
        const first = (q: number) => (over.has(v[asks[q * 2]]) ? 0 : 1);
        // trams last: they take the room the trains leave
        const yielding = (q: number) => (tram[v[asks[q * 2]]] ? 1 : 0);
        order.sort((x, y) => yielding(x) - yielding(y) || first(x) - first(y) || asks[x * 2 + 1] - asks[y * 2 + 1] || asks[x * 2] - asks[y * 2]);
        for (const q of order) {
          const j = asks[q * 2], c = v[j], route = v[j + 1], sx = v[j + 2], i = cand[c], p = f.trips[i * 2];
          const [A, B] = span(c, sx), occ = B - A;
          const elsewhere = mustWait.get(c);
          if (elsewhere && elsewhere[0] !== res && elsewhere[1] < B) {
            // it has to wait at another conflict before its back clears this one: it stands short of
            // this one too (so it does not block it while it waits) and takes no turn here; one
            // found long over it (come into view there) is left where it is
            if (A < uTime && uTime - A <= CONFLICT_WAIT_MAX && lag[i] <= 2 * CONFLICT_WAIT_MAX) {
              lag[i] = this.capLag(i, lag[i] + uTime - A);
              tauOf[c] = uTime - f.trips[i * 2 + 1] - lag[i];
              cs[c] = profileS(n, p, tauOf[c]);
              changed = moved = true;
            }
            continue;
          }
          // it goes once every train on a crossing route ahead of it in the order has cleared (none
          // slips in before one waiting, even where it would clear in time)
          let go = A;
          for (let again = true, rounds = 0; again && rounds < 8; rounds++) {
            again = false;
            for (let g = 0; g < grants.length; g += 4) {
              if (grants[g + 3] <= go || grants[g] === c || !conflict(route, grants[g + 1])) continue;
              if (!tram[c]) {
                if (!tram[grants[g]]) go = grants[g + 3];
              } else if (tram[grants[g]]) {
                go = grants[g + 3];
              } else if (grants[g + 2] < go + occ) {
                // a train due over it while it would be: the tram waits for that train to clear
                go = grants[g + 3];
                again = true;
              }
            }
          }
          if (go <= A + 1e-6) {
            grants.push(c, route, A, A + occ);
            if (waitRes[i] === res) this.endWait(i, A);
            if (elsewhere?.[0] === res) mustWait.delete(c);
            continue;
          }
          if (!elsewhere || A < elsewhere[1]) {
            mustWait.set(c, [res, A]);
            if (elsewhere?.[0] !== res) moved = true;
          }
          // a wait runs from when it first had to stand, whichever conflicts it stands for since
          if (waitRes[i] < 0) waitFrom[i] = A;
          waitRes[i] = res;
          // (a lag past twice the cap: waits chained over several conflicts, let over too)
          if (go - waitFrom[i] > CONFLICT_WAIT_MAX || lag[i] > 2 * CONFLICT_WAIT_MAX) {
            // too long: let over now, drawn through what is there (waitFrom -Infinity: let over, so it
            // keeps going until it is over the point)
            grants.push(c, route, A, A + occ);
            if (waitFrom[i] !== -Infinity) {
              this.conflictLetThrough++;
              const w = A - waitFrom[i];
              if (w > this.conflictLongest) this.conflictLongest = w;
              if (this.log) {
                const by: number[] = [];
                for (let g = 0; g < grants.length - 4; g += 4) if (grants[g + 3] > A && conflict(route, grants[g + 1])) by.push(f.trips[cand[grants[g]] * 2], +(grants[g + 3] - uTime).toFixed(0), +(cs[grants[g]]).toFixed(0));
                this.log.push({ res, p, s: +cs[c].toFixed(0), sx: +sx.toFixed(0), wait: +(go - waitFrom[i]).toFixed(0), by });
              }
              waitFrom[i] = -Infinity;
            }
            if (mustWait.get(c)?.[0] === res) mustWait.delete(c);
            continue;
          }
          // it goes at `go`: late by go - A, or standing at the hold point until then
          const extra = Math.min(go, uTime) - A;
          if (extra > 0) {
            const l = this.capLag(i, lag[i] + extra);
            if (l - lag[i] > 1e-3) moved = true;
            if (l !== lag[i]) { lag[i] = l; changed = true; }
            tauOf[c] = uTime - f.trips[i * 2 + 1] - lag[i];
            cs[c] = profileS(n, p, tauOf[c]);
          }
          grants.push(c, route, go, go + occ);
          if (go <= uTime) {
            this.endWait(i, go);
            if (mustWait.get(c)?.[0] === res) mustWait.delete(c);
          } else if (A <= uTime) {
            this.conflictHeld++;
            this.conflictWaitMax = Math.max(this.conflictWaitMax, uTime - waitFrom[i]);
          }
        }
      }
    }
    // a wait no conflict holds any more (one let over keeps going until it is over the point)
    for (let c = 0; c < cand.length; c++) {
      const i = cand[c];
      if (waitRes[i] >= 0 && waitFrom[i] !== -Infinity && !mustWait.has(c)) waitRes[i] = -1;
    }
    return changed;
  }

  /**
   * T-3202: the turns on two-way single track. Each candidate is looked at on the next stretch of its
   * run it has not cleared: its time there from its timetable and lag, [A, B], from leaving its stop
   * onto it to reaching its stop past it. One already on it keeps it until B. The rest go in the order
   * of their A, each at A unless a train going the other way holds the stretch then (or would before
   * it is clear), else once that train is in, standing at its stop meanwhile (its lag grows). Updates
   * `cs` and `tauOf` of those it holds; true when a lag changed.
   */
  private holdOnSingles(f: GuardFrame, cand: number[], cs: number[], half: number[], tauOf: number[]): boolean {
    const n = this.net!, meta = n.meta, lag = this.lag, prevS = this.prevS;
    if (this.singlePhases !== n.phases) { this.singleCache.clear(); this.singlePhases = n.phases; }
    const uTime = f.time - f.epoch;
    this.singleHeld = 0;
    // per stretch: candidate, way over it, A, B, already on it (1) or not
    const regs = new Map<number, number[]>();
    for (let c = 0; c < cand.length; c++) {
      const i = cand[c], p = f.trips[i * 2], { geo, gr: run } = trainFrame(n, p, 0);
      const st = this.singleOn.get(geo);
      if (!st) continue;
      const L = meta[p * 4 + 3], base = f.trips[i * 2 + 1] + lag[i];
      // the stretches in the order this run meets them
      for (let q = run === 0 ? 0 : st.length - 4; q >= 0 && q < st.length; q += run === 0 ? 4 : -4) {
        const a = run === 0 ? st[q + 1] : L - st[q + 2], b = run === 0 ? st[q + 2] : L - st[q + 1];
        const [tIn, tOut] = this.singleSpan(n, p, a, b, half[c]);
        if (base + tOut <= uTime || tOut <= tIn) continue;
        const was = prevS[i], sIn = profileS(n, p, tIn);
        // (one first looked at this frame, come into view or after a clock jump, takes its turn by its
        // timetable like the rest, so two found on the stretch together are parted)
        const on = !Number.isNaN(was) && was > sIn + HOLD_TOL_M;
        const v = regs.get(st[q]), row = [c, st[q + 3] ^ run, base + tIn, base + tOut, on ? 1 : 0];
        if (v) v.push(...row);
        else regs.set(st[q], row);
        break;
      }
    }
    let changed = false;
    const R = 5;
    for (const v of regs.values()) {
      if (v.length < 2 * R) continue;
      let both = false;
      for (let j = R; j < v.length && !both; j += R) both = v[j + 1] !== v[1];
      if (!both) continue;
      // candidate, way, from, to
      const grants: number[] = [];
      const asks: number[] = [];
      for (let j = 0; j < v.length; j += R) {
        if (v[j + 4]) grants.push(v[j], v[j + 1], -Infinity, v[j + 3]);
        else asks.push(j);
      }
      asks.sort((x, y) => v[x + 2] - v[y + 2] || v[x] - v[y]);
      for (const j of asks) {
        const c = v[j], way = v[j + 1], A = v[j + 2], occ = v[j + 3] - A, i = cand[c];
        let go = A;
        for (let again = true, rounds = 0; again && rounds < 8; rounds++) {
          again = false;
          for (let g = 0; g < grants.length; g += 4) {
            if (grants[g + 1] === way || grants[g + 3] + SINGLE_AFTER_S <= go || grants[g + 2] >= go + occ + SINGLE_AFTER_S) continue;
            go = grants[g + 3] + SINGLE_AFTER_S;
            again = true;
          }
        }
        if (go > A + 1e-6 && lag[i] + Math.min(go, uTime) - A > LAG_MAX) {
          // waited too long behind a timetable that cannot be drawn: let on this frame, then dropped
          this.singleLetOn++;
          this.drop.add(i);
          go = A;
        }
        grants.push(c, way, go, go + occ);
        const extra = Math.min(go, uTime) - A;
        if (extra > 0) {
          if (go > uTime) { this.singleHeld++; this.singleWait.add(i); }
          lag[i] += extra;
          changed = true;
          tauOf[c] = uTime - f.trips[i * 2 + 1] - lag[i];
          cs[c] = profileS(n, f.trips[i * 2], tauOf[c]);
        }
      }
    }
    return changed;
  }

  /** Trip times when profile `p` leaves its stop onto the single-track stretch [a, b] along its run
   * (or its front reaches the stretch, `CONFLICT_BEFORE_M` short, where no stop is near) and reaches
   * its stop past it (or its back is `CONFLICT_AFTER_M` past). */
  private singleSpan(n: NetworkBuffers, p: number, a: number, b: number, h: number): readonly [number, number] {
    const key = p * 2 ** 27 + Math.round(a * 2);
    const tIn = this.singleCache.get(key * 2), tOut = this.singleCache.get(key * 2 + 1);
    if (tIn !== undefined && tOut !== undefined) return [tIn, tOut];
    const ph = n.phases, first = n.meta[p * 4], count = n.meta[p * 4 + 1], dur = n.meta[p * 4 + 2];
    const mid = (a + b) / 2;
    let x = NaN, y = NaN;
    for (let k = first; k < first + count; k++) {
      // where it stands still and from when: a stand, or the end of a braking phase that stops it (a
      // run's last stop has no stand of its own: the trip's last phase brakes to it and stays)
      const t0 = ph[k * 4], v = ph[k * 4 + 2], acc = ph[k * 4 + 3], t1 = k + 1 < first + count ? ph[(k + 1) * 4] : dur;
      let s = ph[k * 4 + 1], from = t0;
      if (v !== 0 || acc !== 0) {
        if (!(acc < 0) || t0 + v / -acc >= t1 - 1e-3) continue;
        from = t0 + v / -acc;
        s += (v * v) / (2 * -acc);
      }
      // the last stand near the start (where it leaves from), the first near the end (where it arrives)
      if (s >= a - SINGLE_STOP_M && s <= Math.min(a + SINGLE_STOP_M, mid)) x = t1;
      else if (Number.isNaN(y) && s >= Math.max(b - SINGLE_STOP_M, mid) && s <= b + SINGLE_STOP_M) y = from;
    }
    if (Number.isNaN(x)) x = a - h - CONFLICT_BEFORE_M <= profileS(n, p, 0) + HOLD_TOL_M ? 0 : timeAt(n, p, a - h - CONFLICT_BEFORE_M + HOLD_TOL_M, dur);
    if (Number.isNaN(y)) y = b + h + CONFLICT_AFTER_M >= profileS(n, p, dur) - HOLD_TOL_M ? dur : timeAt(n, p, b + h + CONFLICT_AFTER_M, dur);
    this.singleCache.set(key * 2, x);
    this.singleCache.set(key * 2 + 1, y);
    return [x, y];
  }

  /** Per candidate, the passing station whose outer track it is on (`PASS_IN`), -1 none (T-2233). */
  private outerAt(f: GuardFrame, cand: number[], cs: number[], half: number[]): Int32Array {
    const meta = this.net!.meta, out = new Int32Array(cand.length).fill(-1);
    for (let c = 0; c < cand.length; c++) {
      const p = f.trips[cand[c] * 2], st = this.passStops.get(profileLine(p));
      // (the stops are along its path: a return run on its own way back is not looked for on them, T-3250)
      if (!st || trainFrame(this.net!, p, 0).geo !== profileLine(p)) continue;
      const run0 = profileRun(p) === 0, L = meta[p * 4 + 3], s = cs[c], h = half[c];
      for (let k = 0; k < st.length; k += 5) {
        // the outer track's leads in its travel direction: in before the platform, out after it
        const at = run0 ? st[k] : L - st[k], ph = st[k + 1], [lin, lout] = run0 ? [st[k + 3], st[k + 4]] : [st[k + 4], st[k + 3]];
        if (s - h >= at - ph - PASS_IN * lin && s + h <= at + ph + lout) { out[c] = st[k + 2]; break; }
      }
    }
    return out;
  }

  /**
   * T-3346: a train standing on a passing station's outer track waits there on screen for a faster
   * train its timetable has pass it first. While that train is drawn short of it but due past it, it
   * takes that train's lag, as far as its stand allows (never drawn back along its run), so the two
   * keep their timetable's order and the time between them. True when a lag changed.
   */
  private waitForPassing(f: GuardFrame, cand: number[], cs: number[], outer: Int32Array, tauOf: number[], uTime: number): boolean {
    const n = this.net!, meta = n.meta, lag = this.lag;
    let changed = false;
    for (let c = 0; c < cand.length; c++) {
      const o = outer[c];
      if (o < 0) continue;
      const i = cand[c], p = f.trips[i * 2], st = this.passStops.get(profileLine(p))!;
      const L = meta[p * 4 + 3], run0 = profileRun(p) === 0;
      let at = NaN;
      for (let k = 0; k < st.length; k += 5) if (st[k + 2] === o) { at = run0 ? st[k] : L - st[k]; break; }
      const key = this.keyAt(p, at - 1), past = cs[c] - at;
      if (key < 0) continue;
      let want = lag[i];
      for (let e = 0; e < cand.length; e++) {
        const j = cand[e];
        if (lag[j] <= want) continue;
        const q = f.trips[j * 2], d = this.passThrough.get(profileLine(q))?.get(o);
        if (d === undefined) continue;
        const atq = profileRun(q) === 0 ? d : meta[q * 4 + 3] - d;
        if (cs[e] >= atq + past || profileS(n, q, uTime - f.trips[j * 2 + 1]) < atq + past) continue;
        if (this.keyAt(q, atq - 1) !== key) continue;
        want = lag[j];
      }
      if (want <= lag[i]) continue;
      const dep = f.trips[i * 2 + 1];
      const stays = (l: number) => Math.abs(profileS(n, p, uTime - dep - l) - cs[c]) < 0.5;
      let lo = lag[i], hi = Math.min(want, LAG_MAX);
      if (!stays(hi)) {
        for (let it = 0; it < 12; it++) { const mid = (lo + hi) / 2; if (stays(mid)) lo = mid; else hi = mid; }
        hi = lo;
      }
      if (hi > lag[i]) { lag[i] = hi; tauOf[c] = uTime - dep - hi; changed = true; }
    }
    return changed;
  }

  /** The track (an edge in the direction of travel, as the guard's lists key them) trip profile `p`
   * is on at `s` along its run, -1 none. */
  private keyAt(p: number, s: number): number {
    const n = this.net!, T = n.pathTable!, E = n.pathEntry!, PF = n.pathFrom!, PL = n.pathLen!;
    const { geo, gr: run } = trainFrame(n, p, 0);
    const first = T[geo * 2], count = T[geo * 2 + 1], d = run === 0 ? s : n.meta[p * 4 + 3] - s;
    const k = upper(PF, first, first + count, d) - 1;
    if (k < first || d > PF[k] + PL[k]) return -1;
    return run === 0 ? E[k] : E[k] ^ 1;
  }

  /** Trip `i`'s wait ends: it goes over at `at` (game s - epoch). */
  private endWait(i: number, at: number) {
    const w = at - this.waitFrom[i];
    if (this.waitRes[i] >= 0 && w > 0 && w < Infinity) {
      this.conflictWaits++;
      this.conflictWaitSum += w;
      if (w > this.conflictLongest) this.conflictLongest = w;
    }
    this.waitRes[i] = -1;
  }

  /** Trip times when profile `p`'s front reaches the hold point of a conflict `sx` along its run,
   * and when its back clears it. */
  private tauAt(n: NetworkBuffers, p: number, sx: number, h: number): readonly [number, number] {
    const key = p * 2 ** 27 + Math.round(sx * 2);
    const tIn = this.tauCache.get(key * 2), tOut = this.tauCache.get(key * 2 + 1);
    if (tIn !== undefined && tOut !== undefined) return [tIn, tOut];
    const dur = n.meta[p * 4 + 2];
    const sIn = sx - h - CONFLICT_BEFORE_M, sOut = sx + h + CONFLICT_AFTER_M;
    // over it from the start of the run: from the trip's start, not when it leaves its first stop.
    // A timetabled hold for this conflict stands at the hold point (sim `HOLD_MARGIN_M`, to float32's
    // precision): HOLD_TOL_M keeps it out of the time over it
    const a = sIn <= profileS(n, p, 0) + HOLD_TOL_M ? 0 : timeAt(n, p, sIn + HOLD_TOL_M, dur);
    // a back still over it where the run ends stands there until the trip ends
    const b = sOut >= profileS(n, p, dur) - HOLD_TOL_M ? dur : timeAt(n, p, sOut, dur);
    this.tauCache.set(key * 2, a);
    this.tauCache.set(key * 2 + 1, b);
    return [a, b];
  }
}

/** Numbers per registration on a track: candidate, offset to its coordinate there, the track's length. */
const REG = 3;

/** `order.sort`'s comparator and what it reads, kept so no closure is made for each track each frame: the
 * fronts of a track's registrations and the registrations (`REG` numbers each) */
let sortFr: number[] = [], sortV: number[] = [];
const byFront = (x: number, y: number) => sortFr[y] - sortFr[x] || sortV[x * REG] - sortV[y * REG];

/** `regs` keeps its arrays from frame to frame (emptied, not dropped); `keys` lists the tracks in the order this
 * frame first met them, the order a new map each frame gave */
function push(regs: Map<number, number[]>, keys: number[], key: number, c: number, off: number, zone: number) {
  let v = regs.get(key);
  if (!v) regs.set(key, (v = []));
  // a run over the same edge twice (out and back on one track) counts its nearer pass
  if (!v.length) keys.push(key);
  else for (let j = 0; j < v.length; j += REG) if (v[j] === c) return;
  v.push(c, off, zone);
}

/** The first index in [lo, hi) whose value is above `x`. */
function upper(a: Float32Array, lo: number, hi: number, x: number): number {
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (a[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The latest trip time, no later than `tauMax`, at which profile `p` is at offset `s` or short
 * of it: the inverse of `profileS`. */
export function timeAt(n: NetworkBuffers, p: number, s: number, tauMax: number): number {
  const ph = n.phases, first = n.meta[p * 4], count = n.meta[p * 4 + 1];
  if (!count) return tauMax;
  // the last phase starting at or before s
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ph[mid * 4 + 1] <= s) lo = mid;
    else hi = mid - 1;
  }
  const t = ph[lo * 4], s0 = ph[lo * 4 + 1], v = ph[lo * 4 + 2], a = ph[lo * 4 + 3];
  const ds = Math.max(0, s - s0);
  let tt: number;
  if (v === 0 && a === 0) {
    // standing there: until the next phase starts
    tt = lo + 1 < first + count ? ph[(lo + 1) * 4] - t : 0;
  } else if (Math.abs(a) < 1e-9) tt = ds / v;
  else {
    const disc = v * v + 2 * a * ds;
    tt = disc <= 0 ? (a < 0 ? v / -a : 0) : (-v + Math.sqrt(disc)) / a;
  }
  return Math.min(tauMax, t + Math.max(0, tt));
}
