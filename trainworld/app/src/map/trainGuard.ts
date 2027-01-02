// T-1965: trains are drawn from their own line's timetable, so a faster train would be drawn
// through a slower one ahead of it on the same track. The guard holds such a train back on screen:
// each frame, for the trains in or near the view on lines that share track with another line, a
// train may come no closer than a small gap behind the back of the train ahead on its track, nor
// onto a platform track or merge another train is on (T-5801: a platform is one block, so a train
// whose body overlaps it occupies back to its near end). Held trains are drawn late in their own run (`lag`, game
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
// only draws where it is spent. Trains can meet at a passing loop.

import { lineOfRow, phaseAt } from "./trainEval";
import { arriveS, backBaseOf, profileS, trainFrame, trainFrameInto } from "./networkEval";
import { CameraKey, type LocalCamera } from "./gl";
import { LineKind } from "../workers/lineKind";
import { TURN_MIN_S } from "../game/trackSpecs";
import { isRailVehicle, vehicleKind, vehicleMetres, type NetworkBuffers } from "./networkTypes";
import { throatAt } from "./lineTails";
import { BAY_SLOTS, BAY_STRIDE, bayP } from "./terminalBays";

/** T-2980, T-7086: the place a trip leaving an end starts from (same frame as arrival codes), -1 none. */
const leftFrom = (v: number) => (v < BAY_SLOTS ? -1 : v);
import type { EditTouched } from "../workers/protocol";
import { LATE_MAX_S, metaAt, nextTrip, pathLength, PHASE_EPS_S, phaseCount, phaseFirst, profileLine, profileRun, shownSeconds, TRAIN_TIME_EPS_S, tripDrawn, tripKey, tripsByLine, tripSeconds, type ProfileMeta } from "./profiles";
import { sameNumbers } from "../same";
import { trace } from "../game/freezeTrace";

export { TRAIN_TIME_EPS_S };
const MIN_TAU_S = 2 * TRAIN_TIME_EPS_S;
const STEADY_MOVE_M = 1;
const sessionCounts = { hide: 0, back: 0, jump: 0 };

/** Room left between a held train's front and the back of the train ahead, m. */
export const GUARD_GAP_M = 30;
/** A held train makes up its lag at this many seconds a game second: drawn up to 30% faster than
 * its timetable until it is back on it. */
export const LAG_DECAY = 0.3;
/** T-3264: the lag of a dropped trip, past any trip's length: drawn, picked and tagged nowhere. A train
 * the guard would hold later than LATE_MAX_S is dropped rather than drawn through the train it waits for,
 * with its later trips already due; it comes back on time at its first departure not yet due. */
export const LAG_DROPPED = 1e9;
/** A stand starting further on than the train stopped, m, is a turn partway: it reverses there, and leaves from half a
 * train past the junction (sim `profile::run` `jump`). */
const TURN_JUMP_M = 1;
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
/** T-3202: a stop this near either end of a single-track stretch, m, is where a train waits for it and
 * where it is clear of it (a dead end's train stands mid-platform, a hold short of the stretch) */
const SINGLE_STOP_M = 300;
/** T-3202: a train goes onto a single-track stretch this long after one coming the other way has
 * reached its stop, game s */
export const SINGLE_AFTER_S = 5;
/** A pass of a run over single track that reverses there (sim `capacity::Pass`). */
const BOTH_WAYS = 2;

/** A profile's time on a two-way single-track stretch (T-7791): the way it goes over it (-1: it turns back there), where the
 * stretch starts and ends along its run (m), and the trip seconds it is on it (`singleSpan`). */
export interface SingleUse { stretch: number; way: number; a: number; b: number; from: number; to: number }

/** a missing list is an empty one */
const NO_LIST = new Float64Array(0);

/** What the guard needs of the frame: the time and the view. */
export interface GuardFrame {
  /** game seconds, absolute */
  time: number;
  /** the trip buffer's epoch */
  epoch: number;
  trips: Float32Array;
  /** per trip, when it stops being drawn - epoch (T-206) */
  ends: Float32Array | null;
  /** per trip, the profile of the trip its train runs next, NaN none (T-245, `nextTrip`) */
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

/** How long trip `i` lasts on screen, s (`shownSeconds`). */
const lasts = (f: GuardFrame, meta: ProfileMeta, i: number): number =>
  shownSeconds(tripSeconds(meta, metaAt(meta, f.trips[i * 2])), f.trips[i * 2 + 1], f.ends?.[i]);

export class TrainGuard {
  /** per trip of the buffer: game seconds it is drawn behind its timetable */
  lag = new Float32Array(0);
  private lastTau = new Float64Array(0);
  private shownAt = new Float64Array(0);
  private carried = new Uint8Array(0);
  private lastFrame = NaN;
  private steadyTime = NaN;
  private frame = 1;
  private visited = new Uint32Array(0);
  private visits = new Int32Array(0);
  private visitCount = 0;
  private active: number[] = [];
  private step = 0;
  readonly steadyCounts = sessionCounts;
  /** per trip: its lag was taken from the train ahead (held behind it), so a stand of its own timetable's can take it back */
  private gapped = new Uint8Array(0);
  /** per trip: its offset along its run as last drawn, NaN when not guarded last frame */
  private prevS = new Float64Array(0);
  /** per trip: the conflict it is waiting at (-1 none) and since when (game s - epoch) */
  private waitRes = new Int32Array(0);
  private waitFrom = new Float64Array(0);
  /** per trip: the single-track stretch it is waiting for (-1 none) and since when (game s - epoch),
   * so waiting trains keep FIFO order instead of tying at `uTime` as lag grows */
  private singleWaitAt = new Int32Array(0);
  private singleWaitFrom = new Float64Array(0);
  /** conflicts were guarded last frame */
  private waiting = false;
  private trips: Float32Array | null = null;
  private epoch = NaN;
  private net: NetworkBuffers | null = null;
  private view = new CameraKey();
  private phases: Float32Array | null = null;
  private meta: ProfileMeta | null = null;
  private ends: Float32Array | null = null;
  private nexts: Float32Array | null = null;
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
  /** T-3202, per run (line * 2 + run) with any: its passes over two-way single track in the order it meets them, 4 numbers
   * each: stretch, where it starts and ends along the run (m), and the way (0, 1 or BOTH_WAYS) */
  private singleOn = new Map<number, number[]>();
  private singleData: Float64Array = NO_LIST;
  /** per profile and stretch start: the trip times it leaves its stop onto the stretch and reaches
   * its stop past it (`singleSpan`) */
  private singleCache = new Map<number, number>();
  private singlePhases: Float32Array | null = null;
  /** per profile and hold point: where it stands by its timetable just past it (`standNear`) */
  private standCache = new Map<number, number>();
  private standPhases: Float32Array | null = null;
  /** the last frame: trains standing for single track; since the last `resetCounts`, trains let on
   * at LATE_MAX_S (checks) */
  singleHeld = 0;
  singleLetOn = 0;
  /** since the last `resetCounts`: trips dropped at LATE_MAX_S (checks) */
  droppedCount = 0;
  /** this frame: trips held past LATE_MAX_S, dropped at the end of `update` */
  private drop = new Set<number>();  /** the game time of the last update: the lags hold for the frame drawn at it */
  lastTime = NaN;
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
  /** the trips standing at their stop for single track this frame, each with those it waits for */
  private singleWait = new Map<number, number[]>();
  /** T-5801: `NetworkBuffers.platforms` indexed by `line * 2 + run` -> first span offset & span count */
  private platData: Float64Array | undefined = undefined;
  private platStart = new Int32Array(0);
  private platCount = new Int32Array(0);
  private maxPlatSpan = 0;

  resetCounts() {
    this.conflictLongest = 0;
    this.conflictWaits = 0;
    this.conflictWaitSum = 0;
    this.conflictLetThrough = 0;
    this.singleLetOn = 0;
    this.droppedCount = 0;
  }

  /** T-4460: what the last `setNetwork` kept besides the flags and boxes: per edge the lines on it, one entry for each
   * path entry over it (a line's own entries and its return run's both count) */
  private kept: { edgeLines: Map<number, number[]>; lines: number } | null = null;
  /** checks: the last `setNetwork` patched the last network's state by the lines that changed */
  lastPatched = false;

  /**
   * The state a network's lines give the guard. Given the edit's `touched` (and a network posted as changes to the last
   * one), only the lines whose path entries, cars or samples changed are read again, and the lines sharing an edge with
   * one of them; else the whole network (T-4460).
   */
  setNetwork(n: NetworkBuffers, touched?: EditTouched | null) {
    if (n === this.net) return;
    this.view.reset();
    const was = this.net, kept = this.kept;
    this.net = n;
    this.kept = null;
    this.lastPatched = false;
    this.tauCache.clear();
    this.singleCache.clear();
    if (n.platforms !== this.platData) this.readPlatforms(n.platforms);
    const singleLines = this.readSingles(n.singles ?? NO_LIST);
    const T = n.pathTable, E = n.pathEntry;
    const lines = (n.lineTable.length / 4) | 0;
    // a row of the path table past the lines is a return run's own way back, its line's (T-3250)
    const base = backBaseOf(n.lineTable), lineOf = lineOfRow(base);
    const patch = !!(kept && was && touched && !touched.all && n.patch && was.serial !== undefined && n.patch.base === was.serial && T && E && was.pathTable && was.pathEntry &&
      was.pathTable.length === T.length && kept.lines === lines && this.boxes && this.boxes.length === lines * 4 &&
      this.trackBase.length === lines && this.allBase.length === lines);
    this.moveRes = [];
    this.movePairs.clear();
    this.baysFor = null;
    if (!T || !E) {
      this.crossOn.clear();
      this.moveIdx.clear();
      this.boxes = null;
      this.guardedTrack = new Uint8Array(lines);
      this.guardedAll = new Uint8Array(lines);
      this.guarded = this.guardedTrack;
      return;
    }
    /** a line's rows: its own and its return run's */
    const rowsOf = (ln: number) => {
      return ln < base ? [ln, ln + base].filter((r) => 2 * r + 1 < T.length) : [];
    };
    const edgeLines = patch ? kept!.edgeLines : new Map<number, number[]>();
    const dirty = new Set<number>(singleLines), boxDirty = new Set<number>();
    if (patch) {
      const T0 = was!.pathTable!, E0 = was!.pathEntry!, PT = n.pathTrack, PT0 = was!.pathTrack, touchedEdges = new Set<number>();
      // the rows whose path entries differ, exactly (what an edit changes of a line's path is not always in `touched`)
      for (let r = 0; r < lines && 2 * r + 1 < T.length; r++) {
        const f = T[2 * r], c = T[2 * r + 1], f0 = T0[2 * r], c0 = T0[2 * r + 1];
        let same = c === c0;
        for (let i = 0; same && i < c; i++) same = E[f + i] === E0[f0 + i] && (PT ? PT[f + i] : 0) === (PT0 ? PT0[f0 + i] : 0);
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
      }
      const onEdge = (edge: number) => { for (const ln of edgeLines.get(edge) ?? []) dirty.add(ln); };
      for (const e of touchedEdges) onEdge(e);
      for (let l = 0; l < base; l++) if (isRailVehicle(n, l) !== isRailVehicle(was!, l)) (dirty.add(l), boxDirty.add(l));
      for (const id of touched!.paths) if (id >= 0 && id < lines) boxDirty.add(id);
      // the flat crossings and junction moves by edge: a line is read again where one appeared or went
      if (!sameNumbers(n.conflicts ?? NO_LIST, was!.conflicts ?? NO_LIST)) {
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
      this.guardedTrack = new Uint8Array(lines);
      this.guardedAll = new Uint8Array(lines);
      for (let ln = 0; ln < base; ln++) dirty.add(ln);
      this.boxes = new Float32Array(lines * 4);
    }
    this.guarded = this.guardedTrack;
    // a line is guarded when another shares an edge with it (a bus runs on roads, and is not), or it has a place at
    // a crossing, or a single-track stretch
    for (const ln of dirty) {
      this.guardedTrack[ln] = this.guardedAll[ln] = 0;
      if (!isRailVehicle(n, ln)) continue;
      if (this.onSingles(ln)) this.guardedTrack[ln] = this.guardedAll[ln] = 1;
      for (const r of rowsOf(ln)) {
        const f = T[2 * r], c = T[2 * r + 1];
        for (let k = f; k < f + c; k++) {
          const edge = E[k] >> 1;
          if (edgeLines.get(edge)?.some((o) => o !== ln)) { this.guardedTrack[ln] = this.guardedAll[ln] = 1; break; }
          if (this.crossOn.has(edge) || (k + 1 < f + c && (this.moveIdx.has(E[k] * MOVE_KEY + E[k + 1]) || this.moveIdx.has((E[k + 1] ^ 1) * MOVE_KEY + (E[k] ^ 1))))) this.guardedAll[ln] = 1;
        }
      }
    }
    this.trackBase = this.guardedTrack.slice();
    this.allBase = this.guardedAll.slice();
    // (every rail line's: one with places at its ends is guarded too, `placeLines`)
    const box = this.boxes!, S = n.samples;
    const own = (l: number) => {
      box.fill(0, l * 4, l * 4 + 4);
      if (!isRailVehicle(n, lineOf(l))) return false;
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
        if (ln < base && own(ln + base)) widen(ln, ln + base);
      }
    } else for (let l = 0; l < lines; l++) if (own(l) && lineOf(l) !== l) widen(lineOf(l), l);
    this.kept = { edgeLines, lines };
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
    g.setNetwork(n);
    const bad: string[] = [];
    const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.prototype.every.call(a, (v: number, i: number) => v === b[i] || (v !== v && b[i] !== b[i]));
    if (!same(this.trackBase, g.trackBase)) bad.push("guarded");
    if (!same(this.allBase, g.allBase)) bad.push("guarded with crossings");
    if (!same(this.boxes ?? [], g.boxes ?? [])) bad.push("boxes");
    const sameMap = <V,>(a: Map<number, V>, b: Map<number, V>) => a.size === b.size && [...a].every(([k, v]) => JSON.stringify(v instanceof Map ? [...v] : v) === JSON.stringify(b.get(k) instanceof Map ? [...(b.get(k) as unknown as Map<number, number>)] : b.get(k)));
    if (!sameMap(this.singleOn, g.singleOn)) bad.push("single-track stretches");
    const sorted = (m: Map<number, number[]>) => JSON.stringify([...m].map(([k, v]) => [k, v.slice().sort((x, y) => x - y)]).sort((x, y) => (x[0] as number) - (y[0] as number)));
    if (sorted(this.kept.edgeLines) !== sorted(g.kept!.edgeLines)) bad.push("lines on edges");
    if (this.crossOn.size !== g.crossOn.size || this.moveIdx.size !== g.moveIdx.size) bad.push("conflicts");
    return bad.length ? bad.join(", ") : null;
  }

  /** T-5801, `ClockState.platforms`: index each `(line, run)` row's platform spans `[from, to]` in run offsets. */
  private readPlatforms(data: Float64Array | undefined) {
    this.platData = data;
    this.maxPlatSpan = 0;
    if (!data || data.length < 1) {
      this.platStart = new Int32Array(0);
      this.platCount = new Int32Array(0);
      return;
    }
    const rows = data[0] | 0;
    const start = new Int32Array(rows), count = new Int32Array(rows);
    let k = 1, maxSpan = 0;
    for (let r = 0; r < rows && k < data.length; r++) {
      const c = data[k++] | 0;
      start[r] = k;
      count[r] = c;
      for (let j = 0; j < c && k + j * 2 + 1 < data.length; j++) {
        const span = data[k + j * 2 + 1] - data[k + j * 2];
        if (span > maxSpan) maxSpan = span;
      }
      k += c * 2;
    }
    this.platStart = start;
    this.platCount = count;
    this.maxPlatSpan = maxSpan;
  }

  /** T-5801: the back of what a train of profile `p` covering `[back, front]` occupies on its track:
   * `min(back, from)` for any platform span `[from, to]` of its `(line, run)` it overlaps, else `back`. */
  private occupiedBack(p: number, back: number, front: number): number {
    const P = this.platData;
    if (!P) return back;
    const row = profileLine(p) * 2 + profileRun(p);
    if (row < 0 || row >= this.platCount.length) return back;
    const count = this.platCount[row];
    if (!count) return back;
    const base = this.platStart[row];
    let out = back;
    for (let k = 0; k < count; k++) {
      const from = P[base + k * 2];
      if (from >= front) break;
      const to = P[base + k * 2 + 1];
      if (to > back && from < out) out = from;
    }
    return out;
  }

  /** T-3202, `ClockState.singles`: index each run's passes over two-way single track. The lines that came onto some or left
   * it. A waiting train keeps its place only where its run still meets the stretch at the same place, the same way. */
  private readSingles(data: Float64Array): number[] {
    if (sameNumbers(data, this.singleData)) return [];
    const was = this.singleOn, now = new Map<number, number[]>();
    for (let row = 0, k = 1; row < data[0]; row++) {
      const end = k + 1 + data[k] * 4;
      if (data[k]) now.set(row, Array.from(data.subarray(k + 1, end)));
      k = end;
    }
    this.singleData = data;
    this.singleOn = now;
    for (let i = 0; i < this.singleWaitAt.length; i++) {
      const q = this.singleWaitAt[i];
      if (q < 0) continue;
      const row = singleRow(this.trips![i * 2]), pass = was.get(row)?.slice(q, q + 4) ?? [], st = now.get(row) ?? [];
      let at = 0;
      while (at < st.length && !sameNumbers(st.slice(at, at + 4), pass)) at += 4;
      this.singleWaitAt[i] = at < st.length ? at : -1;
    }
    return [...was.keys(), ...now.keys()].filter((r) => was.has(r) !== now.has(r)).map((r) => r >> 1);
  }

  /** One of the line's runs goes over two-way single track. */
  private onSingles(line: number) { return this.singleOn.has(line * 2) || this.singleOn.has(line * 2 + 1); }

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
    const lines = this.guardedTrack.length;
    for (let i = 0; i < f.trips.length / 2; i++) {
      if (B[i * BAY_STRIDE + 2] < BAY_SLOTS) continue;
      const l = profileLine(f.trips[i * 2]);
      if (l < lines && isRailVehicle(this.net!, l)) this.guardedTrack[l] = this.guardedAll[l] = 1;
    }
    return true;
  }

  private hasState(i: number) {
    return this.lag[i] !== 0 || !Number.isNaN(this.prevS[i]) || this.singleWaitAt[i] >= 0 || !!this.gapped[i];
  }

  // A skipped trip ran on time. Restore its history once, before either clampHolds or steady reads it.
  private visit(f: GuardFrame, i: number) {
    const stamp = this.visited[i];
    if (stamp === this.frame) return;
    if (stamp !== this.frame - 1 && Number.isFinite(this.steadyTime)) {
      const time = this.steadyTime - f.epoch, tau = time - f.trips[i * 2 + 1];
      const meta = this.net!.meta, row = metaAt(meta, f.trips[i * 2]);
      const drawn = phaseCount(meta, row) > 0 && tripDrawn(tau, lasts(f, meta, i), time, f.ends?.[i]);
      this.lastTau[i] = drawn || tau >= 0 ? tau : NaN;
      this.shownAt[i] = drawn ? this.lastFrame : NaN;
    }
    this.visited[i] = this.frame;
    this.visits[this.visitCount++] = i;
  }

  /** The trip buffer changed: each trip keeps its lag and last place by its profile and departure. */
  private remap(f: GuardFrame) {
    const n = f.trips.length / 2;
    const lag = new Float32Array(n), prevS = new Float64Array(n).fill(NaN);
    const lastTau = new Float64Array(n).fill(NaN), shownAt = new Float64Array(n).fill(NaN);
    const waitRes = new Int32Array(n).fill(-1), waitFrom = new Float64Array(n), gapped = new Uint8Array(n);
    const singleWaitAt = new Int32Array(n).fill(-1), singleWaitFrom = new Float64Array(n);
    // New trips start with explicit empty history, even if the last frame ran at the same time.
    const visited = new Uint32Array(n).fill(this.frame - 1);
    this.active.length = 0;
    const old = this.trips;
    if (old && this.lag.length) {
      const was = new Map<number, number>();
      for (let i = 0; i < this.lag.length; i++) {
        const skipped = this.visited[i] !== this.frame - 1;
        if (this.hasState(i) || !Number.isNaN(this.lastTau[i]) ||
            (skipped && this.steadyTime - this.epoch - old[i * 2 + 1] >= -TRAIN_TIME_EPS_S))
          was.set(tripKey(old[i * 2], old[i * 2 + 1] + this.epoch), i);
      }
      if (was.size) for (let i = 0; i < n; i++) {
        const j = was.get(tripKey(f.trips[i * 2], f.trips[i * 2 + 1] + f.epoch));
        if (j !== undefined) {
          visited[i] = this.visited[j];
          if (this.hasState(j)) this.active.push(i);
          lag[i] = this.lag[j];
          lastTau[i] = this.lastTau[j];
          shownAt[i] = this.shownAt[j];
          prevS[i] = this.prevS[j];
          waitRes[i] = this.waitRes[j];
          gapped[i] = this.gapped[j];
          waitFrom[i] = this.waitFrom[j] + this.epoch - f.epoch;
          singleWaitAt[i] = this.singleWaitAt[j];
          singleWaitFrom[i] = this.singleWaitFrom[j] + this.epoch - f.epoch;
        }
      }
    }
    this.visited = visited;
    this.visits = new Int32Array(n);
    this.lag = lag;
    this.lastTau = lastTau;
    this.shownAt = shownAt;
    this.carried = new Uint8Array(n);
    this.prevS = prevS;
    this.waitRes = waitRes;
    this.waitFrom = waitFrom;
    this.singleWaitAt = singleWaitAt;
    this.singleWaitFrom = singleWaitFrom;
    this.gapped = gapped;
    this.trips = f.trips;
    this.epoch = f.epoch;
  }

  clearLag(): boolean {
    this.view.reset();
    if (!this.lag.some((v) => v !== 0)) return false;
    this.lag.fill(0);
    return true;
  }

  draw(f: GuardFrame, lc: LocalCamera, version: number): boolean {
    const n = this.net;
    if (!n) return false;
    // Even at a fixed time the view selects candidates and service edits replace tables in place.
    const conflicts = f.close !== false;
    if (this.view.same(lc, f.w, f.h, +conflicts, version) &&
        f.time === this.lastTime && f.epoch === this.epoch && f.trips === this.trips &&
        (f.bays ?? null) === this.baysFor && f.ends === this.ends && f.nexts === this.nexts &&
        n.phases === this.phases && n.meta === this.meta) return false;
    this.phases = n.phases;
    this.meta = n.meta;
    this.ends = f.ends;
    this.nexts = f.nexts;
    const changed = this.update(f, conflicts);
    if (changed === undefined) return false;
    const steadied = this.steady(f, performance.now());
    this.active.length = 0;
    for (let k = 0; k < this.visitCount; k++) {
      const i = this.visits[k];
      if (this.hasState(i)) this.active.push(i);
    }
    this.frame++;
    return steadied || changed;
  }

  /**
   * Work out every guarded trip's lag for the frame; true when `lag` changed. Candidates are the
   * trips of guarded lines drawn in or near the view.
   */
  private update(f: GuardFrame, conflicts: boolean): boolean | undefined {
    const n = this.net!;
    if (!n.pathTable || !n.pathEntry || !n.pathFrom || !n.pathLen) return;
    this.guarded = conflicts ? this.guardedAll : this.guardedTrack;
    const placed = this.placeLines(f);
    if (placed || f.trips !== this.trips || f.epoch !== this.epoch) this.remap(f);
    if (!conflicts && this.waiting) { this.waitRes.fill(-1); this.waiting = false; }
    this.waiting = conflicts;
    const dt = f.time - this.lastTime;
    this.lastTime = f.time;
    const lag = this.lag, prevS = this.prevS;
    let changed = false;
    this.carried.fill(0);
    this.step = dt;
    if (!(dt >= 0 && dt <= JUMP_S)) {
      this.step = 0;
      this.steadyTime = NaN;
      this.active.length = 0;
      this.gapped.fill(0);
      this.lastTau.fill(NaN);
      this.shownAt.fill(NaN);
      // a jump of the clock: everyone back on their timetable
      for (let i = 0; i < lag.length; i++) if (lag[i]) { lag[i] = 0; changed = true; }
      prevS.fill(NaN);
      this.waitRes.fill(-1);
      this.singleWaitAt.fill(-1);
    }
    const decay = LAG_DECAY * this.step;
    const uTime = f.time - f.epoch;
    const T = n.pathTable, E = n.pathEntry, PT = n.pathTrack, PF = n.pathFrom, PL = n.pathLen, meta = n.meta;
    // the candidates: trip, offset along its run now, half its length
    const sc = this.scratch;
    const cand = sc.cand, cs = sc.cs, half = sc.half, tauOf = sc.tauOf;
    cand.length = cs.length = half.length = tauOf.length = 0;
    const lo = -VIEW_MARGIN_PX, hiX = f.w + VIEW_MARGIN_PX, hiY = f.h + VIEW_MARGIN_PX;
    if (this.seen.length !== this.guarded.length) this.seen = new Uint8Array(this.guarded.length);
    const { seen, boxes: box, guarded, visits } = this;
    const { offsets, indices } = tripsByLine(f.trips);
    seen.fill(0);
    this.visitCount = 0;
    for (let line = 0; line < guarded.length && line < offsets.length - 1; line++) {
      if (!guarded[line] || offsets[line] === offsets[line + 1]) continue;
      if (f.project && box) {
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (let k = 0; k < 4; k++) {
          const q = f.project(box[line * 4 + (k & 1 ? 2 : 0)], box[line * 4 + (k & 2 ? 3 : 1)]);
          x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
        }
        // (a corner behind the camera projects to nonsense: kept)
        if (Number.isFinite(x0 + x1 + y0 + y1) && (x1 < lo || x0 > hiX || y1 < lo || y0 > hiY)) continue;
      }
      seen[line] = 1;
      for (let j = offsets[line]; j < offsets[line + 1]; j++) this.visit(f, indices[j]);
    }
    for (const i of this.active) this.visit(f, i);
    // Candidate order breaks ties between holds.
    visits.subarray(0, this.visitCount).sort();
    for (let v = 0; v < this.visitCount; v++) {
      const i = visits[v];
      const p = f.trips[i * 2], line = profileLine(p);
      const l0 = lag[i];
      if (l0 >= LAG_DROPPED) { prevS[i] = NaN; continue; }
      const li = l0 > decay ? l0 - decay : 0;
      if (!li) this.gapped[i] = 0;
      if (!seen[line]) {
        if (l0) { lag[i] = li; changed = true; }
        prevS[i] = NaN;
        this.singleWaitAt[i] = -1;
        continue;
      }
      const dep = f.trips[i * 2 + 1];
      const tau = uTime - dep - li;
      const end = f.ends ? f.ends[i] : -Infinity;
      const row = metaAt(meta, p);
      if (!phaseCount(meta, row) || !tripDrawn(tau, lasts(f, meta, i), uTime, end)) {
        if (l0 !== li) { lag[i] = li; changed = true; }
        prevS[i] = NaN;
        this.singleWaitAt[i] = -1;
        continue;
      }
      const s = profileS(n, p, tau);
      // (a line on single track in view has all its trains looked at: the one coming the other way
      // onto a stretch in view is often far out of it, T-3202)
      const { geo, d } = trainFrameInto(n, p, s, sc.frame);
      if (f.project && !this.onSingles(line)) {
        // the nearest sample of the row it is drawn along is near enough for the view
        const first = n.lineTable[geo * 4], count = n.lineTable[geo * 4 + 1], step = n.lineTable[geo * 4 + 3];
        const si = first + Math.max(0, Math.min(count - 1, Math.round(d / step)));
        const q = f.project(n.samples[si * 2], n.samples[si * 2 + 1]);
        const px = q[0], py = q[1];
        if (!(px >= lo && px <= hiX && py >= lo && py <= hiY)) {
          if (l0 !== li) { lag[i] = li; changed = true; }
          prevS[i] = NaN;
          this.singleWaitAt[i] = -1;
          continue;
        }
      }
      cand.push(i);
      cs.push(s);
      half.push(halfLength(n, p));
      tauOf.push(tau);
      if (l0 !== li) { lag[i] = li; changed = true; }
    }
    this.guardedCount = cand.length;
    this.heldCount = 0;
    this.conflictHeld = 0;
    this.conflictWaitMax = 0;
    this.singleWait.clear();
    this.drop.clear();
    if (!cand.length) return this.clampHolds(f, uTime) || changed;
    const sNew = sc.sNew;
    if (cand.length >= 2) {
      if (this.singleOn.size && this.holdOnSingles(f, cand, cs, half, tauOf)) changed = true;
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
      sNew.length = 0;
      for (let c = 0; c < cs.length; c++) sNew.push(cs[c]);
      for (let c = 0; c < cand.length; c++) {
        // (a return run on its own way back takes that way's entries, as a run 0, T-3250)
        const i = cand[c], p = f.trips[i * 2], line = profileLine(p), { geo, gr: run } = trainFrameInto(n, p, 0, sc.frame);
        if (this.drop.has(i)) continue;
        // on a line here for its conflicts alone (it shares no track), a train standing out its turn
        // at the end of its run holds no one: the next one, late from a wait, would queue behind it
        // there and pass its lateness on to the one after, and so on (lags to the 20-minute cap)
        if (!this.guardedTrack[line] && tauOf[c] >= tripSeconds(meta, metaAt(meta, p))) continue;
        // T-2980: nor one standing at an end with two places: it is on its own platform or siding,
        // and a train due at its place waits for it below
        if (f.bays && f.bays[i * BAY_STRIDE + 2] >= 0 && tauOf[c] >= arriveS(n, p)) continue;
        const L = pathLength(meta, metaAt(meta, p)), first = T[geo * 2], count = T[geo * 2 + 1];
        const was = prevS[i];
        const bodyBack = Math.min(cs[c], Number.isNaN(was) ? cs[c] : was) - half[c];
        const a = this.occupiedBack(p, bodyBack, cs[c] + half[c]), b = cs[c] + half[c] + gapM + 10;
        // the entries in run 0's offsets [d0, d1]
        const d0 = run === 0 ? a : L - b, d1 = run === 0 ? b : L - a;
        let k = upper(PF, first, first + count, d0) - 1;
        if (k < first) k = first;
        for (; k < first + count && PF[k] <= d1; k++) {
          const len = PL[k];
          if (PF[k] + len < d0) continue;
          const key = (run === 0 ? E[k] : E[k] ^ 1) * 32 + (PT ? PT[k] : 0);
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
      // where a train on it has its back (body alone, or extended to an occupied platform's near end),
      // clamped to the track's start; Infinity when it holds no one
      const holdsBody = (c: number, off: number, zone: number) => {
        const back = sNew[c] + off - half[c];
        return back < zone && back + 2 * half[c] > 0 ? Math.max(back, 0) : Infinity;
      };
      const holdsPlat = (c: number, off: number, zone: number) => {
        const s = sNew[c], h = half[c];
        const back = this.occupiedBack(f.trips[cand[c] * 2], s - h, s + h) + off;
        return back < zone && s + off + h > 0 ? Math.max(back, 0) : Infinity;
      };
      for (let pass = 0; pass < 6; pass++) {
        let moved = false;
        lists.forEach((v) => {
          let mBody = Infinity, mPlat = Infinity;
          for (let j = 0; j < v.length; j += REG) {
            const c = v[j], off = v[j + 1], zone = v[j + 2];
            const was = prevS[cand[c]];
            const prevFront = (Number.isNaN(was) ? cs[c] : was) + off + half[c];
            // T-5801: a follower whose front was already past the platform's near end last frame keeps
            // the body cap (never moved backwards); every other follower waits before the platform.
            const m = prevFront > mPlat ? mBody : Math.min(mBody, mPlat);
            if (m < Infinity) {
              const cap = m - gapM - off - half[c];
              if (sNew[c] > cap + 1e-6) {
                sNew[c] = cap;
                moved = true;
              }
            }
            mBody = Math.min(mBody, holdsBody(c, off, zone));
            mPlat = Math.min(mPlat, holdsPlat(c, off, zone));
          }
        });
        if (!moved) break;
      }
      if (f.bays) this.holdForPlaces(f, cand, cs, half, tauOf, sNew);
    } else {
      this.singleHeld = 0;
      this.singleWaitAt[cand[0]] = -1;
      sNew.length = 0;
      sNew.push(cs[0]);
    }
    // a held candidate's lag: the time in its run when it was at its new place
    for (let c = 0; c < cand.length; c++) {
      const i = cand[c], p = f.trips[i * 2];
      if (sNew[c] < cs[c] - 1e-3) {
        const tau = timeAt(n, p, Math.max(0, sNew[c]), tauOf[c]);
        const l = this.capLag(i, uTime - f.trips[i * 2 + 1] - tau);
        if (l > lag[i]) { lag[i] = l; changed = true; }
        this.gapped[i] = 1;
        this.heldCount++;
      } else if (this.gapped[i] && lag[i] > 0 && this.waitRes[i] < 0 && !this.singleWait.has(i)) {
        // free again, and standing in a stop its own timetable has (a hold at a merge, charged to it
        // already): the wait it stood behind the train ahead was this one, so it leaves when its
        // timetable says, the stand shortened by the lag (a turn partway keeps `TURN_MIN_S`). Where it stands is the same.
        const onTime = uTime - f.trips[i * 2 + 1];
        const l = onTime - Math.min(timeAt(n, p, cs[c], onTime), Math.max(tauOf[c], turnCutTo(n, p, tauOf[c])));
        if (l < lag[i] - 0.5) { lag[i] = Math.max(0, l); changed = true; }
      }
      prevS[i] = sNew[c] < cs[c] - 1e-3 ? profileS(n, p, uTime - f.trips[i * 2 + 1] - lag[i]) : cs[c];
      // its train's next trip leaves as late as this one ends, no later when this one has made some up: else the train is
      // on both, or on neither, in between
      if (f.ends && f.nexts && !this.drop.has(i)) {
        // and on down its train's trips not started yet, which carry nothing themselves: else a trip
        // after the next would leave on time and draw the train twice (T-3264)
        let at = i, end = f.trips[i * 2 + 1] + lasts(f, meta, i) + lag[i];
        for (let k = 0; k < 8; k++) {
          const j = nextTrip(f.trips, f.ends, f.nexts, at), want = Math.max(0, end - f.ends[at]);
          if (j < 0 || lag[j] >= LATE_MAX_S || (!want && !lag[j])) break;
          // (trip i is still drawn, so `end` is no earlier than now: this never takes back a wait of j's own,
          // which starts at its departure)
          this.visit(f, j);
          const l = Math.fround(this.capLag(j, want));
          if (l > 0) {
            this.carried[j] = 1;
            if (this.gapped[i]) this.gapped[j] = 1;
          }
          if (l !== lag[j]) { lag[j] = l; changed = true; }
          if (l >= LATE_MAX_S) break;
          at = j;
          end = f.trips[j * 2 + 1] + lasts(f, meta, j) + lag[j];
        }
      }
    }
    changed = this.clampHolds(f, uTime) || changed;
    for (const i of this.drop) { this.dropTrain(f, i, uTime); changed = true; }
    return changed;
  }

  /** A hold right on a visibility boundary can round to either side in the shader. */
  private clampHolds(f: GuardFrame, time: number) {
    const { lag, lastTau, carried } = this, meta = this.net!.meta;
    let changed = false;
    for (let v = 0; v < this.visitCount; v++) {
      const i = this.visits[v];
      if (!(lag[i] > 0 && lag[i] < LAG_DROPPED)) continue;
      const elapsed = time - f.trips[i * 2 + 1], tau = elapsed - lag[i];
      const duration = lasts(f, meta, i);
      let target: number;
      if (Math.abs(tau) < MIN_TAU_S) {
        // A carried trip's train is still on its earlier run.
        target = carried[i] ? -MIN_TAU_S : MIN_TAU_S;
      } else if (time > (f.ends?.[i] ?? -Infinity) && Math.abs(tau - duration) < MIN_TAU_S) {
        // Let a free train finish even when a frame advances less than the margin.
        if (tau > lastTau[i] && tau >= lastTau[i] + this.step) continue;
        const finished = !Number.isNaN(lastTau[i]) && Number.isNaN(this.shownAt[i]);
        target = duration + (finished ? MIN_TAU_S : -MIN_TAU_S);
      } else continue;
      const l = Math.fround(Math.max(0, elapsed - target));
      if (lag[i] !== l) { lag[i] = l; changed = true; }
    }
    return changed;
  }

  /** Before culling, so gathered trips and a full VAO share the same history. */
  private steady(f: GuardFrame, wallNow: number): boolean {
    const { net, lag, lastTau, shownAt, steadyCounts, step } = this;
    if (!net || this.trips !== f.trips || this.epoch !== f.epoch) return false;
    const time = f.time - f.epoch;
    let changed = false;
    for (let v = 0; v < this.visitCount; v++) {
      const i = this.visits[v];
      const profile = f.trips[i * 2], row = metaAt(net.meta, profile), dep = f.trips[i * 2 + 1];
      const elapsed = time - dep, tau = elapsed - lag[i], prev = lastTau[i];
      const consecutive = shownAt[i] === this.lastFrame && !Number.isNaN(prev);
      const hidden = !tripDrawn(tau, lasts(f, net.meta, i), time, f.ends?.[i]);
      if (lag[i] >= LAG_DROPPED || !phaseCount(net.meta, row) ||
          (hidden && (tau >= 0 || !consecutive || this.carried[i]))) {
        if (!Number.isNaN(shownAt[i])) shownAt[i] = NaN;
        continue;
      }
      // Accumulate small retreats against the furthest drawn time, even across a stand.
      let drawn = consecutive ? Math.max(prev, tau) : tau;
      if (consecutive) {
        let kind: keyof typeof steadyCounts | undefined;
        const limit = prev + (1 + LAG_DECAY) * step;
        // A disappearing train needs holding even at a stand, where its distance hasn't changed.
        if (hidden || (prev - tau > TRAIN_TIME_EPS_S &&
            profileS(net, profile, prev) - profileS(net, profile, tau) >= STEADY_MOVE_M)) {
          kind = hidden ? "hide" : "back";
        } else if (lag[i] < Math.fround(elapsed - limit) &&
            Math.abs(profileS(net, profile, tau) - profileS(net, profile, prev)) >= STEADY_MOVE_M) {
          kind = "jump";
        }
        if (kind) {
          steadyCounts[kind]++;
          if (steadyCounts.hide + steadyCounts.back + steadyCounts.jump <= 20)
            trace("train-steady", { line: profileLine(profile), profile, dep: dep + f.epoch, kind, tau, lag: lag[i] });
          lag[i] = Math.max(0, elapsed - (kind === "jump" ? limit : prev));
          // The next platform and crossing decisions need the position after float32 rounding.
          drawn = elapsed - lag[i];
          this.prevS[i] = profileS(net, profile, drawn);
          changed = true;
        }
      }
      lastTau[i] = drawn;
      shownAt[i] = wallNow;
    }
    this.steadyTime = f.time;
    this.lastFrame = wallNow;
    return changed;
  }

  /** A lag `l` for trip `i`, at most LATE_MAX_S; one past it marks the trip to be dropped (T-3264). */
  private capLag(i: number, l: number): number {
    if (l <= LATE_MAX_S) return l;
    this.drop.add(i);
    return LATE_MAX_S;
  }

  /** T-3264: trip `i` is dropped, and so are its train's next trips already due (`uTime`, game s -
   * epoch); later trips not yet due have any carried lag cleared so the train comes back on time. */
  private dropTrain(f: GuardFrame, i: number, uTime: number) {
    const lag = this.lag;
    this.droppedCount++;
    let cleared = false;
    for (let j = i, k = 0; j >= 0 && k < 64; j = nextTrip(f.trips, f.ends, f.nexts, j), k++) {
      if (k > 0 && lag[j] >= LAG_DROPPED) break;
      this.visit(f, j);
      this.prevS[j] = NaN;
      this.waitRes[j] = -1;
      this.singleWaitAt[j] = -1;
      if (k > 0 && f.trips[j * 2 + 1] > uTime) {
        if (cleared && !(lag[j] > 0)) break;
        lag[j] = 0;
        this.gapped[j] = 0;
        cleared = true;
        continue;
      }
      if (cleared) break;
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
      return B[ox] >= BAY_SLOTS && cs[x] - half[x] < Math.max(bayP(B[ox + 1]), 2 * half[x] + 5);
    };
    const add = (m: Map<number, number[]>, k: number, c: number) => {
      const v = m.get(k);
      if (v) v.push(c);
      else m.set(k, [c]);
    };
    // per place, the trains standing at it and those leaving from it, grouped once so each train
    // below reads only its own place's (linear in trains, not every pair, each frame)
    const taken = new Set<number>(), standing = new Map<number, number[]>(), leavers = new Map<number, number[]>();
    for (let c = 0; c < cand.length; c++) {
      if (this.drop.has(cand[c])) continue;
      const o = cand[c] * BAY_STRIDE, lv = leaving(c);
      // (by one on its way in too: the nearest takes it first, below)
      if (B[o + 2] >= BAY_SLOTS) taken.add(B[o + 2]);
      if (lv) taken.add(leftFrom(B[o]));
      if (stand[c]) add(standing, B[o + 2], c);
      if (lv) add(leavers, leftFrom(B[o]), c);
    }
    if (!taken.size) return;
    const toEnd = (c: number) => pathLength(meta, metaAt(meta, f.trips[cand[c] * 2])) - (Number.isNaN(prevS[cand[c]]) ? cs[c] : prevS[cand[c]]);
    // T-3231: per place, the trains past their hold point on the way in (`going`) and those waiting at
    // it (`queued`), as drawn this frame. Nearest first, so the one ahead is placed when the next is
    // looked at: the following rule ran before this, behind where the one ahead would be unheld.
    const going = new Map<number, number[]>(), queued = new Map<number, number[]>();
    const order = cand.map((_, c) => c).sort((a, b) => toEnd(a) - toEnd(b) || a - b);
    for (const c of order) {
      const i = cand[c], p = f.trips[i * 2], o = i * BAY_STRIDE, place = B[o + 2];
      if (this.drop.has(i) || place < BAY_SLOTS || !taken.has(place) || stand[c]) continue;
      const L = pathLength(meta, metaAt(meta, p)), plat = Math.max(bayP(B[o + 3]), 2 * half[c] + 5);
      const clear = Math.max(plat, throatAt(n.lineTail, profileLine(p), profileRun(p)));
      const short = L - clear - GUARD_GAP_M - half[c];
      // (where its timetable has it stand for the place further on, its front short of the platform, it
      // waits there: held short of that, it would carry the timetable's whole wait as lag)
      const st = this.standNear(n, p, short, L - plat - half[c]), hold = Number.isNaN(st) ? short : st;
      // standing there itself, or leaving from it, is not taking it from itself; nor is one standing
      // to leave over single track until this one is in (T-3202), which would wait for it for ever
      // (any other train coming in finds the place taken).
      // One standing there or on its way in ahead of this one holds it short of the crossover, or,
      // where this one is past that already, its train length and the gap behind its back: the
      // following rule leaves out a train standing at an end, and the two would stand on one platform.
      // One waiting at the hold point ahead of it only keeps it that far behind
      const was = Number.isNaN(prevS[i]) ? cs[c] : prevS[i];
      let other = false, behind = Infinity;
      const ahead = (x: number, holds: boolean) => {
        if (holds) other = true;
        const q = f.trips[cand[x] * 2], lenQ = pathLength(meta, metaAt(meta, q));
        const bodyBack = sNew[x] - half[x];
        const platBack = this.occupiedBack(q, bodyBack, sNew[x] + half[x]);
        const platNear = L - (lenQ - platBack);
        const bx = was + half[c] > platNear ? bodyBack : platBack;
        behind = Math.min(behind, L - (lenQ - bx) - GUARD_GAP_M - half[c]);
      };
      const letsIn = (x: number) => x !== c && !!this.singleWait.get(cand[x])?.includes(i);
      const there = standing.get(place) ?? [], off = leavers.get(place) ?? [], first = there.some(letsIn) || off.some(letsIn);
      for (const x of there) if (x !== c && !letsIn(x)) ahead(x, true);
      if (!other) other = off.some((x) => x !== c && !letsIn(x));
      for (const x of going.get(place) ?? []) ahead(x, true);
      // (the train a standing one waits for goes in before those queued for the place, which wait on other track: it is what
      // frees it. One queued on its own track it is behind by the following rule)
      if (!first) for (const x of queued.get(place) ?? []) ahead(x, false);
      // already over the crossover: it goes on, behind the one ahead
      const cap = other && was <= hold + 1 ? Math.min(hold, behind) : behind;
      if (sNew[c] > cap) {
        if (this.placeLog && this.placeLog.length < 40) this.placeLog.push({ t: f.time, i, place, s: +cs[c].toFixed(0), L, lag: this.lag[i], cap: +cap.toFixed(0), who: cand.map((j, x) => [j, B[j * BAY_STRIDE], B[j * BAY_STRIDE + 2], stand[x] ? 1 : 0, +(cs[x] - half[x]).toFixed(0), +tauOf[x].toFixed(0), +this.lag[j].toFixed(0), f.trips[j * 2]]).filter((w) => leftFrom(w[1] as number) === place || w[2] === place) });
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
    const ph = n.phases, row = metaAt(n.meta, p), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row);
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
    const tram = cand.map((i) => vehicleKind(n, profileLine(f.trips[i * 2])) === LineKind.Tram);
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
      if (this.drop.has(i)) continue;
      const L = pathLength(meta, metaAt(meta, p)), first = T[geo * 2], count = T[geo * 2 + 1];
      const was = prevS[i], s = cs[c], h = half[c];
      // a conflict at sx concerns it from its front at the hold point (sx - h - before) to its back
      // clear (sx + h + after), since where it was last frame; and one whose hold point it reaches
      // before its back clears one it is at (so it does not go over that one only to stop on it)
      const a = Math.min(s, Number.isNaN(was) ? s : was) - h - CONFLICT_AFTER_M;
      const b = s + 3 * h + 2 * CONFLICT_BEFORE_M + CONFLICT_AFTER_M + this.maxPlatSpan + 1;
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
      const i = cand[c], [tIn, tOut] = this.tauAt(n, f.trips[i * 2], sx, half[c]);
      const base = f.trips[i * 2 + 1] + lag[i], last = lasts(f, meta, i);
      return [base + tIn, tOut < last - 1e-3 ? base + tOut : Math.max(base + last, f.ends?.[i] ?? -Infinity)];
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
    const overIt = (c: number, sx: number) => {
      const p = f.trips[cand[c] * 2], near = this.occupiedBack(p, sx, sx);
      return prevS[cand[c]] > near - half[c] - CONFLICT_BEFORE_M + 2 * HOLD_TOL_M || this.tauAt(n, p, sx, half[c])[0] === 0;
    };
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
   * it is clear), else once that train is in, standing at its stop meanwhile (its lag grows); one
   * that would meet a train with no way past it isn't given a turn (`singleChains`). Updates
   * `cs` and `tauOf` of those it holds; true when a lag changed.
   */
  private holdOnSingles(f: GuardFrame, cand: number[], cs: number[], half: number[], tauOf: number[]): boolean {
    const n = this.net!, meta = n.meta, lag = this.lag, prevS = this.prevS;
    if (this.singlePhases !== n.phases) { this.singleCache.clear(); this.singlePhases = n.phases; }
    const uTime = f.time - f.epoch;
    this.singleHeld = 0;
    const regs = new Map<number, SingleReg[]>(), all: SingleReg[] = [];
    let trains = 0;
    for (let c = 0; c < cand.length; c++) {
      const i = cand[c], p = f.trips[i * 2], st = this.singleOn.get(singleRow(p)), waited = this.singleWaitAt[i];
      // a train keeps its turn until it is on the stretch: let go, it takes some frames to move off, and one waiting at the other
      // end would else come before it, then it before that one, and neither would leave
      this.singleWaitAt[i] = -1;
      if (!st || this.drop.has(i)) continue;
      const base = f.trips[i * 2 + 1] + lag[i], had = all.length;
      const r: SingleRun = { c, p, st, last: lasts(f, meta, i), half: half[c] };
      for (let q = 0; q < st.length; q += 4) {
        const [tIn, tOut] = this.singleTimes(n, r, q);
        if (base + tOut + SINGLE_AFTER_S <= uTime || tOut <= tIn) continue;
        const clearing = base + tOut <= uTime;
        const was = prevS[i], sIn = profileS(n, p, tIn);
        // (one first looked at this frame, come into view or after a clock jump, takes its turn by its
        // timetable like the rest, so two found on the stretch together are parted)
        const on = clearing || was > sIn + HOLD_TOL_M;
        const reg: SingleReg = { run: r, q, stretch: st[q], way: wayOver(r, q), from: base + tIn, to: base + tOut, on };
        const v = regs.get(reg.stretch);
        if (v) v.push(reg);
        else regs.set(reg.stretch, [reg]);
        all.push(reg);
        if (!on && waited === q && reg.from <= uTime + 1e-6) this.singleWaitAt[i] = waited;
        if (clearing) continue;
        // on a short passing loop where the train reaches the next stretch before its back clears
        // this one, register on the next stretch too so it cannot cross that hold point unguarded
        if (on && q + 4 < st.length && this.singleTimes(n, r, q + 4)[0] <= tOut + SINGLE_AFTER_S) continue;
        break;
      }
      if (all.length > had) trains++;
    }
    if (trains < 2) return false;
    let changed = false;
    const keyOf = (r: SingleReg) => {
      const i = cand[r.run.c];
      return this.singleWaitAt[i] === r.q ? this.singleWaitFrom[i] : r.from;
    };
    const inTurn = (x: SingleReg, y: SingleReg) => keyOf(x) - keyOf(y) || x.run.c - y.run.c;
    /** the train stands where it waits for stretch `r` until `go`, for the trips `by`; false when that is too long behind its
     * timetable and it is dropped */
    const holdUntil = (r: SingleReg, go: number, by: number[]): boolean => {
      const c = r.run.c, i = cand[c], A = r.from, extra = Math.min(go, uTime) - A;
      if (go <= A + 1e-6) return true;
      if (lag[i] + extra > LATE_MAX_S) {
        // waited too long behind a timetable that cannot be drawn: dropped rather than drawn through
        this.singleLetOn++;
        this.drop.add(i);
        // (nor does it take the turns it has on other stretches)
        for (const v of turns.values()) for (let g = 0; g < v.length; g += 4) if (v[g] === c) v[g + 2] = Infinity;
        return false;
      }
      if (go > uTime && uTime >= A - 1e-6) {
        this.singleHeld++;
        this.singleWait.set(i, by);
        if (this.singleWaitAt[i] !== r.q) {
          this.singleWaitAt[i] = r.q;
          this.singleWaitFrom[i] = A;
        }
      }
      if (extra > 0) {
        lag[i] += extra;
        this.gapped[i] = 1;
        changed = true;
        tauOf[c] = uTime - f.trips[i * 2 + 1] - lag[i];
        cs[c] = profileS(n, r.run.p, tauOf[c]);
      }
      return true;
    };
    const { there, due } = this.singleChains(n, all, uTime);
    // per stretch with trains both ways, its turns: candidate, way, from, to
    const turns = new Map<number, number[]>();
    for (const [stretch, v] of regs) if (v.some((r) => r.way !== v[0].way)) turns.set(stretch, v.flatMap((r) => (r.on ? [r.run.c, r.way, -Infinity, r.to] : [])));
    for (const r of all.filter((r) => !r.on).sort(inTurn)) {
      const { way, from: A } = r, c = r.run.c, occ = r.to - A, ahead = due.get(r), grants = turns.get(r.stretch);
      // A train doesn't enter single track while another there has any of the same track to go over the other way before it
      // can stand clear: they could stand facing each other for good. Going in to wait partway would do where their ways
      // part before they meet, but two trains inside can each be in the other's way. It stands where it waits for its
      // stretch and is asked again next frame, with no slot kept for it: one kept ahead of the train coming out would lock
      // both. A train waiting outside counts as being there for those due after it, so a stream the other way can't keep
      // it out. A train already there goes on untested.
      const by = ahead ? there.filter((d) => d.c !== c && !this.drop.has(cand[d.c]) && against(ahead, d.ahead)).map((d) => cand[d.c]) : [];
      if (by.length) {
        if (holdUntil(r, Infinity, by)) there.push({ c, ahead: ahead! });
        continue;
      }
      if (grants) {
        let go = A;
        const maxRounds = Math.max(8, grants.length / 4 + 1);
        for (let again = true, rounds = 0; again && rounds < maxRounds; rounds++) {
          again = false;
          // a faster train entering behind a slower one going the same way cannot pass it on single track
          let sameEnd = go + occ;
          for (let g = 0; g < grants.length; g += 4) {
            if (grants[g + 1] === way && grants[g + 2] <= go && grants[g + 3] + 1 > sameEnd) sameEnd = grants[g + 3] + 1;
          }
          for (let g = 0; g < grants.length; g += 4) {
            if (grants[g] === c || grants[g + 1] === way || grants[g + 3] + SINGLE_AFTER_S <= go || grants[g + 2] >= sameEnd + SINGLE_AFTER_S) continue;
            go = grants[g + 3] + SINGLE_AFTER_S;
            again = true;
          }
        }
        // (every train the other way that is over it before `go`, one behind a slower one included)
        if (go > A) for (let g = 0; g < grants.length; g += 4) if (grants[g] !== c && grants[g + 1] !== way && grants[g + 2] < go) by.push(cand[grants[g]]);
        if (!holdUntil(r, go, by)) continue;
        let end = go + occ;
        for (let g = 0; g < grants.length; g += 4) {
          if (grants[g + 1] === way && grants[g + 2] <= go && grants[g + 3] + 1 > end) end = grants[g + 3] + 1;
        }
        grants.push(c, way, go, end);
      }
      if (ahead) there.push({ c, ahead });
    }
    return changed;
  }

  /** What each train takes of single track from where it is before it can stand clear of it (stretch and way in turn): the
   * trains on it, and by registration those due onto it. */
  private singleChains(n: NetworkBuffers, all: SingleReg[], uTime: number) {
    /** the train can't stand clear between row `q` of its run and the next */
    const joined = ({ st, half }: SingleRun, q: number) => q >= 0 && q + 4 < st.length && st[q + 5] - st[q + 2] < 2 * half;
    const taken = (r: SingleRun, q: number) => { const [tIn, tOut] = this.singleTimes(n, r, q); return tOut > tIn; };
    const chain = (r: SingleRun, q: number) => {
      const out = [r.st[q], wayOver(r, q)];
      for (; joined(r, q) && taken(r, q + 4); q += 4) out.push(r.st[q + 4], wayOver(r, q + 4));
      return out;
    };
    // (a train on single track by what it takes from the stretch it entered last)
    const there: { c: number; ahead: number[] }[] = [], due = new Map<SingleReg, number[]>();
    for (const r of all) {
      const { run, q } = r, { c } = run, top = there[there.length - 1];
      // (past a stretch of the chain already: standing at a stop inside it, or between two of its stretches)
      const within = joined(run, q - 4) && taken(run, q - 4), known = within && top?.c === c;
      if (r.on && known) top.ahead = chain(run, q);
      else if (r.on || (within && !known)) there.push({ c, ahead: chain(run, r.on ? q : q - 4) });
      else if (!within && uTime >= r.from - 1e-6) due.set(r, chain(run, q));
    }
    return { there, due };
  }

  /** When train `r` leaves its stop onto row `q` of its run and when it is clear of it, trip s (a run that ends on the stretch
   * holds it no longer than its trip lasts). */
  private singleTimes(n: NetworkBuffers, r: SingleRun, q: number): readonly [number, number] {
    const [tIn, clear] = this.singleSpan(n, r.p, r.st[q + 1], r.st[q + 2], r.half);
    return [tIn, Math.min(clear, r.last)];
  }

  /** T-7791: what profile `p` takes of two-way single track by its timetable, in the order it meets it, for the timetable
   * chart. The network must be the guard's (`network`). */
  singleUses(p: number): SingleUse[] {
    const n = this.net, out: SingleUse[] = [];
    if (!n || !phaseCount(n.meta, metaAt(n.meta, p))) return out;
    if (this.singlePhases !== n.phases) { this.singleCache.clear(); this.singlePhases = n.phases; }
    const st = this.singleOn.get(singleRow(p)) ?? [], half = halfLength(n, p);
    for (let q = 0; q < st.length; q += 4) {
      const [stretch, a, b, way] = st.slice(q, q + 4), [from, to] = this.singleSpan(n, p, a, b, half);
      if (to > from) out.push({ stretch, way: way === BOTH_WAYS ? -1 : way, a, b, from, to });
    }
    return out;
  }

  /** The network the guard was last given. */
  get network() { return this.net; }

  /** The lines with trains on the two-way single track `line` runs over, itself included; none where it runs over none. */
  singleLines(line: number): number[] {
    const on = new Set<number>(), out = new Set<number>();
    for (const [r, st] of this.singleOn) if (r >> 1 === line) for (let i = 0; i < st.length; i += 4) on.add(st[i]);
    for (const [r, st] of this.singleOn) for (let i = 0; i < st.length; i += 4) if (on.has(st[i])) { out.add(r >> 1); break; }
    return [...out].sort((a, b) => a - b);
  }

  /** Trip times when profile `p` leaves its stop onto the single-track stretch [a, b] along its run
   * (or its front reaches the stretch, `CONFLICT_BEFORE_M` short, where no stop is near) and reaches
   * its stop past it (or its back is `CONFLICT_AFTER_M` past). */
  private singleSpan(n: NetworkBuffers, p: number, a: number, b: number, h: number): readonly [number, number] {
    const key = p * 2 ** 27 + Math.round(a * 2);
    const tIn = this.singleCache.get(key * 2), tOut = this.singleCache.get(key * 2 + 1);
    if (tIn !== undefined && tOut !== undefined) return [tIn, tOut];
    const ph = n.phases, row = metaAt(n.meta, p), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row), dur = tripSeconds(n.meta, row);
    const mid = (a + b) / 2;
    const s0 = profileS(n, p, 0), sEnd = profileS(n, p, dur);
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
      if (s >= a - SINGLE_STOP_M && s <= Math.min(a + SINGLE_STOP_M, mid) && s <= a + 1) x = t1;
      else if (Number.isNaN(y) && s >= Math.max(b - SINGLE_STOP_M, mid) && s <= b + SINGLE_STOP_M && s >= b - 1) y = from;
    }
    if (Number.isNaN(x)) x = a - h - CONFLICT_BEFORE_M <= s0 + HOLD_TOL_M ? 0 : timeAt(n, p, a - h - CONFLICT_BEFORE_M + HOLD_TOL_M, dur);
    if (Number.isNaN(y)) y = b + h + CONFLICT_AFTER_M >= sEnd - HOLD_TOL_M ? dur : timeAt(n, p, b + h + CONFLICT_AFTER_M, dur);
    this.singleCache.set(key * 2, x);
    this.singleCache.set(key * 2 + 1, y);
    return [x, y];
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
    const dur = tripSeconds(n.meta, metaAt(n.meta, p));
    const near = this.occupiedBack(p, sx, sx);
    const sIn = near - h - CONFLICT_BEFORE_M, sOut = sx + h + CONFLICT_AFTER_M;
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

/** Profile `p`'s run in `TrainGuard.singleOn`. */
const singleRow = (p: number) => profileLine(p) * 2 + profileRun(p);
/** A train's run over single track this frame: candidate, profile, its passes (`TrainGuard.singleOn`), the trip seconds it
 * lasts and half its length. */
interface SingleRun { c: number; p: number; st: number[]; last: number; half: number }
/** One pass of it (at `q`): which way, its time there, and whether it is on the stretch. */
interface SingleReg { run: SingleRun; q: number; stretch: number; way: number; from: number; to: number; on: boolean }
/** The way a train goes over row `q`. Only trains going the same way can share a stretch, so each that reverses on it has a way
 * of its own, below zero. */
const wayOver = (r: SingleRun, q: number) => (r.st[q + 3] === BOTH_WAYS ? -1 - r.c : r.st[q + 3]);
/** Whether two trains (`TrainGuard.singleChains`) take any stretch opposite ways. */
const against = (v: number[], w: number[]) => {
  for (let k = 0; k < v.length; k += 2) for (let j = 0; j < w.length; j += 2) if (v[k] === w[j] && v[k + 1] !== w[j + 1]) return true;
  return false;
};
/** Half the length of profile `p`'s train, m. */
const halfLength = (n: NetworkBuffers, p: number) => Math.min(vehicleMetres(n, profileLine(p)), pathLength(n.meta, metaAt(n.meta, p))) / 2;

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

/** The trip time a late train's stand at `tau` may be cut to: a turn partway keeps `TURN_MIN_S` on the map, where the
 * train makes up LAG_DECAY a second as it stands. Infinity for any other stand, and on the move. */
function turnCutTo(n: NetworkBuffers, p: number, tau: number): number {
  const ph = n.phases, row = metaAt(n.meta, p), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row), k = phaseAt(n, first, count, tau);
  if (ph[k * 4 + 2] !== 0 || ph[k * 4 + 3] !== 0 || k + 1 >= first + count) return Infinity;
  if (ph[k * 4 + 1] - profileS(n, p, ph[k * 4] - 2 * PHASE_EPS_S) <= TURN_JUMP_M) return Infinity;
  return ph[(k + 1) * 4] - TURN_MIN_S * (1 + LAG_DECAY);
}

/** The latest trip time, no later than `tauMax`, at which profile `p` is at offset `s` or short
 * of it: the inverse of `profileS`. */
export function timeAt(n: NetworkBuffers, p: number, s: number, tauMax: number): number {
  const ph = n.phases, row = metaAt(n.meta, p), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row);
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
