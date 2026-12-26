// Train GPU slot tables, staging, trip buffer sync, and transform-feedback probe (T-5108, moved out of renderer.ts).

import { readBoardHour, trainStands } from "../game/boarding";
import { linesById, world } from "../game/world";
import type { WorldView } from "../game/types";
import { BEND_FLOATS, curveRefs, placeRefs } from "./bandConstants";
import { compile, uniforms } from "./gl";
import { backBaseOf, sameRefs, strokeSpans } from "./networkEval";
import type { NetPatch, NetworkBuffers } from "./networkTypes";
import { BEND_LIMIT, PHASE_ROOM, bendRows, blankSlots, checkSlots, phaseRows, planSlots, putSlots, sampleRows, slottedLineTable, slottedMeta, trainNamesTest, type SlotLayout, type SlotNames, type SlotSrc } from "./trainSlots";
import type { EditTouched } from "../workers/protocol";
import { profileLine, type ProfileMeta } from "./profiles";
import { BAY_STRIDE } from "./terminalBays";
import { LINES_W, PROBE_FS, PROBE_VS, TEX_W } from "./rendererShaders";
import { BAYS, EPOCH_S, STAGE_WAIT_MS, type TexName, type TripArgs, noBays } from "./rendererParts";
import { attrib, buffer, texture, type TexKind } from "./rendererStrokes";
import { bindTrainTextures } from "./rendererDraw";
import type { NetworkRenderer } from "./renderer";

/** the trains' tables kept in slots (trainSlots.ts) */
export type SlotName = "samples" | "bendAt" | "bends" | "phases" | "stretch" | "lane" | "curve" | "fill" | "slevel";

const EMPTY_FILL_ROWS: ReadonlyMap<number, Float32Array> = new Map();

/** the lane texture's four numbers of `count` samples from `first` into `v` from 0 (`putLane`) */
function packLane(v: Float32Array, first: number, count: number, lane?: Float32Array, band?: Float32Array, side?: Float32Array) {
  for (let i = 0; i < count; i++) {
    const k = first + i;
    v[i * 4] = lane ? lane[k] ?? 1 : 1;
    v[i * 4 + 1] = band?.[k * 2] ?? 0;
    v[i * 4 + 2] = band?.[k * 2 + 1] ?? 0;
    v[i * 4 + 3] = side?.[k] ?? 0;
  }
}

/** T-4280: per line id its keys in the per-sample tables (`runs`: its run 0 and its return run's own way back, trainSlots.ts
 * `sampleRows`), else its phase tables' (its id) */
function namedKeys(ids: readonly number[], runs: boolean): Set<number> {
  const out = new Set<number>();
  for (const id of ids) if (runs) out.add(id * 2).add(id * 2 + 1); else out.add(id);
  if (trainNamesTest.drop) for (const k of out) { out.delete(k); break; }
  return out;
}

/** T-4280: the lists the trains' tables are written by, against network `was`'s own arrays: the samples and bends of the
 * lines whose drawn runs changed (`touched.paths`; `bendAt` also where a line's bend points moved slot, since its codes
 * point at them), the phase tables of `touched.phases`, the stretches and lanes of the patch's `stretches` and `lanes` */
function trainNames(was: NetworkBuffers, n: NetworkBuffers, touched: EditTouched, patch: NetPatch, bendsWere: SlotLayout | null, bends: SlotLayout): Partial<Record<SlotName, SlotNames>> {
  const paths = namedKeys(touched.paths, true), bendAt = new Set(paths);
  if (bends !== bendsWere) for (const [k, a] of bends.at) if (bendsWere?.at.get(k) !== a) bendAt.add(k);
  const lane = namedKeys(patch.lanes, true);
  // A new stroke can have the same tangent but refer to a newly appended bend list.
  const curve = new Set(lane);
  for (const key of paths) lane.add(key);
  const ranges = patch.ranges.lines;
  for (let j = 0; j < ranges.length; j += 2) {
    for (let i = ranges[j]; i < ranges[j] + ranges[j + 1]; i++) {
      const key = n.lines.colour[i] * 2;
      curve.add(key).add(key + 1);
    }
  }
  // (near the bend points a code can hold, the clock worker draws the runs past it straight, wherever they lie: compared)
  const cut = Math.max(was.bends?.length ?? 0, n.bends?.length ?? 0) / 3 + 32 >= BEND_LIMIT;
  return {
    samples: { keys: paths, from: [was.samples] },
    ...(cut ? {} : { bendAt: { keys: bendAt, from: [was.sampleBend] }, bends: { keys: paths, from: [was.bends] } }),
    phases: { keys: namedKeys(touched.phases, false), from: [was.phases] },
    stretch: { keys: namedKeys(patch.stretches, true), from: [was.sampleStretch] },
    curve: patch.modes.lines === "whole" ? undefined : { keys: curve, from: [was.sampleCurve, was.lines.places ?? was.lines.bends] },
    lane: { keys: lane, from: [was.sampleLane?.length ? was.sampleLane : undefined, was.sampleBand, was.sampleSide] },
  };
}

/** Upload `guard.lag` into `lagBuf` if deferred (needed before full `trainVao` or `probe()`). */
export function flushLagBuf(rnd: NetworkRenderer) {
  if (!rnd.lagBufStale) return;
  rnd.lagBufStale = false;
  if (rnd.guard.lag.length !== rnd.tripCount || !rnd.tripCount || !rnd.lagBuf) return;
  const gl = rnd.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, rnd.lagBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, rnd.guard.lag);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
}

/** game seconds trip `i` of the buffer is drawn behind its timetable (T-1965) */
export function tripLag(rnd: NetworkRenderer, i: number): number {
  return rnd.follow && i >= 0 ? rnd.guard.lag[i] ?? 0 : 0;
}

/** the trip buffer's index of a trip (profile, departure - epoch), for the train inspector */
export function tripIndex(rnd: NetworkRenderer, profile: number, depRel: number): number {
  const d = rnd.trips;
  for (let i = 0; i < d.length; i += 2) if (d[i] === profile && Math.abs(d[i + 1] - depRel) < 0.01) return i / 2;
  return -1;
}

/** Only the service changed (a train count, T-229): the run profiles' phase tables and meta are
 * replaced and every other buffer kept, rather than uploading the whole network again. */
export function setService(rnd: NetworkRenderer, phases: Float32Array, meta: ProfileMeta, touched?: EditTouched | null) {
  const n = rnd.net;
  if (!n) return;
  // (T-4280: the lines whose tables the worker names as changed since the last it posted)
  const named = touched && !touched.all ? { keys: namedKeys(touched.phases, false), from: [n.phases] } : null;
  n.phases = phases;
  n.meta = meta;
  rnd.phaseSlots = planPhases(rnd, meta);
  putTrain(rnd, "phases", n, named);
  if (rnd.checkPatch) checkTrains(rnd, ["phases"], n);
  rnd.putTexture("meta", slottedMeta(meta, rnd.phaseSlots), "rgba32f", TEX_W);
}

/** T-4274: upload the trains' slotted tables for network `n` inside `setNetwork`. */
export function uploadTrainTables(
  rnd: NetworkRenderer,
  n: NetworkBuffers,
  was: NetworkBuffers | null,
  patch: NetPatch | null,
  touched: EditTouched | null | undefined,
  same: Set<string>,
  put: (name: TexName, field: string | string[] | null, make: () => [ArrayBufferView, TexKind, number]) => void,
) {
  const tt = performance.now();
  const was0 = rnd.sampleSlots, bendsWere = rnd.bendSlots, base = backBaseOf(n.lineTable, n.meta);
  const rows = sampleRows(n.lineTable, base);
  rnd.sampleSlots = planSlots(was0, rows, TEX_W);
  if (!(rnd.bendSlots && rnd.sampleSlots === was0 && same.has("sampleBend") && same.has("bends")))
    rnd.bendSlots = planSlots(rnd.bendSlots, n.sampleBend ? bendRows(n.sampleBend, rows) : [], TEX_W, BEND_LIMIT);
  const phasesWere = rnd.phaseSlots;
  if (!(phasesWere && same.has("meta"))) rnd.phaseSlots = planPhases(rnd, n.meta);
  // T-4280: each table written where the worker names a line changed since the network before (or its slot moved)
  const names = patch && was && touched && !touched.all ? trainNames(was, n, touched, patch, bendsWere, rnd.bendSlots!) : null;
  rnd.trainNamed = names ? { paths: touched!.paths.length, phases: touched!.phases.length, stretches: patch!.stretches.length, lanes: patch!.lanes.length } : null;
  for (const name of ["samples", "bendAt", "bends", "phases", "stretch", "curve"] as const) putTrain(rnd, name, n, names?.[name]);
  const sw = rnd.slotTex.samples!.wrote, tw = rnd.slotTex.stretch!.wrote, stale = rnd.fillStale ? rnd.trainsWrote : null;
  // (two networks before a frame, as two staged states due at once: the lines either wrote)
  rnd.trainsWrote = sw === "all" || tw === "all" || stale === "all" ? "all" : new Set([...(stale ?? []), ...sw, ...tw]);
  put("lines", null, () => [slottedLineTable(n.lineTable.length ? n.lineTable : new Float32Array(4), base, rnd.sampleSlots!), "rgba32f", LINES_W]);
  if (!(rnd.phaseSlots === phasesWere && same.has("meta") && rnd.tex.meta)) rnd.putTexture("meta", slottedMeta(n.meta, rnd.phaseSlots!), "rgba32f", TEX_W);
  // the Traffic view's bands were the last network's
  rnd.trafficBands = null; // view: ridersRibbon
  putLane(rnd, n, names?.lane);
  rnd.trainMs = performance.now() - tt;
}

export function planPhases(rnd: NetworkRenderer, meta: ProfileMeta): SlotLayout {
  return planSlots(rnd.phaseSlots, phaseRows(meta), TEX_W, Infinity, PHASE_ROOM);
}

/** Two texels per sample in the same slots, then the posted bends. Keeping both in
 * one texture leaves TRAIN_VS within WebGL2's sixteen vertex samplers. With places, a texel per
 * sample and no tail: the rows it names are in the strokes' own texture. */
function curveTable(n: NetworkBuffers, S: SlotLayout, old?: ReadonlyMap<number, Float32Array>, changed?: ReadonlySet<number>): [TexKind, SlotLayout, SlotSrc] {
  const at = new Map<number, number>(), count = new Map<number, number>(), rows = new Map<number, Float32Array>();
  const samples = n.sampleCurve, bands = n.lines.band, places = n.lines.places, bends = places ? undefined : n.lines.bends;
  const base = backBaseOf(n.lineTable, n.meta), texels = places ? 1 : 2, floats = 4 * texels;
  for (const [key, a] of S.at) {
    const first = S.first.get(key)!, size = S.count.get(key)!;
    at.set(key, a * texels);
    count.set(key, size * texels);
    const kept = old?.get(key);
    if (kept && kept.length === size * floats && !changed?.has(key)) {
      rows.set(key, kept);
      continue;
    }
    if (!samples || !bands || !(places ?? bends)?.length) continue;
    const start = n.sampleStrokeBase?.[(key >> 1) + (key & 1) * base] ?? 0;
    const row = new Float32Array(size * floats);
    for (let i = 0; i < size; i++) {
      const o = 2 * (first + i), code = samples[o], segment = start + Math.abs(code) - 1;
      if (!code) continue;
      if (places) placeRefs(row, i * floats, bands, places, segment, samples[o + 1]);
      else curveRefs(row, i * floats, bands, segment, samples[o + 1], Math.sign(code));
    }
    rows.set(key, row);
  }
  const tail = S.cap * texels;
  if (bends?.length) {
    at.set(-1, tail);
    count.set(-1, bends.length / BEND_FLOATS);
    rows.set(-1, bends);
  }
  const end = tail + (count.get(-1) ?? 0);
  const cap = tail + Math.ceil((bends?.buffer.byteLength ?? 0) / (BEND_FLOATS * 4));
  const src: SlotSrc = { srcs: [samples, places ?? bends], per: [], rowMap: rows };
  const range = n.patch?.bendRanges?.lines;
  if (range && range.generation === n.lines.bendGeneration) src.append = { key: -1, start: range.start * BEND_FLOATS };
  return ["rgba32f", { ...S, at, count, end, cap, packed: false }, src];
}

/** T-4274: train table `name`'s kind, layout and sources for network `n` */
function trainSrc(rnd: NetworkRenderer, name: SlotName, n: NetworkBuffers, named?: SlotNames | null): [TexKind, SlotLayout, SlotSrc] | null {
  const S = rnd.sampleSlots, B = rnd.bendSlots, P = rnd.phaseSlots;
  if (!S || !B || !P) return null;
  switch (name) {
    case "samples": return ["rg32f", S, { srcs: [n.samples], per: [2] }];
    case "bendAt": return ["r32f", S, { srcs: [n.sampleBend], per: [1], shift: (k) => (B.at.get(k) ?? 0) - (B.first.get(k) ?? 0) }];
    case "bends": return ["rgba32f", B, { srcs: [n.bends], per: [3], pack: (out, f, c) => {
      for (let i = 0; i < c; i++) {
        const k = (f + i) * 3;
        out[i * 4] = n.bends![k];
        out[i * 4 + 1] = n.bends![k + 1];
        out[i * 4 + 2] = n.bends![k + 2];
        out[i * 4 + 3] = 0;
      }
    } }];
    case "phases": return ["rgba32f", P, { srcs: [n.phases], per: [4] }];
    case "stretch": return ["r32f", S, { srcs: [stretchOf(rnd, n)], per: [1] }];
    case "curve": {
      const prev = rnd.slotTex.curve;
      const reuse = named && prev?.srcs.every((v, i) => named.from[i] === v);
      return curveTable(n, S, reuse ? prev?.rowMap ?? undefined : undefined, named?.keys);
    }
    case "lane": {
      const lane = n.sampleLane?.length ? n.sampleLane : undefined, band = rnd.trafficBands?.sample ?? n.sampleBand; // view: ridersRibbon
      return ["rgba32f", S, { srcs: [lane, band, n.sampleSide], per: [1, 2, 1], pack: (out, f, c) => packLane(out, f, c, lane, band, n.sampleSide) }];
    }
    case "fill": return ["rg32f", S, { srcs: [], per: [2], rowMap: rnd.fillSrc ?? EMPTY_FILL_ROWS, fillVal: -1 }];
    case "slevel": return ["r32f", S, { srcs: [rnd.sampleLv ?? undefined], per: [1] }];
  }
}

/** T-4274: train table `name` written for network `n` through its layout */
export function putTrain(rnd: NetworkRenderer, name: SlotName, n: NetworkBuffers, named?: SlotNames | null) {
  const t = trainSrc(rnd, name, n, named);
  if (!t) return;
  const u0 = rnd.gpuBytes.up;
  const k = putSlots(rnd, rnd.slotTex[name] ?? null, t[0], TEX_W, t[1], t[2], named);
  if (k.compared) rnd.trainCompares[name] = (rnd.trainCompares[name] ?? 0) + 1;
  rnd.slotTex[name] = k;
  rnd.tex[name] = k.tex;
  rnd.texSent[name] = (rnd.texSent[name] ?? 0) + rnd.gpuBytes.up - u0;
}

/** `?patch=check` (T-4274): train tables `names` read back, each line's slot against the network's values */
export function checkTrains(rnd: NetworkRenderer, names: SlotName[], n: NetworkBuffers) {
  const bad: string[] = [];
  for (const name of names) {
    const k = rnd.slotTex[name], t = trainSrc(rnd, name, n);
    if (!k || !t) continue;
    const keys = checkSlots(rnd, k, TEX_W, t[1], t[2]);
    if (keys.length) bad.push(`${name} (${keys.length} slots, keys ${keys.slice(0, 4).join(" ")})`); // i18n-ignore: diagnostics, not shown to players
  }
  if (bad.length) console.error(`T-4274 check: the trains' tables in slots differ from the network's: ${bad.join(", ")}`);
}

/** each train sample's stop-to-stop stretch (run 0's numbering), where a trip's loads are looked up (T-164) */
function stretchOf(rnd: NetworkRenderer, n: NetworkBuffers): Float32Array {
  if (n.sampleStretch) return n.sampleStretch;
  if (rnd.stretchFor?.n === n) return rnd.stretchFor.v;
  const nSamples = Math.max(1, n.samples.length / 2);
  const stretch = new Float32Array(nSamples).fill(-1);
  // (a sample's stroke is its line's own, its slot's base added: T-4153)
  const spans = n.sampleStroke && n.lines.stretch ? strokeSpans(n) : null;
  for (let x = 0; spans && x < spans.length; x += 3)
    for (let k = spans[x], ke = Math.min(nSamples, k + spans[x + 1]); k < ke; k++) {
      const i = n.sampleStroke![k];
      if (i >= 0) stretch[k] = n.lines.stretch![i + spans[x + 2]];
    }
  rnd.stretchFor = { n, v: stretch };
  return stretch;
}

/** T-3420: per sample its height in levels, for the cars on a hidden level (null: none hidden) */
export function putLevels(rnd: NetworkRenderer, lv: Float32Array | null) {
  rnd.sampleLv = lv;
  if (lv && rnd.net) putTrain(rnd, "slevel", rnd.net);
  else if (rnd.tex.slevel) rnd.dropTexture("slevel");
}

/** per sample: how far apart its tracks are (T-658) and its line's band's shift as drawn (T-1799),
 * line widths and metres (T-2132) */
export function putLane(rnd: NetworkRenderer, n: NetworkBuffers, named?: SlotNames | null) {
  putTrain(rnd, "lane", n, named);
}

/** per train sample, no fill known (-1), for `m` samples: one array while `m` stays */
export function blankFill(rnd: NetworkRenderer, m: number): Float32Array {
  if (rnd.blank?.length !== m * 2) rnd.blank = new Float32Array(m * 2).fill(-1);
  return rnd.blank;
}

/** Before a frame draws: a network's fill blank while `setLayers` has not put one (T-4262). */
export function freshFill(rnd: NetworkRenderer) {
  const S = rnd.sampleSlots;
  if (!rnd.fillStale || !rnd.net || !S) return;
  rnd.fillStale = false;
  // T-4274: blank where the last network's fill is not this one's (a line written or moved since the fill was), else blank whole
  const k = rnd.slotTex.fill, w = rnd.trainsWrote;
  if (!k || w === "all" || k.layout.base !== S.base || k.rows < Math.ceil(S.cap / TEX_W)) {
    rnd.fillSrc = null;
    putTrain(rnd, "fill", rnd.net);
    return;
  }
  const keys: number[] = [];
  for (const [key, a] of S.at) if (w.has(key) || k.layout.at.get(key) !== a || k.layout.count.get(key) !== S.count.get(key)) keys.push(key);
  if (keys.length) blankSlots(rnd, k, TEX_W, S, keys, -1);
}

/** Draw a state (`apply` puts it in) from game time `at`, once its trips have come (`loads`: with their loads). */
export function stage(rnd: NetworkRenderer, version: number, at: number, apply: () => void, loads = false) {
  rnd.staged.push({ version, at, since: performance.now(), apply, trips: [], loads });
}

/** Put in every staged state now: a state drawn at once comes after them. */
export function flushStaged(rnd: NetworkRenderer) {
  while (rnd.staged.length) putStaged(rnd, rnd.staged.shift()!);
}

export function putStaged(rnd: NetworkRenderer, s: NetworkRenderer["staged"][number]) {
  s.apply();
  for (const t of s.trips) putTrips(rnd, ...t);
}

/** Put in the staged states due at `time`, in order. */
export function releaseStaged(rnd: NetworkRenderer, time: number) {
  const now = performance.now();
  const due = (i: number): boolean => {
    const s = rnd.staged[i];
    if (time < s.at) return false;
    // trips that never come (the worker restarted) hold a state up no longer than this
    if (now - s.since > STAGE_WAIT_MS) return true;
    if (!s.loads) return s.trips.length > 0;
    return s.trips.some((t) => t[3]) || (i + 1 < rnd.staged.length && due(i + 1));
  };
  while (rnd.staged.length && due(0)) putStaged(rnd, rnd.staged.shift()!);
}

/** Trips for the hour starting at `epoch` (from the worker); those of a staged state wait with it. */
export function setTrips(rnd: NetworkRenderer, ...t: TripArgs) {
  const version = t[1];
  for (let i = rnd.staged.length - 1; i >= 0; i--) {
    if (rnd.staged[i].version <= version) {
      rnd.staged[i].trips.push(t);
      return;
    }
  }
  putTrips(rnd, ...t);
}

export function putTrips(rnd: NetworkRenderer, epoch: number, version: number, data: Float32Array, board?: Float32Array, ends?: Float32Array, nexts?: Float32Array, bays?: Float32Array) {
  const old = rnd.tripsBy.get(epoch);
  if (old && old.version > version) return;
  const hour = board ? readBoardHour(epoch, board) : undefined;
  rnd.tripsBy.set(epoch, { version, data, ends: ends && ends.length === data.length / 2 ? ends : undefined, nexts: nexts && nexts.length === data.length / 2 ? nexts : undefined, bays: BAYS && bays && bays.length === (data.length / 2) * BAY_STRIDE ? bays : undefined, board: hour && hour.trips === data.length / 2 ? hour : undefined });
  if (epoch === rnd.tripEpoch) rnd.tripVersion = -1; // re-upload on the next draw
}

/** A trip's loads are numbered by its line's stops when they were worked out, and a new world comes before its network and
 * trips: those of a line whose stops changed have no load until then, on the map, in the hover and in the panel. */
export function dropOldLoads(rnd: NetworkRenderer, was: WorldView, now: WorldView) {
  const old = linesById(was), changed = new Set<number>();
  for (const l of now.save.lines) {
    const o = old.get(l.id);
    if (o && !(sameRefs(o.stops, l.stops) && sameRefs(was.lineStats[l.id]?.backRun, now.lineStats[l.id]?.backRun))) changed.add(l.num);
  }
  if (!changed.size) return;
  for (const { data, board } of rnd.tripsBy.values()) {
    if (!board) continue;
    for (let i = 0; i < data.length; i += 2) if (changed.has(profileLine(data[i]))) board.offs[i] = -1;
  }
  rnd.tripVersion = -1; // re-upload on the next draw
}

/** Make the trip buffer hold the trips of the hour `time` is in, when they are here. */
export function sync(rnd: NetworkRenderer, time: number): number {
  const epoch = Math.floor(time / EPOCH_S) * EPOCH_S;
  if (epoch !== rnd.epoch) {
    rnd.epoch = epoch;
    rnd.rebases++;
    for (const k of rnd.tripsBy.keys()) if (k < epoch) rnd.tripsBy.delete(k);
    rnd.onEpoch(epoch);
  }
  const t = rnd.tripsBy.get(epoch);
  if (t && (rnd.tripEpoch !== epoch || rnd.tripVersion !== t.version)) {
    const gl = rnd.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, rnd.tripBuf);
    gl.bufferData(gl.ARRAY_BUFFER, t.data.length ? t.data : new Float32Array(2), gl.DYNAMIC_DRAW);
    // when each is drawn until (T-206); without them, the end of its run and turnaround
    gl.bindBuffer(gl.ARRAY_BUFFER, rnd.endBuf);
    gl.bufferData(gl.ARRAY_BUFFER, t.ends?.length ? t.ends : new Float32Array(Math.max(1, t.data.length / 2)).fill(-1e9), gl.DYNAMIC_DRAW);
    // each trip's place in the boarding account's loads (T-164), -1 without one
    const offs = t.board ? t.board.offs : null;
    gl.bindBuffer(gl.ARRAY_BUFFER, rnd.loadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, offs?.length ? offs : new Float32Array(Math.max(1, t.data.length / 2) * 2).fill(-1), gl.DYNAMIC_DRAW);
    const w = world.peek(), lines = w && linesById(w);
    const stands = t.board ? trainStands(t.board, t.data, t.ends ?? null, t.nexts ?? null, (line) => {
      const l = lines?.get(String(line)), st = l && w!.lineStats[l.id];
      return st ? { stops: l.stops, st } : null;
    }) : null;
    gl.bindBuffer(gl.ARRAY_BUFFER, rnd.standBuf);
    gl.bufferData(gl.ARRAY_BUFFER, stands ?? new Float32Array(Math.max(1, t.data.length / 2) * 4), gl.DYNAMIC_DRAW);
    // where each stands at its ends (T-2980), -1 none
    gl.bindBuffer(gl.ARRAY_BUFFER, rnd.bayBuf);
    gl.bufferData(gl.ARRAY_BUFFER, t.bays?.length ? t.bays : noBays(t.data.length / 2), gl.DYNAMIC_DRAW);
    // every train on its timetable until the guard says otherwise (it keeps each trip's lag)
    gl.bindBuffer(gl.ARRAY_BUFFER, rnd.lagBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(Math.max(1, t.data.length / 2)), gl.DYNAMIC_DRAW);
    rnd.lagDirty = true;
    rnd.lagBufStale = false;
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    if (t.board?.loads.length) {
      if (rnd.loadTex) gl.deleteTexture(rnd.loadTex);
      rnd.loadTex = texture(rnd, t.board.loads, "r32f", TEX_W, []);
    }
    rnd.board = t.board ?? null;
    if (rnd.fullTraffic) rnd.writeFull(); // view: crowdedMarks
    rnd.tripEpoch = epoch;
    rnd.tripVersion = t.version;
    rnd.tripCount = t.data.length / 2;
    rnd.trips = t.data;
    rnd.tripEnds = t.ends ?? null;
    rnd.tripNexts = t.nexts ?? null;
    rnd.tripBays = t.bays ?? null;
    rnd.tripLoads = offs;
    rnd.tripStands = stands;
  }
  // Until the new hour's trips arrive, the last hour's keep running on their own epoch.
  return time - rnd.tripEpoch;
}

/**
 * GPU positions (local units, x/y and side triples; 1e9 when off the track) of every trip in the buffer at
 * game time `time`, read back by transform feedback. For precision checks; changes GL state
 * freely, so only call it on a renderer with a context of its own.
 */
export function probe(rnd: NetworkRenderer, time: number): Float32Array {
  const gl = rnd.gl;
  if (!rnd.probeProg) {
    rnd.probeProg = compile(gl, PROBE_VS, PROBE_FS, ["v_pos"]);
    rnd.probeU = uniforms(gl, rnd.probeProg, ["u_time", "u_phases", "u_meta", "u_samples", "u_lane_tex", "u_bend_at", "u_bends", "u_lines", "u_back_base", "u_tail", "u_tail_rows"]);
  }
  releaseStaged(rnd, time);
  const uTime = rnd.sync(time);
  flushLagBuf(rnd);
  const n = rnd.tripCount;
  if (!rnd.probeVao) {
    rnd.probeVao = gl.createVertexArray()!;
    gl.bindVertexArray(rnd.probeVao);
    attrib(rnd, rnd.probeProg, "a_trip", rnd.tripBuf!, 2, gl.FLOAT, 0);
    attrib(rnd, rnd.probeProg, "a_end", rnd.endBuf!, 1, gl.FLOAT, 0);
    attrib(rnd, rnd.probeProg, "a_lag", rnd.lagBuf!, 1, gl.FLOAT, 0);
    attrib(rnd, rnd.probeProg, "a_bay", rnd.bayBuf!, 4, gl.FLOAT, 0);
    gl.bindVertexArray(null);
  }
  const out = buffer(rnd, new Float32Array(Math.max(1, n) * 3), []);
  gl.useProgram(rnd.probeProg);
  gl.uniform1f(rnd.probeU.u_time, uTime);
  bindTrainTextures(rnd, rnd.probeU);
  gl.bindVertexArray(rnd.probeVao);
  gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, out);
  gl.enable(gl.RASTERIZER_DISCARD);
  gl.beginTransformFeedback(gl.POINTS);
  gl.drawArrays(gl.POINTS, 0, n);
  gl.endTransformFeedback();
  gl.disable(gl.RASTERIZER_DISCARD);
  gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
  gl.bindVertexArray(null);
  const res = new Float32Array(n * 3);
  gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, out);
  gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, res);
  gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, null);
  gl.deleteBuffer(out);
  return res;
}
