// Station selection, hit-testing, shapes, and reach (T-5108, moved out of renderer.ts).

import { ANNEX_ROOM, PLATFORM_POINTS, ST_BUFFER, ST_BUILDING, ST_ONE, ST_ONE_MID, ST_ONE_NEG, ST_ROOM, ST_SPAN, ST_TERMINAL, ST_TRAM, TERMINAL_CAP, bridgeShape, connectorHalfPx, insideStation, platformPoints, pointInPoly, stationAnnexes, stationCoords, stationMarginPx, stationReachPx, stationShape, type Project, type StationShape } from "./stationGeometry";
import { UPGRADE } from "../game/upgrades";
import { timed } from "../game/stepTimes";
import { checkPatches } from "../game/worldDiff";
import { LOT_STRIDE } from "./facilityPlace";
import { platformShapeAt } from "./networkEval";
import type { NetworkBuffers } from "./networkTypes";
import { HOT_STATIONS } from "./rendererShaders";
import { rewrite } from "./rendererStrokes";
import type { NetworkRenderer } from "./renderer";

/** Station `i` on screen as the last draw drew it (stationGeometry.ts): its platform, or zoomed
 * out its own dot (T-313). */
export function drawnShapeOf(rnd: NetworkRenderer, i: number, project: Project): StationShape {
  return rnd.stationShapeOf(i, project);
}

/** The bridges between linked stations (T-217) drawn selected, on screen: both their stations
 * are; zoomed out, the connectors between selected dots (T-313). */
export function selectedBridges(rnd: NetworkRenderer, project: Project): StationShape[] {
  const n = rnd.net;
  if (!n) return [];
  const out: StationShape[] = [];
  if (!rnd.stationStyle.boxes) {
    const p = rnd.connPairs, c = rnd.connEnds, half = connectorHalfPx(rnd.stationStyle);
    for (let k = 0; k < p.length / 2; k++) {
      if (!rnd.drawnSelected(p[k * 2]) || !rnd.drawnSelected(p[k * 2 + 1])) continue;
      const b = bridgeShape(c[k * 4], c[k * 4 + 1], c[k * 4 + 2], c[k * 4 + 3], project, rnd.stationStyle);
      if (b) out.push({ ...b, halfWidth: half });
    }
    return out;
  }
  const idx = n.stationLinkIdx, ends = n.stationLinks;
  if (!idx || !ends) return out;
  for (let k = 0; k < idx.length / 2; k++) {
    if (!rnd.drawnSelected(idx[k * 2]) || !rnd.drawnSelected(idx[k * 2 + 1])) continue;
    const b = bridgeShape(ends[k * 4], ends[k * 4 + 1], ends[k * 4 + 2], ends[k * 4 + 3], project, rnd.stationStyle);
    if (b) out.push(b);
  }
  return out;
}

/** Station `i` on screen as a platform or its own dot (stationGeometry.ts). */
export function stationShapeOf(rnd: NetworkRenderer, i: number, project: Project, plain = false): StationShape {
  const n = rnd.net!;
  const flag = Math.round(n.stations[i * 3 + 2]);
  const one = (flag & ST_ONE) === 0 ? 0 : (flag & ST_ONE_NEG) !== 0 ? -1 : 1;
  return stationShape(n.stations[i * 3], n.stations[i * 3 + 1], platformShapeAt(n, i), n.stationShape?.[i * 4 + 3] ?? 0, project, rnd.stationStyle, (flag & 1) !== 0, plain ? 0 : one, { tram: (flag & ST_TRAM) !== 0, mid: (flag & ST_ONE_MID) !== 0, span: (flag & ST_SPAN) !== 0 });
}

/** T-5063: extra platform box `k` of `net.extraBoxes` on screen (`boxes` mode only). */
export function extraShapeOf(rnd: NetworkRenderer, k: number, project: Project): StationShape {
  const eb = rnd.net!.extraBoxes!;
  const flag = Math.round(eb.st[k * 3 + 2]), P2 = 2 * PLATFORM_POINTS;
  const sh = { mx: eb.shape[k * 4], my: eb.shape[k * 4 + 1], ax: eb.axis[k * 2], ay: eb.axis[k * 2 + 1], phi: eb.shape[k * 4 + 2], pts: eb.line.subarray(k * P2, (k + 1) * P2) };
  return stationShape(eb.st[k * 3], eb.st[k * 3 + 1], sh, eb.shape[k * 4 + 3], project, rnd.stationStyle, (flag & 1) !== 0, 0, { tram: (flag & ST_TRAM) !== 0, span: (flag & ST_SPAN) !== 0 });
}

/** The bridge program's hovered instances (T-730): the pairs in `pairs` (station indices, two
 * an instance) with both stations hovered. */
export function hotPairs(rnd: NetworkRenderer, bu: Record<string, WebGLUniformLocation | null>, pairs: Int32Array, hot: number[]) {
  let k = 0;
  rnd.hotList.fill(-1);
  if (hot.length > 1) for (let j = 0; j * 2 < pairs.length && k < HOT_STATIONS; j++) {
    if (hot.includes(pairs[j * 2]) && hot.includes(pairs[j * 2 + 1])) rnd.hotList[k++] = j;
  }
  rnd.gl.uniform1iv(bu.u_hot_st, rnd.hotList);
  rnd.gl.uniform1i(bu.u_hot_n, k);
}

/** Whether station `i` is drawn selected: the selected station, or in complex view its complex. */
export function drawnSelected(rnd: NetworkRenderer, i: number) {
  return i === rnd.selectedStation || rnd.selectedAlso.has(i);
}

/** The topmost station drawn at a point, with a small pointer tolerance; demand halos are not
 * targets. Selected stations are drawn last (T-189), so they come first; zoomed far out they are
 * the only ones drawn (T-205). Zoomed out each dot gives its own station (T-313): of dots that
 * overlap, the one whose centre is nearest. */
export function stationAt(rnd: NetworkRenderer, px: number, py: number, project: Project, padding = 7): number {
  const n = rnd.net;
  if (!n || rnd.stationsOff) return -1;
  const dots = !rnd.stationStyle.boxes;
  const hit = (i: number) => {
    const annexed = !dots && (n.stations[i * 3 + 2] & ST_ROOM) !== 0;
    const s = rnd.drawnShapeOf(i, project);
    return insideStation(s, px, py, padding) || (annexed && rnd.annexesOf(i, s).some((x) => insideStation(x.shape, px, py, padding))) ? s : null;
  };
  const wedgesFor = (sel: boolean): number => {
    if (!dots && n.stationWedges?.length) {
      for (const w of n.stationWedges) {
        if (rnd.drawnSelected(w.a) !== sel || rnd.stationHidden(w.a)) continue;
        if (pointInPoly(w.outer, px, py, project, padding)) return w.a;
      }
    }
    return -1;
  };
  const extrasFor = (sel: boolean): number => {
    if (!dots && n.extraBoxes?.count) {
      const eb = n.extraBoxes;
      for (let k = eb.count - 1; k >= 0; k--) {
        const i = eb.owner[k];
        if (rnd.drawnSelected(i) !== sel || rnd.stationHidden(i)) continue;
        if (insideStation(rnd.extraShapeOf(k, project), px, py, padding)) return i;
      }
    }
    return -1;
  };
  const [ox, oy] = project(0, 0), [ex, ey] = project(1000, 0), [nx, ny] = project(0, 1000), [fx, fy] = project(1000, 1000);
  const a = (ex - ox) / 1000, c = (ey - oy) / 1000, b = (nx - ox) / 1000, e = (ny - oy) / 1000;
  const flat = Math.abs(fx - (ex + nx - ox)) + Math.abs(fy - (ey + ny - oy)) < 0.01;
  if (rnd.stationCull) {
    // T-1763 Stage 3: test only selectedDrawn() for sel=true and StationIndex spatial candidates
    // for sel=false (O(log N + K) on both flat and globe cameras, preserving exact descending order).
    const selList = rnd.selectedDrawn();
    if (selList.length > 1) selList.sort((x, y) => y - x);
    let best = -1, bestD = Infinity;
    for (let k = 0; k < selList.length; k++) {
      const i = selList[k];
      if (rnd.stationHidden(i)) continue;
      const s = hit(i);
      if (!s) continue;
      if (!dots) return i;
      const d = Math.hypot(px - s.x, py - s.y);
      if (d < bestD) [best, bestD] = [i, d];
    }
    if (best >= 0) return best;
    const es = extrasFor(true);
    if (es >= 0) return es;
    const ws = wedgesFor(true);
    if (ws >= 0) return ws;
    if (rnd.stationStyle.hidden) return -1;
    const margin = stationMarginPx(rnd.stationStyle, padding);
    const { idx, count } = rnd.stationIndex.queryPoint(n, px, py, project, margin, flat ? [ox, oy, a, b, c, e] : null);
    const reach = flat ? rnd.stationReachNow(n) : null;
    const perLoc = reach ? 1.01 * Math.max(Math.hypot(a, c), Math.hypot(b, e)) : 0;
    const extra = reach ? stationReachPx(rnd.stationStyle, reach.halfWidth, perLoc) + padding + 2 : 0;
    for (let k = 0; k < count; k++) {
      const i = idx[k];
      if (rnd.drawnSelected(i) || rnd.stationHidden(i)) continue;
      if (reach) {
        const annexed = !dots && (n.stations[i * 3 + 2] & ST_ROOM) !== 0;
        const x = n.stations[i * 3], y = n.stations[i * 3 + 1], r = reach.r[i] * perLoc + extra * (annexed ? 3 : 1);
        const sx = ox + a * x + b * y, sy = oy + c * x + e * y;
        if (Math.abs(sx - px) > r || Math.abs(sy - py) > r) continue;
      }
      const s = hit(i);
      if (!s) continue;
      if (!dots) return i;
      const d = Math.hypot(px - s.x, py - s.y);
      if (d < bestD) [best, bestD] = [i, d];
    }
    if (best >= 0) return best;
    const ef = extrasFor(false);
    if (ef >= 0) return ef;
    return wedgesFor(false);
  }
  // T-724: on a flat camera, a station whose node is further from the pointer than its platform
  // and shape reach is skipped before its shape is worked out (same answers)
  const reach = flat ? rnd.stationReachNow(n) : null;
  const perLoc = 1.01 * Math.max(Math.hypot(a, c), Math.hypot(b, e));
  const extra = reach ? stationReachPx(rnd.stationStyle, reach.halfWidth, perLoc) + padding + 2 : 0;
  for (const sel of rnd.stationStyle.hidden ? [true] : [true, false]) {
    let best = -1, bestD = Infinity;
    for (let i = n.stationCount - 1; i >= 0; i--) {
      if (rnd.drawnSelected(i) !== sel || rnd.stationHidden(i)) continue;
      const annexed = !dots && (n.stations[i * 3 + 2] & ST_ROOM) !== 0;
      if (reach) {
        // an annex reaches about two box widths past the box (T-1416)
        const x = n.stations[i * 3], y = n.stations[i * 3 + 1], r = reach.r[i] * perLoc + extra * (annexed ? 3 : 1);
        const sx = ox + a * x + b * y, sy = oy + c * x + e * y;
        if (Math.abs(sx - px) > r || Math.abs(sy - py) > r) continue;
      }
      const s = hit(i);
      if (!s) continue;
      if (!dots) return i;
      const d = Math.hypot(px - s.x, py - s.y);
      if (d < bestD) [best, bestD] = [i, d];
    }
    if (best >= 0) return best;
    const ex = extrasFor(sel);
    if (ex >= 0) return ex;
    const w = wedgesFor(sel);
    if (w >= 0) return w;
  }
  return -1;
}

/** Per station, local units from its node to the farthest point of its platform's centre line,
 * and the widest true half width of any (stationAt's skip, T-724); worked out when first asked
 * for, a few ms where scanning every station's shape cost Japan's network 100 ms a move (T-1020). */
export function stationReachNow(rnd: NetworkRenderer, n: NetworkBuffers): { r: Float32Array; halfWidth: number } {
  if (rnd.reachOf?.net === n) return rnd.reachOf;
  return timed("station.reach", () => (rnd.reachOf = stationReachStep(n, rnd.reachOf, rnd.checkPatch || checkPatches())));
}

/** The selected stations drawn, by index: the selected one, or its complex in complex view. */
export function selectedDrawn(rnd: NetworkRenderer): number[] {
  const n = rnd.net;
  if (!n) return [];
  const out = new Set<number>();
  for (const i of [rnd.selectedStation, ...rnd.selectedAlso]) if (i >= 0 && i < n.stationCount) out.add(i);
  return [...out];
}

/** The selected stations as drawn, with the bridges or connectors between them (T-217, T-313):
 * the outline and glow go round them, and the demand bubbles are cut away round them so they
 * show above (T-189). */
export function selectedShapes(rnd: NetworkRenderer, project: Project, offFloors = false): StationShape[] {
  const out: StationShape[] = [];
  const sel = rnd.selectedDrawn();
  for (const i of sel) {
    // a station building's members: its floor's outline goes round them (T-2219)
    if (offFloors && Math.round(rnd.net!.stations[i * 3 + 2]) & ST_BUILDING) continue;
    const s = rnd.drawnShapeOf(i, project);
    out.push(s, ...rnd.annexesOf(i, s).map((x) => x.shape));
  }
  if (rnd.stationStyle.boxes && rnd.net?.extraBoxes?.count && sel.length) {
    const eb = rnd.net.extraBoxes, selSet = new Set(sel);
    for (let k = 0; k < eb.count; k++) {
      const i = eb.owner[k];
      if (!selSet.has(i) || (offFloors && (Math.round(rnd.net.stations[i * 3 + 2]) & ST_BUILDING))) continue;
      out.push(rnd.extraShapeOf(k, project));
    }
  }
  return out.concat(rnd.selectedBridges(project));
}

/** Station `i`'s annexes on screen (T-1416), `s` its shape as drawn: none zoomed out. */
export function annexesOf(rnd: NetworkRenderer, i: number, s: StationShape) {
  return rnd.stationStyle.boxes ? stationAnnexes(s, Math.round(rnd.net!.stations[i * 3 + 2]), rnd.stationStyle.ringPx) : [];
}

/** The upgrade drawn at a point on station `i` (T-1416), its UPGRADE bit, or 0: the waiting room,
 * a terminal's thick end, or the car park whose hover names station `i` (T-1528). */
export function upgradeAt(rnd: NetworkRenderer, i: number, px: number, py: number, project: Project): number {
  const n = rnd.net;
  if (!n || rnd.stationsOff || !rnd.stationStyle.boxes || i < 0 || i >= n.stationCount) return 0;
  const s = rnd.drawnShapeOf(i, project);
  for (const x of rnd.annexesOf(i, s)) if (insideStation(x.shape, px, py, 1) && x.kind === ANNEX_ROOM) return UPGRADE.waitingRoom;
  const flags = Math.round(n.stations[i * 3 + 2]);
  if ((flags & ST_TERMINAL) && (flags & ST_BUFFER) && insideStation(s, px, py, 2)) {
    const [a] = stationCoords(s, px, py);
    if (a < TERMINAL_CAP * rnd.stationStyle.ringPx + 2 - s.halfLength) return UPGRADE.terminal;
  }
  if (!insideStation(s, px, py, 2)) {
    const k = rnd.lotAt(px, py, project);
    if (k >= 0 && rnd.lots.lots[k * LOT_STRIDE + 8] === i) return UPGRADE.parkRide;
  }
  return 0;
}

/** The car park drawn under a point (T-1528), its index in `lots.lots`, or -1: drawn from
 * STATION_BOX_ZOOM in. */
export function lotAt(rnd: NetworkRenderer, px: number, py: number, project: Project): number {
  return rnd.stationStyle.boxes && !rnd.stationsOff ? rnd.lots.at(px, py, project, (k) => rnd.lotHidden(k)) : -1;
}

/** A selected station drawn at a point, or -1 (picking: it is above the demand bubbles). */
export function selectedStationAt(rnd: NetworkRenderer, px: number, py: number, project: Project, padding = 2): number {
  if (rnd.stationsOff) return -1;
  for (const i of rnd.selectedDrawn()) {
    if (rnd.stationHidden(i)) continue;
    const s = rnd.drawnShapeOf(i, project);
    if (s && insideStation(s, px, py, padding)) return i;
  }
  if (rnd.stationStyle.boxes && rnd.net?.stationWedges?.length) {
    for (const w of rnd.net.stationWedges) {
      if (!rnd.drawnSelected(w.a) || rnd.stationHidden(w.a)) continue;
      if (pointInPoly(w.outer, px, py, project, padding)) return w.a;
    }
  }
  return -1;
}

/** T-5063: upload `stationSelFlags` into `extraSelBuf` and `extraPlatSelBuf` (always small, synced immediately). */
export function syncExtraSel(rnd: NetworkRenderer) {
  const eb = rnd.net?.extraBoxes, flags = rnd.stationSelFlags;
  if (eb && rnd.extraSelBuf && rnd.extraCount > 0) {
    const ef = new Float32Array(rnd.extraCount);
    for (let k = 0; k < rnd.extraCount; k++) ef[k] = flags[eb.owner[k]];
    rewrite(rnd, rnd.extraSelBuf, ef);
  }
  if (rnd.extraPlatSelBuf && rnd.extraPlatCount > 0) {
    const pf = new Float32Array(rnd.extraPlatCount);
    for (let k = 0; k < rnd.extraPlatCount; k++) pf[k] = flags[rnd.extraPlatOwners[k]];
    rewrite(rnd, rnd.extraPlatSelBuf, pf);
  }
}

/** Upload `stationSelFlags`, `bridgeFlags` and `connFlags` to full buffers if deferred (before full VAO draw). */
export function flushStationSelBuf(rnd: NetworkRenderer) {
  if (!rnd.selBufStale || !rnd.net) return;
  rnd.selBufStale = false;
  const n = rnd.net, flags = rnd.stationSelFlags;
  if (rnd.stationSelBuf) rewrite(rnd, rnd.stationSelBuf, flags.subarray(0, Math.max(1, n.stationCount)));
  if (rnd.platSelBuf && rnd.platCount > 0) {
    const pf = new Float32Array(rnd.platCount);
    for (let k = 0; k < rnd.platCount; k++) pf[k] = flags[rnd.platStations[k]];
    rewrite(rnd, rnd.platSelBuf, pf);
  }
  rnd.syncExtraSel();
  const idx = n.stationLinkIdx;
  if (idx?.length && rnd.bridgeFlagBuf) rewrite(rnd, rnd.bridgeFlagBuf, rnd.bridgeFlags.subarray(0, Math.max(2, idx.length)));
  if (rnd.connPairs.length && rnd.connFlagBuf) rewrite(rnd, rnd.connFlagBuf, rnd.connFlags.subarray(0, Math.max(2, rnd.connPairs.length)));
}

/** Upload `crowds` to full `crowdBuf` / `dotCrowdBuf` if deferred (before full VAO draw). */
export function flushCrowdBuf(rnd: NetworkRenderer) {
  if (!rnd.crowdBufStale) return;
  rnd.crowdBufStale = false;
  if (rnd.crowdBuf) rewrite(rnd, rnd.crowdBuf, rnd.crowds.crowds);
  if (rnd.dotCrowdBuf) rewrite(rnd, rnd.dotCrowdBuf, rnd.crowds.dotCrowds);
}

/** two float arrays bit for bit */
export function sameWords(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}

export interface StationReach { net: NetworkBuffers; r: Float32Array; halfWidth: number; maxHwAt: number }

/** T-4314: work counters for the stations' reach pass (last call and totals) */
export const reachWork = { calls: 0, patched: 0, whole: 0, lastStations: 0, stations: 0 };

/** `?reachTest=drop` (checks): skips the first named station in `patch.stations.changed`, which `?patch=check` must catch */
export const reachTest = { drop: typeof location !== "undefined" && new URLSearchParams(location.search).get("reachTest") === "drop" };

function stationReachAt(n: NetworkBuffers, i: number): number {
  const sh = platformShapeAt(n, i);
  const q = platformPoints(sh);
  let m = Math.hypot(sh.mx, sh.my) + Math.hypot(sh.ax, sh.ay);
  for (let j = 0; j + 1 < q.length; j += 2) m = Math.max(m, Math.hypot(q[j], q[j + 1]));
  return m;
}

function stationReachWhole(n: NetworkBuffers): StationReach {
  const r = new Float32Array(n.stationCount), s = n.stationShape;
  let halfWidth = 0, maxHwAt = -1;
  for (let i = 0; i < n.stationCount; i++) {
    const hw = s?.[i * 4 + 3] ?? 0;
    if (hw > halfWidth) { halfWidth = hw; maxHwAt = i; }
    r[i] = stationReachAt(n, i);
  }
  return { net: n, r, halfWidth, maxHwAt };
}

/** T-4314: stations' reach for `n`, patched from `prev` using `n.patch.stations` (touching only the named stations)
 * when `prev` is `n.patch.base`, else built whole; under `check`, compared against a fresh whole build. */
export function stationReachStep(n: NetworkBuffers, prev: StationReach | null, check: boolean): StationReach {
  const sp = prev && n.patch?.stations && prev.net.serial === n.patch.base ? n.patch.stations : null;
  let out: StationReach;
  let touched = 0;
  if (sp) {
    const s = n.stationShape;
    const changed = reachTest.drop && sp.changed.length ? sp.changed.slice(1) : sp.changed;
    let r: Float32Array;
    let halfWidth = 0, maxHwAt = -1;
    if (sp.runs === null && changed.length === 0) {
      r = prev!.r;
      halfWidth = prev!.halfWidth;
      maxHwAt = prev!.maxHwAt;
    } else {
      if (sp.runs === null) {
        r = prev!.r.slice();
        if (prev!.maxHwAt >= 0 && !changed.includes(prev!.maxHwAt)) {
          halfWidth = prev!.halfWidth;
          maxHwAt = prev!.maxHwAt;
        }
      } else {
        r = new Float32Array(n.stationCount);
        for (let k = 0; k + 2 < sp.runs.length; k += 3) {
          const i0 = sp.runs[k], j0 = sp.runs[k + 1], count = sp.runs[k + 2];
          r.set(prev!.r.subarray(j0, j0 + count), i0);
          if (maxHwAt < 0 && prev!.maxHwAt >= j0 && prev!.maxHwAt < j0 + count) {
            halfWidth = prev!.halfWidth;
            maxHwAt = i0 + (prev!.maxHwAt - j0);
          }
        }
      }
      for (const i of changed) {
        r[i] = stationReachAt(n, i);
        touched++;
        if (maxHwAt >= 0) {
          const hw = s?.[i * 4 + 3] ?? 0;
          if (hw > halfWidth) { halfWidth = hw; maxHwAt = i; }
        }
      }
      if (maxHwAt < 0 && n.stationCount > 0) {
        for (let i = 0; i < n.stationCount; i++) {
          const hw = s?.[i * 4 + 3] ?? 0;
          if (hw > halfWidth) { halfWidth = hw; maxHwAt = i; }
        }
      }
    }
    out = { net: n, r, halfWidth, maxHwAt };
    reachWork.patched++;
    if (check) timed("dev.check.reach", () => {
      const whole = stationReachWhole(n);
      if (!sameWords(whole.r, r) || whole.halfWidth !== halfWidth) console.error("T-4314 check: the stations' reach patched from the last network differs from a whole build");
    });
  } else {
    out = stationReachWhole(n);
    touched = n.stationCount;
    reachWork.whole++;
  }
  reachWork.calls++;
  reachWork.lastStations = touched;
  reachWork.stations += touched;
  return out;
}
