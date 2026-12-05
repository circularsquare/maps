// Visibility filtering for hidden lines, levels, modes, blueprints, stations, lots and marks (T-5108, moved out of renderer.ts).

import { levelOfCode } from "./levelCode";
import { LOT_BLUEPRINT, LOT_STRIDE } from "./facilityPlace";
import { sampleValue, stationIndexOf, strokeSpans } from "./networkEval";
import { F_BLUEPRINT, type NetworkBuffers } from "./networkTypes";
import { LINES_W } from "./rendererShaders";
import { codeHidden, hidden as vis, levelShown, lotOff, modesHidden, pickSkip, stationOff, strokeMode } from "./visibility";
import { edgesNear } from "./snapIndex";
import { MARK_STRIDE } from "./markData";
import type { NetworkRenderer } from "./renderer";
import { putLevels } from "./rendererTrains";

/** T-4400: a mark is on a track that passes within this many local units of it (marks sit on their track's points) */
const MARK_ON_TRACK = 1.5;

/** the stations on a hidden level or of hidden kinds only (T-4400), a blueprint the player hid, or hidden ahead of
 * the network (T-4145) */
export function hideStations(rnd: NetworkRenderer, n: NetworkBuffers) {
  rnd.stationHid = new Uint8Array(n.stationCount);
  if (vis.levels || vis.modes || vis.blueprints) {
    for (let i = 0; i < n.stationCount; i++) if (stationOff(n.stationIds[i], (n.stations[i * 3 + 2] & 2) === 0)) rnd.stationHid[i] = 1;
  }
  for (const id of rnd.ahead.hideStations) {
    const i = stationIndexOf(n, String(id));
    if (i >= 0) rnd.stationHid[i] = 1;
  }
  rnd.lots.setShown(vis.levels || vis.modes || vis.blueprints || rnd.ahead.hideStations.size ? (k) => lotHidden(rnd, k) : null);
  rnd.selDrawnKey = "";
}

/** T-3420: the line colours with a hidden line's alpha 0 (the stroke and train shaders read it) */
export function shownColours(rnd: NetworkRenderer, n: NetworkBuffers): Uint8Array {
  // T-4114: a line deleted and not yet out of the network too; T-4145: a line's colour ahead of the network
  const gone = [...rnd.ahead.lines].filter(([, a]) => !a.edges).map(([l]) => l);
  if (!vis.lines.size && !gone.length && !rnd.ahead.colours.size) return n.lineColours;
  // a new line (a copy) has an id past the network's colours, or a slot it left unused (alpha 0, not drawn)
  let top = n.lineColours.length;
  for (const l of rnd.ahead.colours.keys()) top = Math.max(top, l * 4 + 4);
  const c = new Uint8Array(top);
  c.set(n.lineColours);
  for (const [l, rgb] of rnd.ahead.colours) {
    c.set(rgb, l * 4);
    if (!c[l * 4 + 3]) c[l * 4 + 3] = 255;
    const shs = n.shareSlots?.get(l);
    if (shs) for (const sh of shs) if (sh * 4 + 3 < c.length) { c.set(rgb, sh * 4); if (!c[sh * 4 + 3]) c[sh * 4 + 3] = 255; }
  }
  for (const l of [...vis.lines, ...gone]) {
    if (l * 4 + 3 < c.length) c[l * 4 + 3] = 0;
    const shs = n.shareSlots?.get(l);
    if (shs) for (const sh of shs) if (sh * 4 + 3 < c.length) c[sh * 4 + 3] = 0;
  }
  return c;
}

/** Whether station `i` is hidden (T-3420, T-4407). */
export function stationHidden(rnd: NetworkRenderer, i: number): boolean {
  const n = rnd.net;
  if (n && (rnd.hiddenFor !== n || rnd.hiddenV !== vis.v)) {
    return stationOff(n.stationIds[i], (n.stations[i * 3 + 2] & 2) === 0) || rnd.ahead.hideStations.has(Number(n.stationIds[i]));
  }
  return rnd.stationHid[i] === 1;
}

/** Whether Park and Ride lot `k` is hidden (T-4407). */
export function lotHidden(rnd: NetworkRenderer, k: number): boolean {
  const n = rnd.net, l = rnd.lots.lots, o = k * LOT_STRIDE;
  if (!n || o + 8 >= l.length) return false;
  const s = l[o + 8];
  return rnd.stationHidden(s) || lotOff(n.stationIds[s], (l[o + 7] & LOT_BLUEPRINT) === 0);
}

/** T-3560: whether a train (as `tripAt` places it) is on a hidden level, not drawn or pickable */
export function tripOnOffLevel(rnd: NetworkRenderer, at: { geo: number; gr: number; s: number }): boolean {
  const n = rnd.net;
  if (!vis.levels || !rnd.sampleLv || !n) return false;
  const d = at.gr === 0 ? at.s : n.lineTable[at.geo * 4 + 2] - at.s;
  return levelShown(sampleValue(n, rnd.sampleLv, at.geo, d)) < 0.5;
}

/** T-3420: per train sample, its height in levels (its line stroke's start), for the cars on a hidden level */
export function sampleLevels(n: NetworkBuffers): Float32Array {
  const m = Math.max(1, n.samples.length / 2), out = new Float32Array(m), s = n.sampleStroke;
  // (a sample's stroke is its line's own, its slot's base added: T-4153; samples between slots keep the last level)
  const spans = s ? strokeSpans(n) : new Int32Array(0);
  let last = 0, k = 0;
  for (let x = 0; x < spans.length; x += 3) {
    for (; k < spans[x] && k < m; k++) out[k] = last;
    for (const ke = Math.min(m, spans[x] + spans[x + 1]); k < ke; k++) {
      const rel = s![k], i = rel + spans[x + 2];
      if (rel >= 0 && i < n.lines.count) last = levelOfCode(n.lines.level[i], 0);
      out[k] = last;
    }
  }
  for (; k < m; k++) out[k] = last;
  return out;
}

/** T-3420: what the player hid, put into the line colours, the station flags, the picks and the trains' heights */
export function applyHidden(rnd: NetworkRenderer, n: NetworkBuffers) {
  rnd.hiddenFor = n;
  rnd.hiddenV = vis.v;
  if (rnd.tex.colours) rnd.putTexture("colours", rnd.shownColours(n), "rgba8", LINES_W);
  hideStations(rnd, n);
  putLevels(rnd, vis.levels ? sampleLevels(n) : null);
  const L = n.lines, T = n.track;
  if (vis.lines.size || vis.levels || vis.modes || vis.blueprints) {
    const bp = vis.blueprints, modes = vis.modes;
    pickSkip.set(L.seg, (i) => vis.lines.has(L.colour[i]) || codeHidden(L.level[i]) || (bp && (L.flags[i] & F_BLUEPRINT) !== 0));
    if (vis.levels || modes || bp) pickSkip.set(T.seg, (i) => codeHidden(T.level[i]) || (modes & strokeMode(T.flags[i])) !== 0 || (bp && (T.flags[i] & F_BLUEPRINT) !== 0));
    else pickSkip.delete(T.seg);
  } else {
    pickSkip.delete(L.seg);
    pickSkip.delete(T.seg);
  }
  hideMarks(rnd, n);
}

/** T-4400: the junction, crossing and ramp marks that lie on track of hidden kinds only, not drawn or picked */
function hideMarks(rnd: NetworkRenderer, n: NetworkBuffers) {
  const mk = n.marks;
  if (!mk) return;
  if (!vis.modes) {
    pickSkip.delete(mk);
    rnd.marks.setShown(mk);
    return;
  }
  const off = new Set<number>(), R = MARK_ON_TRACK;
  for (let i = 0; i < mk.length; i += MARK_STRIDE) {
    const x = mk[i], y = mk[i + 1];
    let bits = 0;
    for (const { edge, pts, ks } of edgesNear(n, x, y, R) ?? []) {
      for (const k of ks) {
        const ax = pts[k], ay = pts[k + 1], dx = pts[k + 3] - ax, dy = pts[k + 4] - ay, l2 = dx * dx + dy * dy;
        const u = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
        if ((ax + u * dx - x) ** 2 + (ay + u * dy - y) ** 2 <= R * R) { bits |= vis.edgeModes(edge); break; }
      }
    }
    if (modesHidden(bits)) off.add(i);
  }
  if (!off.size) {
    pickSkip.delete(mk);
    rnd.marks.setShown(mk);
    return;
  }
  pickSkip.set(mk, (i) => off.has(i));
  const kept: number[] = [];
  for (let i = 0; i < mk.length; i += MARK_STRIDE) if (!off.has(i)) for (let k = 0; k < MARK_STRIDE; k++) kept.push(mk[i + k]);
  rnd.marks.setShown(new Float32Array(kept));
}
