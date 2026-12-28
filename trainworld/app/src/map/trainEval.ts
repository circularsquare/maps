// Leaf CPU/GPU train-evaluation twins (`phaseAt`, `profileS`, `turnAt`, `lineAt`, `bendAt`, `trainFrame`, `TRAIN_EVAL_GLSL`).
// Imports only `profiles.ts` at runtime so `rendererShaders.ts` and `networkEval.ts` can both import it without a cycle.
import type { NetworkBuffers } from "./networkTypes";
import { PHASE_EPS_S, PROFILES_PER_LINE, PROFILES_PER_RUN, PROFILE_VARS, SLOTS, TRAIN_TIME_EPS_S, metaAt, metaLines, pathLength, phaseCount, phaseFirst, profileLine, profileRun, type ProfileMeta } from "./profiles";

/** The phase of a profile's `count` phases from `first` that trip time `tau` is in: the last one starting by then, else the first. */
export function phaseAt(n: NetworkBuffers, first: number, count: number, tau: number): number {
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (n.phases[mid * 4] <= tau + PHASE_EPS_S) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** How far before a run's end a cabin starts to go round to the other cable, m: half a circle between cables 4 m apart
 * takes this much either side at an even speed. */
const TURN_M = 3.14;

/** A cabin's run goes on past its end, where it comes back on the other cable (the sim's `LineSvc::drawn_phases`); no
 * other vehicle's does. */
const goesRound = (n: NetworkBuffers, first: number, count: number, len: number) => n.phases[(first + count - 1) * 4 + 1] > len;

/** Offset at trip time `tau` as the phases have it, past the run's end too. */
function phaseS(n: NetworkBuffers, first: number, count: number, tau: number): number {
  const lo = phaseAt(n, first, count, tau);
  const t = n.phases[lo * 4], s = n.phases[lo * 4 + 1], v = n.phases[lo * 4 + 2], a = n.phases[lo * 4 + 3];
  let tt = Math.max(0, tau - t);
  if (a < 0) tt = Math.min(tt, v / -a);
  return s + v * tt + 0.5 * a * tt * tt;
}

/** How far along its run a trip has got at `tau`, m: it never goes back, and at the last stop it is the run's length. What
 * asks which stops a train has reached reads this; `profileS` is where it is drawn, the same but for a cabin going round. */
export function goneS(n: NetworkBuffers, profile: number, tau: number): number {
  const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row);
  return count ? Math.max(0, Math.min(pathLength(n.meta, row), phaseS(n, first, count, tau))) : 0;
}

/** Offset along a profile's run at trip time `tau`: the shader's arithmetic in float64. */
export function profileS(n: NetworkBuffers, profile: number, tau: number): number {
  const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row);
  if (!count) return 0;
  const len = pathLength(n.meta, row), s = phaseS(n, first, count, tau);
  if (!goesRound(n, first, count, len)) return Math.max(0, Math.min(len, s));
  const e = Math.abs(len - s);
  return len - (e > TURN_M ? e : TURN_M / 2 + e * e / (2 * TURN_M));
}

/** What a train's distance to its own rail is multiplied by: 1, and for a cabin going round an end down to -1, the other
 * cable's. */
export function turnAt(n: NetworkBuffers, profile: number, tau: number): number {
  const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row), len = pathLength(n.meta, row);
  if (!count || !goesRound(n, first, count, len)) return 1;
  return Math.sin(Math.PI / 2 * Math.max(-1, Math.min(1, (len - phaseS(n, first, count, tau)) / TURN_M)));
}

/** The sample segment of a line (two or more samples) that offset `d` along run 0 is on: its first
 * sample's index, and how far along the segment `d` is, 0-1. */
export function sampleSegment(n: NetworkBuffers, line: number, d: number): [number, number] {
  const first = n.lineTable[line * 4], count = n.lineTable[line * 4 + 1], len = n.lineTable[line * 4 + 2], step = n.lineTable[line * 4 + 3];
  const dd = Math.max(0, Math.min(len, d));
  const i0 = Math.min(Math.floor(dd / step), count - 2);
  const segLen = Math.max(1e-3, Math.min(step, len - i0 * step));
  return [first + i0, Math.max(0, Math.min(1, (dd - i0 * step) / segLen))];
}

/** Row point in local units and metres left to its own rail. */
export function lineAt(n: NetworkBuffers, line: number, d: number): [number, number, number] {
  const first = n.lineTable[line * 4], side = n.sampleSide;
  if (n.lineTable[line * 4 + 1] < 2) return [n.samples[first * 2], n.samples[first * 2 + 1], side?.[first] ?? 0];
  const [si, f] = sampleSegment(n, line, d);
  const [bx, by, bs] = bendAt(n, si, f);
  return [
    n.samples[si * 2] + (n.samples[si * 2 + 2] - n.samples[si * 2]) * f + bx,
    n.samples[si * 2 + 1] + (n.samples[si * 2 + 3] - n.samples[si * 2 + 1]) * f + by,
    (side ? side[si] + (side[si + 1] - side[si]) * f : 0) + bs,
  ];
}

/** T-4075: how far the track at `f` (0-1) between sample `si` and the next lies off the straight between them, local
 * units: between its bend points, the interval cut in equal parts (the train shader's `bendAt`). */
export function bendAt(n: Pick<NetworkBuffers, "sampleBend" | "bends">, si: number, f: number): [number, number, number] {
  const code = n.sampleBend?.[si] ?? 0, b = n.bends;
  if (!code || !b) return [0, 0, 0];
  const m = code % 32, start = (code - m) / 32;
  const u = f * (m + 1), j = Math.min(Math.floor(u), m), g = u - j;
  const offset = (i: number) => {
    const a = j > 0 ? b[(start + j - 1) * 3 + i] : 0, c = j < m ? b[(start + j) * 3 + i] : 0;
    return a + (c - a) * g;
  };
  return [offset(0), offset(1), offset(2)];
}

/** T-3250: the line table's slot of a line's return run where it takes its own way back (the clock
 * worker's second half of the table, after the `meta` lines), else -1. */
export function backSlotOf(table: ArrayLike<number>, meta: ProfileMeta, line: number): number {
  const lines = backBaseOf(table, meta);
  if (!lines || line >= lines) return -1;
  return table[(lines + line) * 4 + 1] >= 2 ? lines + line : -1;
}

/** T-3250: the lines in the line table when it has a second half of return runs' own slots, else 0
 * (the train shader's `u_back_base`). */
export function backBaseOf(table: ArrayLike<number>, meta: ProfileMeta): number {
  const lines = metaLines(meta);
  return lines > 0 && table.length >= lines * 8 ? lines : 0;
}

/** Where profile `p`'s train `s` m along its run is drawn: the line table's row (`geo`, its line or
 * its return run's own slot), the run it is drawn as (`gr`) and the offset along that row. */
export function trainFrame(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number): { geo: number; gr: number; d: number } {
  return trainFrameInto(n, p, s, { geo: 0, gr: 0, d: 0 });
}

/** `trainFrame` written into `out` (T-4370: the train guard asks it of every train in view each frame) */
export function trainFrameInto<T extends { geo: number; gr: number; d: number }>(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number, out: T): T {
  const line = profileLine(p), run = profileRun(p);
  const slot = run === 1 ? backSlotOf(n.lineTable, n.meta, line) : -1;
  if (slot >= 0) { out.geo = slot; out.gr = 0; out.d = s; } else { out.geo = line; out.gr = run; out.d = run === 0 ? s : pathLength(n.meta, metaAt(n.meta, p)) - s; }
  return out;
}

/** GLSL twin of `lineAt`/`bendAt` and `phaseAt`/`profileS`/`trainFrameInto` (`TRAIN_VS` and `PROBE_VS`). */
export const TRAIN_EVAL_GLSL = (texW: number, linesW: number) => `
/** The point at distance d (m) along run 0 of a line (L from the line table). */
vec3 sampleAt(int i) {
  ivec2 uv = tc(i, ${texW});
  return vec3(texelFetch(u_samples, uv, 0).xy, texelFetch(u_lane_tex, uv, 0).w);
}
vec3 lineAt(vec4 L, float d) {
  float first = L.x, count = L.y, len = L.z, step = L.w;
  float dd = clamp(d, 0.0, len);
  float i0 = clamp(floor(dd / step), 0.0, max(count - 2.0, 0.0));
  float seg = max(min(step, len - i0 * step), 1e-3);
  float f = clamp((dd - i0 * step) / seg, 0.0, 1.0);
  int si = int(first + i0);
  vec3 p = mix(sampleAt(si), sampleAt(si + 1), f);
  // T-4075: where the track bends between the two, through its bend points
  int code = int(texelFetch(u_bend_at, tc(si, ${texW}), 0).x + 0.5);
  if (code > 0) {
    int m = code & 31, start = code >> 5;
    float u = f * float(m + 1);
    int j = min(int(floor(u)), m);
    vec3 a = j > 0 ? texelFetch(u_bends, tc(start + j - 1, ${texW}), 0).xyz : vec3(0.0);
    vec3 b = j < m ? texelFetch(u_bends, tc(start + j, ${texW}), 0).xyz : vec3(0.0);
    p += mix(a, b, u - float(j));
  }
  return p;
}

/** The train's distance along run 0 of its line now; false if it is not on the track. */
bool trainDist(out vec4 L, out float d, out int line, out float runLen) {
  int prof = int(a_trip.x + 0.5);
  line = prof / ${PROFILES_PER_LINE};
  // its row in the profile table, as profiles.ts metaAt
  int lines = int(texelFetch(u_meta, tc(0, ${texW}), 0).z);
  vec4 H = texelFetch(u_meta, tc(line < lines ? line : lines, ${texW}), 0);
  int width = int(H.y), slot = (prof / ${PROFILE_VARS}) % ${2 * SLOTS}, v = prof % ${PROFILE_VARS};
  int row = v < width ? int(H.x) + slot * width + v : lines;
  vec4 M = texelFetch(u_meta, tc(row, ${texW}), 0);
  runLen = M.w;
  float tau = u_time - a_trip.y - a_lag;
  const float eps = float(${TRAIN_TIME_EPS_S});
  // (profiles.ts shownSeconds)
  float lasts = a_end > a_trip.y ? min(M.z, a_end - a_trip.y) : M.z;
  if (M.y < 0.5 || tau < -eps || (tau > lasts + eps && u_time > a_end + eps)) return false;
  int lo = int(M.x), hi = int(M.x + M.y) - 1;
  for (int k = 0; k < 18; k++) {
    if (lo >= hi) break;
    int mid = (lo + hi + 1) / 2;
    if (texelFetch(u_phases, tc(mid, ${texW}), 0).x <= tau + ${PHASE_EPS_S}) lo = mid; else hi = mid - 1;
  }
  vec4 p = texelFetch(u_phases, tc(lo, ${texW}), 0);
  float tt = max(tau - p.x, 0.0);
  if (p.w < 0.0) tt = min(tt, p.z / -p.w);
  float s = p.y + p.z * tt + 0.5 * p.w * tt * tt;
  if (texelFetch(u_phases, tc(int(M.x + M.y) - 1, ${texW}), 0).y > M.w) {
    // (\`turnAt\`)
    float e = M.w - s;
    g_turn = sin(1.5707963 * clamp(e / ${TURN_M}, -1.0, 1.0));
    e = abs(e);
    s = M.w - (e > ${TURN_M} ? e : 0.5 * ${TURN_M} + e * e * ${1 / (2 * TURN_M)});
  } else s = clamp(s, 0.0, M.w);
  if (lo > int(M.x) && lo < int(M.x + M.y) - 1) {
    vec4 p1 = texelFetch(u_phases, tc(lo + 1, ${texW}), 0);
    if (p.z == 0.0 && p.w == 0.0) g_stand = clamp((tau - p.x) / max(p1.x - p.x, 1e-3), 0.0, 1.0);
    // braking into a stand: not there yet, though the stretch ahead may already be the next one
    else if (p.w < 0.0 && p1.z == 0.0 && p1.w == 0.0) g_stand = 0.0;
  }
  int run = (prof / ${PROFILES_PER_RUN}) % 2;
  d = run == 0 ? s : M.w - s;
  L = texelFetch(u_lines, tc(line, ${linesW}), 0);
  if (run == 1 && u_back_base > 0 && line < u_back_base) {
    vec4 B = texelFetch(u_lines, tc(u_back_base + line, ${linesW}), 0);
    if (B.y > 1.5) { L = B; d = s; g_own = true; }
  }
  if (L.y < 1.5) return false;
  return true;
}`;
