// Leaf CPU/GPU train-evaluation twins (`phaseAt`, `profileS`, `roundEnd`, `lineAt`, `bendAt`, `trainFrame`, `TRAIN_EVAL_GLSL`).
// Keep runtime imports free of renderer dependencies so the shaders and networkEval can both use this module.
import { CABLE_ROUND } from "../game/trackSpecs";
import { EARTH_C, eastStep } from "./geo";
import type { NetworkBuffers } from "./networkTypes";
import { PHASE_EPS_S, PROFILES_PER_LINE, PROFILES_PER_RUN, PROFILE_VARS, SLOTS, TRAIN_TIME_EPS_S, metaAt, pathLength, phaseCount, phaseFirst, profileLine, profileRun } from "./profiles";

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

const { straightM: STRAIGHT_M, radiusM: RADIUS_M } = CABLE_ROUND;
/** The way round an end, m (the sim's `CABIN_WAY_M`). */
const WAY_M = 2 * STRAIGHT_M + Math.PI * RADIUS_M;

/** Where a cabin `past` m beyond its run's end is on its way round to the other wire, as it is drawn (the sim's `round_end`):
 * `along` m from the end of its run (0 or less), then `ahead` m on in the run's last direction, `side` times its own rail's
 * distance from the middle (1, down to -1 on the other wire), and turned by `angle` towards that wire. */
export interface RoundEnd { along: number; ahead: number; side: number; angle: number }
export function roundEnd(past: number): RoundEnd {
  const angle = Math.max(0, Math.min(Math.PI, (past - STRAIGHT_M) / RADIUS_M));
  return {
    along: Math.min(0, past) - Math.max(0, past - WAY_M),
    ahead: Math.max(0, Math.min(STRAIGHT_M, past, WAY_M - past)) + RADIUS_M * Math.sin(angle),
    side: Math.cos(angle), angle,
  };
}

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
  return goesRound(n, first, count, len) ? len + roundEnd(s - len).along : Math.max(0, Math.min(len, s));
}

/** Where a cabin past its run's end is (`roundEnd`), null for a train on its run. */
export function roundAt(n: NetworkBuffers, profile: number, tau: number): RoundEnd | null {
  const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row), len = pathLength(n.meta, row);
  const past = count && goesRound(n, first, count, len) ? phaseS(n, first, count, tau) - len : 0;
  return past > 0 ? roundEnd(past) : null;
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
    n.samples[si * 2] + eastStep(n.samples[si * 2 + 2] - n.samples[si * 2]) * f + bx,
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
 * worker's second half of the table, after the outbound rows), else -1. */
export function backSlotOf(table: ArrayLike<number>, line: number): number {
  const lines = backBaseOf(table);
  if (line >= lines) return -1;
  return table[(lines + line) * 4 + 1] >= 2 ? lines + line : -1;
}

export const lineOfRow = (base: number) => (row: number) => base > 0 && row >= base ? row - base : row;

export function newLineTable(lines: number): Float32Array {
  return new Float32Array(Math.max(1, lines) * 8);
}

/** A trains-only update can change meta before the geometry. Each half has one four-float row per line. */
export function backBaseOf(table: ArrayLike<number>): number {
  return Math.floor(table.length / 8);
}

/** Where profile `p`'s train `s` m along its run is drawn: the line table's row (`geo`, its line or
 * its return run's own slot), the run it is drawn as (`gr`) and the offset along that row. */
export function trainFrame(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number): { geo: number; gr: number; d: number } {
  return trainFrameInto(n, p, s, { geo: 0, gr: 0, d: 0 });
}

/** `trainFrame` written into `out` (T-4370: the train guard asks it of every train in view each frame) */
export function trainFrameInto<T extends { geo: number; gr: number; d: number }>(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number, out: T): T {
  const line = profileLine(p), run = profileRun(p);
  const slot = run === 1 ? backSlotOf(n.lineTable, line) : -1;
  if (slot >= 0) { out.geo = slot; out.gr = 0; out.d = s; } else { out.geo = line; out.gr = run; out.d = run === 0 ? s : pathLength(n.meta, metaAt(n.meta, p)) - s; }
  return out;
}

/** GLSL twin of `roundEnd`, `lineAt`/`bendAt` and `phaseAt`/`profileS`/`trainFrameInto` (`TRAIN_VS` and `PROBE_VS`). */
export const TRAIN_EVAL_GLSL = (texW: number, linesW: number) => `
// A train's place along a row is a pair: x whole samples, y metres past that sample (more than a step, or under 0, is fine). One
// float32 of metres is 0.5 m coarse 5,000 km out; neither half of the pair grows with the trip. \`step\`: metres a sample.
vec2 cutM(float m, float step) {
  float whole = floor(m / step);
  return vec2(whole, m - whole * step);
}
/** Metres from \`m\` on to a place, exact near \`m\`. */
float pastM(vec2 d, float m, float step) {
  vec2 c = cutM(m, step);
  return (d.x - c.x) * step + (d.y - c.y);
}
/** The place as far from the end of \`len\` metres as \`d\` is from their start. */
vec2 fromEnd(vec2 d, float len, float step) {
  vec2 c = cutM(len, step);
  return vec2(c.x - d.x, c.y - d.y);
}
/** The samples a place on row L has passed, on the row. */
float samplesTo(vec4 L, vec2 d) { return clamp(d.x + floor(d.y / L.w), 0.0, floor(L.z / L.w)); }
/** The interval of row L a place is on, and how far along it, 0-1 (\`sampleSegment\`). */
vec2 intervalAt(vec4 L, vec2 d) {
  float i0 = min(samplesTo(L, d), max(L.y - 2.0, 0.0));
  return vec2(i0, clamp(((d.x - i0) * L.w + d.y) / max(min(L.w, L.z - i0 * L.w), 1e-3), 0.0, 1.0));
}
vec3 sampleAt(int i) {
  ivec2 uv = tc(i, ${texW});
  return vec3(texelFetch(u_samples, uv, 0).xy, texelFetch(u_lane_tex, uv, 0).w);
}
/** The point at a place along a row (L from the line table). */
vec3 lineAt(vec4 L, vec2 d) {
  vec2 at = intervalAt(L, d);
  float f = at.y;
  int si = int(L.x + at.x);
  vec3 p0 = sampleAt(si), p1 = sampleAt(si + 1);
  p1[0] -= ${EARTH_C} * floor((p1[0] - p0[0]) / ${EARTH_C} + 0.5);
  vec3 p = mix(p0, p1, f);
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

/** \`roundEnd\`: along, ahead, side, angle. */
vec4 roundEnd(float past) {
  float angle = clamp((past - ${STRAIGHT_M.toFixed(1)}) / ${RADIUS_M.toFixed(1)}, 0.0, ${Math.PI});
  float ahead = clamp(min(past, ${WAY_M} - past), 0.0, ${STRAIGHT_M.toFixed(1)}) + ${RADIUS_M.toFixed(1)} * sin(angle);
  return vec4(min(0.0, past) - max(0.0, past - ${WAY_M}), ahead, cos(angle), angle);
}

/** The train's place along run 0 of its line now; false if it is not on the track. */
bool trainDist(out vec4 L, out vec2 d, out int line, out float runLen) {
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
  int run = (prof / ${PROFILES_PER_RUN}) % 2;
  L = texelFetch(u_lines, tc(line, ${linesW}), 0);
  if (run == 1 && u_back_base > 0 && line < u_back_base) {
    vec4 B = texelFetch(u_lines, tc(u_back_base + line, ${linesW}), 0);
    if (B.y > 1.5) { L = B; g_own = true; }
  }
  if (L.y < 1.5) return false;
  // Late in a long trip a phase's start and the departure are both large and of opposite sign: added first they give the
  // phase's start on the hour's clock, small and exact.
  float now = u_time - a_lag;
  int lo = int(M.x), hi = int(M.x + M.y) - 1;
  for (int k = 0; k < 18; k++) {
    if (lo >= hi) break;
    int mid = (lo + hi + 1) / 2;
    if (texelFetch(u_phases, tc(mid, ${texW}), 0).x + a_trip.y <= now + ${PHASE_EPS_S}) lo = mid; else hi = mid - 1;
  }
  vec4 p = texelFetch(u_phases, tc(lo, ${texW}), 0);
  float into = now - (p.x + a_trip.y);
  float tt = max(into, 0.0);
  if (p.w < 0.0) tt = min(tt, p.z / -p.w);
  vec2 s = cutM(p.y, L.w);
  s.y += p.z * tt + 0.5 * p.w * tt * tt;
  float over = pastM(s, M.w, L.w);
  bool rounds = texelFetch(u_phases, tc(int(M.x + M.y) - 1, ${texW}), 0).y > M.w;
  if (over > 0.0) {
    s = cutM(M.w, L.w);
    if (rounds) {
      vec4 way = roundEnd(over);
      g_round = way.yzw;
      s.y += way.x;
    }
  } else if (!rounds && pastM(s, 0.0, L.w) < 0.0) s = vec2(0.0);
  if (lo > int(M.x) && lo < int(M.x + M.y) - 1) {
    vec4 p1 = texelFetch(u_phases, tc(lo + 1, ${texW}), 0);
    if (p.z == 0.0 && p.w == 0.0) g_stand = clamp(into / max(p1.x - p.x, 1e-3), 0.0, 1.0);
    // braking into a stand: not there yet, though the stretch ahead may already be the next one
    else if (p.w < 0.0 && p1.z == 0.0 && p1.w == 0.0) g_stand = 0.0;
  }
  d = run == 0 || g_own ? s : fromEnd(s, M.w, L.w);
  return true;
}`;
