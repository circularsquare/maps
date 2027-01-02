// T-6088, T-7055: CPU and GPU train-positioning parity (`trainEval.ts` + `terminalBays.ts` vs `TRAIN_VS` / `PROBE_VS`).
// Run with: npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts
import { rowWays, WAY_ENTRY, WAY_HDR } from "./lineTails";
import { placeRefs, sampleOnStroke, strokeWalk } from "./bandConstants";
import { kAtY } from "./geo";
import { placeAt, placeScale } from "./linePlace";
import { placeRows, placeShader } from "./testPlaces";
import { StrokeBuilder } from "./trackStrokes";
import { arriveS, backBaseOf, lineAt, profileS, TRAIN_EVAL_GLSL, trainCarAt, trainFrame, tripAt } from "./networkEval";
import type { LocalCamera } from "./gl";
import { goneS, roundAt, roundEnd } from "./trainEval";
import { CABLE_ROUND } from "../game/trackSpecs";
import { LAG_DECAY, TrainGuard } from "./trainGuard";
import { LineKind } from "../workers/lineKind";
import { isRailVehicle, setVehicle, trainsDrawn, VEHICLE_SIZE, type NetworkBuffers } from "./networkTypes";
import { packMeta, PHASE_EPS_S, profileOf } from "./profiles";
import { LINES_W, PROBE_VS, TEX_W, TRAIN_VS } from "./rendererShaders";
import { BAY_RUNS_ON, BAY_SLOTS, bayP, endClear, otherRow, profileTimes, TRAIN_ROW_GLSL, trainBounds, trainCentre, trainRowAt } from "./terminalBays";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const near = (a: number, b: number, eps = 1e-6) => Math.abs(a - b) <= eps;

/** Extract a GLSL function body by name from `src` (balanced braces). */
function glslBody(src: string, sig: string): string {
  const at = src.indexOf(sig);
  assert(at >= 0, `missing GLSL signature: ${sig}`);
  const open = src.indexOf("{", at);
  let depth = 0, i = open;
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}" && --depth === 0) break;
  }
  return src.slice(open + 1, i);
}

// 1. Phase-jump tolerance (T-6088): accelerating, braking to s = 100 at t = 50,
// zero stand at s = 180 from t = 50, accelerating away from there
const jumpPhases = new Float32Array([
  0, 0, 0, 0.16,
  25, 50, 4, -0.16,
  50, 180, 0, 0,
  50, 180, 0, 0.5,
]);
const jumpNet = { phases: jumpPhases, meta: packMeta(1, [[0, 0, 4, 100, 1000]]) } as unknown as NetworkBuffers;
assert(profileS(jumpNet, 0, 50) === 180, `at the jump it is on the far side, got ${profileS(jumpNet, 0, 50)}`);
assert(profileS(jumpNet, 0, 50 - PHASE_EPS_S / 2) === 180, `just short of the jump it is on the far side, got ${profileS(jumpNet, 0, 50 - PHASE_EPS_S / 2)}`);
const before = profileS(jumpNet, 0, 49);
assert(before < 100 && before > 99, `a second before the jump it is still braking, short of 100, got ${before}`);

// 2. Source ownership: TRAIN_VS and PROBE_VS each contain TRAIN_EVAL_GLSL and TRAIN_ROW_GLSL once, with no duplicates
const evalGlsl = TRAIN_EVAL_GLSL(TEX_W, LINES_W);
const rowGlsl = TRAIN_ROW_GLSL(TEX_W, LINES_W);
for (const [name, vs] of [["TRAIN_VS", TRAIN_VS], ["PROBE_VS", PROBE_VS]] as const) {
  assert(vs.includes(`<= now + ${PHASE_EPS_S})`), `${name}'s phase search takes the same tolerance`);
  assert(vs.split(evalGlsl).length === 2, `${name} contains TRAIN_EVAL_GLSL once`);
  assert(vs.split(rowGlsl).length === 2, `${name} contains TRAIN_ROW_GLSL once`);
  const rest = vs.replace(evalGlsl, "").replace(rowGlsl, "");
  for (const fn of ["vec3 lineAt(", "bool trainDist(", "void otherRow(", "float bayP(", "float endClear(", "vec2 trainCentre(", "vec3 trainRowAt("]) {
    assert(!rest.includes(fn), `${name} defines no duplicate ${fn}`);
  }
}
assert(TRAIN_VS.includes("d = trainCentre(d, L, g_run, a_bay, cabin ? 0.0 : totalM);"), "TRAIN_VS calls trainCentre");

type Pair = { x: number; y: number };
type Vec4 = { x: number; y: number; z: number; w: number };
const vec2 = (x: number, y = x): Pair => ({ x, y });
const exact = <T,>(v: T) => v;
/** A named value as the GPU holds it. */
const float32 = (v: number | Pair) => (typeof v === "number" ? Math.fround(v) : { x: Math.fround(v.x), y: Math.fround(v.y) });
/** GLSL with each float or pair it names passed through `named`. */
const namedGlsl = (glsl: string) => glsl
  .replace(/\b(float|vec2) (\w+) = ([^;]+);/g, "$1 $2 = named($3);")
  .replace(/(^|\s)(s|tt|d) = ([^;]+);/gm, "$1$2 = named($3);")
  .replace(/\bs\.y \+= ([^;]+);/g, "s.y = named(s.y + $1);");
/** The shader's own functions for a train's place (`cutM` and the rest) as JavaScript. */
function placeFns(named: (v: any) => any) {
  const sigs = ["vec2 cutM(", "float pastM(", "vec2 fromEnd(", "float samplesTo(", "vec2 intervalAt("];
  const names = sigs.map((s) => s.slice(s.indexOf(" ") + 1, -1));
  const src = sigs.map((sig, i) => {
    const at = evalGlsl.indexOf(sig) + sig.length, params = evalGlsl.slice(at, evalGlsl.indexOf(")", at)).replace(/\w+ (\w+)/g, "$1");
    const body = namedGlsl(glslBody(evalGlsl, sig)).replace(/return ([^;]+);/g, "return named($1);")
      .replace(/\b(float|vec2)\s+/g, "let ").replace(/\b(min|max|floor)\(/g, "Math.$1(");
    return `const ${names[i]} = (${params}) => {${body}};`;
  }).join("\n");
  return new Function("named", "vec2", "clamp", `${src}\nreturn { ${names.join(", ")} };`)(
    named, vec2, (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x)),
  ) as {
    cutM(m: number, step: number): Pair; pastM(d: Pair, m: number, step: number): number; fromEnd(d: Pair, len: number, step: number): Pair;
    samplesTo(L: Vec4, d: Pair): number; intervalAt(L: Vec4, d: Pair): Pair;
  };
}
const { cutM, pastM, fromEnd, intervalAt } = placeFns(exact);

// 3. arriveS single-source parity: networkEval.arriveS matches terminalBays.profileTimes.arrive
{
  const pBrake = profileOf(0, 0, 0), pHold = profileOf(0, 1, 0);
  // braking last phase: t=40, s=200, v=12, a=-0.8 -> arrive = 40 + 12 / 0.8 = 55
  // standing last phase: t=72, s=300, v=0, a=0 -> arrive = 72
  const ph = new Float32Array([
    0, 0, 10, 0,
    40, 200, 12, -0.8,
    0, 0, 10, 0,
    72, 300, 0, 0,
  ]);
  const meta = packMeta(1, [[pBrake, 0, 2, 100, 290], [pHold, 2, 2, 120, 300]]);
  const net = { phases: ph, meta } as unknown as NetworkBuffers;
  const times = profileTimes(meta, [0], () => ph);
  assert(near(arriveS(net, pBrake), 55) && near(arriveS(net, pBrake), times.get(pBrake)!.arrive), "arriveS matches profileTimes on braking phase");
  assert(near(arriveS(net, pHold), 72) && near(arriveS(net, pHold), times.get(pHold)!.arrive), "arriveS matches profileTimes on standing phase");
}

// 4. Numeric parity: bayP, endClear, trainCentre (GLSL from TRAIN_ROW_GLSL vs TS in terminalBays.ts)
{
  const toJs = (s: string) => s
    .replace(/\bmax\(/g, "Math.max(")
    .replace(/\bmin\(/g, "Math.min(")
    .replace(/\bfloat\s+/g, "let ");
  const gpuBayP = new Function("v", toJs(glslBody(rowGlsl, "float bayP("))) as (v: number) => number;
  const gpuEndClear = new Function("v", "trainM", toJs(glslBody(rowGlsl, "float endClear("))) as (v: number, m: number) => number;
  const gpuCentre = new Function("d", "L", "gr", "bay", "trainM", "endClear", "pastM", "fromEnd", "vec2", toJs(glslBody(rowGlsl, "vec2 trainCentre("))) as (
    d: Pair, L: Vec4, gr: number, bay: { y: number; w: number }, trainM: number, ec: typeof gpuEndClear, pm: typeof pastM, fe: typeof fromEnd, v: typeof vec2,
  ) => Pair;

  for (const v of [0, 80, 160, -1, -21, -81, -201]) {
    assert(near(gpuBayP(v), bayP(v)), `bayP parity at v=${v}`);
    for (const trainM of [20, 120, 160, 240]) {
      assert(near(gpuEndClear(v, trainM), endClear(v, trainM)), `endClear parity at v=${v}, trainM=${trainM}`);
    }
  }
  for (const [rowLen, pa, pb, trainM] of [
    [500, 100, 100, 160],   // dead ends both sides
    [500, -51, -81, 160],   // through overhangs (50 m and 80 m)
    [500, -121, 80, 160],   // overhang > half train at start, dead end at finish
    [100, 100, 100, 160],   // short run where lo > hi
  ]) {
    for (const gr of [0, 1]) {
      const [lo, hi] = trainBounds(rowLen, gr, pa, pb, trainM);
      for (const d of [-10, 0, 30, 80, 250, 460, 500, 520]) {
        const cpu = trainCentre(d, lo, hi);
        const gpu = pastM(gpuCentre(cutM(d, 50), { x: 0, y: 0, z: rowLen, w: 50 }, gr, { y: pa, w: pb }, trainM, gpuEndClear, pastM, fromEnd, vec2), 0, 50);
        assert(near(gpu, cpu), `trainCentre parity rowLen=${rowLen} gr=${gr} pa=${pa} pb=${pb} d=${d}: gpu=${gpu} cpu=${cpu}`);
      }
    }
  }
}

// 5. Numeric parity: lineAt + bendAt (GLSL from TRAIN_EVAL_GLSL vs TS in trainEval.ts)
{
  const samples = new Float32Array([0, 0, 100, 0, 200, 20, 300, 20]);
  const sampleSide = new Float32Array([2, 2, -2, -2]);
  // segment 0: no bends; segment 1: 1 bend point at bends[0]; segment 2: 3 bend points at bends[1..3]
  const sampleBend = new Float32Array([0, (0 << 5) | 1, (1 << 5) | 3, 0]);
  const bends = new Float32Array([
    5, 10, 0.5,
    2, -4, 0.2,
    6, -8, 0.4,
    3, -3, 0.1,
  ]);
  const lineTable = new Float32Array([0, 4, 300, 100, 0, 0, 0, 0]);
  const net = { samples, sampleSide, sampleBend, bends, lineTable } as unknown as NetworkBuffers;

  const lineBody = glslBody(evalGlsl, "vec3 lineAt(")
    .replace(/texelFetch\(u_bend_at,\s*tc\(([^,]+),\s*\d+\),\s*0\)\.x/g, "bendAtTex($1)")
    .replace(/texelFetch\(u_bends,\s*tc\(([^,]+),\s*\d+\),\s*0\)\.xyz/g, "bendsTex($1)")
    .replace(/\bvec3\(0\.0\)/g, "[0, 0, 0]")
    .replace(/\bp\s*\+=\s*mix\(([^;]+)\);/g, "{ const _m = mix($1); p = [p[0]+_m[0], p[1]+_m[1], p[2]+_m[2]]; }")
    .replace(/\b(float|int|vec2|vec3)\s+/g, "let ")
    .replace(/\bmax\(/g, "Math.max(")
    .replace(/\bmin\(/g, "Math.min(")
    .replace(/\bfloor\(/g, "Math.floor(")
    .replace(/\bint\(/g, "Math.trunc(")
    .replace(/\bfloat\(/g, "(");
  const mix = (a: number[], b: number[], f: number) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  const gpuLineAt = new Function("L", "d", "sampleAt", "bendAtTex", "bendsTex", "intervalAt", "mix", lineBody) as (
    L: Vec4, d: Pair,
    sa: (i: number) => number[], ba: (i: number) => number, bt: (i: number) => number[],
    ia: typeof intervalAt, mx: typeof mix,
  ) => number[];
  const L = { x: 0, y: 4, z: 300, w: 100 };
  const sampleAt = (i: number) => [samples[i * 2], samples[i * 2 + 1], sampleSide[i]];
  const bendAtTex = (i: number) => sampleBend[i];
  const bendsTex = (i: number) => [bends[i * 3], bends[i * 3 + 1], bends[i * 3 + 2]];

  for (const d of [-10, 0, 35, 100, 125, 150, 175, 200, 212.5, 250, 287.5, 300, 340]) {
    const cpu = lineAt(net, 0, d);
    // the same place whether its metres are under a step or run on over several
    for (const pair of [cutM(d, L.w), vec2(0, d)]) {
      const gpu = gpuLineAt(L, pair, sampleAt, bendAtTex, bendsTex, intervalAt, mix);
      assert(near(gpu[0], cpu[0]) && near(gpu[1], cpu[1]) && near(gpu[2], cpu[2]), `lineAt parity at d=${d}: gpu=${gpu} cpu=${cpu}`);
    }
  }
}

// 6. Numeric parity: trainDist (GLSL from TRAIN_EVAL_GLSL vs profileS + trainFrame)
{
  const p0 = profileOf(0, 0, 0), p1 = profileOf(0, 1, 0);
  const meta = packMeta(1, [[p0, 0, 4, 100, 1000], [p1, 0, 4, 100, 1000]]);
  const sharedTable = new Float32Array([0, 5, 1000, 250, 0, 0, 0, 0]);
  const splitTable = new Float32Array([0, 5, 1000, 250, 5, 5, 1000, 250]);

  const distBody = namedGlsl(glslBody(evalGlsl, "bool trainDist("))
    .replace(/texelFetch\(u_meta,\s*tc\(([^,]+),\s*\d+\),\s*0\)/g, "metaTex($1)")
    .replace(/texelFetch\(u_phases,\s*tc\(([^,]+),\s*\d+\),\s*0\)/g, "phaseTex($1)")
    .replace(/texelFetch\(u_lines,\s*tc\(([^,]+),\s*\d+\),\s*0\)/g, "lineTex($1)")
    .replace(/\bconst\s+float\s+/g, "const ")
    .replace(/\b(int|float|bool|vec2|vec4)\s+/g, "let ")
    .replace(/\bint\(/g, "Math.trunc(")
    .replace(/\bfloat\(/g, "(")
    .replace(/\bmax\(/g, "Math.max(")
    .replace(/\bmin\(/g, "Math.min(")
    .replace(/(\w+)\s*\/\s*(\d+)(?=\s*;|\s*\))/g, "Math.trunc($1 / $2)")
    .replace(/return false;/g, "return { ok: false };")
    .replace(/= (\(lo \+ hi \+ 1\) \/ 2);/g, "= Math.trunc($1);")
    .replace(/\b(sin|abs)\(/g, "Math.$1(")
    .replace(/return true;/g, "return { ok: true, L, d, line, runLen, own: g_own, round: g_round };");
  const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
  const gpuRoundEnd = new Function("past", "min", "max", "clamp", "vec4", glslBody(evalGlsl, "vec4 roundEnd(")
    .replace(/\bfloat\s+/g, "let ").replace(/\b(sin|cos)\(/g, "Math.$1("),
  ).bind(null) as (past: number, min: typeof Math.min, max: typeof Math.max, cl: typeof clamp, vec4: (...v: number[]) => number[]) => number[];
  const gpuRound = (past: number) => {
    const [x, y, z, w] = gpuRoundEnd(past, Math.min, Math.max, clamp, (...v) => v);
    return { x, yzw: { x: y, y: z, z: w } };
  };
  const trainDistJs = (named: (v: any) => any) => new Function(
    "roundEnd", "named", "cutM", "pastM", "fromEnd", "vec2", "a_trip", "a_end", "a_lag", "u_time", "u_back_base", "metaTex", "phaseTex", "lineTex", "clamp",
    "let L, d, line, runLen, g_stand = -1, g_own = false, g_round = { x: 0, y: 1, z: 0 };\n" + distBody,
  ).bind(null, gpuRound, named, ...(({ cutM, pastM, fromEnd }) => [cutM, pastM, fromEnd])(placeFns(named)), vec2) as (
    aTrip: { x: number; y: number }, aEnd: number, aLag: number, uTime: number, backBase: number,
    mTex: (i: number) => { x: number; y: number; z: number; w: number },
    pTex: (i: number) => { x: number; y: number; z: number; w: number },
    lTex: (i: number) => { x: number; y: number; z: number; w: number },
    cl: typeof clamp,
  ) => { ok: boolean; L?: Vec4; d?: Pair; line?: number; runLen?: number; own?: boolean; round?: { x: number; y: number; z: number } };

  const gpuTrainDist = trainDistJs(exact);
  const metres = (g: { L?: Vec4; d?: Pair }) => pastM(g.d!, 0, g.L!.w);

  const texels = new Float32Array(meta.buffer);
  const mTex = (i: number) => ({ x: texels[i * 4], y: texels[i * 4 + 1], z: texels[i * 4 + 2], w: texels[i * 4 + 3] });
  const pTex = (i: number) => ({ x: jumpPhases[i * 4], y: jumpPhases[i * 4 + 1], z: jumpPhases[i * 4 + 2], w: jumpPhases[i * 4 + 3] });

  for (const [label, table, backBase] of [["shared", sharedTable, 1], ["own-back", splitTable, 1]] as const) {
    const net = { phases: jumpPhases, meta, lineTable: table } as unknown as NetworkBuffers;
    const lTex = (i: number) => ({ x: table[i * 4], y: table[i * 4 + 1], z: table[i * 4 + 2], w: table[i * 4 + 3] });
    for (const prof of [p0, p1]) {
      for (const tau of [-5, 0, 10, 49, 50 - PHASE_EPS_S / 2, 50, 60, 105]) {
        const g = gpuTrainDist({ x: prof, y: 0 }, -1e9, 0, tau, backBase, mTex, pTex, lTex, clamp);
        if (tau < 0 || tau > 100) {
          assert(!g.ok, `trainDist off-track (${label} prof=${prof} tau=${tau})`);
          continue;
        }
        const s = profileS(net, prof, tau);
        const f = trainFrame(net, prof, s);
        assert(g.ok && near(metres(g), f.d) && (g.own ? backBase : 0) === f.geo, `trainDist parity (${label} prof=${prof} tau=${tau}): gpu=${JSON.stringify(g)} cpu=${JSON.stringify(f)}`);
        assert(g.round!.x === 0 && g.round!.y === 1 && roundAt(net, prof, tau) === null, `a train keeps to its own rail (${label} prof=${prof} tau=${tau})`);
      }
    }
  }

  // five days into a trip, 5,100 km out with as much still ahead, float32 throughout: cruising, braking, standing and off again
  {
    const len = 10_300_456.7, dep = Math.fround(-431_003.3), gpu = trainDistJs(float32);
    const phases = new Float32Array([
      0, 0, 11.8, 0, 432_000.6, 5_100_123.4, 33.3, 0, 432_100.2, 5_103_440.1, 33.3, -0.5,
      432_166.8, 5_104_549, 0, 0, 432_200.4, 5_104_549, 0, 0.5, 432_267, 5_105_658, 33.3, 0,
    ]);
    const m = packMeta(1, [[p0, 0, 6, 900_000, len], [p1, 0, 6, 900_000, len]]), tex = new Float32Array(m.buffer), count = Math.ceil(len / 50) + 1;
    const vec = (t: Float32Array) => (i: number) => ({ x: t[i * 4], y: t[i * 4 + 1], z: t[i * 4 + 2], w: t[i * 4 + 3] });
    // (the case is hard enough: trip time and distance each as one float32 miss it)
    let single = 0;
    for (let time = 1000; time < 1090; time += 1.7) {
      const t = Math.fround(time), tau = Math.fround(t - dep), [at, s, v] = phases.subarray(4);
      single = Math.max(single, Math.abs(Math.fround(s + v * Math.fround(tau - at)) - (s + v * (t - dep - at))));
    }
    assert(single > 0.3, `one float32 each for time and distance is only ${single} m off`);
    for (const table of [new Float32Array([0, count, len, 50, 0, 0, 0, 0]),new Float32Array([0, count, len, 50, count, count, len, 50])]) {
      const net = { phases, meta: m, lineTable: table } as unknown as NetworkBuffers;
      for (const prof of [p0, p1]) for (let time = 1000; time < 1400; time += 1.7) {
        const t = Math.fround(time), g = gpu({ x: prof, y: dep }, -1e9, 0, t, 1, vec(tex), vec(phases), vec(table), clamp);
        const want = trainFrame(net, prof, profileS(net, prof, t - dep)).d;
        assert(g.ok && near(metres(g), want, 0.01), `five days in, profile ${prof} at ${t} s: the shader has it ${metres(g) - want} m off`);
      }
    }
  }

  // 200 m at 5 m/s, then at 1 m/s from 10 m before the end, round, and to 10 m along the other wire: a cabin goes round; a
  // train that stands at its run's very end doesn't
  const { straightM, radiusM } = CABLE_ROUND, way = 2 * straightM + Math.PI * radiusM, end = 200 + way + 10;
  const round = new Float32Array([0, 10, 4.5, 0, 40, 190, 1, 0, 60 + way, end, 0, 0]), stands = new Float32Array([0, 10, 4.75, 0, 40, 200, 0, 0]);
  const at = (phases: Float32Array, tau: number) => {
    const count = phases.length / 4, m = packMeta(1, [[p0, 0, count, 100, 200], [p1, 0, count, 100, 200]]), tex = new Float32Array(m.buffer);
    const net = { phases, meta: m, lineTable: sharedTable } as unknown as NetworkBuffers;
    const vec = (t: Float32Array) => (i: number) => ({ x: t[i * 4], y: t[i * 4 + 1], z: t[i * 4 + 2], w: t[i * 4 + 3] });
    const g = gpuTrainDist({ x: p0, y: 0 }, -1e9, 0, tau, backBaseOf(sharedTable), vec(tex), vec(phases), vec(sharedTable), clamp), s = profileS(net, p0, tau);
    const { ahead, side, angle } = roundAt(net, p0, tau) ?? roundEnd(0);
    assert(g.ok && near(metres(g), s) && near(g.round!.x, ahead) && near(g.round!.y, side) && near(g.round!.z, angle), `going round at ${tau} s: gpu=${JSON.stringify(g)} cpu=${s}, ${ahead}, ${side}, ${angle}`);
    // which stop it is at goes by how far it has got: on to the run's end, never back
    const gone = goneS(net, p0, tau);
    assert(gone >= s && gone >= goneS(net, p0, tau - 1) && (tau < 50 ? gone === s : phases === stands || gone === 200), `${tau} s into its run a train has got ${gone} m, drawn at ${s}`);
    return [s, ahead, side, angle];
  };
  // every row of the way round: on its run, 5 m on, half round, 5 m back, and on its run again
  const turned = 50 + straightM + Math.PI * radiusM;
  for (const [tau, ...want] of [
    [20, 100, 0, 1, 0], [40, 190, 0, 1, 0], [50, 200, 0, 1, 0], [53, 200, 3, 1, 0], [50 + way / 2, 200, 7, 0, Math.PI / 2],
    [turned, 200, 5, -1, Math.PI], [turned + 2, 200, 3, -1, Math.PI], [50 + way + 4, 196, 0, -1, Math.PI], [90, 190, 0, -1, Math.PI],
  ]) {
    const got = at(round, tau);
    assert(got.every((v, i) => near(v, want[i], 1e-5)), `a cabin ${tau} s into its run is at ${got}, not ${want}`);
  }
  for (const tau of [0, 39, 40, 90]) assert(at(stands, tau)[1] === 0, "a train standing at its run's end keeps to its own rail");

  // both ends of a line 200 m long, straight or bent at its platforms: a cabin comes in on run r's wire, goes round and leaves
  // as the next trip of the other run, always on its way and never with a jump
  const K = kAtY(0), STEP_M = 5, count = 41;
  for (const bent of [0, 0.5]) for (const r of [0, 1]) {
    const pts = [[0, 0]];
    for (let i = 1; i < count; i++) {
      const a = i === 1 ? -bent : i === count - 1 ? bent : 0;
      pts.push([pts[i - 1][0] + STEP_M * K * Math.cos(a), pts[i - 1][1] + STEP_M * K * Math.sin(a)]);
    }
    const net = {
      samples: Float64Array.from(pts.flat()), sampleSide: new Float32Array(count).fill(-radiusM), phases: round, vehicles: Float32Array.of(3, 1 / 24, 1, LineKind.Cable),
      meta: packMeta(1, [[p0, 0, 3, 60 + way, 200], [p1, 0, 3, 60 + way, 200]]), lineTable: Float32Array.of(0, count, 200, STEP_M, 0, 0, 0, 0),
    } as unknown as NetworkBuffers;
    const ways = [profileOf(0, r, 0), profileOf(0, 1 - r, 0)], v = r ? -1 : 1;
    const [ex, ey] = pts[r ? 0 : count - 1], [bx, by] = pts[r ? 1 : count - 2], on = [(ex - bx) / STEP_M, (ey - by) / STEP_M];
    const mid = [ex + on[0] * straightM, ey + on[1] * straightM];
    const cabin = (tau: number) => {
      const next = tau > 60 + way, p = tripAt(net, ways[next ? 1 : 0], next ? 60 + way : 0, tau, 1e9)!, car = trainCarAt(net, p, 0), f = next ? -v : v;
      return { x: car.x / K, y: car.y / K, heading: Math.atan2(f * car.dy, f * car.dx), row: car.row };
    };
    // (0.15 m a step: a quarter second at the 0.6 m/s cabins go round at)
    for (let tau = 40; tau < 70 + way; tau += 0.15) {
      const a = cabin(tau), b = cabin(tau + 0.15), where = `at ${tau} s, run ${r}${bent ? ", bent" : ""}`;
      const step = Math.hypot(b.x - a.x, b.y - a.y), turn = Math.abs(Math.atan2(Math.sin(b.heading - a.heading), Math.cos(b.heading - a.heading)));
      // (1 m/s round the end, then off at 4.5 m/s)
      assert(step < (tau + 0.15 < 60 + way ? 0.3 : 1.2) && turn < 0.15, `a cabin jumps ${step} m and turns ${turn} ${where}`);
      if (tau < 50 + straightM || tau > turned) continue;
      const off = [a.x - mid[0] / K, a.y - mid[1] / K], out = (off[0] * on[0] + off[1] * on[1]) / K, d = Math.hypot(off[0], off[1]);
      assert(near(d, radiusM, 0.05) && out > -0.05, `a cabin is ${d} m from the half circle's middle and ${out} m past it ${where}`);
    }
  }

  // docs/track-and-service.md "Trains on a running line": a train whose next trip leaves 34 s before its full turnaround
  // is over is one train, on time and held a second by the guard, in the shader and in `tripAt` (T-8188)
  const run = new Float32Array([0, 0, 10, 0, 90, 900, 10, -0.5]), FULL = 290, LEAVES = FULL - 34, LAST = LEAVES + FULL;
  const ends = new Float32Array([LEAVES, LAST]), trips = new Float32Array([p0, 0, p1, LEAVES]);
  const turns = {
    phases: run, meta: packMeta(1, [[p0, 0, 2, FULL, 1000], [p1, 0, 2, FULL, 1000]]), lineTable: sharedTable, vehicles: Float32Array.of(40, 2, 2, LineKind.Train),
    samples: new Float32Array([0, 0, 250, 0, 500, 0, 750, 0, 1000, 0]),
    pathTable: new Float64Array([0, 1]), pathEntry: new Float64Array([0]), pathFrom: new Float64Array([0]), pathLen: new Float64Array([1000]),
  } as unknown as NetworkBuffers;
  for (const [kind, metres, count, guarded, distant] of [
    [LineKind.Train, 20, 1, true, true],
    [LineKind.Bus, 20, 1, false, true],
    [LineKind.Cable, 20, 1, false, false],
    [LineKind.Ferry, 25, 1, false, true],
    [LineKind.Train, 12, 1, true, true],
    [LineKind.Tram, 40, 2, true, true],
  ] as const) {
    const n = { ...turns, vehicles: new Float32Array(VEHICLE_SIZE) };
    setVehicle(n.vehicles, 0, metres, 1, count, kind);
    const at = tripAt(n, p0, 0, 50)!;
    assert(at.trainM === metres && at.count === count, `kind ${kind}: ${at.count} parts over ${at.trainM} m`);
    assert(isRailVehicle(n, 0) === guarded, `guard eligibility for kind ${kind} at ${metres} m`);
    assert(trainsDrawn(n, 0, false) === distant && trainsDrawn(n, 0, true), `visibility for kind ${kind}`);
  }
  const turnMeta = new Float32Array(turns.meta.buffer), vec4 = (t: Float32Array) => (i: number) => ({ x: t[i * 4], y: t[i * 4 + 1], z: t[i * 4 + 2], w: t[i * 4 + 3] });
  // An unrelated train keeps the guard active even with just one train on A–J–B–J–C.
  const reversals = [["switchback", 1000, 180, false], ["shunt", 200, 10, true]] as const;
  for (const [kind, stub, dwell, following] of reversals) for (const offset of [-50, 50]) {
    const name = `${kind} (stand ${offset} m)`;
    const guard = new TrainGuard(), other = profileOf(1, 0, 0);
    const b = 300 + stub, length = b * 2, arrive = b / 10, leave = arrive + dwell, end = leave + arrive;
    const net = {
      ...turns,
      phases: new Float32Array([
        0, 0, 10, 0, arrive - 10, b - 100, 10, -1, arrive, b + offset, 0, 0,
        leave, b + 50, 0, 1, leave + 10, b + 100, 10, 0, 0, 0, 1, 0,
      ]),
      meta: packMeta(2, [[p0, 0, 5, end, length], [p1, 0, 5, end, length], [other, 5, 1, 1000, 1000]]),
      lineTable: new Float32Array([0, 5, length, length / 4, ...sharedTable, 0, 0, 0, 0]), vehicles: Float32Array.of(40, 2, 2, LineKind.Train, 40, 2, 2, LineKind.Train),
      pathTable: new Int32Array([0, 4, 4, 1]), pathEntry: new Int32Array([0, 2, 3, 4, 6]),
      pathFrom: new Float32Array([0, 300, b, b + stub, 0]), pathLen: new Float32Array([300, stub, stub, 300, 1000]),
      singles: new Float64Array([4, 1, 0, 300, b + stub, 2, 1, 0, 300, b + stub, 2, 1, 1, 0, 1000, 0, 0]),
    };
    guard.setNetwork(net);
    const frame = { epoch: 0, trips: new Float32Array(following ? [p0, 0, p0, 46] : [p0, 0, other, 0]), ends: null, nexts: null, project: null, w: 0, h: 0 };
    const camera = { m: [], globe: [], plane: [], at: [] } as unknown as LocalCamera;
    for (let time = 47; time <= end; time++) {
      guard.draw({ ...frame, time }, camera, 0);
      assert(guard.guardedCount === 2, `${name} needs two active trains at ${time}`);
      assert(guard.lag[0] === 0, `train waited ${guard.lag[0]} s for its own ${name} at ${time}`);
      if (following && time === 80) assert(guard.lag[1] > 0, "following train must wait for the returning train");
    }
    assert(profileS(net, p0, end - guard.lag[0]) === length, `${name} reaches the next stop`);
    // Both approaches to J put the second train on the same inbound track during the turn.
    for (const second of [p0, p1]) {
      // The game jumps to the return offset at arrival. Have a train waiting before that jump.
      const pair = new TrainGuard(), dep = offset > 0 ? arrive - 30 : arrive + dwell / 2 - 25;
      pair.setNetwork(net);
      const trips = new Float32Array([p0, 0, second, dep]);
      let reached = false;
      for (let time = 1; time <= 2 * end; time++) {
        pair.draw({ ...frame, trips, time }, camera, 0);
        assert(pair.lag[0] === 0, `${name} first train blocked at ${time}`);
        const tau = time - dep - pair.lag[1];
        if (time === leave) assert(pair.lag[1] > 0, `${name} second train must wait at J`);
        if (time >= arrive && profileS(net, p0, time) < b + stub) {
          assert(profileS(net, second, tau) < 300, `${name} second train entered at ${time} before the first cleared`);
        }
        if (tau >= end) {
          reached = profileS(net, second, tau) === length;
          break;
        }
      }
      assert(reached, `${name} second train reaches its last stop`);
    }
  }
  for (const heldAt of [NaN, LEAVES - 0.5]) {
    const guard = new TrainGuard();
    guard.setNetwork(turns);
    const frame = { epoch: 0, trips, ends, nexts: new Float32Array([p1, NaN]), bays: new Float32Array([BAY_SLOTS, 80, BAY_SLOTS + 1, 80, BAY_SLOTS + 1, 80, BAY_SLOTS, 80]), project: null, w: 0, h: 0 };
    const camera = { m: [], globe: [], plane: [], at: [] } as unknown as LocalCamera;
    // (not at the second it leaves, when both trips are there within the shader's rounding)
    for (let t = 0.5; t < LAST; t++) {
      // (its next trip still 40 s late from when the train was, before it made that up at a stop)
      if (t === heldAt) guard.lag.set([1 + LAG_DECAY, 40]);
      guard.draw({ ...frame, time: t }, camera, 0);
      if (t === heldAt) assert(near(guard.lag[0], 1) && near(guard.lag[1], 1, 1e-3), `held 1 s, its next trip leaves ${guard.lag[1]} s late`);
      const drawn = [0, 1].filter((i) => {
        const cpu = tripAt(turns, trips[i * 2], trips[i * 2 + 1], t, ends[i], undefined, undefined, 0, guard.lag[i]);
        const gpu = gpuTrainDist({ x: trips[i * 2], y: trips[i * 2 + 1] }, ends[i], guard.lag[i], t, backBaseOf(sharedTable), vec4(turnMeta), vec4(run), vec4(sharedTable), clamp);
        assert(gpu.ok === !!cpu, `trip ${i} at ${t} s: the shader ${gpu.ok ? "draws" : "leaves out"} it, tripAt doesn't agree`);
        return gpu.ok;
      });
      assert(drawn.length === 1, `one train is drawn ${drawn.length} times at ${t} s${heldAt === heldAt ? ", held a second" : ""}`);
    }
  }
  // its next trip already due as this one ends a second late, and held at its start by a train 20 m out on its track:
  // the hold stays (both are drawn for 0.01 s, and the next trip comes first in the list, so its own hold is worked out first)
  {
    const guard = new TrainGuard();
    guard.setNetwork(turns);
    const frame = {
      epoch: 0, trips: new Float32Array([p1, LEAVES, p0, 0, p1, LEAVES - 1]), ends: new Float32Array([LAST, LEAVES, LAST - 1]), nexts: new Float32Array([NaN, p1, NaN]),
      bays: new Float32Array([BAY_SLOTS + 1, 80, BAY_SLOTS, 80, BAY_SLOTS, 80, BAY_SLOTS + 1, 80, BAY_SLOTS + 2, 80, BAY_SLOTS + 2, 80]), project: null, w: 0, h: 0,
    };
    const camera = { m: [], globe: [], plane: [], at: [] } as unknown as LocalCamera;
    const due = LEAVES + 1.005;
    guard.draw({ ...frame, time: due - 0.5 }, camera, 0);
    guard.lag.set([1 + LAG_DECAY / 2, 1 + LAG_DECAY / 2]);
    guard.draw({ ...frame, time: due }, camera, 0);
    assert(guard.lag[0] >= 1.005, `due and held by the train ahead, its delay is lowered to ${guard.lag[0]} s`);
    guard.draw({ ...frame, time: due + 1 }, camera, 0);
    assert(guard.lag[0] > 1.9, `held a second longer, its delay is ${guard.lag[0]} s`);
  }
}

// 7. Numeric parity: otherRow + trainRowAt (walks past both ends, partner platforms, reversed runs gr=0/1, runs-on continuations)
{
  // Compile GLSL otherRow, wayAt, and trainRowAt directly from TRAIN_ROW_GLSL
  const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
  const mix2 = (a: { x: number; y: number }, b: { x: number; y: number }, f: number) => ({ x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f });

  const otherBody = glslBody(rowGlsl, "void otherRow(")
    .replace(/texelFetch\(u_lines,\s*tc\(([^,]+),\s*\d+\),\s*0\)/g, "lineTex($1)")
    .replace(/\bvec4\(0\.0\)/g, "{ x: 0, y: 0, z: 0, w: 0 }");
  const gpuOtherRow = new Function(
    "line", "gr", "bay", "g_own", "u_back_base", "lineTex",
    "let O, rowL, rowO, cs, ce;\n" + otherBody + "\nreturn { O, rowL, rowO, cs, ce };",
  ) as (
    line: number, gr: number, bay: { x: number; y: number; z: number; w: number }, gOwn: boolean, backBase: number,
    lTex: (i: number) => { x: number; y: number; z: number; w: number },
  ) => { O: { x: number; y: number; z: number; w: number }; rowL: number; rowO: number; cs: boolean; ce: boolean };

  const wayBody = glslBody(rowGlsl, "vec2 wayAt(")
    .replace(/texelFetch\(u_tail,\s*tc\(([^,]+),\s*\d+\),\s*0\)\.xy/g, "tailTex($1)")
    .replace(/\b(float|int|vec2)\s+/g, "let ")
    .replace(/\bmax\(/g, "Math.max(")
    .replace(/\bmin\(/g, "Math.min(")
    .replace(/\bfloor\(/g, "Math.floor(")
    .replace(/\bint\(/g, "Math.trunc(")
    .replace(/\bfloat\(/g, "(");
  const gpuWayAt = new Function("first", "count", "span", "into", "tailTex", "clamp", "mix", wayBody) as (
    first: number, count: number, span: number, into: number,
    tTex: (i: number) => { x: number; y: number }, cl: typeof clamp, mx: typeof mix2,
  ) => { x: number; y: number };

  const rowBody = glslBody(rowGlsl, "vec3 trainRowAt(")
    .replace(/texelFetch\(u_tail,\s*tc\(([^,]+),\s*\d+\),\s*0\)\.xy/g, "tailTex($1)")
    .replace(/vec3\(p\.xy \+ (.+), 0\.0\) : p;/, "((_o) => [p[0] + _o.x, p[1] + _o.y, 0])($1) : p;")
    .replace(/\bvec2\(0\.0\)/g, "{ x: 0, y: 0 }")
    .replace(/\b(float|int|vec2|vec3|bool)\s+/g, "let ")
    .replace(/\bmod\(([^,]+),\s*([^)]+)\)/g, "(($1) % ($2))")
    .replace(/\bint\(/g, "Math.trunc(")
    .replace(/return\s+([^;]+);/g, "return { pos: $1, row: rr, d: rd };");
  const gpuTrainRowAt = new Function(
    "L", "rowL", "O", "rowO", "cs", "ce", "line", "run", "gr", "runLen", "bay", "d", "u_tail_rows", "lineAt", "tailTex", "wayAt", "cutM", "pastM", "fromEnd", "vec2",
    "let R, rr, rd;\n" + rowBody,
  ) as (
    L: { x: number; y: number; z: number; w: number }, rowL: number,
    O: { x: number; y: number; z: number; w: number }, rowO: number,
    cs: boolean, ce: boolean, line: number, run: number, gr: number, runLen: number,
    bay: { x: number; y: number; z: number; w: number }, d: Pair, tailRows: number,
    la: (row: Vec4, x: Pair) => number[],
    tTex: (i: number) => { x: number; y: number },
    wa: (first: number, count: number, span: number, into: number) => { x: number; y: number },
    cm: typeof cutM, pm: typeof pastM, fe: typeof fromEnd, v: typeof vec2,
  ) => { pos: number[]; row: number; d: Pair };

  // 7a. otherRow parity (TS otherRow vs GLSL otherRow), including <2 samples on main/back rows
  {
    const tables: [string, Float32Array, number][] = [
      ["two-rows", new Float32Array([0, 2, 100, 100, 2, 2, 100, 100]), 1],
      ["no-back", new Float32Array([0, 2, 100, 100, 0, 0, 0, 0]), 1],
      ["short-main", new Float32Array([0, 1, 100, 100, 1, 2, 100, 100]), 1],
      ["short-back", new Float32Array([0, 2, 100, 100, 2, 1, 100, 100]), 1],
    ];
    const bayCases: [string, number[]][] = [
      ["both-runs-on", [BAY_RUNS_ON, -1e6 - 1, BAY_RUNS_ON, -1e6 - 1]],
      ["start-runs-on", [BAY_RUNS_ON, -1e6 - 1, 2 + BAY_SLOTS, 80]],
      ["end-runs-on", [3 + BAY_SLOTS, -51, BAY_RUNS_ON, -1e6 - 1]],
      ["normal-bays", [2 + BAY_SLOTS, 100, 3 + BAY_SLOTS, -51]],
    ];
    for (const [tName, table, backBase] of tables) {
      const lTex = (i: number) => ({ x: table[i * 4], y: table[i * 4 + 1], z: table[i * 4 + 2], w: table[i * 4 + 3] });
      for (const [bName, bay] of bayCases) {
        const bayVec = { x: bay[0], y: bay[1], z: bay[2], w: bay[3] };
        for (const [gOwn, geo] of [[false, 0], [true, 1]] as const) {
          for (const gr of [0, 1]) {
            const cpu = otherRow(table, backBase, 0, geo, gr, bay, 0);
            const g = gpuOtherRow(0, gr, bayVec, gOwn, backBase, lTex);
            const gpuOther = g.cs || g.ce ? g.rowO : -1;
            assert(gpuOther === cpu, `otherRow parity (${tName} ${bName} gOwn=${gOwn} gr=${gr}): gpu=${gpuOther} cpu=${cpu}`);
          }
        }
      }
    }
  }

  // 7b. trainRowAt parity over partner ways, own/other walks past both ends, gr=0 & gr=1, and runs-on continuations
  // Line 0 (shared row 0, 100 m): ways & walks for BOTH run 0 (gr=0) and run 1 (gr=1, reversed on row 0)
  // Line 1 (no ways/walks, row 1, 100 m) + back row 2 for line 0 (for split-row run 1 gr=0 & runs-on)
  const samplesWorld = new Float64Array([
    0, 0, 50, 0, 100, 0,     // row 0: line 0 main
    200, 0, 300, 0,          // row 1: line 1 main (no ways/walks)
    100, 10, 50, 10, 0, 10,  // row 2: line 0 back slot (when backBase = 2)
    300, 10, 200, 10,        // row 3: line 1 back slot
  ]);
  const sampleSide = new Float32Array([1.5, 1.5, 1.5, 1, 1, -1.5, -1.5, -1.5, -1, -1]);
  const splitRows = new Float32Array([
    0, 3, 100, 50,
    3, 2, 100, 100,
    5, 3, 100, 50,
    8, 2, 100, 100,
  ]);
  const shiftX = -321.5, shiftY = 123.25;
  const samplesLocal = Float32Array.from(samplesWorld, (v, i) => v + (i % 2 ? shiftY : shiftX));
  const run0Ways = [
    { run: 0 as const, end: 0 as const, place: 3, s0: 0, s1: 20, pts: [] },
    { run: 0 as const, end: 1 as const, place: 3, s0: 70, s1: 100, pts: [] },
    { run: 1 as const, end: 0 as const, place: 3, s0: 0, s1: 25, pts: [] },
    { run: 1 as const, end: 1 as const, place: 3, s0: 75, s1: 100, pts: [] },
  ];
  const run0Walks = [
    { run: 0 as const, end: 0 as const, place: 2, s0: -20, s1: 0, pts: [] },
    { run: 0 as const, end: 1 as const, place: 2, s0: 100, s1: 120, pts: [] },
    { run: 0 as const, end: 0 as const, place: 3, s0: -20, s1: 0, pts: [] },
    { run: 0 as const, end: 1 as const, place: 3, s0: 100, s1: 120, pts: [] },
    { run: 1 as const, end: 0 as const, place: 2, s0: -20, s1: 0, pts: [] },
    { run: 1 as const, end: 1 as const, place: 2, s0: 100, s1: 120, pts: [] },
    { run: 1 as const, end: 0 as const, place: 3, s0: -20, s1: 0, pts: [] },
    { run: 1 as const, end: 1 as const, place: 3, s0: 100, s1: 120, pts: [] },
  ];
  // Shared-row fixture (backSlot = -1): run 1 is reversed along row 0 (gr = 1)
  const ptsShared = [
    // ways: r0 e0, r0 e1, r1 e0 (at x=100..75), r1 e1 (at x=25..0)
    new Float64Array([0, 4, 10, 4, 20, 4]),
    new Float64Array([70, 4, 85, 4, 100, 4]),
    new Float64Array([100, -4, 87.5, -4, 75, -4]),
    new Float64Array([25, -4, 12.5, -4, 0, -4]),
    // walks: r0 own e0/e1, r0 other e0/e1, r1 own e0/e1, r1 other e0/e1
    new Float64Array([-20, -2, -10, -1, 0, 0]),
    new Float64Array([100, 0, 110, -1, 120, -2]),
    new Float64Array([-20, 6, -10, 5, 0, 4]),
    new Float64Array([100, 4, 110, 5, 120, 6]),
    new Float64Array([120, 2, 110, 1, 100, 0]),
    new Float64Array([0, 0, -10, 1, -20, 2]),
    new Float64Array([120, -6, 110, -5, 100, -4]),
    new Float64Array([0, -4, -10, -5, -20, -6]),
  ];
  const tailShared = new Float32Array((2 * WAY_HDR + 12 * WAY_ENTRY + 36) * 2);
  const sharedRows = splitRows.slice();
  sharedRows.fill(0, 8);
  rowWays(tailShared, 0, -1, sharedRows, samplesWorld, [40, 35], run0Ways, run0Walks, ptsShared, 2 * WAY_HDR);

  // Split-row fixture (backSlot = 2): run 1 runs forward on row 2 (gr = 0)
  const ptsSplit = [
    ...ptsShared.slice(0, 2),
    new Float64Array([100, 14, 87.5, 14, 75, 14]),
    new Float64Array([25, 14, 12.5, 14, 0, 14]),
    ...ptsShared.slice(4, 8),
    new Float64Array([120, 8, 110, 9, 100, 10]),
    new Float64Array([0, 10, -10, 9, -20, 8]),
    new Float64Array([120, 16, 110, 15, 100, 14]),
    new Float64Array([0, 14, -10, 15, -20, 16]),
  ];
  const tailSplit = new Float32Array((2 * WAY_HDR + 12 * WAY_ENTRY + 36) * 2);
  rowWays(tailSplit, 0, 2, splitRows, samplesWorld, [40, 35], run0Ways, run0Walks, ptsSplit, 2 * WAY_HDR);

  const rowByFirst = new Map<number, number>([[0, 0], [3, 1], [5, 2], [8, 3]]);
  const bayConfigs: [string, number[]][] = [
    ["own", [2 + BAY_SLOTS, -21, 2 + BAY_SLOTS, -21]],
    ["other", [3 + BAY_SLOTS, -21, 3 + BAY_SLOTS, -21]],
    ["own-other", [2 + BAY_SLOTS, -21, 3 + BAY_SLOTS, -21]],
    ["other-own", [3 + BAY_SLOTS, -21, 2 + BAY_SLOTS, -21]],
    ["runs-on", [BAY_RUNS_ON, -1e6 - 1, BAY_RUNS_ON, -1e6 - 1]],
  ];
  const sampleDs = [-35, -15, -0.5, 0, 10, 20, 50, 80, 99.5, 100, 115, 135];

  for (const [mode, tail, lineTable, cases] of [
    ["shared", tailShared, sharedRows, [
      { line: 0, run: 0, rowL: 0, gr: 0, gOwn: false },
      { line: 0, run: 1, rowL: 0, gr: 1, gOwn: false },
      { line: 1, run: 0, rowL: 1, gr: 0, gOwn: false },
      { line: 1, run: 1, rowL: 1, gr: 1, gOwn: false },
    ]],
    ["split", tailSplit, splitRows, [
      { line: 0, run: 0, rowL: 0, gr: 0, gOwn: false },
      { line: 0, run: 1, rowL: 2, gr: 0, gOwn: true },
    ]],
  ] as const) {
    const backBase = backBaseOf(lineTable);
    const lTex = (i: number) => ({ x: lineTable[i * 4], y: lineTable[i * 4 + 1], z: lineTable[i * 4 + 2], w: lineTable[i * 4 + 3] });
    const net = { samples: samplesLocal, sampleSide, lineTable, lineTail: tail } as unknown as NetworkBuffers;
    const evalRow = (r: number, x: number) => lineAt(net, r, x);
    const evalRowVec = (row: Vec4, x: Pair) => evalRow(rowByFirst.get(row.x)!, pastM(x, 0, row.w));
    const tailTex = (i: number) => ({ x: tail[i * 2], y: tail[i * 2 + 1] });
    const wayAtBound = (first: number, count: number, span: number, into: number) => gpuWayAt(first, count, span, into, tailTex, clamp, mix2);

    for (const c of cases) {
      for (const [bName, bay] of bayConfigs) {
        const bayVec = { x: bay[0], y: bay[1], z: bay[2], w: bay[3] };
        const cpuOther = otherRow(lineTable, backBase, c.line, c.rowL, c.gr, bay, 0);
        const o = gpuOtherRow(c.line, c.gr, bayVec, c.gOwn, backBase, lTex);
        assert((o.cs || o.ce ? o.rowO : -1) === cpuOther, `otherRow mismatch (${mode} line=${c.line} run=${c.run} gr=${c.gr} ${bName})`);
        for (const d of sampleDs) {
          const cpu = trainRowAt(lineTable, tail, c.line, c.run, c.rowL, c.gr, 100, cpuOther, bay, 0, d, evalRow);
          const gpu = gpuTrainRowAt(lTex(c.rowL), c.rowL, o.O, o.rowO, o.cs, o.ce, c.line, c.run, c.gr, 100, bayVec, cutM(d, lineTable[c.rowL * 4 + 3]), 2, evalRowVec, tailTex, wayAtBound, cutM, pastM, fromEnd, vec2);
          assert(
            gpu.row === cpu.row && near(pastM(gpu.d, 0, lineTable[gpu.row * 4 + 3]), cpu.d) && near(gpu.pos[0], cpu.pos[0], 1e-4) && near(gpu.pos[1], cpu.pos[1], 1e-4) && near(gpu.pos[2], cpu.pos[2], 1e-4),
            `trainRowAt parity (${mode} line=${c.line} run=${c.run} gr=${c.gr} ${bName} d=${d}): gpu=${JSON.stringify(gpu)} cpu=${JSON.stringify(cpu)}`,
          );
        }
      }
    }
  }
}

// 8. A line's stored places: its trains are on its stroke as drawn, and the shader puts them where `tripAt` does
{
  const K = kAtY(0), STEP_M = 25, scale = placeScale(14.6, 1), width = 9;
  const profiles = [profileOf(0, 0, 0), profileOf(0, 1, 0)];
  /** A line along `track` (local units, STEP_M apart), its rail `side` m left of run 0, its stroke along `stroke`, each point's place by `place` */
  const build = (track: number[][], stroke: number[][], side: number, place: (i: number) => [number, number, number], reverse = false) => {
    const count = track.length, len = (count - 1) * STEP_M;
    const rows = placeRows(count, place);
    const builder = new StrokeBuilder(true);
    builder.add(stroke.flatMap(([x, y]) => [x, y, 0]), 0, 0, 0, reverse, 0, 0, 0, undefined, undefined, rows);
    const lines = builder.build(), samples = Float32Array.from(track.flat());
    const sampleBand = new Float32Array(count), sampleCurve = new Float32Array(count * 2), walk = strokeWalk(), span = { first: 0, end: lines.count, from: 0, to: 1, rev: reverse };
    for (let i = 0; i < count; i++) sampleOnStroke(lines, walk, span, i / (count - 1), false, track[i][0], track[i][1], STEP_M, sampleBand, sampleCurve, i);
    const meta = packMeta(1, profiles.map((p) => [p, 0, 1, len, len] as const));
    const n = {
      vehicles: Float32Array.of(160, 8, 8, LineKind.Train),
      samples, sampleSide: new Float32Array(count).fill(side), sampleBand, sampleCurve, lines, meta,
      lineTable: Float32Array.of(0, count, len, STEP_M, 0, 0, 0, 0), phases: Float32Array.of(0, 0, 1, 0),
    } as unknown as NetworkBuffers;
    const look = { table: lines.places!, scale, closed: 1, width };
    /** the stroke's ends as drawn */
    const drawn = stroke.map(([x, y], i) => {
      const [mx, my] = placeAt(rows, i, scale);
      return [x + mx * width, y + my * width];
    });
    return { n, look, len, drawn };
  };
  const distM = (x: number, y: number, line: number[][]) => {
    let best = Infinity;
    for (let i = 0; i + 1 < line.length; i++) {
      const [ax, ay] = line[i], dx = line[i + 1][0] - ax, dy = line[i + 1][1] - ay;
      const u = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
      best = Math.min(best, Math.hypot(ax + u * dx - x, ay + u * dy - y));
    }
    return best / K;
  };

  // The train shader's own `placeSample` and `shiftAt`, over what the renderer uploads for them (`placeRefs`)
  const shaderAt = ({ n, look, len }: ReturnType<typeof build>, gr: number, s: number) => {
    const count = n.lineTable[1], refs = new Float32Array(count * 4), px = 3, glsl = placeShader(look.table);
    for (let i = 0; i < count; i++) if (n.sampleCurve![2 * i]) placeRefs(refs, i * 4, n.lines.band!, look.table, Math.abs(n.sampleCurve![2 * i]) - 1, n.sampleCurve![2 * i + 1]);
    const mix = (a: number | number[], b: number | number[], t: number): any => Array.isArray(a) ? a.map((v, k) => v + ((b as number[])[k] - v) * t) : a + ((b as number) - a) * t;
    const sample = new Function("i", "texelFetch", "tc", "u_curve", "placeBetween", "u_place_scale", glslBody(TRAIN_VS, "vec3 placeSample(")) as
      (i: number, fetch: (table: Float32Array, i: number) => object, tc: (i: number) => number, curve: Float32Array, between: typeof glsl.placeBetween, z: number) => number[];
    const placeSample = (i: number) => sample(i, (table, k) => ({ xyz: { x: table[k * 4], y: table[k * 4 + 1], z: table[k * 4 + 2] } }), (k) => k, refs, glsl.placeBetween, scale);
    const shiftAt = new Function("lb", "share", "side", "pxm", "g_run", "mix", "u_place_closed", "g_round", glslBody(TRAIN_VS, "float shiftAt(")) as
      (lb: { y: number }, share: number, side: number, pxm: number, run: number, m: typeof mix, closed: number, round: { y: number }) => number;
    const d = gr ? len - s : s;
    const [p, b, f] = [d, d - 5, d + 5].map((x) => {
      const [X, Y, side] = lineAt(n, 0, x), at = Math.max(0, Math.min(len, x)) / STEP_M, i = Math.min(Math.floor(at), count - 2);
      const [mx, my, share] = mix(placeSample(i), placeSample(i + 1), at - i);
      const m = mix(n.sampleBand![i], n.sampleBand![i + 1], at - i);
      return { x: X, y: Y, move: { x: mx, y: my }, shift: shiftAt({ y: m }, share, side, kAtY(Y) * px, gr, mix, look.closed, { y: 1 }) };
    });
    // main's steps with a camera looking straight down: x right, y up
    const chord = { x: f.x - b.x, y: f.y - b.y }, l = Math.hypot(chord.x, chord.y), dir = [chord.x / l, -chord.y / l], nrm = [-dir[1], dir[0]];
    const moved = (q: typeof p) => dir.map((v, c) => glsl.placeOffset(q.move, chord, v, nrm[c], width * px));
    const [mp, mb, mf] = [p, b, f].map(moved);
    const bs = [b.x * px, -b.y * px].map((v, c) => v + mb[c] + nrm[c] * b.shift), fs = [f.x * px, -f.y * px].map((v, c) => v + mf[c] + nrm[c] * f.shift);
    const sd = [fs[0] - bs[0], fs[1] - bs[1]], sl = Math.hypot(sd[0], sd[1]);
    return [p.x + (mp[0] - sd[1] / sl * p.shift) / px, -(-p.y * px + mp[1] + sd[0] / sl * p.shift) / px];
  };

  const straight = Array.from({ length: 13 }, (_, i) => [i * STEP_M * K, 0]);
  const turn = (2 * Math.PI) / 24, R = (STEP_M * K) / (2 * Math.sin(turn / 2));
  const ring = (r: number) => Array.from({ length: 25 }, (_, i) => [r * Math.cos(i * turn), r * Math.sin(i * turn)]);
  const wave = (share: number) => (i: number): [number, number, number] => [0.4 * Math.sin(i / 3), 0.8 - 0.05 * i, share];
  const loop = (share: number) => (i: number): [number, number, number] => [0.5 * Math.sin(i * turn), 0.3 * Math.cos(i * turn), share];
  const cases = [
    // a single track, its stroke drawn 3 m left of the row its trains run on
    ["single", build(straight, straight.map(([x, y]) => [x, y - 3 * K]), 3, wave(1)), 1],
    ["single, stroke against it", build(straight, straight.map(([x, y]) => [x, y - 3 * K]), 3, wave(1), true), 1],
    // a double as one stroke down its middle, each run's rail 2 m right of its travel
    ["double in a slot", build(straight, straight, -2, wave(1)), 1],
    ["double at full width", build(straight, straight, -2, wave(0)), 0],
    ["loop", build(ring(R), ring(R - 3 * K), 0, loop(1)), 1],
  ] as const;
  for (const [name, c, share] of cases) for (const gr of [0, 1]) for (let s = 10; s < c.len - 10; s += 7) {
    const at = tripAt(c.n, profiles[gr], 0, s, -Infinity, c.look)!, what = `${name}, run ${gr}, ${s} m`;
    assert(at && at.gr === gr, what);
    const off = distM(at.x, at.y, c.drawn);
    // (at full width a train keeps to its own rail, 2 m beside the stroke)
    assert(Math.abs(off - (share ? 0 : 2)) < 0.25, `${what}: ${off} m from its stroke as drawn`);
    const [x, y] = shaderAt(c, gr, s);
    assert(Math.hypot(at.x - x, at.y - y) < 1e-3, `${what}: the shader draws it at ${x}, ${y}, tripAt says ${at.x}, ${at.y}`);
    if (!share) {
      const own = tripAt(c.n, profiles[gr], 0, s)!, bare = lineAt(c.n, 0, at.gr ? c.len - s : s);
      assert((own.y - bare[1]) * (gr ? -1 : 1) > 1.9 * K, `${what}: its rail is on its own side`);
    }
  }
}

// 9. docs/ui-map.md "Taking single track in turn" and "Never through the train ahead": no two trains wait for each other on
// single track, and a late train's turn partway keeps a minute
{
  /** A train's path (edge * 2 + direction) and stops: metres along it, seconds standing there, and metres on that it leaves from (a turn) */
  type Trip = { dep: number; path: number[]; stops: [at: number, stand: number, jump?: number][] };
  /** `NetworkBuffers.singles` where each of `singles` is a stretch of its own */
  const passesOf = (edges: number[], singles: number[], paths: number[][]) => new Float64Array([paths.length * 2, ...paths.flatMap((path) => {
    const out: number[] = [];
    let s = 0;
    path.forEach((e, k) => {
      const from = s, at = out.length - 4;
      s += edges[e >> 1];
      if (k && path[k - 1] === (e ^ 1) && out[at] === e >> 1) { out[at + 2] = s; out[at + 3] = 2; }
      else if (singles.includes(e >> 1)) out.push(e >> 1, from, s, e & 1);
    });
    return [out.length / 4, ...out, 0];
  })]);
  const lay = (edges: number[], singles: number[], trains: Trip[], trainM = 40) => {
    const phases: number[] = [], rows: [number, number, number, number, number][] = [], table: number[] = [], entry: number[] = [], from: number[] = [], len: number[] = [];
    trains.forEach(({ path, stops }, k) => {
      const first = phases.length / 4;
      let t = 0, s = 0;
      table.push(entry.length, path.length);
      for (const e of path) { entry.push(e); from.push(s); len.push(edges[e >> 1]); s += edges[e >> 1]; }
      for (let j = 0; j + 1 < stops.length; j++) {
        const [at, stand, jump = 0] = stops[j], a = at + jump, b = stops[j + 1][0], brakes = t + stand + (b - a) / 10;
        if (stand) phases.push(t, a, 0, 0);
        phases.push(t + stand, a, 0, 1, t + stand + 10, a + 50, 10, 0, brakes, b - 50, 10, -1);
        t = brakes + 10;
      }
      rows.push([profileOf(k, 0, 0), first, phases.length / 4 - first, t, s]);
    });
    const lineTable = new Float32Array(rows.length * 8);
    rows.forEach((r, k) => lineTable.set([k * 5, 5, r[4], r[4] / 4], k * 4));
    const net = {
      samples: new Float32Array(rows.length * 10), phases: new Float32Array(phases), meta: packMeta(rows.length, rows), lineTable,
      vehicles: Float32Array.from(rows.flatMap(() => [trainM, 2, 2, LineKind.Train])),
      pathTable: new Int32Array(table), pathEntry: new Int32Array(entry), pathFrom: new Float32Array(from), pathLen: new Float32Array(len),
      singles: passesOf(edges, singles, trains.map((x) => x.path)),
    } as unknown as NetworkBuffers;
    return { net, trips: new Float32Array(rows.flatMap((r, k) => [r[0], trains[k].dep])), lasts: rows.map((r) => r[3]) };
  };
  const camera = { m: [], globe: [], plane: [], at: [] } as unknown as LocalCamera;
  const frame = (trips: Float32Array, time: number, bays?: Float32Array) => ({ epoch: 0, trips, ends: null, nexts: null, bays, project: null, w: 0, h: 0, time });
  /** When each train leaves its first stop and reaches its last, its longest delay, and every train's place each frame; `edit`
   * is the world from its time on */
  const play = ({ net, trips, lasts }: ReturnType<typeof lay>, dt: number, bays?: Float32Array, edit?: { at: number; to: ReturnType<typeof lay> }) => {
    const guard = new TrainGuard();
    guard.setNetwork(net);
    const left = lasts.map(() => Infinity), reached = left.slice(), late = lasts.map(() => 0), places: number[][] = lasts.map(() => []);
    for (let time = dt; time < 2500 && reached.includes(Infinity); time += dt) {
      const now = edit && time >= edit.at ? edit.to : { net, lasts };
      guard.setNetwork(now.net);
      guard.draw(frame(trips, time, bays), camera, 0);
      now.lasts.forEach((last, i) => {
        const tau = time - trips[i * 2 + 1] - guard.lag[i], s = profileS(now.net, trips[i * 2], tau);
        late[i] = Math.max(late[i], guard.lag[i]);
        if (s > 1) left[i] = Math.min(left[i], time);
        if (tau >= last) reached[i] = Math.min(reached[i], time);
        places[i].push(s);
      });
    }
    return { left, reached, late, places };
  };
  const turning = (dep: number, path: number[]): Trip => ({ dep, path, stops: [[0, 0], [1250, 180, 100], [2600, 0]] });
  const through = (dep: number, path: number[], m: number): Trip => ({ dep, path, stops: [[0, 0], [m, 0]] });
  // a switchback A-J-B-J-C, all single: A-J is edge 0, J-B 1, J-C 2
  const arms = [300, 1000, 300], ac = [0, 2, 3, 4], ca = [5, 2, 3, 1];
  // an edit that only makes a piece before the stretch longer: the guard patched by it is the one made whole from the network
  {
    const world = (m: number) => lay([m, 1000], [1], [through(0, [0, 2], m + 1000), through(20, [3, 1], m + 1000)]).net;
    const guard = new TrainGuard(), paths = { edges: [0], nodes: [], lines: [], paths: [0, 1], phases: [] };
    guard.setNetwork({ ...world(500), serial: 1 });
    guard.setNetwork({ ...world(700), serial: 2, patch: { base: 1 } } as unknown as NetworkBuffers, paths);
    assert(guard.lastPatched && guard.checkWhole() === null, `patched ${guard.lastPatched}, differs in: ${guard.checkWhole()}`);
  }
  // (with short frames a train let go takes several to move off)
  for (const dt of [1, 0.25]) {
    for (const [name, w, first, second] of [
      ["a switchback", lay(arms, [0, 1, 2], [turning(0, ac), turning(20, ca)]), 0, 1],
      // 60 m of double track between the stub and A's arm (edge 3), and trains 80 m long
      ["a loop shorter than the train", lay([240, 1000, 300, 60], [0, 1, 2], [turning(20, [0, 6, 2, 3, 4]), turning(0, [5, 2, 3, 7, 1])], 80), 1, 0],
      // one on the stem for a branch, one on that branch for the stem
      ["a stem and two branches", lay([1000, 1000, 1000], [0, 1, 2], [through(0, [0, 2], 2000), through(10, [3, 1], 2000)]), 0, 1],
    ] as const) {
      const { left, reached, late } = play(w, dt);
      assert(reached.every(Number.isFinite), `${name}: both trains arrive, not at ${reached}`);
      assert(late[first] === 0 && late[second] <= w.lasts[first], `${name}: delays of ${late} s`);
      assert(left[second] >= reached[first], `${name}: the second train enters at ${left[second]} s, the first is off at ${reached[first]} s`);
    }
    // A-J-C against C-J-B (edges 0 A-J, 1 J-C, 2 J-B): the one from C never needs A-J, but the other waits at A until it is
    // off J-C all the same. Waiting inside, at J, is what traps trains: on Connor's Boston save one on the shared track and
    // one off a branch of it met head on that way
    {
      const { late, reached } = play(lay([1000, 1000, 1000], [0, 1, 2], [{ dep: 10, path: [0, 2], stops: [[0, 0], [1000, 20], [2000, 0]] }, through(0, [3, 4], 2000)]), dt);
      assert(reached.every(Number.isFinite) && late[1] === 0 && late[0] < 120, `a branch the other doesn't need: delays of ${late} s`);
    }
    // three from C two minutes apart, one from A due after the first
    {
      const { left, reached } = play(lay(arms, [0, 1, 2], [turning(0, ca), turning(30, ac), turning(120, ca), turning(240, ca)]), dt);
      assert(reached.every(Number.isFinite) && left[1] < left[2] && left[1] < left[3], `against a stream the trains leave at ${left} s`);
    }
    // trains waiting at both ends of one stretch go in the order they were due
    {
      const { left, reached } = play(lay([1000], [0], [through(0, [0], 1000), through(20, [1], 1000), through(40, [0], 1000), through(50, [1], 1000)]), dt);
      assert(reached.every(Number.isFinite) && left.every((x, i) => i === 0 || x > left[i - 1]), `over one stretch the trains leave at ${left} s`);
    }
    // an edit while the second train waits: it keeps its turn, unless it goes onto the stretch from the other end now
    for (const [name, path, third, keeps] of [["another line's edit", [1], through(60, [0], 1000), true], ["a new way onto the stretch", [0], through(40, [1], 1000), false]] as const) {
      const world = (second: readonly number[], last: number) => lay([1000], [0], [through(0, [0], 1000), through(20, [...second], 1000), { ...third, stops: [[0, 0], [last, 0]] }]);
      const { left, reached } = play(world([1], 1000), dt, undefined, { at: 70, to: world(path, 990) });
      assert(reached.every(Number.isFinite) && left[1] < left[2] === keeps, `${name}: the trains leave at ${left} s`);
    }
    // one that waits to go over the stretch a second time, round a loop (edge 1), keeps its turn by that pass alone
    for (const [pass, keeps] of [[0, true], [1, false]] as const) {
      const w = lay([1000, 1000], [0], [through(0, [0], 1000), { dep: -210, path: [0, 2, 1], stops: [[0, 0], [2000, 20], [3000, 0]] }, through(60, [0], 1000)]), singles = w.net.singles!.slice();
      // (rows, then train 0's one pass and its empty way back, then how many train 1 has)
      singles[8 + pass * 4 + 1] += 10;
      const { left, places } = play(w, dt, undefined, { at: 70, to: { ...w, net: { ...w.net, singles } } }), back = (places[1].findIndex((s) => s > 2001) + 1) * dt;
      assert(back > 0 && back < left[2] === keeps, `pass ${pass} moved: it goes back at ${back} s, the third train at ${left[2]} s`);
    }
    // C has one platform: the train standing there lets in the one it waits for, and not another (on double track, edge 3)
    {
      const P = BAY_SLOTS, { left, reached, late, places } = play(lay([...arms, 1000], [0, 1, 2], [turning(0, ac), turning(20, ca), through(200, [6], 1000)]), dt,
        new Float32Array([-1, 0, P, 80, P, 80, -1, 0, -1, 0, P, 80]));
      assert(reached.every(Number.isFinite) && late[0] === 0 && left[1] >= reached[0], `one platform: trains arrive at ${reached} s, ${late} s late`);
      const over = places[2].findIndex((s, k) => s + 20 > 1000 - 80 && places[1][k] < 1);
      assert(over < 0, `one platform: a third train is at ${places[2][over]} m while another stands there`);
    }
    // the one let in stays behind a train queued for the platform on its own track (edge 1, from edge 2)
    {
      const P = BAY_SLOTS, { places } = play(lay([1000, 280, 1000], [0], [through(0, [0, 2], 1280), through(-6, [4, 2], 1280), { dep: 10, path: [3, 1], stops: [[0, 20], [1280, 0]] }]), dt,
        new Float32Array([-1, 0, P, 80, -1, 0, P, 80, P, 80, -1, 0]));
      const gap = Math.min(...places[0].map((s, k) => (s > 1000 && places[1][k] < 1279 ? places[1][k] - s : Infinity)));
      assert(gap > 69, `one platform: the train let in comes within ${gap} m of the one queued ahead of it`);
    }
    // a train dropped while the one off its stretch (onto edge 2) has its 5 s keeps no other out
    {
      const w = lay([1000, 1000, 1000], [0, 1, 2], [through(-108, [1, 4], 2000),through(-1198.5, [0, 2], 2000), through(-1198.4, [3, 1], 2000)]), guard = new TrainGuard();
      guard.setNetwork(w.net);
      guard.draw(frame(w.trips, 1), camera, 0);
      guard.lag.set([0, 1200.2, 1200.2]);
      guard.draw(frame(w.trips, 2), camera, 0);
      assert(guard.droppedCount === 1 && guard.lag[2] < 1201, `past the limit ${guard.droppedCount} trains are dropped, delays of ${guard.lag} s`);
    }
    // a train dropped as it asks for the next stretch (edge 2, with 30 m of double before it) gives up the one it is on too
    {
      const w = lay([1000, 30, 1000], [0, 2], [through(-1303.2, [0, 2, 4], 2030), through(-48, [5, 3, 1], 2030), through(1.5, [1], 1000)]), guard = new TrainGuard();
      guard.setNetwork(w.net);
      guard.draw(frame(w.trips, 1), camera, 0);
      guard.lag[0] = 1200.2;
      (guard as unknown as { prevS: Float64Array }).prevS[0] = 985;
      guard.draw(frame(w.trips, 2), camera, 0);
      assert(guard.droppedCount === 1 && guard.lag[2] === 0, `${guard.droppedCount} dropped on its way to the next stretch, delays of ${guard.lag} s`);
    }
    // a train let onto A-J about five minutes late, once the one standing on it is off, then a stand on double track (edge 1)
    for (const [name, stand, jump, path, least, most] of [
      ["a turn partway", 180, 100, [0, 2, 3, 4], 60, 62],
      ["a shunt", 10, 100, [0, 2, 3, 4], 5, 10],
      ["a stop", 120, 0, [0, 2, 4], 0, 2],
    ] as const) {
      const on = 1600 + jump;
      const { late, places } = play(lay([1000, 700, 1000], [0], [
        { dep: 0, path: [1], stops: [[0, 0], [500, 240], [1000, 0]] }, { dep: 5, path: [...path], stops: [[0, 0], [1600, stand, jump], [2200, 0]] },
      ]), dt);
      const at = places[1].findIndex((s) => s >= on), off = places[1].findIndex((s) => s > on), stood = (off - at) * dt;
      assert(late[1] > 300 && stood >= least && stood <= most, `${name} of ${stand} s, ${late[1]} s late: it stands ${stood} s`);
    }
  }
}

console.log("networkEval.test: ok");
