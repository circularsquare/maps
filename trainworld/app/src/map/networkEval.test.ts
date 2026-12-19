// T-6088: a trip time at a phase's start, as the shader's float32 arithmetic lands near it, is in that phase. A train the
// guard holds at a turn's jump (braking to one side, its zero stand on the other from the same instant) is then drawn on
// the far side every frame, not flipping between the two.
// Run with: npx vite-node src/map/networkEval.test.ts
import { profileS } from "./networkEval";
import type { NetworkBuffers } from "./networkTypes";
import { PHASE_EPS_S } from "./profiles";
import { PROBE_VS, TEX_W, TRAIN_VS } from "./rendererShaders";
import { TRAIN_ROW_GLSL } from "./terminalBays";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// one profile, laid out as logoNetwork.ts `runPhases` (t, s, v, a per phase): accelerating, braking to s = 100 at t = 50,
// a zero stand at s = 180 from t = 50 (the far side of a turn), accelerating away from there
const phases = new Float32Array([
  0, 0, 0, 0.16,
  25, 50, 4, -0.16,
  50, 180, 0, 0,
  50, 180, 0, 0.5,
]);
const n = { phases, meta: new Float32Array([0, 4, 100, 1000]) } as unknown as NetworkBuffers;

assert(profileS(n, 0, 50) === 180, `at the jump it is on the far side, got ${profileS(n, 0, 50)}`);
assert(profileS(n, 0, 50 - PHASE_EPS_S / 2) === 180, `just short of the jump it is on the far side, got ${profileS(n, 0, 50 - PHASE_EPS_S / 2)}`);
const before = profileS(n, 0, 49);
assert(before < 100 && before > 99, `a second before the jump it is still braking, short of 100, got ${before}`);

const rowGlsl = TRAIN_ROW_GLSL(TEX_W);
for (const [name, vs] of [["TRAIN_VS", TRAIN_VS], ["PROBE_VS", PROBE_VS]] as const) {
  assert(vs.includes(`<= tau + ${PHASE_EPS_S})`), `${name}'s phase search takes the same tolerance`);
  assert(vs.split(rowGlsl).length === 2, `${name} contains TRAIN_ROW_GLSL once`);
  const rest = vs.replace(rowGlsl, "");
  assert(!/\b(endClear|bayP)\s*\(/.test(rest) || !rest.includes("float endClear(") && !rest.includes("float bayP("), `${name} defines no other endClear or bayP`);
}

console.log("networkEval.test: ok");
