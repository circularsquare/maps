// T-7054: parity check between TS `defaultWayFor` and Rust `compile::default_way` (via WASM `default_track_way`).
// Checks docs/track-and-service.md "Track settings" (default multi-track bundle directions).
// Run with: npm run test:ts --prefix trainworld/app src/game/trackShare.test.ts
import init, { default_track_way } from "../wasm/track/sim";
import { defaultWayFor } from "./trackShare";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await init({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) });

let cases = 0;
for (const rightHand of [true, false]) {
  for (let n = 1; n <= 16; n++) {
    for (let slot = 0; slot < n; slot++) {
      const ts = defaultWayFor(slot, n, rightHand);
      const sim = default_track_way(n, slot, rightHand);
      assert(ts === sim, `defaultWayFor(${slot}, ${n}, ${rightHand}) = ${ts}, sim default_way = ${sim}`);
      cases++;
    }
  }
}

console.log(`trackShare: ${cases} defaultWayFor/default_way parity cases ok`);
