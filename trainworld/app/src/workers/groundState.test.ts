// T-8381 (docs/architecture.md "Order of answers"): what a landing of ground does for its state, for every mix of what it meets.
// The orders of events themselves run in groundOrder.test.ts.
// Run with: npm run test:ts --prefix trainworld/app src/workers/groundState.test.ts
import { landingState, type LandingState } from "./groundState";

for (const handling of [false, true]) for (const net of [null, false, true]) for (const landings of [0, 1, 2, 3]) for (const trips of [false, true]) {
  const waiting = net === null ? null : { net, landings };
  const want: LandingState = handling ? "whole" : net === null ? "new" : landings > 1 && !trips ? "owe" : net ? "join" : "after";
  const got = landingState({ handling, waiting, trips });
  if (got !== want) throw new Error(`handling ${handling}, waiting ${JSON.stringify(waiting)}, trips ${trips}: ${got}, not ${want}`);
}
console.log("PASS groundState.test.ts");
