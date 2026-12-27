// T-7927: the cars the clock worker gives the trip model, by the line's type of train.
// Rule: docs/track-and-service.md "Trains and lines".
// The sim takes a tram's share itself, so a tram's cars go whole under both sets of rules.
// Run with: npx vite-node src/game/demandCars.test.ts
import { demandCars } from "./boarding";
import { setChannel } from "./trackBuild";
import type { TrainType } from "./trainTypes";

for (const channel of ["live", "next"] as const) {
  setChannel(channel);
  for (const [type, cars, want] of [["tram", 2, 2], ["train", 8, 8], ["intercity", 8, 7]] as [TrainType, number, number][]) {
    const got = demandCars({ type, cars });
    if (got !== want) throw new Error(`${channel}, ${type} of ${cars}: ${got}, want ${want}`);
  }
}
console.log("demandCars.test: ok");
