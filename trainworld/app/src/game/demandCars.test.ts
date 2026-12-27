// T-7927: the cars the clock worker gives the trip model, by the line's type of train.
// Rule: docs/track-and-service.md "Trains and lines".
// The sim takes a tram's share itself, so a tram's cars go whole under both sets of rules.
// Run with: npx vite-node src/game/demandCars.test.ts
import { demandCars } from "./boarding";
import { setChannel } from "./trackBuild";
import { TRAIN_TYPES } from "./trackSpecs";
import type { TrainType } from "./trainTypes";

for (const [channel, train] of [["live", 8], ["next", 7.5]] as const) {
  setChannel(channel);
  const scaled = (type: "train" | "highSpeed" | "intercity") => [type, 8, 8 * TRAIN_TYPES[type].ridersScale];
  for (const [type, cars, want] of [["tram", 2, 2], ["train", 8, train], scaled("train"), scaled("highSpeed"), scaled("intercity")] as [TrainType, number, number][]) {
    const got = demandCars({ type, cars });
    if (got !== want) throw new Error(`${channel}, ${type} of ${cars}: ${got}, want ${want}`);
  }
}
console.log("demandCars.test: ok");
