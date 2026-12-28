// T-7927: the cars the clock worker gives the trip model, by the line's type of train.
// Rule: docs/track-and-service.md "Trains and lines".
// The sim takes a tram's share itself, so a tram's cars go whole.
// Run with: npx vite-node src/game/demandCars.test.ts
import { demandCars } from "./boarding";
import { TRAIN_TYPES } from "./trackSpecs";
import type { TrainType } from "./trainTypes";

const scaled = (type: "train" | "highSpeed" | "intercity") => [type, 8, 8 * TRAIN_TYPES[type].ridersScale];
for (const [type, cars, want] of [["tram", 2, 2], ["train", 8, 7.5], scaled("train"), scaled("highSpeed"), scaled("intercity")] as [TrainType, number, number][]) {
  const got = demandCars({ type, cars });
  if (got !== want) throw new Error(`${type} of ${cars}: ${got}, want ${want}`);
}
console.log("demandCars.test: ok");
