// T-5950: what each bus size holds as the player sees it: the size picker's hover, the train panel's Full at and
// load bar, the map's on-board tag (`vehicleRoom`), against the sim's (`BusSize::spec`).
// Run with: npx vite-node src/game/buses.test.ts
import { BUS_SIZES } from "./buses";
import { accountCars, vehicleRoom } from "./boarding";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const want = [{ crush: 70, rated: 47 }, { crush: 120, rated: 80 }, { crush: 130, rated: 87 }];
assert(BUS_SIZES.length === want.length, `${BUS_SIZES.length} sizes`);
for (const size of BUS_SIZES) {
  const w = want[size], c = vehicleRoom({ type: undefined, bus: { size }, cars: 1 });
  assert(Math.round(c.crush) === w.crush, `size ${size}: ${c.crush} at crush, want ${w.crush}`);
  assert(Math.round(c.rated) === w.rated, `size ${size}: ${c.rated} at the rated load, want ${w.rated}`);
}
const tram = { cars: 2, type: "tram" } as const;
assert(accountCars(tram) === 1.5, "tram");
const line = { cars: 1, type: undefined };
assert(accountCars({ ...line, bus: { size: 1 } }) === 0.5, "articulated bus");
assert(accountCars({ ...line, bus: { ferry: { boat: 2 } } }) === 8, "large boat");
console.log("buses.test: ok");
