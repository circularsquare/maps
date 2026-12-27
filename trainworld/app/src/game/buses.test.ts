// T-5950: what each bus size holds as the player sees it: the size picker's hover, the train panel's Full at and
// load bar, the map's on-board tag (`capacity` of `BUSES` cars), against the sim's (`BUS_CRUSH`, Articulated 120).
// Run with: npx vite-node src/game/buses.test.ts
import { BUSES } from "./buses";
import { setChannel } from "./trackBuild";
import { accountCars, capacity } from "./boarding";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const want = [{ crush: 70, rated: 47 }, { crush: 120, rated: 80 }];
for (const [i, w] of want.entries()) {
  const c = capacity(BUSES[i].cars);
  assert(Math.round(c.crush) === w.crush, `size ${i}: ${c.crush} at crush, want ${w.crush}`);
  assert(Math.round(c.rated) === w.rated, `size ${i}: ${c.rated} at the rated load, want ${w.rated}`);
}
const tram = { cars: 2, tram: true, fast: false };
for (const channel of ["live", "next"] as const) {
  setChannel(channel);
  assert(accountCars(tram) === (channel === "live" ? 2 : 1.5), channel + " tram");
  const line = { cars: 1, tram: false, fast: false };
  assert(accountCars({ ...line, bus: { size: 1 } }) === 0.5, channel + " articulated bus");
  assert(accountCars({ ...line, bus: { ferry: { boat: 2 } } }) === 8, channel + " large boat");
}
console.log("buses.test: ok");
