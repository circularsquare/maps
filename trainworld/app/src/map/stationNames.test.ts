// docs/track-and-service.md "Placing stations, curve speed and levels": sharing a name has a shorter reach than taking a free one.
import { canShareRealName } from "./realStationNames";

const station = { st: {}, i: 0 };
for (const [distance, gap, nearest, expected] of [
  [150, 500, station, true],
  [151, 151, station, false],
  [300, 300, station, false],
  [100, 501, station, false],
  [100, 200, { ...station, i: 1 }, false],
  [100, 200, { ...station, st: {} }, false],
] as const) {
  const actual = canShareRealName({ ...station, d: distance }, gap, () => nearest);
  if (actual !== expected) throw new Error(`Real name reuse at ${distance} m, neighbor ${gap} m away, same station ${nearest === station}: got ${actual}`);
}
