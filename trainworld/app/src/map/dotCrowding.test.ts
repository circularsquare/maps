// Which station dots hide as the map zooms out: docs/ui-map.md "Stations".
import { worldStep } from "../game/frame";
import { CROWD_GAP_PX, crowdStations, hideLevels, sameStations, HUB_GAP_PX, UNITS_PER_PX, type CrowdStations } from "./dotCrowding";
import { DOT_LEVEL_MAX, DOT_LEVELS_PER_ZOOM, STATIONS_ZOOM } from "./stationGeometry";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
interface S { id: number; x: number; y: number; tram?: boolean; hub?: number; lines?: [train: number, tram: number] }
function levels(list: S[]): Map<number, number> {
  const column = (v: (s: S) => number) => Float64Array.from(list, v);
  const stations: CrowdStations = {
    id: column((s) => s.id), x: column((s) => s.x), y: column((s) => s.y), tram: column((s) => (s.tram ? 1 : 0)),
    hub: column((s) => s.hub ?? s.id), trainLines: column((s) => s.lines?.[0] ?? 0), tramLines: column((s) => s.lines?.[1] ?? 0),
  };
  const job = hideLevels(stations);
  for (;;) {
    const step = job.next();
    if (step.done) return new Map(list.map((s, i) => [s.id, step.value[i]]));
  }
}
const at = (m: Map<number, number>, id: number) => m.get(id)!;
const unitsPerPx = (zoom: number) => UNITS_PER_PX / 2 ** zoom;
/** `n` by `n` stations `gap` apart from (x, 0), numbered from `first` by row */
const grid = (n: number, gap: number, first: number, x = 0): S[] =>
  Array.from({ length: n * n }, (_, i) => ({ id: first + i, x: x + (i % n) * gap, y: Math.floor(i / n) * gap }));

const line = Array.from({ length: 40 }, (_, i): S => ({ id: 1000 + i, x: 500_000 + i * 2500, y: 0 }));
const town = grid(11, 900, 1);
const both = levels([...town, ...line]);
assert(line.every((s) => at(both, s.id) === 0), "a line on its own keeps its dots");
assert(town.every((s) => at(both, s.id) > 0 && at(both, s.id) < DOT_LEVEL_MAX), "a dense grid hides");
assert(at(both, 61) > at(both, 1), "its middle before its corner");
const zoom = STATIONS_ZOOM + at(both, 61) / DOT_LEVELS_PER_ZOOM, want = Math.log2((CROWD_GAP_PX * UNITS_PER_PX) / (900 * Math.SQRT2));
assert(zoom >= want && zoom < want + 1 / DOT_LEVELS_PER_ZOOM, `the middle hides where its 8th neighbor is ${CROWD_GAP_PX} px away`);
assert([...levels(grid(6, 20, 1)).values()].every((l) => l === 0), "stations closer than 200 m are one place");

// the same answer in any order
const mixed = [...town, ...line].map((s, i): S => ({ ...s, tram: i % 3 === 0, lines: [i % 5, i % 7] }));
const order = levels(mixed), turned = levels([...mixed].sort((a, b) => ((a.id * 7919) % 101) - ((b.id * 7919) % 101)));
assert(mixed.every((s) => at(order, s.id) === at(turned, s.id)), "the order stations come in doesn't matter");

// interchanges kept among the crowd stand HUB_GAP_PX apart at every zoom
const hubs = town.map((s): S => ({ ...s, lines: [1 + (s.id * 37) % 7, 0] }));
const kept = levels(hubs);
assert(Math.min(...hubs.map((s) => at(kept, s.id))) === 0, "the biggest interchange always shows");
assert(hubs.every((s) => at(kept, s.id) <= at(both, s.id)), "an interchange never hides before crowding says so");
for (let z = STATIONS_ZOOM; z < 12.8; z += 0.05) {
  const shown = hubs.filter((s) => at(kept, s.id) < at(both, s.id) && z >= STATIONS_ZOOM + at(kept, s.id) / DOT_LEVELS_PER_ZOOM);
  for (const a of shown) for (const b of shown) {
    if (a !== b) assert(Math.hypot(a.x - b.x, a.y - b.y) >= HUB_GAP_PX * unitsPerPx(z) * 0.999, `hubs ${a.id} and ${b.id} too close at ${z}`);
  }
}
const even = levels(town.map((s): S => (s.id === 60 || s.id === 61 ? { ...s, lines: [4, 0] } : s)));
assert(at(even, 60) === 0 && at(even, 61) > 0, "of equal interchanges the lower number stays");
const tram = levels(town.map((s): S => (s.id === 60 ? { ...s, lines: [0, 5] } : s.id === 61 ? { ...s, lines: [3, 0] } : s)));
assert(at(tram, 61) === 0 && at(tram, 60) > 0, "a tram line counts half a train line");

// a complex: one average for each kind, and its trains kept before its trams
const complex = levels(town.map((s): S => (s.id === 60 || s.id === 61 || s.id === 62 ? { ...s, hub: 60, tram: s.id === 62, lines: [3, 2] } : s)));
assert(at(complex, 60) === 0 && at(complex, 61) === 0 && at(complex, 62) > 0, "a complex keeps its train stations");
assert(at(levels(town.map((s): S => (s.id < 3 ? { ...s, hub: 1 } : s))), 1) === at(levels(town.map((s): S => (s.id < 3 ? { ...s, hub: 1 } : s))), 2), "a complex hides together");

// tram stops crowd no train station
const quiet = grid(3, 9000, 5000), trams = grid(11, 900, 6000).map((s): S => ({ ...s, tram: true }));
const among = levels([...quiet, ...trams]), alone = levels(quiet);
assert(quiet.every((s) => at(among, s.id) === at(alone, s.id)), "tram stops don't hide train stations");
assert(levels([]).size === 0, "no stations");

// a town over 180 degrees hides as it would anywhere, its complex's middle in the town
const split = town.map((s): S => ({ ...s, ...(s.id === 60 || s.id === 61 ? { hub: 60, lines: [4, 0] } : s.id === 63 ? { lines: [3, 0] } : {}) }));
const over = levels(split.map((s) => ({ ...s, x: worldStep(s.x + 180 * 111_195 - 4500) }))), plain = levels(split);
assert(split.every((s) => Math.abs(at(over, s.id) - at(plain, s.id)) <= 1), "180 degrees is no edge");

// what an interchange's lines are
const station = (num: number, more = {}) => ({ id: String(num), num, x: num, y: 0, built: true, ...more });
const game = (status: string) => ({
  save: { stations: [station(1, { complex: 1 }), station(2, { complex: 1, tram: true }), station(3, { port: true })], lines: [{ id: "a", stops: ["1", "2", "3"] }, { id: "b", stops: ["2"] }, { id: "c", stops: ["1"] }] },
  lineStats: { a: { type: "x", status: "running" }, b: { type: "x", tram: true, status }, c: { type: "x", status: "inactive" } },
}) as unknown as Parameters<typeof crowdStations>[0];
const counted = new Map<string, boolean>(), first = crowdStations(game("running"), counted);
assert(String([...first.id, ...first.trainLines, ...first.tramLines]) === "1,2,1,1,1,1", "each running line counts once for its complex, ports aside");
assert(sameStations(first, crowdStations(game("owed"), counted)), "a line being worked out keeps its answer");
assert(!sameStations(first, crowdStations(game("inactive"), counted)), "a stopped line counts no more");
console.log("dot crowding: hide levels hold");
