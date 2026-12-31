// docs/architecture.md "Real networks": one network opens as the file downloaded, several as one with their names and fleets.
// Run with: npm run test:ts --prefix trainworld/app src/workers/realJoin.test.ts
import * as sim from "../wasm/track/sim";
import { encodeSave, SAVE_FORMAT, type RealPart } from "./saveFile";
import { EDGE_INFO_STRIDE } from "./infoRows";
import { openReal } from "./realJoin";

const { default: init, NetworkJoin, TrackApi } = sim;

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (got: unknown, want: unknown, what: string) =>
  assert(JSON.stringify(got) === JSON.stringify(want), `${what}: expected ${JSON.stringify(want)}, got ${JSON.stringify(got)}`);

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await init({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) });

/** A network of two stations and a line for each of `lines`, 2 km apart from `y` on. */
async function part(id: string, y: number, lines: string[], fleets: { fleet?: number; fleetTram?: number }): Promise<RealPart> {
  const a = new TrackApi(0, 0, true);
  a.set_cash(1e9);
  const edgeIds = () => { const rows = a.edges_info(); return Array.from({ length: rows.length / EDGE_INFO_STRIDE }, (_, i) => rows[i * EDGE_INFO_STRIDE]); };
  lines.forEach((name, i) => {
    const at = y + i * 2000, before = new Set(edgeIds());
    assert(a.add_route(Float64Array.of(0, 0, -1500, at, 0, 0, 0, 1500, at, 0), new Float64Array(), 2, false) === 0, `${name}'s track: ${a.issue_kinds()}`);
    const track = edgeIds().find((e) => !before.has(e))!;
    const stops = [-1000, 1000].map((x) => {
      assert(a.add_station(2, track, x, at, 120, `${name} ${x}`) === 0, `${name}'s station: ${a.issue_kinds()}`);
      return a.last_stations()[0];
    });
    assert(a.set_line_with_trains(a.new_line_id(), Uint32Array.from(stops), 4, 2, 1, 0, 0, name) === 0, `${name}: ${a.issue_kinds()}`);
  });
  const header = { game: "anitabuilder" as const, format: SAVE_FORMAT, level: TrackApi.save_level(), city: "nyc", clock: 0, cash: 0, ledger: [], fares: { base: 1, perKm: 0 }, ...fleets };
  const bytes = await encodeSave(header, a.save());
  return {
    id, save: bytes.slice().buffer as ArrayBuffer,
    names: { stations: [[`${lines[0]} -1000`, -1000000, y * 1000, `${id} station`]], lines: lines.map((name, i) => [i, name, `${id} ${name}`, ""]) },
  };
}

const parts = [await part("one", 0, ["1", "2"], { fleet: 5 }), await part("two", 20000, ["1"], { fleet: 7, fleetTram: 3 })];

async function one_network_opens_its_own_bytes() {
  const add = NetworkJoin.prototype.add;
  NetworkJoin.prototype.add = () => { throw new Error("one network was joined"); };
  try {
    const { save, names } = await openReal([parts[0]]);
    assert(save instanceof Uint8Array && save.buffer === parts[0].save && save.length === parts[0].save.byteLength, "the downloaded bytes are opened");
    assert(names === parts[0].names, "with their names");
  } finally {
    NetworkJoin.prototype.add = add;
  }
}

async function names_and_fleets_join() {
  const { save, names } = await openReal(parts);
  assert(!(save instanceof Uint8Array), "two networks are joined");
  same([save.header.fleet, save.header.fleetTram, save.header.level], [12, 3, TrackApi.save_level()], "fleets and level");
  same(names, {
    stations: [["1 -1000", -1000000, 0, "one station"], ["1 -1000", -1000000, 20000000, "two station"]],
    lines: [[0, "1", "one 1", ""], [1, "2", "one 2", ""], [2, "1", "two 1", ""]],
  }, "names");
  const a = new TrackApi(0, 0, true);
  assert(a.load(save.track), "the joined track opens");
  same([0, 1, 2].map((l) => a.line_name(l)), ["1", "2", "1"], "lines");
  const cut = await openReal([{ ...parts[0], drop: [1, 2] }, { ...parts[1], drop: [3, 4] }]);
  same(cut.drop, [1, 2, 3, 4], "the stations left out");
  // a part without names adds none, and still moves the ids after it
  const later = await openReal([{ ...parts[0], names: undefined }, parts[1]]);
  same(later.names, { stations: parts[1].names!.stations, lines: [[2, "1", "two 1", ""]] }, "names of the second alone");
}

await one_network_opens_its_own_bytes();
await names_and_fleets_join();
console.log("realJoin.test.ts: all assertions passed");
