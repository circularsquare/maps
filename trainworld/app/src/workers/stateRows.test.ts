// docs/architecture.md "App, map and basemap" (the map the tools click on is patched right after each edit): a water mask
// that landed with no state read after it (every node's flags moved) doesn't hold back the rows the next edits touch.
// Run with: npm run test:ts --prefix trainworld/app src/workers/stateRows.test.ts
import init, { TrackApi } from "../wasm/track/sim";
import { PlatformLines } from "./platformLines";
import type { ClockEdge, ClockNode } from "./protocol";
import { StateRows } from "./stateRows";
import { ALL, type RowEnv } from "./stateRowsParts";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await init({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) });

const [LON, LAT] = [-73.985, 40.758];
const api = new TrackApi(LON, LAT, true);
api.set_cash(1e12);
const rows = new StateRows(), platforms = new PlatformLines();
const env: RowEnv = {
  lngLat: (x, y) => [x / 1000, y / 1000],
  periodHours: new Float64Array([4, 6, 4, 4, 6]),
  platformLine: (a, id, x, y, platform) => platforms.of(a, id, x, y, platform, 1),
  platformLineNow: (a, id, x, y, platform, changed) => platforms.peekOf(a, id, x, y, platform, 1, changed),
  busRow: () => { throw new Error("no buses here"); },
};
function read() {
  rows.bind(api, "frame");
  rows.begin(api);
  const edges = rows.edges(api);
  platforms.sync(edges);
  const nodes = rows.nodes(api, env);
  platforms.setLines(rows.lines(api, env, nodes));
  return { edges, nodes };
}
const lay = (y: number) =>
  assert(api.add_route(Float64Array.of(0, 0, -1500, y, 0, 0, 0, 1500, y, 0), new Float64Array(), 2, false) === 0, `track goes down at ${y}`);
/** the quick reply's rows for what was touched since the last read */
function reply() {
  const t = api.peek_touched(), ne = t[0];
  assert(ne !== ALL, "a mask touches only the track in its box");
  const edgeIds = t.subarray(1, 1 + ne), nodeIds = t.subarray(1 + ne);
  const got = rows.touchedRows(api, env, edgeIds, nodeIds, 2000);
  assert(got, "an edit after a mask has a quick reply");
  assert(nodeIds.length && [...nodeIds].every((id) => got.nodes.some((n) => n.id === id)), "every touched node is in it");
  return got;
}

lay(0);
read();
api.add_pack_water(100, 0, 0, 1, 1, Uint32Array.of(0, 2), Uint16Array.of(0, 1), LON + 1, LAT);
assert(api.peek_flag_nodes()[0] === ALL, "the mask moved every node's flags");
lay(2000);
const first = reply();
lay(4000);
const second = reply();
assert(second.nodes.length > first.nodes.length, "the second edit's nodes join the first's");

const state = read();
const same = (kind: string, got: readonly (ClockEdge | ClockNode)[], want: readonly (ClockEdge | ClockNode)[]) => {
  const by = new Map(want.map((r) => [r.id, JSON.stringify(r)]));
  for (const r of got) assert(JSON.stringify(r) === by.get(r.id), `${kind} ${r.id} is the state's row`);
};
for (const got of [first, second]) {
  same("edge", got.edges, state.edges);
  same("node", got.nodes, state.nodes);
}

console.log("stateRows: edits after a water mask keep their quick reply; ok");
