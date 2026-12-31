// T-4442: Parity between incremental edge/node flag helpers (`patchEdgeSets`, `patchNodeSets`,
// `edgeSetsOf`, `nodeSetsOf`) and whole-map `edgeSets` / `nodeSets` across additions, mutations,
// removals, and station upgrade changes.
// Run with: npx vite-node src/workers/stateRowsParts.test.ts
import type { TrackApi } from "../wasm/track/sim";
import {
  complexSource,
  shows,
  edgeSets,
  edgeSetsOf,
  nodeSets,
  nodeSetsOf,
  patchEdgeSets,
  patchNodeSets,
  patchTrackSets,
  trackDifference,
  trackSets,
  upgradesOf,
  type EdgeSets,
  type NodeSets,
} from "./stateRowsParts";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

interface EdgeFlags {
  off?: boolean;
  hsr?: boolean;
  oneWay?: 0 | 1 | 2;
  join?: number;
  limit?: number;
  ramp?: number;
  ordinary?: number;
}

interface NodeFlags {
  complex?: number;
  dots?: number;
  off?: boolean;
  named?: boolean;
  unbound?: boolean;
  one?: 0 | 1 | 2;
  onePlatform?: boolean;
  fare?: number;
  ups?: number;
  upUpkeepM?: number;
  left?: number;
  right?: number;
}

function makeFakeApi(edges: Map<number, EdgeFlags>, nodes: Map<number, NodeFlags>) {
  let wholeCalls = 0;
  const pairs = <T>(m: Map<number, T>, pick: (v: T) => number): Float64Array => {
    const out: number[] = [];
    for (const [id, v] of m) {
      const n = pick(v);
      if (n) out.push(id, n);
    }
    return Float64Array.from(out);
  };
  const ids = <T>(m: Map<number, T>, pick: (v: T) => boolean): Uint32Array => {
    const out: number[] = [];
    for (const [id, v] of m) if (pick(v)) out.push(id);
    return Uint32Array.from(out);
  };
  const api = {
    off_edges: () => { wholeCalls++; return ids(edges, (e) => !!e.off); },
    hsr_edges: () => { wholeCalls++; return ids(edges, (e) => !!e.hsr); },
    oneway_edges: () => { wholeCalls++; return pairs(edges, (e) => e.oneWay ?? 0); },
    join_edges: () => { wholeCalls++; return pairs(edges, (e) => e.join ?? 0); },
    edge_limits: () => { wholeCalls++; return pairs(edges, (e) => e.limit ?? 0); },
    edge_ramps: () => { wholeCalls++; return pairs(edges, (e) => e.ramp ?? 0); },
    ordinary_tracks: () => { wholeCalls++; return pairs(edges, (e) => e.ordinary ?? 0); },
    edge_flags_of: (want: Uint32Array) => {
      const out: number[] = [];
      for (const id of want) {
        const e = edges.get(id);
        if (!e) continue;
        out.push(id, e.off ? 1 : 0, e.hsr ? 1 : 0, e.oneWay ?? 0, e.join ?? 0, e.limit ?? 0, e.ramp ?? 0, e.ordinary ?? 0);
      }
      return Float64Array.from(out);
    },
    off_stations: () => { wholeCalls++; return ids(nodes, (n) => !!n.off); },
    named_stations: () => { wholeCalls++; return ids(nodes, (n) => !!n.named); },
    unbound_stations: () => { wholeCalls++; return ids(nodes, (n) => !!n.unbound); },
    one_track_stations: () => { wholeCalls++; return pairs(nodes, (n) => n.one ?? 0); },
    one_platform_stations: () => { wholeCalls++; return ids(nodes, (n) => !!n.onePlatform); },
    station_fares: () => { wholeCalls++; return pairs(nodes, (n) => n.fare ?? 0); },
    station_upgrades: () => { wholeCalls++; return pairs(nodes, (n) => n.ups ?? 0); },
    station_upgrade_upkeep: () => { wholeCalls++; return pairs(nodes, (n) => (n.upUpkeepM && n.upUpkeepM > 0 ? n.upUpkeepM : 0)); },
    station_groups: () => { wholeCalls++; return Uint32Array.from([...nodes].flatMap(([id, n]) => [id, n.complex ?? id, n.dots ?? id])); },
    station_besides: () => { wholeCalls++; return Float64Array.from([...nodes].flatMap(([id, n]) => n.left === undefined && n.right === undefined ? [] : [id, n.left ?? NaN, n.right ?? NaN])); },
    node_flags_of: (want: Uint32Array) => {
      const out: number[] = [];
      for (const id of want) {
        const n = nodes.get(id);
        if (!n) continue;
        out.push(
          id,
          n.off ? 1 : 0,
          n.named ? 1 : 0,
          n.unbound ? 1 : 0,
          n.one ?? 0,
          n.onePlatform ? 1 : 0,
          n.fare ?? 0,
          n.ups ?? 0,
          n.upUpkeepM ?? 0, n.complex ?? id, n.dots ?? id,
          n.left ?? NaN, n.right ?? NaN,
        );
      }
      return Float64Array.from(out);
    },
  } as unknown as TrackApi;
  return { api, resetWhole: () => { wholeCalls = 0; }, getWhole: () => wholeCalls };
}

function sameSet(a: Set<number>, b: Set<number>, label: string) {
  assert(a.size === b.size, `${label}: size ${a.size} !== ${b.size}`);
  for (const k of a) assert(b.has(k), `${label}: missing ${k}`);
}

function sameMap(a: Map<number, number>, b: Map<number, number>, label: string) {
  assert(a.size === b.size, `${label}: size ${a.size} !== ${b.size}`);
  for (const [k, v] of a) assert(b.get(k) === v, `${label}: key ${k} -> ${v} !== ${b.get(k)}`);
}

function assertEdgeSetsEqual(got: EdgeSets, want: EdgeSets, label: string) {
  sameSet(got.offEdges, want.offEdges, `${label}.offEdges`);
  sameSet(got.hsrEdges, want.hsrEdges, `${label}.hsrEdges`);
  sameMap(got.oneWays, want.oneWays, `${label}.oneWays`);
  sameMap(got.joins, want.joins, `${label}.joins`);
  sameMap(got.limits, want.limits, `${label}.limits`);
  sameMap(got.ramps, want.ramps, `${label}.ramps`);
  sameMap(got.ordinary, want.ordinary, `${label}.ordinary`);
}

function assertNodeSetsEqual(got: NodeSets, want: NodeSets, label: string) {
  sameSet(got.offStations, want.offStations, `${label}.offStations`);
  sameSet(got.namedStations, want.namedStations, `${label}.namedStations`);
  sameSet(got.unbound, want.unbound, `${label}.unbound`);
  sameMap(got.ones, want.ones, `${label}.ones`);
  sameSet(got.onePlatforms, want.onePlatforms, `${label}.onePlatforms`);
  sameMap(got.fares, want.fares, `${label}.fares`);
  sameMap(got.ups, want.ups, `${label}.ups`);
  sameMap(got.complex, want.complex, label);
  sameMap(got.dots, want.dots, label);
  sameMap(got.besideLeft, want.besideLeft, `${label}.besideLeft`);
  sameMap(got.besideRight, want.besideRight, `${label}.besideRight`);
  sameMap(got.upUpkeep, want.upUpkeep, `${label}.upUpkeep`);
}

function restrictEdgeSets(whole: EdgeSets, ids: readonly number[]): EdgeSets {
  const keep = new Set(ids);
  const fSet = (s: Set<number>) => new Set([...s].filter((k) => keep.has(k)));
  const fMap = <V>(m: Map<number, V>) => new Map([...m].filter(([k]) => keep.has(k)));
  return {
    offEdges: fSet(whole.offEdges),
    hsrEdges: fSet(whole.hsrEdges),
    oneWays: fMap(whole.oneWays),
    joins: fMap(whole.joins),
    limits: fMap(whole.limits),
    ramps: fMap(whole.ramps),
    ordinary: fMap(whole.ordinary),
  };
}

function restrictNodeSets(whole: NodeSets, ids: readonly number[]): NodeSets {
  const keep = new Set(ids);
  const fSet = (s: Set<number>) => new Set([...s].filter((k) => keep.has(k)));
  const fMap = <V>(m: Map<number, V>) => new Map([...m].filter(([k]) => keep.has(k)));
  return {
    offStations: fSet(whole.offStations),
    namedStations: fSet(whole.namedStations),
    unbound: fSet(whole.unbound),
    ones: fMap(whole.ones),
    onePlatforms: fSet(whole.onePlatforms),
    fares: fMap(whole.fares),
    ups: fMap(whole.ups),
    complex: fMap(whole.complex), dots: fMap(whole.dots),
    besideLeft: fMap(whole.besideLeft), besideRight: fMap(whole.besideRight),
    upUpkeep: fMap(whole.upUpkeep),
  };
}

// 1. Seed initial map state with varied edge and node flags.
const edges = new Map<number, EdgeFlags>([
  [10, { off: true, hsr: true, oneWay: 1, join: 3, limit: 120, ramp: 2, ordinary: 12 }],
  [20, { oneWay: 2, limit: 80 }],
  [30, {}],
]);
const nodes = new Map<number, NodeFlags>([
  [100, { off: true, named: true, unbound: true, one: 1, onePlatform: true, fare: 2, ups: 0b101, upUpkeepM: 0.25, left: 11 }],
  [200, { complex: 100, dots: 100, named: true, one: 2, ups: 0b010, upUpkeepM: 0.1 }],
  [300, {}],
]);
const fake = makeFakeApi(edges, nodes);

const eState = edgeSets(fake.api);
const nState = nodeSets(fake.api, upgradesOf(fake.api));

// 2. `edgeSetsOf` / `nodeSetsOf` match restricted whole-map sets without calling whole-map getters.
fake.resetWhole();
const subEdges = [10, 30, 999];
const subEdgeSets = edgeSetsOf(fake.api, Uint32Array.from(subEdges));
const subNodes = [100, 300, 999];
const subNodeSets = nodeSetsOf(fake.api, Uint32Array.from(subNodes));
assert(fake.getWhole() === 0, `edgeSetsOf/nodeSetsOf must not call whole-map getters (got ${fake.getWhole()})`);
assertEdgeSetsEqual(subEdgeSets, restrictEdgeSets(eState, subEdges), "edgeSetsOf subset");
assertNodeSetsEqual(subNodeSets, restrictNodeSets(nState, subNodes), "nodeSetsOf subset");

// 3. `patchEdgeSets` parity: additions, mutations, flag removals, and edge deletion.
edges.set(30, { hsr: true, oneWay: 2, join: 5, limit: 200, ramp: 1, ordinary: 1 }); // add flags to previously empty edge
edges.set(10, { off: false, hsr: false, oneWay: 0, join: 0, limit: 90, ramp: 0 }); // remove most flags, mutate limit
edges.delete(20); // delete edge completely
edges.set(40, { off: true, ramp: 4 }); // brand-new edge
const touchedEdges = [10, 20, 30, 40];
patchEdgeSets(eState, fake.api.edge_flags_of(Uint32Array.from(touchedEdges)), touchedEdges);
assertEdgeSetsEqual(eState, edgeSets(fake.api), "patchEdgeSets after add/mutate/remove/delete");

// 4. `patchNodeSets` parity: additions, upgrade changes, flag removals, and node deletion.
nodes.set(300, { complex: 100, off: true, named: true, one: 1, fare: 4, ups: 0b111, upUpkeepM: 0.75, left: 0, right: -9 }); // add flags + upgrades
nodes.set(100, { off: false, named: true, unbound: false, one: 2, onePlatform: false, fare: 0, ups: 0b100, upUpkeepM: 0.05 }); // change upgrades/upkeep & remove flags
nodes.set(200, { named: false, one: 0, ups: 0, upUpkeepM: 0 }); // clear all flags and upgrades
nodes.delete(200); // delete node completely
nodes.set(400, { unbound: true, onePlatform: true, ups: 0b001, upUpkeepM: 0.02 }); // brand-new station
const touchedNodes = [100, 200, 300, 400];
patchNodeSets(nState, fake.api.node_flags_of(Uint32Array.from(touchedNodes)), touchedNodes);
assertNodeSetsEqual(nState, nodeSets(fake.api, upgradesOf(fake.api)), "patchNodeSets after add/upgrade/remove/delete");

// 5. `nodeSetsOf` reflects updated upgrades & cleared upkeep on single-node lookup.
nodes.set(100, { named: true, ups: 0, upUpkeepM: 0 });
fake.resetWhole();
const singleNode = nodeSetsOf(fake.api, Uint32Array.from([100]));
assert(fake.getWhole() === 0, `single nodeSetsOf must not call whole-map getters (got ${fake.getWhole()})`);
assertNodeSetsEqual(singleNode, restrictNodeSets(nodeSets(fake.api, upgradesOf(fake.api)), [100]), "nodeSetsOf cleared upgrades");

// A slot survives deletion of one of its pieces. Reusing an id must not retain any of its old rows.
const pieces = new Map<number, { slot: number; tracks: number; side?: number }>();
function trackApi() {
  const read = (ids?: Uint32Array) => Array.from(ids ?? pieces.keys()).filter(id => pieces.has(id));
  const bundles = (ids?: Uint32Array) => Uint32Array.from(read(ids).flatMap(id => [id, 9, pieces.get(id)!.slot]));
  const tracks = (ids?: Uint32Array) => {
    const rows = read(ids).flatMap(id => Array.from({ length: pieces.get(id)!.tracks }, (_, i) =>
      [i, id, 1, i, -1, i, i]).flat());
    return Float32Array.of(rows.length / 7, ...rows);
  };
  const plans = (ids?: Uint32Array) => Uint32Array.from(read(ids).filter(id => pieces.get(id)!.tracks > 2).flatMap(id => [id, 2, 1]));
  const sides = (ids?: Uint32Array) => Uint32Array.from(read(ids).flatMap(id => {
    const side = pieces.get(id)!.side;
    return side ? [id, side] : [];
  }));
  const empty = () => new Uint32Array();
  return {
    edge_bundles: bundles, edge_bundles_of: bundles, track_rows: tracks, track_rows_of: tracks,
    planned_tracks: plans, planned_tracks_of: plans, loose_track_ends: empty, loose_track_ends_of: empty,
    own_way_pieces: empty, own_way_pieces_of: empty, own_way_sides: sides, own_way_sides_of: sides, set_way_tracks: empty, set_way_tracks_of: empty,
    spreads: empty, spreads_of: empty, platform_continues: empty, platform_continues_of: empty, planned_joints: empty, planned_joints_of: empty,
  } as unknown as TrackApi;
}
const model = trackApi(), kept = trackSets(model);
function patchTracks(id: number, wide: boolean) {
  const ids = Uint32Array.of(id, 100), moved = new Set<number>();
  patchTrackSets(kept, trackSets(model, ids), ids, moved);
  assert(moved.size === 1 && moved.has(id), `unexpected changed pieces ${[...moved]}`);
  const diff = trackDifference(kept, trackSets(model));
  assert(diff === null, `track patch differs at ${diff}`);
  assert(kept.width.wide === wide, `wrong wide after changing ${id}`);
}
pieces.set(99, { slot: 0, tracks: 1 });
patchTracks(99, false);
pieces.set(1, { slot: 1, tracks: 2 });
patchTracks(1, true);
for (const side of [1, 2]) {
  pieces.set(1, { slot: 1, tracks: 2, side });
  patchTracks(1, true);
  assert(kept.side.get(1) === (side === 1), "a side change alone reaches the edge");
}
pieces.set(2, { slot: 1, tracks: 2 });
patchTracks(2, true);
pieces.delete(1);
patchTracks(1, true);
pieces.set(2, { slot: 0, tracks: 2 });
patchTracks(2, false);
pieces.set(1, { slot: 0, tracks: 3 });
patchTracks(1, true);
pieces.delete(1);
patchTracks(1, false);
pieces.set(1, { slot: 0, tracks: 1 });
patchTracks(1, false);

{
  const port = { id: 1, name: "Pier", port: [1, 2] as [number, number], named: true as const };
  const station = { id: 2, name: "Central" };
  const other = { id: 3, name: "Market" };
  const mixed = complexSource([other, port, station]);
  assert(mixed.source === station && mixed.size === 2 && mixed.name === "Central", "older typed port cannot name stations");
  const shown = shows(port, mixed.name);
  assert(shown.name === "Pier" && shown.hub === "Central", "port keeps its own name alongside the complex name");
  const own = { ...station, own: "Park" };
  const lone = complexSource([port, own]);
  assert(lone.size === 1 && lone.name === "Park" && shows(own, lone.name).hub === undefined, "one unbound station names the complex");
  const dock = { ...port, id: 0, name: "Dock", named: undefined };
  const ports = complexSource([dock, port]);
  assert(ports.size === 0 && ports.source === port && shows(dock, ports.name).hub === "Pier", "ports alone share the typed name");
  assert(complexSource([{ ...port, named: undefined }, dock]).source === dock, "oldest unnamed port wins");
}

console.log("stateRowsParts.test: ok");
