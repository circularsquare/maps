// docs/architecture.md "App, map and basemap" (the map the tools click on is patched right after each edit): a water mask
// that landed with no state read after it (every node's flags moved) doesn't hold back the rows the next edits touch.
// Run with: npm run test:ts --prefix trainworld/app src/workers/stateRows.test.ts
import init, { TrackApi } from "../wasm/track/sim";
import { backPathOf } from "../map/runRows";
import { drawnLine, movedPaths } from "./clockPatchLines";
import { PlatformLines } from "./platformLines";
import type { ClockEdge, ClockNode } from "./protocol";
import { StateRows } from "./stateRows";
import { boxChanges, parseHeldRails } from "./heldRails";
import { oneBox } from "../map/trackStrokes";
import type { HeldBox } from "../game/types";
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

// A waiting side can change the overlay without moving a rail or changing the station's laid faces.
{
  const edge = state.edges[0].id;
  assert(api.add_station_as(3, edge, 0, 0, 120, "Mid", 1, 2, 0, 0) === 0, "island");
  const station = api.last_stations()[0];
  // Without a line the worker always walks the full network.
  const other = state.edges[1];
  assert(api.add_station(1, other.a, 0, 0, 200, "P") === 0, "west");
  const west = api.last_stations()[0];
  assert(api.add_station(1, other.b, 0, 0, 200, "Q") === 0, "east");
  const east = api.last_stations()[0];
  assert(api.set_line_with_trains(api.new_line_id(), Uint32Array.of(west, east), 4, 2, 0, 0, 0, "L") === 0, "line");
  assert(api.construct_all() === 0, "build island");
  api.settle_owed();
  read();
  const pic = api.station_picture(station);
  assert(api.set_platform_edges(station, pic[10], pic[0], 1, 1) === 0, "wait for outer side");
  const overlay = () => {
    const next = rows.log.next;
    read();
    const change = rows.log.since(next, true);
    assert(change && change.ids[1].has(station), "overlay reads the station again");
    return api.held_rails_rows(Uint32Array.from(change.ids[0]), Uint32Array.from(change.ids[1]));
  };
  const patch = overlay();
  const waiting = parseHeldRails(patch, id => rows.nodeRow(id)!).entries.get(station);
  assert(patch[1] === 0 && waiting?.boxes[0]?.id === station, "box without rails");
  assert(api.undo() === 0, "undo waiting side");
  const drop = overlay();
  assert(parseHeldRails(drop, id => rows.nodeRow(id)!).entries.get(station) === null, "undo drops the box");

  const single: ClockNode = { ...rows.nodeRow(station)!, slots: [0], slotOffs: [0], faces: [0, 3] };
  const box: HeldBox = { id: station, root: station, off: false, x: single.x, y: single.y, level: 0,
    heading: 0, platformLen: 120, slotOffs: [0], faces: [0, 3] };
  assert(!boxChanges(single, { ...box, slotOffs: [0.006], x: box.x + 0.006 }), "6 mm drift keeps the built box");
  assert(!boxChanges(single, { ...box, beside: [100, null] }), "distant neighbour leaves width alone");
  assert(boxChanges(single, { ...box, beside: [4, null] }), "near neighbour limits the width");
  const removed = { ...box, faces: [0, 1] };
  assert(boxChanges(single, removed), "taking off one side changes the box");
  assert(oneBox({ ...single, faces: removed.faces }, () => 0, false)?.side === -1, "remaining face sets the side");
  const outer = { ...single, slotOffs: [2, -2], plannedSlots: [1] };
  assert(!boxChanges(outer, { ...box, slotOffs: outer.slotOffs, faces: [0, 3, 1, 2] }), "new outer platform leaves the built box alone");
}

{
  const piece = state.edges[2].id;
  const island = (x: number) => {
    assert(api.add_station_as(3, piece, x, 4000, 120, "Island", 1, 2, x, 4000) === 0, "plan island");
    return api.last_stations()[0];
  };
  const left = island(-800), right = island(800);
  read();
  const node = (id: number) => rows.nodeRow(id)!;
  const full = () => parseHeldRails(api.held_rails_rows(new Uint32Array(), new Uint32Array()), node);
  const both = full();
  const before = both.entries.get(right)?.rails.get(piece);
  assert(before && before === both.entries.get(left)?.rails.get(piece), "stations share one set of rails");
  const far = node(right), next = rows.log.next;
  assert(api.remove_station(left) === 0, "delete first island");
  read();
  const change = rows.log.since(next, true);
  assert(change && change.ids[1].has(right), "read the planned station again for its far curve");
  assert(node(right) === far, "the surviving station's own row stayed put");
  const patch = parseHeldRails(api.held_rails_rows(Uint32Array.from(change.ids[0]), Uint32Array.from(change.ids[1])), node);
  assert(patch.entries.get(left) === null, "deleted station drops its entry");
  const after = patch.entries.get(right)?.rails.get(piece);
  assert(after && JSON.stringify(after) !== JSON.stringify(before), "the far curve changed");
  assert(JSON.stringify(after) === JSON.stringify(full().entries.get(right)?.rails.get(piece)), "updated rails match a fresh read");
}

// docs/ui-inspectors.md "Stops" (The track chip): a nearby station on another track changes a stop's choices
// (`line_stop_picks`), so the line's kept row stays equal to a fresh whole read without stamping the line.
{
  const a = new TrackApi(LON, LAT, true);
  a.set_cash(1e12);
  const make = () => {
    const r = new StateRows(), p = new PlatformLines();
    const e: RowEnv = {
      lngLat: (x, y) => [x / 1000, y / 1000],
      periodHours: new Float64Array([4, 6, 4, 4, 6]),
      platformLine: (api, id, x, y, platform) => p.of(api, id, x, y, platform, 1),
      platformLineNow: (api, id, x, y, platform, changed) => p.peekOf(api, id, x, y, platform, 1, changed),
      busRow: () => { throw new Error("no buses here"); },
    };
    return () => {
      r.bind(a, "frame");
      r.begin(a);
      const edges = r.edges(a);
      p.sync(edges);
      const nodes = r.nodes(a, e);
      const lines = r.lines(a, e, nodes);
      p.setLines(lines);
      return { edges, nodes, lines };
    };
  };
  const readKept = make();
  const route = (y: number) =>
    assert(a.add_route(Float64Array.of(0, 0, 0, y, 0, 0, 0, 4000, y, 0), new Float64Array(), 2, false) === 0, `double at ${y}`);
  route(0);
  route(80);
  const s0 = readKept();
  const nodeAt = (nodes: readonly ClockNode[], x: number, y: number) => {
    const n = nodes.find((m) => Math.hypot(m.x - x, m.y - y) < 5);
    assert(n, `node at (${x}, ${y})`);
    return n.id;
  };
  const edgeAt = (edges: readonly ClockEdge[], nodes: readonly ClockNode[], y: number) => {
    const end = nodeAt(nodes, 0, y);
    const e = edges.find((ed) => ed.a === end || ed.b === end);
    assert(e, `edge at y=${y}`);
    return e.id;
  };
  const e1 = edgeAt(s0.edges, s0.nodes, 0), e2 = edgeAt(s0.edges, s0.nodes, 80);
  const n0 = nodeAt(s0.nodes, 0, 0), n1 = nodeAt(s0.nodes, 4000, 0);
  assert(a.add_station(1, n0, 0, 0, 200, "P") === 0, "end P");
  assert(a.add_station(1, n1, 4000, 0, 200, "Q") === 0, "end Q");
  a.set_station_one(Float64Array.of(1500, -5));
  assert(a.add_station(2, e1, 1500, 0, 120, "M") === 0, "middle M");
  a.set_station_one(new Float64Array());
  a.settle_owed();
  const s1 = readKept();
  const stationNear = (nodes: readonly ClockNode[], x: number, y: number) => {
    const n = nodes.filter((m) => m.platform > 0).sort((u, v) => Math.hypot(u.x - x, u.y - y) - Math.hypot(v.x - x, v.y - y))[0];
    assert(n, `station near (${x}, ${y})`);
    return n.id;
  };
  const p = stationNear(s1.nodes, 0, 0), q = stationNear(s1.nodes, 4000, 0), m = stationNear(s1.nodes, 1500, 0);
  const line = a.new_line_id();
  assert(a.set_line_with_trains(line, Uint32Array.of(p, m, q), 4, 2, 0, 0, 0, "L") === 0, "line L");
  a.settle_owed();
  readKept();
  const picksBefore = [...a.line_stop_picks(line)];

  assert(a.add_station(2, e2, 1500, 80, 120, "N") === 0, "nearby N");
  a.settle_owed();
  const picksAfter = [...a.line_stop_picks(line)];
  assert(JSON.stringify(picksAfter) !== JSON.stringify(picksBefore), `line_stop_picks changed: ${picksBefore} -> ${picksAfter}`);

  const kept = readKept().lines.find((x) => x.id === line);
  const whole = make()().lines.find((x) => x.id === line);
  assert(kept && whole, "line row present");
  assert(JSON.stringify(kept) === JSON.stringify(whole), `kept line row equals whole read:\nkept:  ${JSON.stringify(kept)}\nwhole: ${JSON.stringify(whole)}`);
  console.log("stateRows: nearby station keeps line row in sync with whole read; ok");
}

// The rows sent right after an edit carry a line's way back as the page was patched (`movedPaths`), though its
// timetable, on track the edit took apart, is still owed: the last waypoint past a last stop taken off.
{
  const a = new TrackApi(LON, LAT, true);
  a.set_cash(1e12);
  const r = new StateRows(), p = new PlatformLines();
  const e: RowEnv = { ...env, platformLine: (w, id, x, y, platform) => p.of(w, id, x, y, platform, 1), platformLineNow: (w, id, x, y, platform, changed) => p.peekOf(w, id, x, y, platform, 1, changed) };
  const readRows = () => {
    r.bind(a, "frame");
    r.begin(a);
    const edges = r.edges(a);
    p.sync(edges);
    const nodes = r.nodes(a, e);
    const lines = r.lines(a, e, nodes);
    p.setLines(lines);
    return { edges, nodes, lines };
  };
  assert(a.add_route(Float64Array.of(0, 0, 0, 0, 0, 0, 0, 6000, 0, 0), new Float64Array(), 2, false) === 0, "double track");
  /** the piece under `x`, and how far along it */
  const at = (x: number) => {
    const { edges, nodes } = readRows(), xs = new Map(nodes.map((n) => [n.id, n.x]));
    const edge = edges.find((d) => (xs.get(d.a)! - x) * (xs.get(d.b)! - x) < 0)!;
    return { edge: edge.id, at: (x - xs.get(edge.a)!) / (xs.get(edge.b)! - xs.get(edge.a)!) };
  };
  const stops = [300, 1500, 2700].map((x) => {
    assert(a.add_station(2, at(x).edge, x, 0, 120, `S${x}`) === 0, `station at ${x}`);
    return a.last_stations()[0];
  });
  const line = a.new_line_id();
  assert(a.set_line_with_trains(line, Uint32Array.from(stops), 4, 2, 0, 0, 0, "L") === 0, "line");
  const via = at(4200);
  assert(a.add_line_via(line, via.edge, 0, via.at) === 0, `waypoint: ${a.issue_kinds()}`);
  assert(a.construct_all() === 0, "build");
  a.settle_owed();
  const before = readRows().lines;
  a.set_answer_first(true);
  // (a waypoint's place on the line is the fourth of its six numbers)
  assert(a.take_place(line, a.line_vias(line)[3]) === 0 && !a.line_vias(line).length, `the waypoint off: ${a.issue_kinds()}`);
  assert(a.owes(), "its services are owed");
  const moved = movedPaths(a, new Map(before.map((l) => [l.id, l])));
  assert(typeof moved !== "string" && moved.lines[0]?.back?.length, `patched with a way back: ${JSON.stringify(moved)}`);
  const row = readRows().lines.find((l) => l.id === line)!;
  assert(a.owes() && !a.line_run_rows(line).length, "premise: the sim names no run rows yet");
  const back = JSON.stringify(moved.lines[0].back);
  assert(JSON.stringify(backPathOf(row.runRows)) === back, `the row's way back: ${backPathOf(row.runRows)} for ${back}`);
  a.settle_owed();
  const settled = readRows().lines.find((l) => l.id === line)!;
  assert(JSON.stringify(backPathOf(settled.runRows)) === back && settled.runRows!.own.length, "and keeps it once settled");
  console.log("stateRows: a line owed its timetable keeps its way back; ok");

  // a new line's second stop: its route is in the row while its trains are owed, which is what the map draws
  const fresh = a.new_line_id();
  assert(a.set_line_with_trains(fresh, Uint32Array.of(stops[0]), 4, 2, 0, 0, 0, "N") === 0, "one stop");
  a.settle_owed();
  readRows();
  assert(a.toggle_stop(fresh, stops[1]) === 0 && a.owes(), `second stop: ${a.issue_kinds()}`);
  const second = readRows().lines.find((l) => l.id === fresh)!;
  assert(a.owes() && !second.ok && second.path.length && drawnLine(second), `its route is in the row: ${JSON.stringify(second)}`);
  console.log("stateRows: a new line's route is in its row at its second stop; ok");

  // docs/architecture.md "Edits that owe services": while services are owed and the old track still stands, the row's
  // `runRows` still carries the old service's way back while `line_back_path` (and `movedPaths`) already names the new.
  {
    const ownBack = a.new_line_id();
    assert(a.set_line_with_trains(ownBack, Uint32Array.from(stops), 4, 2, 0, 0, 0, "B") === 0, "line B");
    const viaBack = at(900);
    assert(a.add_line_via(ownBack, viaBack.edge, 1, viaBack.at) === 0, `return waypoint: ${a.issue_kinds()}`);
    assert(a.construct_all() === 0, "build B");
    a.settle_owed();
    const beforeB = readRows().lines;
    const oldBack = backPathOf(beforeB.find((l) => l.id === ownBack)!.runRows);
    assert(oldBack.length > 0 && JSON.stringify(oldBack) === JSON.stringify([...a.line_back_path(ownBack)]), `premise: line B has a way back of its own: ${oldBack}`);
    a.set_answer_first(true);
    assert(a.toggle_stop(ownBack, stops[2]) === 0 && a.owes(), `last stop off: ${a.issue_kinds()}`);
    const newBack = [...a.line_back_path(ownBack)];
    assert(JSON.stringify(newBack) !== JSON.stringify(oldBack), `new way back differs: old ${oldBack}, new ${newBack}`);
    const owedRow = readRows().lines.find((l) => l.id === ownBack)!;
    assert(a.owes() && a.line_run_rows(ownBack).length > 0, "old track still stands so run rows remain");
    assert(JSON.stringify(backPathOf(owedRow.runRows)) === JSON.stringify(oldBack), `owed row keeps old way back: ${backPathOf(owedRow.runRows)} vs ${oldBack}`);
    a.settle_owed();
    const settledRow = readRows().lines.find((l) => l.id === ownBack)!;
    assert(JSON.stringify(backPathOf(settledRow.runRows)) === JSON.stringify(newBack), `settled row matches new way back: ${backPathOf(settledRow.runRows)} vs ${newBack}`);
    console.log("stateRows: owed row keeps old way back until settled; ok");
  }
}
