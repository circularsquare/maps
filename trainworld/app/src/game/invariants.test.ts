// T-5440: each track, station, line and edit rule `invariants.ts` checks fires on the shape that breaks it and on no
// other, a break is logged once while it lasts, only on dev servers and localhost, and the log stays bounded.
// Run with: npx vite-node src/game/invariants.test.ts
import { editViolations, InvariantLog, localOrDev, stateViolations, TOLD_MAX, type StateRows, type Violation } from "./invariants";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

type Rows = { edges: StateRows["edges"][number][]; nodes: StateRows["nodes"][number][]; lines: StateRows["lines"][number][] };
/** two stations, 1 and 2, on piece 10 of two tracks, and a line running between them */
function good(): Rows {
  return {
    edges: [{ id: 10, a: 1, b: 2, tracks: 2 }],
    nodes: [
      { id: 1, platform: 200, slotsOn: 10, placeSlots: [7, 0, 8, 1], slots: [0], plannedSlots: [1] },
      { id: 2, platform: 200 },
      { id: 3, platform: 100, anchor: 10, placeSlots: [9, 1], slots: [1] },
    ],
    lines: [{ id: 5, running: true, ok: true, stops: [1, 2], path: [20] }],
  };
}
const rules = (s: Rows) => stateViolations(s).map((v) => v.rule).sort();
const only = (s: Rows, rule: string) => {
  const got = rules(s);
  assert(got.length === 1 && got[0] === rule, `expected only ${rule}, got ${JSON.stringify(stateViolations(s))}`);
};

assert(rules(good()).length === 0, `a sound network breaks nothing: ${JSON.stringify(stateViolations(good()))}`);
{ const s = good(); s.nodes[0].slotsOn = 11; only(s, "station.piece-missing"); }
{ const s = good(); s.edges.push({ id: 11, a: 4, b: 2, tracks: 2 }); s.nodes[0].slotsOn = 11; only(s, "station.piece-not-at-node"); }
{ const s = good(); s.nodes[2].slots = [1, 2]; only(s, "station.slot-out-of-range"); }
{ const s = good(); s.nodes[2].placeSlots = [9, 1, 9, 3]; s.nodes[2].slots = [1, 3]; only(s, "station.slot-out-of-range"); }
{ const s = good(); s.nodes[0].plannedSlots = undefined; only(s, "station.platform-no-box"); }
{ const s = good(); s.nodes[0].port = [0, 0]; s.nodes[0].slotsOn = 99; assert(!rules(s).length, "a port has no box piece to check"); }
{ const s = good(); s.lines[0].stops = [1, 4]; only(s, "line.stop-missing"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], backStops: [2, 4] }; only(s, "line.stop-missing"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], planStops: [3, 1, 2], stopStart: 1 }; assert(!rules(s).length, "a partly built line running the plan's part at stopStart is sound"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], planStops: [3, 1, 2], stopStart: 0 }; only(s, "line.plan-mismatch"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], planStops: [3, 1], stopStart: 1 }; only(s, "line.plan-mismatch"); }
{ const s = good(); s.lines[0].path = [24]; only(s, "line.path-edge-missing"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], planPath: [20, 26] }; only(s, "line.path-edge-missing"); }
{ const s = good(); s.lines[0].path = []; only(s, "line.empty-run"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], running: false, ok: false, path: [] }; assert(!rules(s).length, "a broken line with no path is the player's to fix, not a glitch"); }
{ const s = good(); s.nodes[1] = { ...s.nodes[1], port: [0, 0] }; s.lines[0].path = []; assert(!rules(s).length, "a ferry runs on no track"); }
{ const s = good(); s.lines[0] = { ...s.lines[0], bus: { built: true, route: [] } as unknown as StateRows["lines"][number]["bus"], path: [] }; assert(!rules(s).length, "a bus runs on no track"); }
// the lookups are emptied after each check: a piece only the last state had is gone from the next
{
  const last = good();
  last.edges.push({ id: 11, a: 1, b: 2, tracks: 2 });
  stateViolations(last);
  const s = good();
  s.nodes[0].slotsOn = 11;
  only(s, "station.piece-missing");
}

// a sound state allocates no violation list (the shared empty one), and a big one checks quickly
assert(stateViolations(good()) === stateViolations(good()), "a sound state returns the shared empty list");
{
  const n = 200_000, big: Rows = { edges: [], nodes: [], lines: [] };
  for (let i = 0; i < n; i++) {
    big.edges.push({ id: i, a: i, b: i + 1, tracks: 2 });
    big.nodes.push({ id: i, platform: 200, slotsOn: i, placeSlots: [7, 0, 8, 1], slots: [0], plannedSlots: [1] });
  }
  for (let i = 0; i < n / 10; i++) big.lines.push({ id: i, running: true, ok: true, stops: [i, i + 1], planStops: [i, i + 1], stopStart: 0, path: [2 * i], planPath: [2 * i] });
  const t0 = performance.now(), got = stateViolations(big), ms = performance.now() - t0;
  assert(got.length === 0, `the big sound state breaks nothing: ${JSON.stringify(got.slice(0, 3))}`);
  console.log(`invariants: ${n} pieces and stations, ${n / 10} lines checked in ${ms.toFixed(1)} ms`);
}

assert(editViolations("removeEdge", 1, 3, ["Cash"]).length === 0, "a refusal with a reason is sound");
assert(editViolations("removeEdge", 1, 3, [])[0]?.rule === "edit.refused-no-reason", "a refusal with no reason is flagged");
assert(editViolations("edgesTracks", 2, 0, [], 4)[0]?.rule === "edit.skipped-no-reason", "edgesTracks leaving pieces out with no reason is flagged");
assert(editViolations("edgesTracks", 2, 0, ["Station"], 4).length === 0, "edgesTracks saying why is sound");
for (const op of ["edgesLevel", "edgesKind", "rebuild", "upgradeAllLegacyStations"]) {
  assert(editViolations(op, 2, 0, [], 4).length === 0, `${op} passing over pieces is normal play (its notice gives the count)`);
}
assert(editViolations("edgesLevel", 2, 0, []).length === 0, "an accepted edit is sound");
assert(editViolations("removeEdge", 1, 3, [])[0].id === editViolations("removeEdge", 9, 4, [])[0].id, "an edit's id leaves out its seq");

const lines: string[] = [];
const told = () => lines.length;
const sink = { warn: (m: string) => lines.push(`warn ${m}`), error: (m: string) => lines.push(`error ${m}`) };
const log = new InvariantLog(sink, true);
const a: Violation = { rule: "station.piece-missing", id: "station 1", cause: "piece 11" };
const b: Violation = { rule: "line.empty-run", id: "line 5", cause: "running with 2 stops and 0 path entries" };
assert(log.snapshot("state", [a, a]).length === 1 && told() === 1 && lines[0].startsWith("error [invariant] station.piece-missing station 1: piece 11"), `a new break is logged once: ${lines}`);
assert(log.snapshot("state", [a, b]).length === 1 && told() === 2, "a lasting break is not logged again");
log.snapshot("state", [b]);
assert(log.snapshot("state", [a, b]).length === 1 && told() === 3, "a break that comes back is logged again");
const [e] = editViolations("removeEdge", 1, 3, []);
assert(log.event(e) && !log.event(e) && told() === 4 && lines[3].startsWith("warn "), "an event is logged once, at its rule's level");
for (let seq = 2; seq < 50; seq++) for (const v of editViolations("removeEdge", seq, 3 + (seq % 5), [])) log.event(v);
assert(told() === 4, "the same edit refused again, at another seq or code, is not logged again");
for (let i = 0; i < TOLD_MAX * 3; i++) log.event({ rule: "pack.unreachable", id: `pack z${i}`, cause: "404" });
assert(log.toldCount === TOLD_MAX, `the told events stay bounded: ${log.toldCount}`);

// logged on dev servers and localhost (built 8800 included, a page's or a worker's `location`), never on the live site
assert(localOrDev(false, "localhost") && localOrDev(false, "127.0.0.1"), "a built localhost:8800 bundle logs");
assert(localOrDev(true, "anita.garden") && localOrDev(true, undefined), "a dev server logs");
assert(!localOrDev(false, "anita.garden") && !localOrDev(false, undefined), "the live site and no location do not log");
{
  const quiet: string[] = [], off = new InvariantLog({ warn: (m: string) => quiet.push(m), error: (m: string) => quiet.push(m) }, false);
  off.snapshot("state", [a]);
  off.event(e);
  assert(!quiet.length && off.toldCount === 0, "an off log says and keeps nothing");
}
console.log("invariants: ok");
