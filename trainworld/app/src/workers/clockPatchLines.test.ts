// T-4451 TS-1: Pure TS tests for `movedPaths` and `applyLinePatch` covering gone lines (A2a),
// breaking deletes while owed or settled (A2b), and NEED_SETTLE retry for mended/partly-built/return-run lines.
// Run with: npx vite-node src/workers/clockPatchLines.test.ts
import type { TrackApi } from "../wasm/track/sim";
import type { ClockLine } from "./protocol";
import { LINE_INFO_STRIDE } from "./infoRows";
import { applyLinePatch, movedPaths, NEED_SETTLE } from "./clockPatchLines";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

interface FakeLine {
  id: number;
  ok: boolean;
  running: boolean;
  broken: boolean;
  path: number[];
  stops: number[];
  backStops?: number[];
  part?: number[];
  runPath?: number[];
  runStops?: number[];
  runRows?: number[];
  backPath?: number[];
  bus?: boolean;
}

function makeLineRow(id: number, overrides: Partial<ClockLine> = {}): ClockLine {
  return {
    id,
    name: `Line ${id}`,
    letter: `${id}`,
    group: 0,
    groupName: "",
    groupSymbol: "",
    groupColour: "",
    outer: [],
    colour: "#ff0000",
    ok: true,
    running: true,
    broken: false,
    tph: [6, 4, 2],
    cars: 4,
    carsSet: 4,
    lengthM: 1000,
    roundTrip: [600, 600, 600],
    trains: [2, 2, 1],
    auto: [false, false, false],
    delay: [0, 0, 0],
    dwell: 20,
    turnaround: 60,
    stops: [1, 2],
    path: [10, 12],
    fromStart: [[0, 300], [0, 300], [0, 300]],
    stopS: [[0, 1000], [0, 1000]],
    fast: false,
    tram: false,
    stretchSpeeds: [],
    waterM: 0,
    shift: 0,
    passed: [],
    reversals: [],
    endTurns: [],
    ways: [],
    oneStops: [],
    hand: 0,
    exact: false,
    visits: [],
    upkeep: 0,
    limit: 0,
    fareDist: false,
    weekend: [],
    restTph: [],
    tphP: [],
    periods: 0,
    periodsOwn: 0,
    hours: [],
    hoursOwn: false,
    ...overrides,
  } as ClockLine;
}

function makeFakeApi(opts: { noted: number[]; owes: boolean; live: FakeLine[] }): TrackApi {
  const byId = new Map(opts.live.map((l) => [l.id, l]));
  return {
    peek_changed_lines: () => Uint32Array.from(opts.noted),
    owes: () => opts.owes,
    is_bus: (id: number) => !!byId.get(id)?.bus,
    is_ferry: () => false,
    lines_info: () => {
      const out = new Float64Array(opts.live.length * LINE_INFO_STRIDE);
      opts.live.forEach((l, idx) => {
        const base = idx * LINE_INFO_STRIDE;
        out[base] = l.id;
        out[base + 2] = l.ok ? 1 : 0;
        out[base + 3] = l.running ? 1 : 0;
        out[base + 4] = l.broken ? 1 : 0;
      });
      return out;
    },
    line_broken: (id: number) => byId.get(id)?.broken ?? false,
    line_path: (id: number) => Uint32Array.from(byId.get(id)?.path ?? []),
    line_part: (id: number) => Uint32Array.from(byId.get(id)?.part ?? []),
    line_run_path: (id: number) => Uint32Array.from(byId.get(id)?.runPath ?? byId.get(id)?.path ?? []),
    line_run_rows: (id: number) => Float64Array.from(byId.get(id)?.runRows ?? []),
    line_back_path: (id: number) => Uint32Array.from(byId.get(id)?.backPath ?? []),
    line_stops: (id: number) => Uint32Array.from(byId.get(id)?.stops ?? []),
    line_back_stops: (id: number) => Uint32Array.from(byId.get(id)?.backStops ?? []),
    line_run_stops: (id: number) => Uint32Array.from(byId.get(id)?.runStops ?? byId.get(id)?.stops ?? []),
  } as unknown as TrackApi;
}

// 1. A2a: deleting a running rail line, an empty line, and a broken line while owed -> goneLines
{
  const l1 = makeLineRow(1, { path: [10, 12] });
  const l2 = makeLineRow(2, { path: [], stops: [], ok: false, running: false });
  const l3 = makeLineRow(3, { path: [20], broken: true, ok: false, running: false });
  const l4 = makeLineRow(4, { path: [30, 32] });
  const posted = new Map([[1, l1], [2, l2], [3, l3], [4, l4]]);
  const api = makeFakeApi({
    noted: [1, 2, 3],
    owes: true,
    live: [{ id: 4, ok: true, running: true, broken: false, path: [30, 32], stops: [1, 2] }],
  });
  const res = movedPaths(api, posted);
  assert(typeof res !== "string", `expected MovedLines, got miss: ${res}`);
  assert(res.lines.length === 0, `expected no moved lines, got ${res.lines.length}`);
  assert(JSON.stringify(res.goneLines) === JSON.stringify([1, 2, 3]), `unexpected goneLines: ${JSON.stringify(res.goneLines)}`);

  const patched = applyLinePatch([l1, l2, l3, l4], res.lines, res.goneLines);
  assert(patched.length === 1 && patched[0].id === 4, `applyLinePatch should leave only line 4, got ${patched.map((x) => x.id)}`);
}

// 2. A2b: breaking delete while owed (running line + partly-built line) -> broken patch without settling
{
  const l1 = makeLineRow(1, {
    path: [10, 12],
    runRows: { mirror: false, runsOn: [false, false], own: [5, 0, 0, 1, 0, 0, -1], back: [5, 0, 0, 1, 1, 0, -1], faded: [] },
  });
  const l2 = makeLineRow(2, { path: [20], planPath: [20, 22], planStops: [1, 2, 3], stopStart: 0 });
  const posted = new Map([[1, l1], [2, l2]]);
  const api = makeFakeApi({
    noted: [1, 2],
    owes: true,
    live: [
      { id: 1, ok: true, running: true, broken: true, path: [10], stops: [1, 2] },
      { id: 2, ok: true, running: true, broken: true, path: [], stops: [1, 2, 3] },
    ],
  });
  const res = movedPaths(api, posted);
  assert(typeof res !== "string", `expected broken patch without settling, got: ${res}`);
  assert(res.goneLines.length === 0, "expected no goneLines");
  assert(res.lines.length === 2, `expected 2 broken lines, got ${res.lines.length}`);
  assert(res.lines[0].id === 1 && res.lines[0].broken === true && JSON.stringify(res.lines[0].path) === "[10]", "line 1 broken patch");
  assert(res.lines[1].id === 2 && res.lines[1].broken === true && JSON.stringify(res.lines[1].path) === "[]", "line 2 broken patch");

  const patched = applyLinePatch([l1, l2], res.lines, res.goneLines);
  assert(patched.length === 2, "both broken lines remain");
  for (const p of patched) {
    assert(p.broken === true && p.ok === false && p.running === false, `line ${p.id} flags`);
    assert(p.planPath === undefined && p.runRows === undefined, `line ${p.id} planPath/runRows cleared`);
  }
  assert(JSON.stringify(patched[0].path) === "[10]" && JSON.stringify(patched[1].path) === "[]", "broken paths applied");
}

// 3. A2b: breaking delete when owes === false (e.g. after settle retry) still patches cleanly
{
  const l1 = makeLineRow(1, { path: [10, 12] });
  const posted = new Map([[1, l1]]);
  const api = makeFakeApi({
    noted: [1],
    owes: false,
    live: [{ id: 1, ok: false, running: false, broken: true, path: [10], stops: [1, 2] }],
  });
  const res = movedPaths(api, posted);
  assert(typeof res !== "string" && res.lines.length === 1 && res.lines[0].broken === true, `expected broken patch after settle, got ${JSON.stringify(res)}`);
}

// 4. A2b: mended line, partly-built line, or backStops line while owed -> NEED_SETTLE, then succeeds after settle
{
  const mended = makeLineRow(1, { broken: true, ok: false, running: false, path: [10] });
  const apiOwed = makeFakeApi({
    noted: [1],
    owes: true,
    live: [{ id: 1, ok: false, running: false, broken: false, path: [10, 12], stops: [1, 2] }],
  });
  assert(movedPaths(apiOwed, new Map([[1, mended]])) === NEED_SETTLE, "mended line while owed must request settle");

  const partLine = makeLineRow(2, { path: [20], planPath: [20, 22], stops: [1, 2], planStops: [1, 2, 3], stopStart: 0 });
  const partApiOwed = makeFakeApi({
    noted: [2],
    owes: true,
    live: [{ id: 2, ok: true, running: true, broken: false, path: [20, 24, 22], runPath: [20, 24], part: [0, 2, 0, 2], stops: [1, 2, 3], runStops: [1, 2] }],
  });
  assert(movedPaths(partApiOwed, new Map([[2, partLine]])) === NEED_SETTLE, "partly-built line while owed must request settle");
  const partApiSettled = makeFakeApi({
    noted: [2],
    owes: false,
    live: [{ id: 2, ok: true, running: true, broken: false, path: [20, 24, 22], runPath: [20, 24], part: [0, 2, 0, 2], stops: [1, 2, 3], runStops: [1, 2] }],
  });
  const settledRes = movedPaths(partApiSettled, new Map([[2, partLine]]));
  assert(typeof settledRes !== "string" && settledRes.lines.length === 1, "settled partly-built line patches");
  assert(JSON.stringify(settledRes.lines[0].path) === "[20,24]" && JSON.stringify(settledRes.lines[0].planPath) === "[20,24,22]", "partly-built paths");

  const backLine = makeLineRow(3, { path: [30], stops: [1, 2], backStops: [2, 1] });
  const backApiOwed = makeFakeApi({
    noted: [3],
    owes: true,
    live: [{ id: 3, ok: true, running: true, broken: false, path: [30, 32], stops: [1, 2], backStops: [2, 1] }],
  });
  assert(movedPaths(backApiOwed, new Map([[3, backLine]])) === NEED_SETTLE, "backStops line while owed must request settle");
}

// 5. Already-broken line staying broken while owed does not trigger NEED_SETTLE
{
  const l1 = makeLineRow(1, { broken: true, ok: false, running: false, path: [10, 12] });
  const api = makeFakeApi({
    noted: [1],
    owes: true,
    live: [{ id: 1, ok: false, running: false, broken: true, path: [10], stops: [1, 2] }],
  });
  const res = movedPaths(api, new Map([[1, l1]]));
  assert(typeof res !== "string" && res.lines.length === 1 && !res.lines[0].broken, `still-broken line path update: ${JSON.stringify(res)}`);
}

// 6. Still-refused cases: new line, ALL noted, bus/BRT line update, blueprint -> partly-built
{
  const l1 = makeLineRow(1);
  const cameWent = movedPaths(makeFakeApi({ noted: [99], owes: false, live: [] }), new Map([[1, l1]]));
  assert(typeof cameWent !== "string" && !cameWent.lines.length && !cameWent.goneLines.length && !cameWent.newLines.length, "a line that came and went patches nothing");
  assert(movedPaths(makeFakeApi({ noted: [0xffffffff], owes: false, live: [] }), new Map([[1, l1]])) === "every line noted", "ALL noted refused");
  const busLine = makeLineRow(5, { ok: true, running: false, bus: { built: false, ferry: false, brt: false, brtBp: false } as unknown as ClockLine["bus"] });
  const busConstructed = makeFakeApi({ noted: [5], owes: false, live: [{ id: 5, ok: true, running: true, broken: false, path: [], stops: [] }] });
  assert(movedPaths(busConstructed, new Map([[5, busLine]])) === "line 5 bus", "live bus/BRT construct falls back to full state");
  const busDeleted = makeFakeApi({ noted: [5], owes: true, live: [] });
  const busDelRes = movedPaths(busDeleted, new Map([[5, busLine]]));
  assert(typeof busDelRes !== "string" && JSON.stringify(busDelRes.goneLines) === "[5]", "deleted bus line still patches via goneLines");
  const bpLine = makeLineRow(6, { ok: true, running: false, path: [10, 12, 14], stops: [1, 2, 3] });
  const nowPart = makeFakeApi({ noted: [6], owes: false, live: [{ id: 6, ok: true, running: true, broken: false, path: [10, 12, 14], runPath: [10, 12], part: [0, 2, 0, 2], stops: [1, 2, 3], runStops: [1, 2] }] });
  assert(movedPaths(nowPart, new Map([[6, bpLine]])) === "line 6's stops", "blueprint -> partly-built refuses patch");
}

// 7. Sequential patches: break line 1, then delete line 1 -> absent from result
{
  const l1 = makeLineRow(1, { path: [10, 12] });
  const l2 = makeLineRow(2, { path: [20, 22] });
  const afterBreak = applyLinePatch([l1, l2], [{ id: 1, path: [10], broken: true }]);
  assert(afterBreak.length === 2 && afterBreak[0].broken === true, "step 1 broke line 1");
  const afterDelete = applyLinePatch(afterBreak, undefined, [1]);
  assert(afterDelete.length === 1 && afterDelete[0].id === 2, "step 2 deleted line 1");
}

// 8. Undo right after a fast delete: id in patchedLines refuses incremental patch (not NEED_SETTLE)
{
  const l1 = makeLineRow(1, { path: [10, 12] });
  const posted = new Map([[1, l1]]);
  const patchedLines = new Set<number>();

  const delApi = makeFakeApi({ noted: [1], owes: true, live: [] });
  const delRes = movedPaths(delApi, posted, patchedLines);
  assert(typeof delRes !== "string" && JSON.stringify(delRes.goneLines) === "[1]", "fast delete patches line 1 out");
  for (const id of delRes.goneLines) patchedLines.add(id);

  const undoApi = makeFakeApi({
    noted: [1],
    owes: false,
    live: [{ id: 1, ok: true, running: true, broken: false, path: [10, 12], stops: [1, 2] }],
  });
  const undoRes = movedPaths(undoApi, posted, patchedLines);
  assert(typeof undoRes === "string" && undoRes !== NEED_SETTLE, `undo after fast delete must refuse patch without NEED_SETTLE, got: ${JSON.stringify(undoRes)}`);

  // After full state posts (patchedLines cleared), fast delete works normally again
  patchedLines.clear();
  const nextDel = movedPaths(delApi, posted, patchedLines);
  assert(typeof nextDel !== "string" && JSON.stringify(nextDel.goneLines) === "[1]", "fast delete works again after patchedLines cleared");
}

// 9. Undo right after a fast breaking delete: id in patchedLines refuses incremental patch (not NEED_SETTLE)
{
  const l1 = makeLineRow(1, {
    path: [10, 12],
    runRows: { mirror: false, runsOn: [false, false], own: [5, 0, 0, 1, 0, 0, -1], back: [5, 0, 0, 1, 1, 0, -1], faded: [] },
  });
  const posted = new Map([[1, l1]]);
  const patchedLines = new Set<number>();

  const breakApi = makeFakeApi({
    noted: [1],
    owes: true,
    live: [{ id: 1, ok: true, running: true, broken: true, path: [10], stops: [1, 2] }],
  });
  const breakRes = movedPaths(breakApi, posted, patchedLines);
  assert(typeof breakRes !== "string" && breakRes.lines.length === 1 && breakRes.lines[0].broken === true, "fast breaking delete patches line 1");
  for (const l of breakRes.lines) patchedLines.add(l.id);

  const undoApi = makeFakeApi({
    noted: [1],
    owes: false,
    live: [{ id: 1, ok: true, running: true, broken: false, path: [10, 12], stops: [1, 2], runRows: [5, 0, 0, 1, 0, 0, -1, -1, 5, 0, 0, 1, 1, 0, -1] }],
  });
  const undoRes = movedPaths(undoApi, posted, patchedLines);
  assert(typeof undoRes === "string" && undoRes !== NEED_SETTLE, `undo after fast breaking delete must refuse patch without NEED_SETTLE, got: ${JSON.stringify(undoRes)}`);

  // After full state posts (patchedLines cleared), subsequent fast breaking delete works normally again
  patchedLines.clear();
  const nextBreak = movedPaths(breakApi, posted, patchedLines);
  assert(typeof nextBreak !== "string" && nextBreak.lines.length === 1 && nextBreak.lines[0].broken === true, "fast breaking delete works again after patchedLines cleared");
}

// 10. TS-2 A4 Construct: blueprint rail line starts running (same path) + patchedLines undo guard
{
  const bp = makeLineRow(10, { ok: true, running: false, path: [10, 12], stops: [1, 2] });
  const posted = new Map([[10, bp]]);
  const patchedLines = new Set<number>();

  const constructApi = makeFakeApi({
    noted: [10],
    owes: false,
    live: [{ id: 10, ok: true, running: true, broken: false, path: [10, 12], stops: [1, 2] }],
  });
  const res = movedPaths(constructApi, posted, patchedLines);
  assert(typeof res !== "string" && res.lines.length === 1, `expected blueprint->running patch, got ${JSON.stringify(res)}`);
  assert(res.lines[0].ok === true && res.lines[0].running === true && !res.lines[0].clearPlan, `unexpected patch fields: ${JSON.stringify(res.lines[0])}`);
  for (const l of res.lines) patchedLines.add(l.id);

  const patched = applyLinePatch([bp], res.lines, res.goneLines);
  assert(patched.length === 1 && patched[0].ok === true && patched[0].running === true, "applyLinePatch marks constructed line running");

  // Immediate undo before full state posts: patchedLines refuses incremental patch cleanly
  const undoApi = makeFakeApi({
    noted: [10],
    owes: false,
    live: [{ id: 10, ok: true, running: false, broken: false, path: [10, 12], stops: [1, 2] }],
  });
  const undoRes = movedPaths(undoApi, posted, patchedLines);
  assert(typeof undoRes === "string" && undoRes !== NEED_SETTLE, `undo after fast Construct must refuse patch without NEED_SETTLE, got ${JSON.stringify(undoRes)}`);

  patchedLines.clear();
  const again = movedPaths(constructApi, posted, patchedLines);
  assert(typeof again !== "string" && again.lines.length === 1 && again.lines[0].running === true, "fast Construct works again after patchedLines cleared");
}

// 11. TS-2 A4 Construct: partly-built rail line finishes its planPath -> clearPlan
{
  const partLine = makeLineRow(11, {
    ok: true,
    running: true,
    path: [10, 12],
    planPath: [10, 12, 14],
    stops: [1, 2],
    planStops: [1, 2, 3],
    stopStart: 0,
  });
  const finishedApi = makeFakeApi({
    noted: [11],
    owes: false,
    live: [{ id: 11, ok: true, running: true, broken: false, path: [10, 12, 14], stops: [1, 2, 3] }],
  });
  const res = movedPaths(finishedApi, new Map([[11, partLine]]));
  assert(typeof res !== "string" && res.lines.length === 1, `expected clearPlan patch, got ${JSON.stringify(res)}`);
  assert(res.lines[0].clearPlan === true && JSON.stringify(res.lines[0].path) === "[10,12,14]", `clearPlan patch: ${JSON.stringify(res.lines[0])}`);

  const patched = applyLinePatch([partLine], res.lines, res.goneLines);
  assert(patched[0].planPath === undefined && patched[0].planStops === undefined && patched[0].stopStart === undefined, "plan fields cleared");
  assert(JSON.stringify(patched[0].path) === "[10,12,14]" && JSON.stringify(patched[0].stops) === "[1,2,3]", "full path and stops applied");
}

// 12. Finding 3: unchanged noted bus/ferry line keeps fast patch; owed bus settles first; changed bus falls back
{
  const busLine = makeLineRow(12, { ok: true, running: true, path: [], stops: [], bus: { built: true, ferry: false, brt: false, brtBp: false } as unknown as ClockLine["bus"] });
  const unchangedSettled = makeFakeApi({ noted: [12], owes: false, live: [{ id: 12, ok: true, running: true, broken: false, path: [], stops: [] }] });
  const res = movedPaths(unchangedSettled, new Map([[12, busLine]]));
  assert(typeof res !== "string" && res.lines.length === 0 && res.goneLines.length === 0, `unchanged bus line should keep fast patch, got ${JSON.stringify(res)}`);

  const unchangedOwed = makeFakeApi({ noted: [12], owes: true, live: [{ id: 12, ok: true, running: true, broken: false, path: [], stops: [] }] });
  assert(movedPaths(unchangedOwed, new Map([[12, busLine]])) === NEED_SETTLE, "noted bus line while owed settles before deciding");

  const changedBus = makeFakeApi({ noted: [12], owes: false, live: [{ id: 12, ok: true, running: false, broken: false, path: [], stops: [] }] });
  assert(movedPaths(changedBus, new Map([[12, busLine]])) === "line 12 bus", "changed bus line still falls back to full state");
}

// 13. TS-3 A5 New line: a rail line new to the page comes whole (`newLines`, from `newRow`), once per posted state;
// without `newRow`, or a bus line, or while owed, it is refused or settles first
{
  const l1 = makeLineRow(1);
  const posted = new Map([[1, l1]]);
  const live = [{ id: 1, ok: true, running: true, broken: false, path: [10, 12], stops: [1, 2] }, { id: 7, ok: true, running: true, broken: false, path: [20, 22], stops: [3, 4] }];
  const rowOf = (li: Float64Array, i: number) => makeLineRow(li[i], { path: [20, 22], stops: [3, 4] });
  const addApi = makeFakeApi({ noted: [7], owes: false, live });
  const patchedLines = new Set<number>();
  const res = movedPaths(addApi, posted, patchedLines, rowOf);
  assert(typeof res !== "string" && res.newLines.length === 1 && res.newLines[0].id === 7 && !res.lines.length, `new line row: ${JSON.stringify(res)}`);
  for (const l of res.newLines) patchedLines.add(l.id);
  const patched = applyLinePatch([l1], res.lines, res.goneLines, res.newLines);
  assert(patched.length === 2 && patched[1].id === 7 && JSON.stringify(patched[1].path) === "[20,22]", "applyLinePatch appends the new line");

  // an undo before the state posts: refused cleanly, not settled
  const undoRes = movedPaths(makeFakeApi({ noted: [7], owes: false, live: [live[0]] }), posted, patchedLines, rowOf);
  assert(typeof undoRes === "string" && undoRes !== NEED_SETTLE, `undo after a new line's patch must refuse, got ${JSON.stringify(undoRes)}`);

  assert(movedPaths(addApi, posted) === "line 7 new", "no row maker: refused");
  assert(movedPaths(makeFakeApi({ noted: [7], owes: true, live }), posted, undefined, rowOf) === NEED_SETTLE, "owed: settle first");
  const busApi = makeFakeApi({ noted: [7], owes: false, live: [live[0], { ...live[1], bus: true }] });
  assert(movedPaths(busApi, posted, undefined, rowOf) === "line 7 new", "a new bus line waits for the state");
}

console.log("clockPatchLines.test.ts: all assertions passed");
