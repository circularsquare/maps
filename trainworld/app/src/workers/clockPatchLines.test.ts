// T-4451 TS-1: Pure TS tests for `movedPaths` and `applyLinePatch` covering gone lines (A2a),
// breaking deletes while owed or settled (A2b), and NEED_SETTLE retry for mended/return-run lines.
// Run with: npx vite-node src/workers/clockPatchLines.test.ts
import type { TrackApi } from "../wasm/track/sim";
import type { ClockLine } from "./protocol";
import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";
import { applyLinePatch, drawnLine, linePatchDiffers, lineStatus, movedPaths, NEED_SETTLE } from "./clockPatchLines";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

for (const [row, expected] of [
  [{}, "owed"],
  [{ stops: [1] }, "planned"],
  [{ broken: true }, "broken"],
  [{ broken: true, ok: true }, "broken"],
  [{ ok: true }, "planned"],
  [{ ok: true, inactive: true }, "inactive"],
  [{ ok: true, running: true }, "running"],
] satisfies [Partial<ClockLine>, string][]) {
  const line = makeLineRow(1, { ok: false, running: false, ...row });
  assert(lineStatus(line) === expected, `expected ${expected} for ${JSON.stringify(row)}`);
}

for (const [row, drawn] of [
  [{}, true],
  [{ path: [] }, false],
  [{ stops: [1] }, false],
  [{ broken: true }, false],
  [{ inactive: true }, false],
  [{ bus: { ferry: false } as unknown as ClockLine["bus"] }, false],
  [{ ok: true }, true],
  [{ ok: true, broken: true }, true],
] satisfies [Partial<ClockLine>, boolean][]) {
  const line = makeLineRow(1, { ok: false, running: false, ...row });
  assert(drawnLine(line) === drawn, `expected drawn ${drawn} for ${JSON.stringify(row)}`);
}

interface FakeLine {
  id: number;
  ok: boolean;
  running: boolean;
  broken: boolean;
  path: number[];
  stops: number[];
  backStops?: number[];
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
    lapM: 2000,
    turnEnds: 2,
    stopDwellS: 0,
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
    type: "train",
    tram: false,
    stretchSpeeds: [],
    waterM: 0,
    shift: 0,
    passed: [],
    reversals: [],
    endTurns: [],
    ways: [],
    oneStops: [],
    exact: false,
    visits: [],
    upkeep: 0,
    limit: 0,
    fareDist: false,
    weekend: [],
    restTph: [],
    tphP: [],
    runRates: [],
    periods: 0,
    periodsOwn: 0,
    hours: [],
    hoursOwn: false,
    ...overrides,
  } as ClockLine;
}

function makeFakeApi(opts: { noted: number[]; edited?: number[]; stamped?: number[]; owes: boolean; live: FakeLine[] }): TrackApi {
  const byId = new Map(opts.live.map((l) => [l.id, l]));
  return {
    peek_noted_lines: () => Uint32Array.from(opts.noted),
    peek_edited_lines: () => Uint32Array.from(opts.edited ?? opts.noted),
    line_moved: (id: number) => (opts.stamped ?? opts.noted).includes(id),
    owes: () => opts.owes,
    is_bus: (id: number) => !!byId.get(id)?.bus,
    is_ferry: () => false,
    lines_info_of: (ids: Uint32Array) => {
      const live = opts.live.filter((l) => ids.includes(l.id));
      const out = new Float64Array(live.length * LINE_INFO_STRIDE);
      live.forEach((l, idx) => {
        const base = idx * LINE_INFO_STRIDE;
        out[base] = l.id;
        out[base + LINE_COL.ok] = l.ok ? 1 : 0;
        out[base + LINE_COL.running] = l.running ? 1 : 0;
        out[base + LINE_COL.broken] = l.broken ? 1 : 0;
      });
      return out;
    },
    line_broken: (id: number) => byId.get(id)?.broken ?? false,
    line_path: (id: number) => Uint32Array.from(byId.get(id)?.path ?? []),
    line_back_path: (id: number) => Uint32Array.from(byId.get(id)?.backPath ?? []),
    line_stops: (id: number) => Uint32Array.from(byId.get(id)?.stops ?? []),
    line_back_stops: (id: number) => Uint32Array.from(byId.get(id)?.backStops ?? []),
    line_exact_asymmetric: () => false,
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

// 2. A2b: breaking delete while owed (running line) -> broken patch without settling
{
  const l1 = makeLineRow(1, {
    path: [10, 12],
    runRows: { mirror: false, runsOn: [false, false], places: [[], []], own: [5, 0, 0, 1, 0, 0, -1], back: [5, 0, 0, 1, 1, 0, -1], throat: [0, 0], alt: [], walks: [] },
  });
  const posted = new Map([[1, l1]]);
  const api = makeFakeApi({
    noted: [1],
    owes: true,
    live: [
      { id: 1, ok: true, running: true, broken: true, path: [10], stops: [1, 2] },
    ],
  });
  const res = movedPaths(api, posted);
  assert(typeof res !== "string", `expected broken patch without settling, got: ${res}`);
  assert(res.goneLines.length === 0, "expected no goneLines");
  assert(res.lines.length === 1, `expected 1 broken line, got ${res.lines.length}`);
  assert(res.lines[0].id === 1 && res.lines[0].broken === true && JSON.stringify(res.lines[0].path) === "[10]", "line 1 broken patch");

  const patched = applyLinePatch([l1], res.lines, res.goneLines);
  assert(patched.length === 1, "broken line remains");
  assert(patched[0].broken === true && patched[0].ok === false && patched[0].running === false, "line 1 flags");
  assert(patched[0].runRows === undefined, "line 1 runRows cleared");
  assert(JSON.stringify(patched[0].path) === "[10]", "broken path applied");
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

// 4. A2b: mended line or backStops line while owed -> NEED_SETTLE
{
  const mended = makeLineRow(1, { broken: true, ok: false, running: false, path: [10] });
  const apiOwed = makeFakeApi({
    noted: [1],
    owes: true,
    live: [{ id: 1, ok: false, running: false, broken: false, path: [10, 12], stops: [1, 2] }],
  });
  apiOwed.line_moved = () => { throw new Error("owed mended line should not read stamps"); };
  assert(movedPaths(apiOwed, new Map([[1, mended]])) === NEED_SETTLE, "mended line while owed must request settle");

  const backLine = makeLineRow(3, { path: [30], stops: [1, 2], backStops: [2, 1] });
  const backOpts = {
    noted: [3],
    owes: true,
    live: [{ id: 3, ok: true, running: true, broken: false, path: [30, 32], stops: [1, 2], backStops: [2, 1] }],
  };
  const posted = new Map([[3, backLine]]);
  assert(movedPaths(makeFakeApi(backOpts), posted) === NEED_SETTLE, "backStops line while owed must request settle");
  const skipped = movedPaths(makeFakeApi({ ...backOpts, stamped: [] }), posted);
  assert(typeof skipped !== "string" && !skipped.lines.length, "unchanged return service should not settle or patch");
  const moved = makeFakeApi({ ...backOpts, edited: [] });
  moved.line_moved = () => { throw new Error("a line only the train work moved should not be stamped"); };
  const waits = movedPaths(moved, posted);
  assert(typeof waits !== "string" && !waits.lines.length, "a line only the train work moved waits for the state");
}

{
  const api = makeFakeApi({ noted: [3], stamped: [], owes: true,
    live: [{ id: 3, ok: true, running: true, broken: false, path: [30, 32], stops: [1, 2] }] });
  const res = movedPaths(api, new Map([[3, makeLineRow(3)]]));
  assert(typeof res !== "string" && res.lines.length === 1 && res.lines[0].path.join() === "30,32",
    "a dropped state can leave the page behind even when the stamp did not change");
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

// 6. Still-refused cases: new line, ALL noted, bus/BRT line update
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
    runRows: { mirror: false, runsOn: [false, false], places: [[], []], own: [5, 0, 0, 1, 0, 0, -1], back: [5, 0, 0, 1, 1, 0, -1], throat: [0, 0], alt: [], walks: [] },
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
    live: [{ id: 1, ok: true, running: true, broken: false, path: [10, 12], stops: [1, 2] }],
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
  assert(res.lines[0].ok === true && res.lines[0].running === true, `unexpected patch fields: ${JSON.stringify(res.lines[0])}`);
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

// 12. Finding 3: unchanged noted bus/ferry line keeps fast patch; owed bus settles first; changed bus falls back
{
  const busLine = makeLineRow(12, { ok: true, running: true, path: [], stops: [], bus: { built: true, ferry: false, brt: false, brtBp: false } as unknown as ClockLine["bus"] });
  const unchangedSettled = makeFakeApi({ noted: [12], owes: false, live: [{ id: 12, ok: true, running: true, broken: false, path: [], stops: [] }] });
  const res = movedPaths(unchangedSettled, new Map([[12, busLine]]));
  assert(typeof res !== "string" && res.lines.length === 0 && res.goneLines.length === 0, `unchanged bus line should keep fast patch, got ${JSON.stringify(res)}`);

  const unchangedOwed = makeFakeApi({ noted: [12], owes: true, live: [{ id: 12, ok: true, running: true, broken: false, path: [], stops: [] }] });
  unchangedOwed.line_moved = () => { throw new Error("owed bus should not read stamps"); };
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

// 14. The way back is the network's for every line with a service, running or not, owed or not; a broken line has none
{
  const runRows: ClockLine["runRows"] = { mirror: false, runsOn: [false, false], places: [[], []], own: [5, 0, 0, 1, 0, 0, -1], back: [7, 0, 0, 1, 1, 0, -1], throat: [0, 0], alt: [], walks: [] };
  const backOf = (running: boolean, owes: boolean, backPath: number[], broken = false) => {
    const row = makeLineRow(1, { ok: !broken, running, broken, path: [10], runRows: broken ? undefined : runRows });
    const res = movedPaths(makeFakeApi({ noted: [1], owes, live: [{ id: 1, ok: !broken, running, broken, path: [10, 12], stops: [1, 2], backPath }] }), new Map([[1, row]]));
    assert(typeof res !== "string" && res.lines.length === 1, `expected one patched line, got ${JSON.stringify(res)}`);
    return (res.lines[0].back ?? []).join();
  };
  for (const running of [true, false]) for (const owes of [true, false]) {
    assert(backOf(running, owes, [17, 11]) === "17,11", `way back sent (running ${running}, owed ${owes})`);
    assert(backOf(running, owes, []) === "", `a way back that now mirrors the path is empty (running ${running}, owed ${owes})`);
  }
  assert(backOf(false, true, [17, 11], true) === "", "a broken line has no way back");
}

// 15. docs/architecture.md "Edits that owe services": linePatchDiffers names field diffs and defers way back while owed
{
  const runRowsOf = (backPieces: number[]): ClockLine["runRows"] => ({
    mirror: !backPieces.length,
    runsOn: [false, false],
    places: [[], []],
    own: [5, 0, 0, 1, 0, 0, -1],
    back: backPieces.flatMap((p) => [p >> 1, 0, 0, 1, p & 1, 0, -1]),
    throat: [0, 0],
    alt: [],
    walks: [],
  });
  const oldRow = makeLineRow(37, { path: [10, 12], runRows: runRowsOf([17, 11, 9]) });
  const newRow = makeLineRow(37, { path: [10, 12], runRows: runRowsOf([17, 11]) });

  // Changed path is named whether owed or not
  const pathOwed = linePatchDiffers(37, { path: [10], back: [17, 11], ok: true, running: true }, oldRow, true);
  assert(pathOwed.diffs.length === 1 && pathOwed.diffs[0] === "line 37's path: patch 1 pieces, state 2", `path diff while owed: ${JSON.stringify(pathOwed)}`);
  assert(JSON.stringify(pathOwed.deferBack) === "[17,11]", "still defers way back while owed");

  // Changed way back when nothing is owed is named with piece counts
  const backSettled = linePatchDiffers(37, { path: [10, 12], back: [17, 11], ok: true, running: true }, oldRow, false);
  assert(backSettled.diffs.length === 1 && backSettled.diffs[0] === "line 37's way back: patch 2 pieces, state 3", `way back diff when settled: ${JSON.stringify(backSettled)}`);
  assert(backSettled.deferBack === undefined, "does not defer when settled");

  // Changed way back while owed (ok: true) is deferred and names nothing
  const backOwed = linePatchDiffers(37, { path: [10, 12], back: [17, 11], ok: true, running: true }, oldRow, true);
  assert(backOwed.diffs.length === 0 && JSON.stringify(backOwed.deferBack) === "[17,11]", `owed way back deferred: ${JSON.stringify(backOwed)}`);

  // Owed patch with ok: false (no service yet, back: []) compares at once against a row with no runRows and does not defer
  const noServiceRow = makeLineRow(38, { path: [10, 12], ok: false, running: false, runRows: undefined });
  const noServiceOwed = linePatchDiffers(38, { path: [10, 12], back: [], ok: false, running: false }, noServiceRow, true);
  assert(noServiceOwed.diffs.length === 0 && noServiceOwed.deferBack === undefined, `owed ok:false not deferred: ${JSON.stringify(noServiceOwed)}`);

  // Checking the deferred way back against the settled row: matching passes, wrong is still caught (T-5155's kind)
  const deferredOk = linePatchDiffers(37, { back: backOwed.deferBack }, newRow, false);
  assert(deferredOk.diffs.length === 0, `settled row matches deferred way back: ${JSON.stringify(deferredOk)}`);
  const deferredWrong = linePatchDiffers(37, { back: backOwed.deferBack }, oldRow, false);
  assert(deferredWrong.diffs.length === 1 && deferredWrong.diffs[0] === "line 37's way back: patch 2 pieces, state 3", `wrong settled way back caught: ${JSON.stringify(deferredWrong)}`);
  const emptyWrong = linePatchDiffers(37, { back: [] }, oldRow, false);
  assert(emptyWrong.diffs.length === 1 && emptyWrong.diffs[0] === "line 37's way back: patch 0 pieces, state 3", `empty vs non-empty way back caught: ${JSON.stringify(emptyWrong)}`);
}

console.log("clockPatchLines.test.ts: all assertions passed");
