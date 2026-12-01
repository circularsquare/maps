// T-5114: fast Node unit tests (no browser, no WASM) for:
//   1. clockState.ts leaf invariant (no reverse imports / cycle) + pure helpers
//   2. clockFollowUpOrder (clockFollowUp ordering rules)
//   3. game/editCap (quiet vs loud vs wide edit tracking)
//   4. workers/stateRowsParts (alignList, patchList, periodsOf, autoOf, weekendOf, weekendsOf, upgradesOf, windowsOf)
//   5. map/lineBands sweep & incremental BandState splice/reuse
//   6. map/terminalBays (splitsAt, splitValue, singleSplitEnds, patchSplits, terminalEnds, profileTimes, assignBays, acrossAt)
// Run: node trainworld/checks/t5114-worker-units.mjs

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire, registerHooks, stripTypeScriptTypes } from "node:module";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_SRC = path.resolve(HERE, "../app/src");
const APP_PKG = path.resolve(HERE, "../app/package.json");
const appRequire = createRequire(APP_PKG);

// Vite compile-time defines read by saveFile.ts / trackBuild.ts when imported directly in Node.
Object.assign(globalThis, {
  __TW_SAVE_LEVEL__: 59,
  __TW_BUILD__: "test",
  __TW_VERSION__: "0.0.0-test",
  __TW_UNOFFICIAL__: true,
  __TW_TRACK__: false,
  __TW_DEMAND__: "test",
  location: { hash: "", search: "", href: "http://localhost/" },
  document: { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {}, removeEventListener() {}, hidden: false },
  window: { addEventListener() {}, removeEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }) },
});

// Resolve extensionless TS imports, JSON imports (without `with { type: "json" }`),
// and bare packages from trainworld/app/node_modules so app/src/*.ts runs directly in Node.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith(".") || specifier.startsWith("/")) {
      const parentDir = context.parentURL ? path.dirname(fileURLToPath(context.parentURL)) : APP_SRC;
      const base = path.resolve(parentDir, specifier);
      for (const cand of [base, `${base}.ts`, `${base}.tsx`, `${base}.js`, path.join(base, "index.ts")]) {
        if (fs.existsSync(cand) && fs.statSync(cand).isFile()) {
          return { url: pathToFileURL(cand).href, shortCircuit: true };
        }
      }
    }
    if (!specifier.startsWith("node:") && !specifier.startsWith("file:")) {
      try {
        return nextResolve(specifier, context);
      } catch {
        const resolved = appRequire.resolve(specifier);
        return { url: pathToFileURL(resolved).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url.endsWith(".json")) {
      const text = fs.readFileSync(fileURLToPath(url), "utf8");
      return { format: "module", source: `export default ${text};`, shortCircuit: true };
    }
    if (url.endsWith(".ts") && !url.endsWith(".d.ts")) {
      const file = fileURLToPath(url);
      const raw = fs.readFileSync(file, "utf8");
      const source = stripTypeScriptTypes(raw, { mode: "transform", sourceUrl: file })
        .replaceAll("import.meta.glob(", "(() => ({}))(")
        .replaceAll("import.meta.env", '({ DEV: false, PROD: true, MODE: "test" })');
      return { format: "module", source, shortCircuit: true };
    }
    return nextLoad(url, context);
  },
});

let passed = 0;
let failed = 0;
function ok(cond, name, detail = "") {
  if (cond) {
    passed++;
  } else {
    failed++;
    console.log(`FAIL  ${name}${detail ? `  (${detail})` : ""}`);
  }
}
const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));

// ---------------------------------------------------------------------------
// 1. clockState.ts leaf invariant & pure helpers
// ---------------------------------------------------------------------------
{
  const src = fs.readFileSync(path.join(APP_SRC, "workers/clockState.ts"), "utf8");
  const imports = [...src.matchAll(/^import\s+(?:type\s+)?[\s\S]*?from\s+["']([^"']+)["'];/gm)].map((m) => ({
    raw: m[0],
    spec: m[1],
    typeOnly: /^import\s+type\s+/.test(m[0]),
  }));
  const badReverse = imports.filter((i) => !i.typeOnly && (/^\.\/clock/.test(i.spec) || i.spec === "./slots"));
  const badWasm = imports.filter((i) => !i.typeOnly && i.spec.includes("/wasm/"));
  ok(badReverse.length === 0, "clockState.ts has no reverse imports to ./clock* or ./slots", badReverse.map((x) => x.spec).join(", "));
  ok(badWasm.length === 0, "clockState.ts has no runtime WASM import", badWasm.map((x) => x.spec).join(", "));

  const cs = await import(pathToFileURL(path.join(APP_SRC, "workers/clockState.ts")).href);

  // gameNow & moneyNow
  const baseAt = cs.wallNow();
  cs.putClk({ t: 36000, rate: 0, at: baseAt });
  cs.putSettledT(36000);
  ok(near(cs.gameNow(), 36000, 1e-3), "clockState.gameNow at rate=0 returns clk.t");
  cs.putSettledT(40000);
  ok(cs.moneyNow() === 40000, "clockState.moneyNow clamps behind settledT");
  cs.putSettledT(30000);
  ok(near(cs.moneyNow(), 36000, 1e-3), "clockState.moneyNow advances with gameNow");

  // setStartZone, pinDayShift, ledgerDay
  cs.setStartZone(undefined);
  ok(cs.dayShift === 0 && !cs.dayPinned && cs.ledgerDay(86400) === 1, "clockState.setStartZone(undefined) resets dayShift");
  cs.putFirstBuiltAt([139.7, 35.7]); // Tokyo (~UTC+9)
  cs.pinDayShift();
  ok(cs.dayPinned && cs.dayShift > 0, "clockState.pinDayShift pins to firstBuiltAt timezone", `dayShift=${cs.dayShift}`);
  const pinnedShift = cs.dayShift;
  cs.putFirstBuiltAt([-74.0, 40.7]);
  cs.pinDayShift();
  ok(cs.dayShift === pinnedShift, "clockState.pinDayShift only pins once");

  // withModded dedup & cap
  cs.putPageModded(["page-a", "shared"]);
  const modded = cs.withModded(["own-1", "shared", 42, "own-1"]);
  ok(JSON.stringify(modded) === JSON.stringify(["own-1", "shared", "page-a"]), "clockState.withModded deduplicates and filters non-strings");
  cs.putPageModded([]);

  // runTail: period followed by no service gets a tail, followed by service gets 0
  const li = new Float64Array(22);
  li[11] = 3600; // roundTrip 3600 s
  li[20] = 300;  // turnaround 300 s -> lead = (3600 - 600) / 4 = 750 s
  const run = [10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
  const tph = [6, 6, 6, 6, 0, 6, 0, 0, 0, 0];
  const tail = cs.runTail(li, 0, run, tph);
  ok(tail.length === 2 && tail[0].length === 5, "clockState.runTail returns [weekday, weekend] x 5 periods");
  ok(tail[0][0] === 0 && tail[0][1] === 0 && tail[0][2] === 0, "clockState.runTail is 0 when next period has service");
  ok(near(tail[0][3], (40 * 750) / 3600), "clockState.runTail charges lead when next period has 0 tph", `${tail[0][3]}`);

  // loanOp + bindCashSync
  let cash = 100;
  let syncedCash = -1;
  cs.bindCashSync((c) => { syncedCash = c; });
  cs.putApi({ cash: () => cash, set_cash: (v) => { cash = v; }, set_unlimited: () => {} });
  cs.setMode("normal");
  cs.putLoan(null);
  cs.putLedger([]);
  ok(cs.loanOp({ op: "borrow", amount: 999 }) === 1, "clockState.loanOp refuses non-offered amount");
  ok(cs.loanOp({ op: "borrow", amount: 1000 }) === 0 && cash === 1100 && syncedCash === 1100 && cs.loan !== null, "clockState.loanOp borrows $1B and invokes cash sync");
  ok(cs.loanOp({ op: "borrow", amount: 1000 }) === 1, "clockState.loanOp refuses second concurrent loan");
  ok(cs.loanOp({ op: "repay" }) === 0 && near(cash, 100) && near(syncedCash, 100) && cs.loan === null, "clockState.loanOp repays full balance and syncs cash");
  cs.setMode("sandbox");
  ok(cs.loanOp({ op: "borrow", amount: 1000 }) === 1, "clockState.loanOp refuses in sandbox mode");
  cs.putApi(null);
}

// ---------------------------------------------------------------------------
// 2. clockFollowUpOrder (pure ordering predicates)
// ---------------------------------------------------------------------------
{
  const fu = await import(pathToFileURL(path.join(APP_SRC, "workers/clockFollowUpOrder.ts")).href);

  // isPreview & jumpsAhead
  for (const kind of ["preview", "previewEdge", "previewNode", "previewNodes"]) {
    ok(fu.isPreview({ kind }), `clockFollowUp.isPreview true for ${kind}`);
    ok(fu.jumpsAhead({ kind }), `clockFollowUp.jumpsAhead true for ${kind}`);
  }
  ok(!fu.isPreview({ kind: "previewStation" }) && fu.jumpsAhead({ kind: "previewStation" }), "previewStation jumpsAhead without being isPreview");
  ok(fu.jumpsAhead({ kind: "query", q: { what: "removal" } }), "removal query jumpsAhead");
  ok(fu.jumpsAhead({ kind: "query", q: { what: "removalSpans" } }), "removalSpans query jumpsAhead");
  ok(!fu.jumpsAhead({ kind: "query", q: { what: "today" } }), "today query does not jumpAhead");

  // passesFollowUp
  for (const kind of ["income", "points", "regionShares", "chargeShares", "clock"]) {
    ok(fu.passesFollowUp({ kind }), `passesFollowUp true for ${kind}`);
  }
  ok(!fu.passesFollowUp({ kind: "riders" }) && !fu.passesFollowUp({ kind: "edit", op: { op: "undo" } }), "passesFollowUp false for riders and edit");

  // waitsFollowUp (unheld vs held)
  const unheld = {};
  const heldBp = { held: { until: 1000, stops: false } };
  ok(fu.waitsFollowUp({ kind: "riders" }, unheld) && fu.waitsFollowUp({ kind: "riders" }, heldBp), "riders always waitsFollowUp");
  ok(fu.waitsFollowUp({ kind: "transfers" }, unheld) && fu.waitsFollowUp({ kind: "transfers" }, heldBp), "transfers always waitsFollowUp");
  ok(fu.waitsFollowUp({ kind: "epoch" }, unheld) && !fu.waitsFollowUp({ kind: "epoch" }, heldBp), "epoch waits only when not held");
  ok(fu.waitsFollowUp({ kind: "query", q: { what: "today" } }, unheld), "non-jump query waits when unheld");
  ok(!fu.waitsFollowUp({ kind: "query", q: { what: "removal" } }, unheld), "removal query jumps instead of waiting");
  ok(!fu.waitsFollowUp({ kind: "query", q: { what: "today" } }, heldBp), "query does not waitFollowUp when held (handled by passesHeld)");

  // passesHeld: blueprint hold vs stop-click hold
  const bp = { until: 1000, stops: false };
  const stops = { until: 1000, stops: true };
  ok(fu.passesHeld({ kind: "edit", early: true, op: { op: "addRoute" } }, bp), "early edit passes blueprint hold");
  ok(!fu.passesHeld({ kind: "edit", early: false, op: { op: "addRoute" } }, bp), "non-early edit breaks blueprint hold");
  ok(fu.passesHeld({ kind: "query", q: { what: "today" } }, bp) && !fu.passesHeld({ kind: "query", q: { what: "stopTiers" } }, bp), "blueprint hold passes HELD_QUERIES only");
  ok(fu.passesHeld({ kind: "riders" }, bp) && !fu.passesHeld({ kind: "riders" }, stops), "riders passes blueprint hold but not stop hold");
  ok(fu.passesHeld({ kind: "edit", rows: true, op: { op: "toggleStop" } }, stops), "rows edit passes stop hold");
  ok(!fu.passesHeld({ kind: "edit", early: true, op: { op: "addRoute" } }, stops), "early non-rows edit breaks stop hold");
  ok(fu.passesHeld({ kind: "query", q: { what: "stopTiers" } }, stops) && !fu.passesHeld({ kind: "query", q: { what: "today" } }, stops), "stop hold passes STOP_QUERIES only");
  ok(fu.passesHeld({ kind: "chargeShares" }, stops) && !fu.passesHeld({ kind: "chargeShares" }, bp), "chargeShares passes stop hold, not blueprint hold");

  // goesAheadRule
  const baseEnv = { net: true, hasPostedNet: true, hasShift: false, game: 7, isService: (op) => op.op === "setTrainCount" };
  ok(fu.goesAheadRule({ kind: "edit", game: 7, op: { op: "route" } }, baseEnv), "main-path non-service edit goesAhead");
  ok(!fu.goesAheadRule({ kind: "edit", game: 7, op: { op: "setTrainCount" } }, baseEnv), "service edit does not goAhead");
  ok(!fu.goesAheadRule({ kind: "edit", game: 7, op: { op: "fares" } }, baseEnv), "ownState edit (fares) does not goAhead");
  ok(!fu.goesAheadRule({ kind: "edit", game: 7, op: { op: "border" } }, baseEnv), "ownState edit (border) does not goAhead");
  ok(!fu.goesAheadRule({ kind: "edit", game: 6, op: { op: "route" } }, baseEnv), "stale game stamp edit does not goAhead");
  ok(!fu.goesAheadRule({ kind: "edit", game: 7, op: { op: "route" } }, { ...baseEnv, hasShift: true }), "anchor shift blocks goesAhead");
  ok(!fu.goesAheadRule({ kind: "edit", game: 7, op: { op: "route" } }, { ...baseEnv, hasPostedNet: false }), "unposted net blocks goesAhead");
  ok(fu.goesAheadRule({ kind: "stationName", game: 7 }, baseEnv), "stationName goesAhead in same game");
  ok(!fu.goesAheadRule({ kind: "stationName", game: 6 }, baseEnv), "stationName blocked for other game");
}

// ---------------------------------------------------------------------------
// 3. game/editCap (quiet / loud / wide edit rules)
// ---------------------------------------------------------------------------
{
  const ec = await import(pathToFileURL(path.join(APP_SRC, "game/editCap.ts")).href);
  const clk = await import(pathToFileURL(path.join(APP_SRC, "game/clock.ts")).href);

  // Set clock to Monday 08:00 (day 1 = Monday in game/days.ts, 08:00 = peak / level 0)
  clk.startClock(1 * 86400 + 8 * 3600);
  clk.clock.setRunning(false);
  clk.clock.tick();

  function makeWorld({ status = "running", trains = [10, 6, 4], rowTrains = null, stops = [] } = {}) {
    const line = {
      id: "L1",
      num: 1,
      stops,
      tph: { high: trains[0] * 2, medium: trains[1] * 2, low: trains[2] * 2 },
    };
    const stats = {
      status,
      shift: 0,
      periods: rowTrains ? rowTrains.length : 3,
      trainsNeeded: trains,
      rows: rowTrains ? { trains: rowTrains, tph: rowTrains.map((n) => n * 2), auto: null } : undefined,
    };
    return { save: { lines: [line] }, lineStats: { L1: stats } };
  }

  // Neutral op does not bump editStamp or touch quietEdits/wideEdits
  ec.resetEdits();
  ec.wideCovered();
  const s0 = ec.editStamp.value;
  ec.noteEdit({ op: "lineLook", line: 1, name: "A" }, makeWorld());
  ok(ec.editStamp.value === s0 && !ec.quietEdits.value && !ec.wideEdits.value, "editCap: neutral op (lineLook) is ignored");

  // Small (<50%) train count change in active period is quiet
  ec.resetEdits();
  ec.noteEdit({ op: "setTrainCount", line: 1, trains: [12, 6, 4] }, makeWorld());
  ok(ec.quietEdits.value === true && ec.wideEdits.value === false, "editCap: <50% train count change in active period is quiet");

  // Cumulative change reaching >=50% vs baseline becomes loud
  ec.noteEdit({ op: "setTrainCount", line: 1, trains: [15, 6, 4] }, makeWorld({ trains: [12, 6, 4] }));
  ok(ec.quietEdits.value === false, "editCap: cumulative >=50% change vs baseline becomes loud");

  // Change in an inactive period (off-peak / night while clock is at 08:00) stays quiet even if huge
  ec.resetEdits();
  ec.noteEdit({ op: "setTrainCount", line: 1, trains: [10, 6, 0] }, makeWorld());
  ok(ec.quietEdits.value === true, "editCap: change in inactive period stays quiet");

  // Dropping active period to 0 is never small -> loud
  ec.resetEdits();
  ec.noteEdit({ op: "setTrainCount", line: 1, trains: [0, 6, 4] }, makeWorld());
  ok(ec.quietEdits.value === false, "editCap: dropping active period trains to 0 is loud");

  // Row-level train count edit (5 periods): small change is quiet, >=50% is loud
  ec.resetEdits();
  ec.noteEdit({ op: "setRowTrains", line: 1, trains: [12, 8, 6, 4, 2] }, makeWorld({ rowTrains: [10, 8, 6, 4, 2] }));
  ok(ec.quietEdits.value === true, "editCap: setRowTrains small change in active row is quiet");
  ec.noteEdit({ op: "setRowTrains", line: 1, trains: [20, 8, 6, 4, 2] }, makeWorld({ rowTrains: [12, 8, 6, 4, 2] }));
  ok(ec.quietEdits.value === false, "editCap: setRowTrains >=50% change in active row is loud");

  // Returning to counts (empty headways) is quiet
  ec.resetEdits();
  ec.noteEdit({ op: "setRowHeadways", line: 1, seconds: [] }, makeWorld({ rowTrains: [10, 8, 6, 4, 2] }));
  ok(ec.quietEdits.value === true, "editCap: clearing row headways is quiet");

  // Non-running line service edit is quiet
  ec.resetEdits();
  ec.noteEdit({ op: "setTrainCount", line: 1, trains: [0, 0, 0] }, makeWorld({ status: "idle" }));
  ok(ec.quietEdits.value === true, "editCap: service edit on non-running line is quiet");

  // Weekend edit on a weekday (day 1 = Monday 08:00) is quiet; on Saturday (day 6) is loud
  ec.resetEdits();
  ec.noteEdit({ op: "rowWeekend", line: 1, trains: [2, 2, 2, 2, 2] }, makeWorld({ rowTrains: [10, 8, 6, 4, 2] }));
  ok(ec.quietEdits.value === true, "editCap: rowWeekend on a weekday is quiet");
  ec.resetEdits();
  clk.clock.set(6 * 86400 + 8 * 3600); // Saturday
  clk.clock.tick();
  ec.noteEdit({ op: "rowWeekend", line: 1, trains: [2, 2, 2, 2, 2] }, makeWorld({ rowTrains: [10, 8, 6, 4, 2] }));
  ok(ec.quietEdits.value === false, "editCap: rowWeekend on a weekend is loud");
  clk.clock.set(1 * 86400 + 8 * 3600);
  clk.clock.tick();

  // Stop edit on zero-train line is quiet; on running line is loud
  ec.resetEdits();
  ec.noteEdit({ op: "toggleStop", line: 1, node: 10 }, makeWorld({ trains: [0, 0, 0] }));
  ok(ec.quietEdits.value === true, "editCap: stop edit on zero-train line is quiet");
  ec.resetEdits();
  ec.noteEdit({ op: "toggleStop", line: 1, node: 10 }, makeWorld({ trains: [4, 2, 1] }));
  ok(ec.quietEdits.value === false, "editCap: stop edit on line with trains is loud");

  // Wide edit (fares) sets wideEdits until wideCovered
  ec.resetEdits();
  ec.wideCovered();
  ec.noteEdit({ op: "fares", base: 2, perKm: 0.1 }, makeWorld());
  ok(ec.wideEdits.value === true && ec.quietEdits.value === false, "editCap: wide edit (fares) sets wideEdits");
  ec.wideCovered();
  ok(ec.wideEdits.value === false, "editCap: wideCovered clears wideEdits");
  ec.lineStopped();
  ok(ec.wideEdits.value === true, "editCap: lineStopped sets wideEdits");
  ec.wideCovered();
}

// ---------------------------------------------------------------------------
// 4. workers/stateRowsParts (list patching, alignment, period/weekend/upgrade decoders)
// ---------------------------------------------------------------------------
{
  const sr = await import(pathToFileURL(path.join(APP_SRC, "workers/stateRowsParts.ts")).href);

  // patchList: empty ids returns exact same array reference
  const orig = [{ id: 1, v: "a" }, { id: 3, v: "c" }, { id: 5, v: "e" }];
  const by = new Map(orig.map((r) => [r.id, r]));
  ok(sr.patchList(orig, by, new Set(), false) === orig, "stateRows.patchList with empty ids returns same ref");

  // patchList: splice path (insert, update, delete while preserving order and untouched refs)
  const updated3 = { id: 3, v: "c2" };
  const added2 = { id: 2, v: "b" };
  const added7 = { id: 7, v: "g" };
  const by2 = new Map([[1, orig[0]], [2, added2], [3, updated3], [7, added7]]);
  const patched = sr.patchList(orig, by2, new Set([2, 3, 5, 7]), true);
  ok(
    patched.map((r) => `${r.id}:${r.v}`).join(",") === "1:a,2:b,3:c2,7:g" && patched[0] === orig[0],
    "stateRows.patchList splices insert/update/delete in id order",
    patched.map((r) => `${r.id}:${r.v}`).join(","),
  );
  ok(orig.length === 3, "stateRows.patchList does not mutate input array");

  // patchList: bulk merge path (> SPLICE_MAX = 256)
  const bigOrig = Array.from({ length: 300 }, (_, i) => ({ id: i * 2, v: i }));
  const bigBy = new Map(bigOrig.map((r) => [r.id, r]));
  const bigIds = new Set();
  for (let i = 0; i < 300; i++) {
    if (i % 3 === 0) { bigBy.delete(i * 2); bigIds.add(i * 2); }
    else if (i % 3 === 1) { const odd = i * 2 + 1; bigBy.set(odd, { id: odd, v: -odd }); bigIds.add(odd); }
  }
  const bigOut = sr.patchList(bigOrig, bigBy, bigIds, true);
  const expectedIds = [...bigBy.keys()].sort((a, b) => a - b);
  ok(
    bigOut.length === expectedIds.length && bigOut.every((r, idx) => r.id === expectedIds[idx]),
    "stateRows.patchList bulk merge (>256 ids) matches sorted map keys",
  );

  // alignList: keeps untouched parallel items, drops gone, inserts new, rebuilds changed
  const was = ["A", "C", "E"];
  const aligned = sr.alignList(was, orig, patched, new Set([2, 3, 5, 7]), (id) => `new-${id}`);
  ok(
    aligned.join(",") === "A,new-2,new-3,new-7",
    "stateRows.alignList aligns parallel array across delete/insert/update",
    aligned.join(","),
  );

  // periodsOf: <=3 periods returns rows=undefined; >3 returns rows with figs/set/auto/weekend
  const fakeApi3 = {
    line_period_count: () => 3,
    line_periods_own: () => 0,
    line_tph_by_period: () => new Float64Array([12, 8, 6, 4, 2]),
    line_hours: () => new Float64Array([6, 10, 16, 20, 22]),
    line_hours_own: () => new Float64Array(0),
  };
  const p3 = sr.periodsOf(fakeApi3, 1, []);
  ok(p3.periods === 3 && p3.rows === undefined && !p3.hoursOwn, "stateRows.periodsOf leaves rows undefined for <=3 periods");

  const fakeApi5 = {
    line_period_count: () => 5,
    line_periods_own: () => 1,
    line_tph_by_period: () => new Float64Array([12, 10, 8, 6, 4]),
    line_hours: () => new Float64Array([6, 10, 16, 20, 22]),
    line_hours_own: () => new Float64Array([6, 10, 16, 20, 22]),
    line_row_headways: () => new Float64Array([300, 0, 450, 0, 900]),
    line_rows: () => new Float64Array([10, 8, 6, 4, 2]),
    line_row_trains: () => new Float64Array([5, 4, 3, 2, 1]),
  };
  const p5 = sr.periodsOf(fakeApi5, 1, [75, 1, 2]);
  ok(
    p5.periods === 5 && p5.hoursOwn &&
    p5.rows?.figs.join(",") === "10,8,6,4,2" &&
    p5.rows?.set.join(",") === "5,4,3,2,1" &&
    p5.rows?.auto?.join(",") === "300,0,450,0,900" &&
    p5.rows?.weekend.join(",") === "75,1,2",
    "stateRows.periodsOf decodes 5-period rows, auto headways, and weekend",
  );

  // autoOf
  ok(sr.autoOf(new Float64Array(0)) === null, "stateRows.autoOf returns null for empty array");
  ok(sr.autoOf(new Float64Array([300, 600, 0]))?.join(",") === "300,600,0", "stateRows.autoOf returns 3-tuple");

  // weekendOf & weekendsOf
  ok(sr.weekendOf(new Float64Array([100, 0, 0, 0, 1, 2, 3, 0])).length === 0, "stateRows.weekendOf omits default 100% share with no own counts");
  ok(sr.weekendOf(new Float64Array([75, 1, 4, 3, 2, 1, 2, 3])).join(",") === "75,1,4,3,2,1,2,3", "stateRows.weekendOf keeps non-default share/counts");
  const wks = sr.weekendsOf({
    line_weekends: () => new Float64Array([
      2, 75, 1, // line 7: w len 2
      3, 10, 20, 30, // line 7: r len 3
      0, // line 9: w len 0
      1, 99, // line 9: r len 1
    ]),
  }, [7, 9]);
  ok(wks.get(7)?.[0].join(",") === "75,1" && wks.get(7)?.[1].join(",") === "10,20,30" && wks.get(9)?.[1].join(",") === "99", "stateRows.weekendsOf unpacks length-prefixed [w, r] pairs per id");

  // upgradesOf
  const up = sr.upgradesOf({ station_upgrades: () => new Float64Array([10, 3, 25, 1]) });
  ok(up.get(10) === 3 && up.get(25) === 1 && up.size === 2, "stateRows.upgradesOf decodes id/mask pairs");

  // backPathOf & runWindowsOf (T-4814)
  const rrMod = await import(pathToFileURL(path.join(APP_SRC, "map/runRows.ts")).href);
  const lrMod = await import(pathToFileURL(path.join(APP_SRC, "map/lineRows.ts")).href);
  const sampleRR = {
    mirror: false,
    runsOn: [false, false],
    own: [10, 0, 0, 0.5, 0, 0, 0, 10, 0, 0.5, 1, 0, 1, 0, 11, 0, 0, 0.75, 1, 1, -1],
    back: [11, 0, 0.75, 1, 1, 0, -1, 12, 0, 0, 0.4, 0, 0, -1, 12, 0, 0.4, 1, 0, 1, -1],
    faded: [],
  };
  const bp1 = rrMod.backPathOf(sampleRR);
  ok(bp1.join(",") === `${(11 << 1) | 1},${12 << 1}`, "runRows.backPathOf folds consecutive rows on one piece/dir", bp1.join(","));
  ok(rrMod.backPathOf(sampleRR) === bp1, "runRows.backPathOf caches array ref per RunRows");
  ok(rrMod.backPathOf(undefined).length === 0, "runRows.backPathOf returns empty for undefined");
  const rw = lrMod.runWindowsOf(sampleRR, [10 << 1, (11 << 1) | 1]);
  ok(rw.join(",") === "0,1,0,0.75", "lineRows.runWindowsOf derives run 0 windows from own rows", rw.join(","));
}

// ---------------------------------------------------------------------------
// 5. map/lineBands sweep & incremental BandState splice/reuse
// ---------------------------------------------------------------------------
{
  const lb = await import(pathToFileURL(path.join(APP_SRC, "map/lineBands.ts")).href);

  // Build a Y-junction:
  //   edge 0: node 0 (0,0) -> node 1 (1000,0)  [shared trunk]
  //   edge 1: node 1 (1000,0) -> node 2 (2000,500) [north branch]
  //   edge 2: node 1 (1000,0) -> node 3 (2000,-500) [south branch]
  const edges = [
    { id: 0, a: 0, b: 1 },
    { id: 1, a: 1, b: 2 },
    { id: 2, a: 1, b: 3 },
  ];
  const pts = new Map([
    [0, new Float32Array([0, 0, 0, 500, 0, 0, 1000, 0, 0])],
    [1, new Float32Array([1000, 0, 0, 1500, 250, 0, 2000, 500, 0])],
    [2, new Float32Array([1000, 0, 0, 1500, -250, 0, 2000, -500, 0])],
  ]);
  const lines = [
    { id: 1, ok: true, path: [0 << 1, 1 << 1] }, // trunk -> north
    { id: 2, ok: true, path: [0 << 1, 2 << 1] }, // trunk -> south
  ];

  const st = lb.newBandState();
  const res1 = lb.lineBands(lines, edges, pts, { state: st, corridors: false });
  ok(res1.order.get(0)?.length === 2, "lineBands: shared trunk edge has 2 ordered lines");
  ok(res1.of.has(1) && res1.of.has(2), "lineBands: both sharing lines get BandProfiles");

  const p1 = res1.of.get(1);
  const p2 = res1.of.get(2);
  const [n1] = lb.bandKnots(p1, 0);
  const [n2] = lb.bandKnots(p2, 0);
  ok(n1 >= 2 && n2 >= 2, "lineBands: trunk entry has at least 2 knots");
  const [o1, w1] = lb.profileAt(p1, 0, 0.5);
  const [o2, w2] = lb.profileAt(p2, 0, 0.5);
  ok(Math.abs(o1 - o2) > 0.1 && near(w1, w2), "lineBands: parallel lines on shared trunk get distinct lateral offsets and equal width", `o1=${o1.toFixed(3)}, o2=${o2.toFixed(3)}`);
  // On the solo branch (entry 1), offset returns to 0
  const [b1] = lb.profileAt(p1, 1, 0.8);
  const [b2] = lb.profileAt(p2, 1, 0.8);
  ok(near(b1, 0, 1e-3) && near(b2, 0, 1e-3), "lineBands: solo branches return to centerline offset 0");

  // Incremental edit: add a 3rd line on trunk -> north, verify incremental state matches a fresh whole rebuild
  const lines3 = [
    ...lines,
    { id: 3, ok: true, path: [0 << 1, 1 << 1] },
  ];
  const endsMap = new Map(edges.map((e) => [e.id, e]));
  const inc = lb.lineBands(lines3, edges, pts, { state: st, corridors: false, ends: endsMap, changed: { pts, ends: endsMap, edges: new Set() } });
  const fresh = lb.lineBands(lines3, edges, pts, { state: lb.newBandState(), corridors: false });
  ok(inc.order.get(0)?.length === 3 && inc.order.get(1)?.length === 2, "lineBands incremental: updates shared counts to 3 on trunk and 2 on north branch");
  const sameOrder = inc.order.get(0)?.join(",") === fresh.order.get(0)?.join(",") && inc.order.get(1)?.join(",") === fresh.order.get(1)?.join(",");
  ok(sameOrder, "lineBands incremental: edge line orders match fresh whole rebuild");
  let maxDiff = 0;
  for (const id of [1, 2, 3]) {
    const a = inc.of.get(id), b = fresh.of.get(id);
    if (!a || !b || a.length !== b.length) { maxDiff = Infinity; break; }
    for (let k = 0; k < 2; k++) {
      for (const f of [0.1, 0.5, 0.9]) {
        const pa = lb.profileAt(a, k, f), pb = lb.profileAt(b, k, f);
        maxDiff = Math.max(maxDiff, Math.abs(pa[0] - pb[0]), Math.abs(pa[1] - pb[1]));
      }
    }
  }
  ok(maxDiff < 1e-4, "lineBands incremental: sampled profiles match fresh whole rebuild", `maxDiff=${maxDiff}`);

  // T-4814: return-only legs get ribbons (two lines sharing a return-only leg edge 3)
  const loopEdges = [
    { id: 0, a: 0, b: 1 },
    { id: 1, a: 1, b: 2 },
    { id: 2, a: 1, b: 3 },
    { id: 3, a: 2, b: 0 }, // return-only leg
  ];
  const loopPts = new Map([
    [0, new Float32Array([0, 0, 0, 500, 0, 0, 1000, 0, 0])],
    [1, new Float32Array([1000, 0, 0, 1500, 500, 0, 2000, 1000, 0])],
    [2, new Float32Array([1000, 0, 0, 1500, -500, 0, 2000, -1000, 0])],
    [3, new Float32Array([2000, 1000, 0, 1000, 1000, 0, 0, 0, 0])],
  ]);
  const loopLines = [
    { id: 1, ok: true, path: [0 << 1, 1 << 1], back: [3 << 1] },
    { id: 2, ok: true, path: [0 << 1, 1 << 1], back: [3 << 1] },
  ];
  const stLoop = lb.newBandState();
  const resLoop = lb.lineBands(loopLines, loopEdges, loopPts, { state: stLoop, corridors: false });
  ok(resLoop.order.get(3)?.length === 2, "lineBands T-4814: return-only leg has 2 ordered lines");
  ok(resLoop.back.has(1) && resLoop.back.has(2), "lineBands T-4814: both lines get return-run BandProfiles");
  const [bo1] = lb.profileAt(resLoop.back.get(1), 0, 0.5);
  const [bo2] = lb.profileAt(resLoop.back.get(2), 0, 0.5);
  ok(Math.abs(bo1 - bo2) > 0.1, "lineBands T-4814: lines sharing return-only leg sit side by side", `bo1=${bo1.toFixed(3)}, bo2=${bo2.toFixed(3)}`);
  // Incremental add of a 3rd line sharing the return-only leg matches fresh rebuild
  const loopLines3 = [...loopLines, { id: 3, ok: true, path: [0 << 1, 2 << 1], back: [3 << 1] }];
  const loopEnds = new Map(loopEdges.map((e) => [e.id, e]));
  const incLoop = lb.lineBands(loopLines3, loopEdges, loopPts, { state: stLoop, corridors: false, ends: loopEnds, changed: { pts: loopPts, ends: loopEnds, edges: new Set() } });
  const freshLoop = lb.lineBands(loopLines3, loopEdges, loopPts, { state: lb.newBandState(), corridors: false });
  ok(incLoop.order.get(3)?.length === 3 && incLoop.order.get(3)?.join(",") === freshLoop.order.get(3)?.join(","), "lineBands T-4814 incremental: return-only leg order matches fresh rebuild");
}

// ---------------------------------------------------------------------------
// 6. map/terminalBays (splits, terminalEnds, profileTimes, assignBays, acrossAt)
// ---------------------------------------------------------------------------
{
  const tb = await import(pathToFileURL(path.join(APP_SRC, "map/terminalBays.ts")).href);
  const { UPGRADE } = await import(pathToFileURL(path.join(APP_SRC, "game/upgrades.ts")).href);
  const { META_PER_LINE, profileOf } = await import(pathToFileURL(path.join(APP_SRC, "map/profiles.ts")).href);

  // splitsAt & splitValue
  const stNode = { id: 1, platform: 160, one: 0, upgrades: 0 };
  const oneNode = { id: 2, platform: 160, one: 1, upgrades: 0 };
  const plainNode = { id: 3, platform: 0, one: 0, upgrades: 0 };
  const singleE = { id: 10, a: 1, b: 3, tracks: 1, oneWay: 0, join: 0, lengthM: 400 };
  const doubleE = { id: 11, a: 1, b: 3, tracks: 2, oneWay: 0, join: 0, lengthM: 400 };
  const joinedE = { id: 12, a: 1, b: 3, tracks: 1, oneWay: 0, join: 1, lengthM: 400 };

  ok(tb.splitsAt(singleE, 0, stNode), "terminalBays.splitsAt true for two-way single track at normal station");
  ok(!tb.splitsAt(singleE, 0, oneNode), "terminalBays.splitsAt false for one-track station");
  ok(!tb.splitsAt(singleE, 0, plainNode), "terminalBays.splitsAt false for plain node");
  ok(!tb.splitsAt(doubleE, 0, stNode), "terminalBays.splitsAt false for double track");
  ok(!tb.splitsAt(joinedE, 0, stNode), "terminalBays.splitsAt false when joined to one track of a double");

  const sp = [{ a: true, p: 80, lead: 60 }];
  ok(tb.splitValue(sp, 0, 400) === 1 && tb.splitValue(sp, 80, 400) === 1, "splitValue is 1 along platform");
  ok(near(tb.splitValue(sp, 110, 400), 0.5), "splitValue is 0.5 at midpoint of ease");
  ok(tb.splitValue(sp, 140, 400) === 0 && tb.splitValue(sp, 300, 400) === 0, "splitValue is 0 past lead");

  // splitsWhole & patchSplits parity
  const nodes = [
    { id: 1, platform: 160, one: 0, upgrades: 0 },
    { id: 2, platform: 0, one: 0, upgrades: 0 },
    { id: 3, platform: 0, one: 0, upgrades: 0 },
  ];
  const edges = [
    { id: 10, a: 1, b: 2, tracks: 1, oneWay: 0, join: 0, lengthM: 100 },
    { id: 11, a: 2, b: 3, tracks: 2, oneWay: 0, join: 0, lengthM: 300 },
  ];
  const sw = tb.splitsWhole(edges, nodes);
  ok(sw.res.stations.has(1) && sw.res.full.has(2) && sw.res.ends.get(10)?.[0]?.p === Infinity, "splitsWhole carries split into adjacent double track (full)");

  const nodesAfter = [{ ...nodes[0], one: 1 }, nodes[1], nodes[2]];
  const nodeMap = new Map(nodesAfter.map((n) => [n.id, n]));
  const atMap = new Map([[1, [edges[0]]], [2, [edges[0], edges[1]]], [3, [edges[1]]]]);
  const patched = tb.patchSplits(sw, [1], (id) => nodeMap.get(id), (n) => atMap.get(n) ?? [], (id) => id);
  ok(!patched.res.stations.has(1) && !patched.res.full.has(2) && !patched.res.ends.has(10), "patchSplits removes split & full when station becomes one-track");

  // terminalEnds + assignBays: two trains arriving close together at a dead-end terminal take BAY_OWN then BAY_OTHER
  const tNodes = [
    { id: 1, platform: 200, one: 0, upgrades: UPGRADE.terminal },
    { id: 2, platform: 200, one: 0, upgrades: 0 },
  ];
  const tEdges = [{ id: 10, a: 1, b: 2, tracks: 2, oneWay: 0, join: 0, lengthM: 2000 }];
  const tLines = [{ id: 0, ok: true, bus: undefined, stops: [1, 2], path: [10 << 1] }];
  const ends = tb.terminalEnds(tEdges, tNodes, tLines);
  const e0 = ends.get(0);
  ok(e0 && e0[0]?.kind === 3 && e0[1]?.kind === 1, "terminalEnds: dead end without terminal is kind 3, with terminal is kind 1");

  // Build minimal phase table for line 0: constant speed 20 m/s over 2000 m -> arrives at t=100 s
  const pRun0 = profileOf(0, 0, 0);
  const pRun1 = profileOf(0, 1, 0);
  const meta = new Float32Array(META_PER_LINE);
  meta[pRun0 * 4] = 0; meta[pRun0 * 4 + 1] = 1;
  meta[pRun1 * 4] = 1; meta[pRun1 * 4 + 1] = 1;
  const phases = new Float32Array([
    0, 0, 20, 0,  // run 0
    0, 0, 20, 0,  // run 1
  ]);
  const pt = tb.profileTimes(meta, [0], () => phases);
  ok(near(pt.get(pRun1)?.at(400), 20), "profileTimes.at computes constant-velocity arrival time");

  // Two trains arriving on run 1 (ending at node 1, which has terminal upgrade -> 2 bays) 10 s apart:
  const cur = new Float32Array([
    pRun1, 0, 200, NaN,
    pRun1, 10, 210, NaN,
  ]);
  const bays = tb.assignBays(cur, 1000, null, ends, (p) => pt.get(p));
  const c0 = tb.bayCode(bays[2]);
  const c1 = tb.bayCode(bays[tb.BAY_STRIDE + 2]);
  ok(c0 === tb.BAY_OWN && c1 === tb.BAY_OTHER, "assignBays puts overlapping arrivals on BAY_OWN then BAY_OTHER", `c0=${c0}, c1=${c1}`);
  ok(tb.bayGroup(bays[2]) === tb.bayGroup(bays[tb.BAY_STRIDE + 2]) && tb.bayGroup(bays[2]) >= 0, "assignBays encodes shared terminal group");

  // bayThru / bayP / endClear / acrossAt
  const thruEnc = -100 - 1;
  ok(tb.bayThru(thruEnc) && tb.bayP(thruEnc) === 100 && tb.endClear(thruEnc, 200) === 0, "bayThru/bayP/endClear decode through-platform overhang");
  ok(!tb.bayThru(200) && tb.bayP(200) === 200 && tb.endClear(200, 200) === 100, "bayThru/bayP/endClear decode dead-end clearance");
  // acrossAt for a train ending on BAY_OTHER crosses from +1 to -1 over [p, p + TURNBACK_M]
  const bayRow = [-1, 0, tb.BAY_OTHER + 4, 200];
  ok(tb.acrossAt(bayRow, 0, 0, 2000, 1000, 120) === 1, "acrossAt stays +1 far from crossover");
  ok(tb.acrossAt(bayRow, 0, 0, 2000, 1900, 120) === -1, "acrossAt reaches -1 inside platform");
  ok(near(tb.acrossAt(bayRow, 0, 0, 2000, 2000 - 200 - tb.TURNBACK_M / 2, 120), 0), "acrossAt is 0 at crossover midpoint");
}

console.log(`T-5114 worker unit tests: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
