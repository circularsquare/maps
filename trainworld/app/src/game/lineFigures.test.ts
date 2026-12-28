// docs/ui-inspectors.md "The Lines tab" (T-8155): a running line with trains that is missing from the shown demand
// figures says "calculating trips…" while a calculation is under way or held, unless trips are off or demand failed.
// Run with: npm run test:ts --prefix trainworld/app src/game/lineFigures.test.ts
import "./testBrowser";
const { DEMAND_DAYS } = await import("./days");
const { demandByDay, demandHeld, demandUpdating } = await import("./demand");
const { linesCalculating, linesPending } = await import("./lineFigures");
const { loadFailed, tripsOff } = await import("./loading");
const { world } = await import("./world");
import type { DemandView, LineDemand } from "./demand";
import type { LineInput, LineStats } from "./types";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const mkLine = (id: string, tphP = [6, 4, 4, 6, 2]): LineInput => ({ id, tphP } as unknown as LineInput);
const mkStats = (status: LineStats["status"]): LineStats => ({ status } as unknown as LineStats);
const mkWorld = (lines: LineInput[], stats: Record<string, LineStats>) =>
  ({ version: 1, save: { lines }, lineStats: stats } as unknown as NonNullable<typeof world.value>);
const mkView = (entries: [string, number][]): DemandView => ({
  version: 1, day: 0, round: 3, final: true,
  lines: new Map(entries.map(([id, ridersPerDay]) => [id, { ridersPerDay } as LineDemand])),
  stations: new Map(),
} as unknown as DemandView);
const setView = (view: DemandView | null) => {
  demandByDay.value = DEMAND_DAYS.map(() => ({ view, cities: new Map(), intercity: null }));
};

const a = mkLine("a");
const zero = mkLine("zero");
const stopped = mkLine("stopped");
const noTrains = mkLine("noTrains", [0, 0, 0, 0, 0]);
world.value = mkWorld([a, zero, stopped, noTrains], {
  a: mkStats("running"),
  zero: mkStats("running"),
  stopped: mkStats("inactive"),
  noTrains: mkStats("running"),
});

// Calculating with no figures yet: every running line with trains says "build"
linesPending.value = new Map();
setView(null);
demandUpdating.value = true;
demandHeld.value = false;
tripsOff.value = false;
assert(linesCalculating.value.get("a") === "build", "running line missing when no figures shown gets calculating label");
assert(linesCalculating.value.get("zero") === "build", "second running line missing gets calculating label");
assert(!linesCalculating.value.has("stopped"), "inactive line does not get calculating label");
assert(!linesCalculating.value.has("noTrains"), "line with no trains does not get calculating label");

// Entry with 0 riders is not missing; absent line still gets label
setView(mkView([["zero", 0]]));
assert(linesCalculating.value.get("a") === "build", "missing running line still gets label beside solved lines");
assert(!linesCalculating.value.has("zero"), "line with 0-rider entry does not get label");

// Held (e.g. paused with recalc off) also shows label for missing line
demandUpdating.value = false;
demandHeld.value = true;
assert(linesCalculating.value.get("a") === "build", "missing running line gets label while demand is held");

// Trips off clears label even if demandHeld stayed true
tripsOff.value = true;
assert(!linesCalculating.value.has("a") && linesCalculating.value === linesPending.value, "tripsOff drops label even with demandHeld");
tripsOff.value = false;

// Nothing calculating or held: no label
demandUpdating.value = false;
demandHeld.value = false;
assert(!linesCalculating.value.has("a") && linesCalculating.value === linesPending.value, "no label when nothing is calculating or held");

// All running lines present: returns the exact same map object as linesPending
demandUpdating.value = true;
setView(mkView([["a", 120], ["zero", 0]]));
const pending = new Map<string, "build" | "change">([["zero", "change"]]);
linesPending.value = pending;
assert(linesCalculating.value === pending, "same map object returned when no line is missing");

// A line already pending as "change" keeps "change" even when missing from demandView
setView(mkView([["a", 120]]));
assert(linesCalculating.value === pending && linesCalculating.value.get("zero") === "change", "already-pending line keeps its kind and map reference");

// Failed calculation drops missing-line label even if demandHeld stayed true
linesPending.value = new Map();
demandUpdating.value = false;
demandHeld.value = true;
setView(mkView([["zero", 0]]));
assert(linesCalculating.value.get("a") === "build", "missing running line shows label before failure");
loadFailed("failed", true);
assert(!linesCalculating.value.has("a") && linesCalculating.value === linesPending.value, "loadFailure drops label even with demandHeld");

console.log("lineFigures.test.ts: ok");
