// docs/ui-map.md "Track display": a station on built track splits a Profit stretch.
import type { DemandView, LineDemand } from "./demand";
import type { MoneyTerms } from "./moneyRules";
import type { WorldView } from "./types";
import "./testBrowser";

const { fedLine } = await import("./demandFeed");
const { world } = await import("./world");
const { forgetMoneyWorld, moneyWorld } = await import("./money");
const { incomeFor } = await import("./moneyRules");
const { freshly, sameBuilt } = await import("./worldDiff");

const terms = {
  fares: { base: 2.5, perKm: 0.2, nodes: [[0, 2.5], [20, 6.5]] },
  economy: 1, upkeepRider: 10,
} as MoneyTerms;
const riders: LineDemand = {
  ridersPerDay: 100, fullestPct: 10, boardings: [100, 0],
  loads: [new Float32Array([100, 0])],
  board: [new Float32Array([100, 0, 0, 0])],
  alight: [new Float32Array([0, 100, 0, 0])],
};
const view = { lines: new Map([["run", { ...riders, ...fedLine(riders) }]]), railTripsPerDay: 100 } as DemandView;
const station = (num: number, built = false) => ({ id: String(num), num, built, lng: -74 + num / 100, lat: 40.75 });
const p = station(3), q = station(4), moved = { ...p, lat: 40.76 };
const run = { id: "run", num: 1, stops: ["1", "2"] };
let version = 0;
function network(extra: typeof p[] = [], stop?: "out" | "back", track?: "node" | "anchor" | "planned") {
  const lines = [run];
  if (stop) lines.push({ id: "plan", num: 2, stops: stop === "out" ? ["1", "3"] : ["1", "2"] });
  return {
    version: ++version, save: { lines, stations: [station(1, true), station(2, true), ...extra] },
    lineStats: {
      run: { status: "running", stopS: [[0, 1000], [0, 1000]] },
      plan: { status: "planned", stopS: [[], []], backRun: stop === "back" ? ["2", "3", "1"] : undefined },
    },
    nodes: new Map([[3, { builtPorts: track === "node" ? 2 : 0, anchor: track && track !== "node" ? 0 : undefined }]]),
    edges: track ? [{ id: 0, built: track !== "planned" }] : [],
  } as unknown as WorldView;
}
function step(label: string, next: WorldView, changed: boolean) {
  const previous = moneyWorld.peek();
  world.value = next;
  const held = moneyWorld.peek();
  if (held !== (changed ? next : previous)) throw Error(label);
  const income = (w: WorldView | null) => freshly(() => incomeFor(w, terms, view, undefined, 0));
  const live = income(next);
  if (!(live.perHour[0] > 0) || !sameBuilt(income(held), live)) throw Error(label + " income");
}

step("start", network(), true);
step("place", network([p]), false);
step("place another", network([p, q]), false);
step("remove one", network([p]), false);
step("move", network([moved]), false);
for (const direction of ["out", "back"] as const) {
  step("add stop " + direction, network([moved], direction), true);
  step("move stop " + direction, network([p], direction), true);
  step("drop stop " + direction, network([p]), true);
  step("move former stop", network([moved]), false);
}
step("build station", network([{ ...moved, built: true }]), true);
step("remove built station", network(), true);
for (const track of ["node", "anchor"] as const) {
  step("place on " + track, network([p], undefined, track), true);
  step("move on " + track, network([moved], undefined, track), true);
  step("remove on " + track, network([], undefined, track), true);
}
const planned = network([p], undefined, "planned");
step("place on planned track", planned, false);
step("build track", { ...planned, version: ++version, edges: planned.edges.map(e => ({ ...e, built: true })) }, true);

const empty = (v: number) => ({ version: v, save: { lines: [], stations: [p] }, lineStats: {}, nodes: new Map(), edges: [] }) as unknown as WorldView;
world.value = empty(50);
const first = moneyWorld.peek();
world.value = empty(51);
forgetMoneyWorld();
if (moneyWorld.peek() !== first) throw Error("still showing previous game");
world.value = empty(52);
if (moneyWorld.peek() !== world.peek()) throw Error("new game");
world.value = empty(1);
if (moneyWorld.peek() !== world.peek()) throw Error("restarted worker");
world.value = empty(1);
if (moneyWorld.peek() !== world.peek()) throw Error("restarted worker with the same version");
