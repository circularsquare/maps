// docs/ui-windows.md "Achievements"
import "../game/testBrowser";
import type { WorldView } from "../game/types";

const { startClock } = await import("../game/clock");
startClock(0);
const { usedAcross } = await import("./trackPick");
const { kAtY } = await import("./geo");

const points = new Map<number, Float32Array>();
const running = new Map<string, boolean>();
const edges = [0, 1, 2, 3].map(slot => {
  const y = slot * 40 * kAtY(0);
  points.set(slot, Float32Array.of(0, y, 0, 1000, y, 0));
  return { id: slot, slot, tracks: 2, bundle: 1, built: true, offsets: [-10, -10, -10, 10, 10, 10], lines: [String(2 * slot), String(2 * slot + 1)] };
});
const lineStats = Object.fromEntries(edges.flatMap(e => e.lines.map((id, slot) => {
  running.set(id, true);
  return [id, { runRows: { own: [e.id, slot, 0, 1, 0, 0, -1], back: [] } }];
})));
const w = { edges, lineStats } as unknown as WorldView;
if (!usedAcross(w, running, points)) throw Error("Four pairs spaced 20 metres apart must count");
running.delete("7");
if (usedAcross(w, running, points)) throw Error("Seven running tracks do not count");
running.set("7", true);
const planned = { ...w, edges: w.edges.map(e => ({ ...e, built: e.id < 3 })) };
if (usedAcross(planned, running, points)) throw Error("Blueprint pieces do not count");
points.set(3, Float32Array.of(0, 1000, 0, 1000, 1000, 0));
if (usedAcross(w, running, points)) throw Error("Distant branches do not count");
