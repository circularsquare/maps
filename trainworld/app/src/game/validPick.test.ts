// docs/ui-building.md "The Select tool": what a narrowed pick of track may be.
// Run with: npm run test:ts --prefix trainworld/app src/game/validPick.test.ts
import "../map/testLocation";
import type { TrackEdge, WorldView } from "./types";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
g.addEventListener ??= () => {};
const { startClock } = await import("./clock");
startClock(500);
const { validPick } = await import("./blueprintPick");
const { world } = await import("./world");
const { kAtY } = await import("../map/geo");
const { live } = await import("../map/live");

// Pieces 1 and 2: two doubles side by side (one quad). Pieces 3 and 4: a double running on into a four track piece.
const edge = (id: number, tracks: number, bundle?: number, slot?: number) =>
  ({ id, a: 2 * id, b: 2 * id + 1, tracks, bundle, slot, built: true, lengthM: 100 }) as TrackEdge;
const line = (x: number, y: number) => new Float32Array([x, y, 0, x + 100, y, 0]);
const edgePts = new Map([[1, line(0, 0)], [2, line(0, 4 * kAtY(0))], [3, line(1000, 0)], [4, line(1100, 0)]]);
live.overlay = { renderer: { net: { edgePts } } } as unknown as typeof live.overlay;
world.value = { edges: [edge(1, 2, 7, 0), edge(2, 2, 7, 1), edge(3, 2), edge(4, 4)], nodes: new Map(), save: { stations: [] } } as unknown as WorldView;

const tracks = (edgeId: number, ...slots: number[]) => slots.map((slot) => ({ edge: edgeId, slot }));
const show = (list: ReturnType<typeof tracks>, keep?: (id: number) => boolean) => {
  const p = validPick({ edges: [], stations: [], built: true, tracks: list }, keep);
  return `${p.edges.join()} ${p.tracks?.map((o) => `${o.edge}:${o.slot}`).join() ?? "whole"}`;
};
function is(got: string, want: string) {
  if (got !== want) throw new Error(`got "${got}", want "${want}"`);
}

is(show([...tracks(1, 0), ...tracks(1, 0)]), "1 1:0");
is(show(tracks(1, 0, 1)), "1 1:0,1:1");
is(show([...tracks(1, 0, 1), ...tracks(2, 0, 1)]), "1,2 whole");
is(show([...tracks(3, 0, 1), ...tracks(4, 1)]), "3,4 3:0,3:1,4:1");
is(show([...tracks(3, 0, 1), ...tracks(4, 0, 1, 2, 3)]), "3,4 whole");
is(show([...tracks(3, 0, 1), ...tracks(4, 1)], (id) => id !== 4), "3 whole");
is(show(tracks(1, 0), () => false), " whole");
