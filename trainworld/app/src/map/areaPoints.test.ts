// docs/ui-building.md "The Select tool": both drawn ends must be inside, in the current view.
import "./testLocation";
import type { TrackEdge, TrackNode, WorldView } from "../game/types";
import type { NetworkBuffers } from "./networkTypes";
import type { Rect } from "./dragBox";
import { anchor, makeAnchor, setAnchor } from "./geo";
import { putShownNet, setPatchedNetReader } from "./trackStrokes";
import { hidden, setBlueprintsHidden, setHidden } from "./visibility";
import { sameBuilt } from "../game/worldDiff";
import { areaPoints, freshArea, freshPick, pickPoints } from "./areaPoints";

function assert(ok: unknown, why: string) {
  if (!ok) throw new Error(why);
}

let reads = 0, pan = 0;
const overlay = {
  toScreen: (x: number, y: number): [number, number] => [x + pan, y],
  toScreenInto(x: number, y: number, out: { [i: number]: number }, at = 0) {
    out[at] = x + pan;
    out[at + 1] = y;
  },
};
const nodes = new Map<number, TrackNode>(), edges: TrackEdge[] = [];
const edgePts = new Map<number, Float32Array>();
const line = (i: number, y: number) => Float32Array.of(i, y, 0, i + 1, y, 0);
for (let i = 0; i <= 20; i++) {
  nodes.set(i, { id: i, lng: 0, lat: 0, flying: i === 8 } as TrackNode);
  if (i === 20) break;
  edges.push({ id: i, a: i, b: i + 1, tracks: i === 2 ? 2 : 1, built: i !== 9, levelMin: 0, levelMax: 0 } as TrackEdge);
  edgePts.set(i, line(i, 0));
}
nodes.get = (id) => { reads++; return Map.prototype.get.call(nodes, id); };
const movePlan = { anchors: new Map(), nodes: new Map([[6, { x: 0.25, y: 0 }]]) };
const w = { nodes, edges, movePlan } as unknown as WorldView;
const net = { edgePts, edgeDraw: new Map([[2, { rails: [line(2, -1), line(2, 3)], order: [0, 1], lane: 0 }]]) } as unknown as NetworkBuffers;
putShownNet(net);
const area = areaPoints(w, net);
let freshReads = 0;
const referenceNodes = new Map(nodes);
referenceNodes.get = (id) => { freshReads++; return Map.prototype.get.call(referenceNodes, id); };
const reference = { ...w, nodes: referenceNodes };
for (pan = 0; pan < 5; pan++) {
  const rect: Rect = [-1, -2, 20 + pan * 0.8, 2];
  const got = area.within(rect, overlay, [8]);
  assert(reads === nodes.size, "one node lookup per handle over the whole drag");
  const expected = freshArea(reference, net, rect, overlay, [8]);
  assert(sameBuilt(got, expected), "plain, double, planned and flyover picks preserve order");
  assert(got.edges.length === (pan ? 19 : 20), "the camera moves and partly enclosed pieces drop out");
}
assert(freshReads === nodes.size * 5, "fresh walk looks up each handle every frame");
const pick = pickPoints(w, net, [2], [1]);
reads = 0;
pick.base(2);
assert(reads === 1, "an off-screen base needs no handle");
assert(pick.handle(2)[3] === 0, "the picked single takes priority over the double");
pick.base(2);
pick.handle(2);
assert(reads === 2, "a repeated hover reuses both places");
const other = pickPoints(w, net, [2], [2]);
other.base(2);
assert(other.handle(2)[3] === 1, "a new pick follows the drawn double");

// Bypass invalidation deliberately so the check must catch a stale base, network and picked rail.
const errors: string[] = [], report = console.error;
try {
  console.error = (message: string) => errors.push(message);
  const live = freshPick(w, net, [2], [1]);
  live.base(2, pick.base(2));
  live.handle(2, pick.handle(2));
  assert(!errors.length, "an unchanged pick matches");
  const moved = new Map(nodes);
  moved.set(2, { ...nodes.get(2)!, lng: 1 });
  freshPick({ ...w, nodes: moved }, net, [2], [1]).base(2, pick.base(2));
  const shifted = new Map(edgePts).set(1, line(1, 4));
  freshPick(w, { ...net, edgePts: shifted }, [2], [1]).handle(2, pick.handle(2));
  freshPick(w, net, [2], [2]).handle(2, pick.handle(2));
} finally {
  console.error = report;
}
assert(sameBuilt(errors, ["T-8364 check: stale pick base", "T-8364 check: stale pick handle", "T-8364 check: stale pick handle"]),
  "live world, renderer network and preferred edges independently expose stale pick points");

function changed(label: string, change: () => void, world = w, drawn = net) {
  const box = areaPoints(w, net), selected = pickPoints(w, net, [2], [1]);
  assert(box.current(w, net) && selected.current(w, net), "same drawing");
  change();
  assert(!box.current(world, drawn) && !selected.current(world, drawn), label);
}
changed("new world with same version", () => {}, { ...w });
changed("planned move undone", () => {}, { ...w, movePlan: undefined });
changed("renderer network", () => {}, w, { ...net });
changed("shown network", () => putShownNet({ ...net }));
changed("click patch", () => setPatchedNetReader(() => net));
changed("patch gone", () => setPatchedNetReader(undefined));
changed("blueprints", () => setBlueprintsHidden(true));
assert(!areaPoints(w, net).within([-10, -2, 30, 2], overlay, []).edges.includes(9), "hidden blueprint");
setBlueprintsHidden(false);
changed("level", () => setHidden(new Set(), 1, 0, hidden));
changed("mode", () => setHidden(new Set(), 0, 1, hidden));
setHidden(new Set(), 0, 0, hidden);
const original = anchor();
changed("draw anchor", () => setAnchor(makeAnchor(0, 0, original.version + 1)));
setAnchor(original);
