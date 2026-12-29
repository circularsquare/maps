// docs/world.md "Track model (sim/src/track)" ("The seam", T-4248). A network the track model has cut elsewhere than at 180 degrees is drawn where the same
// network cut at 180 is, and whatever the clock worker posts of it lies in -180 to 180.
import "../game/bubbleTestEnv";
import { foldRows, foldX, makeFrame, nearX } from "../game/frame";
import { alongLine, anchorWanted, askedAnchor, cutWorld, fromCut, makeAnchor, netAnchor, toLngLat, toLocal, WORLD_ANCHOR, worldToLocal } from "./geo";
import { buildingAt } from "../game/buildings";
import { groundDist, lngLatToPack } from "../game/coords";
import { parseMovePlan } from "./movePlan";
import { parseHeldRails } from "../workers/heldRails";
import type { ClockNode } from "../workers/protocol";

function same(got: unknown, want: unknown, what: string) {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);
}
function close(got: ArrayLike<number>, want: ArrayLike<number>, by: number, what: string) {
  for (let i = 0; i < want.length; i++) if (!(Math.abs(got[i] - want[i]) <= by)) throw new Error(`${what}: ${got[i]}, not ${want[i]}`);
}
const frame = makeFrame({ kind: "merc", lon: 0, lat: 0 }), plane = 40_030_228.884;

// a piece of track in New York, one near the seam's own side and one over 180, in the world units of a cut
const TRACK = [[-74.01, -74, -73.98], [99, 98.9, 98.8], [-179.98, -179.99, 180, 179.99]], LAT = 40.73;
const piecesAt = () => TRACK.map((p) => Float64Array.from(p.flatMap((lng) => [...toLocal(lng, LAT, WORLD_ANCHOR), 0])));
const uncut = piecesAt();
for (const cut of [100, -60, -100]) {
  cutWorld(cut);
  const pieces = piecesAt();
  same(pieces.every((p) => p.every((x, k) => k % 3 || !k || Math.abs(x - p[k - 3]) < 2e4)), true, `every piece is whole, cut at ${cut}`);
  for (const [lng, round] of [[-74, false], [0, true], [180, true], [-179, true]] as const) {
    const at = netAnchor(lng, 41, 1), was = makeAnchor(lng, 41, 1, round);
    same([at.round, at.cut], [true, cut], "held round the anchor");
    // (New York's as they are drawn with no cut; the piece over 180 only round an anchor, where it was torn before)
    pieces.forEach((p, i) => {
      if (i < 2 && lng !== 180 && lng !== -179) close(worldToLocal(p, at), worldToLocal(uncut[i], was), 0.6, `piece ${i} drawn from ${lng}, cut at ${cut}`);
      const drawn = worldToLocal(p, at);
      TRACK[i].forEach((l, k) => close([Math.cos((toLngLat(drawn[k * 3], 0, at)[0] - l) * Math.PI / 180)], [1], 1e-9, `piece ${i}, point ${k} from ${lng}`));
    });
  }
}
cutWorld(-180);
same([netAnchor(-74, 41, 1).round, WORLD_ANCHOR.cut], [false, -180], "a network cut at 180");

// the anchor of a cut network is a round one for every view, and for one as wide as the world the round one at 0
const cutAt = makeAnchor(-74, 41, 1, true, 100);
same(anchorWanted(-74, 41, 10, cutAt, 1), null, "a view the anchor holds");
same(anchorWanted(20, 41, 14, cutAt, 1), { lng: 20, lat: 41, round: true }, "a view far from it");
same(anchorWanted(20, 30, 1, cutAt, 400), { lng: 0, lat: 30, round: true }, "a view wider than the world");
same(anchorWanted(20, 30, 1, makeAnchor(0, 41, 1, true, 100), 400), null, "and held there");

// a box round stations is taken from the cut
same(fromCut([-74, 140, 99], cutAt), [286, 140, 459], "from the cut");
const lngs = [-74, 140];
same(fromCut(lngs, makeAnchor(0, 0, 1)) === lngs, true, "cut at 180");

// folding: what lies in -180 to 180 stays to the bit, a stored point lands on its millimetre and one thing moves whole
const ny = -8825739.277684378, east = 31205616.445;
same([foldX(ny), foldX(plane / 2), foldX(-plane / 2)], [ny, plane / 2, -plane / 2], "inside");
same([foldX(east), foldX(east - 2 * plane), foldX(east + plane)], [-8824612.439, -8824612.439, -8824612.439], "from other copies");
same(foldRows([east, 1, plane / 2 + 5, 2], 2), [east - plane, 1, plane / 2 + 5 - plane, 2], "by the first point");
close(foldRows([plane / 2 - 5, 1, plane / 2 + 5, 2], 2), [plane / 2 - 5, 1, plane / 2 + 5, 2], 0, "over 180 it runs on");
same(foldRows([7, 8, east, 1], 2, 2, 4, true), [7, 8, -8824612.439, 1], "part of a row");
close(frame.toLonLat(east, 0), frame.toLonLat(east - plane, 0), 1e-12, "a place on any copy");
close([nearX(ny, east), nearX(ny, ny + 5)], [ny + 2 * Math.PI * 6371008.8, ny], 1e-3, "the copy nearest another");

// the move plan's rows: each kind of thing, with numbers beside its points that are no x
const plan = (by: number) => Float64Array.from([1, 1, 1, 1,
  7, 7, 0, 2, 1, 3, ny + by, 5, 0, ny + 50 + by, 6, 0, ny + 90 + by, 7, 0, 80, 90,
  4, 7, 0, ny + by, 5, 1, 0.3, 100, 2, -2, 2,
  9, 7, 0, 7, 40, ny + by, 5, 0, 0.3, 100, 1, 0, 11, 1, 0, 0, 0, 2, ny + by, 5, 0, ny + 40 + by, 5, 0,
  0]);
const parsed = (rows: Float64Array) => { const p = parseMovePlan(rows)!; return [[...p.edges.values()], [...p.nodes.values()], [...p.anchors.values()]]; };
const flat = (v: unknown): number[] => typeof v === "number" ? [v] : v && typeof v === "object" ? Object.values(v).flatMap(flat) : [];
const folded = flat(parsed(plan(plane))), want = flat(parsed(plan(0)));
same(folded.length, want.length, "the move plan's numbers");
close(folded, want, 2e-3, "the move plan");

// the rails and boxes held stations move: two pieces' rails, one anchored box and one that is a node
const heldRows = (by: number) => {
  const rails = (piece: number) => [1, piece, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, ny + by, 5, 0, ny + 40 + by, 5, 0];
  const anchored = [1, 2, 0, 3, 12, NaN, 4, 7, 0, 7, 40, ny + by, 5, 0, 0.3, 100, 1, 0, 11, 1, 0, 0, 0, 2, ny + by, 5, 0, ny + 40 + by, 5, 0];
  const node = [0, 0, NaN, NaN, 6, 7, 0, ny + by, 5, 0, 0.3, 100, 0];
  return Float64Array.from([1, 2, 7, 18, ...rails(7), 8, 18, ...rails(8), 2, 4, anchored.length, ...anchored, 6, node.length, ...node, 4, 2, 7, 8, 2, 4, 6]);
};
const far = { x: 0, y: 0 } as ClockNode;
const heldNow = (rows: Float64Array) => { const e = parseHeldRails(rows, () => far).entries.get(4)!; return flat([[...e.rails.values()].map((r) => r.tracks.map((t) => [...t])), e.boxes.map((b) => [b, "way" in b ? [...b.way] : []])]); };
const held0 = heldNow(heldRows(0));
same(held0.filter((v) => Math.abs(v - ny) < 100).length > 6, true, "the held rails' numbers are read");
close(heldNow(heldRows(plane)), held0, 2e-3, "the held rails and boxes");

// the page pans as the cut moves: it asks for an anchor it numbers as the one the worker has just made, and for the next
const held = makeAnchor(-74, 40, 6, true, 100), to = (lng: number, version: number) => ({ lng, lat: 40, version, round: false });
const one = askedAnchor(to(-60, 6), held, 1)!, two = askedAnchor(to(-50, 7), one, one.version - 6)!;
same([one.lng, one.version, two.lng, two.version], [-60, 7, -50, 8], "both pans are taken");
same(askedAnchor(to(-60, 6), held, 0), null, "one overtaken by an opening is not");
same(askedAnchor(to(-60, 9), held, 1)!.version, 9, "a later one keeps its number");

// a line's stops, over 180 or not
same(alongLine([179, -179, -178]), [179, 181, 182], "east over 180");
same(alongLine([-179, 179, 178]), [-179, -181, -182], "west over 180");
same(alongLine([-74, 0, 100]), [-74, 0, 100], "elsewhere as they are");

// a building over 180, its outline running on, under a point on either side of it
const by180 = (m: number) => plane / 2 + m, hall = { id: 3, corners: [by180(-50), 0, by180(50), 0, by180(50), 80, by180(-50), 80], members: [], name: "", built: true } as unknown as Parameters<typeof buildingAt>[0][number];
same([-20, 20 - plane, 70 - plane].map((m) => buildingAt([hall], by180(m), 40)?.id ?? null), [3, 3, null], "a click on a building over 180");
const [e0, e1] = [lngLatToPack(179.999, 0), lngLatToPack(-179.999, 0)];
close([groundDist(e0.x, e0.y, e1.x, e1.y)], [222.4], 1, "ground metres over 180");
console.log("PASS seam");
