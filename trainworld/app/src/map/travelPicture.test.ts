// docs/ui-demand-views.md "Isochrone map"
import { cellGroups, parentIndex, travelIndex, travelKey } from "../workers/commutersProtocol";
import { h3Outline } from "./h3Outline";
import { ownership, paint, travelGeometry, type Geometry } from "./travelPicture";

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}
type Point = [number, number];
function cell(x: number, width = 40, y = 50) {
  const outline = Array.from({ length: 6 }, (_, i): Point => {
    const angle = (i + 0.5) * Math.PI / 3;
    return [x + width * Math.cos(angle) / Math.sqrt(3), y + width * Math.sin(angle) / Math.sqrt(3)];
  });
  return { x, y, width, outline };
}
const lone = [cell(50)];
const areas = ownership(101, 101, lone);
for (let i = 0; i < 6; i++) {
  const a = i * Math.PI / 3;
  const at = (angle: number, r: number) =>
    areas[(50 + Math.round(r * Math.sin(angle))) * 101 + 50 + Math.round(r * Math.cos(angle))];
  check(at(a, 19) === 1 && !at(a, 21) && at(a + Math.PI / 6, 22) === 1, "Each side is nearer than its corners");
}
const mixed = ownership(151, 101, [cell(50, 80), cell(105, 30), cell(135, 30)]);
check(mixed.slice(50 * 151 + 50, 50 * 151 + 136).every(Boolean), "No gap at a change of size");

check(mixed[75 * 151 + 65] === 1 && !mixed[95 * 151 + 65], "A small neighbor cannot cut into a large outline");

const cities = [cell(30), cell(70)];
const shared = ownership(101, 101, cities);
const parts = cities.map((c, i) => Float64Array.of(c.x, c.y, 10 + i, c.width));
const { pixels, times } = paint({ areas: shared, parts }, parts, m => m);
for (let x = 30; x <= 70; x++) {
  const j = 50 * 101 + x;
  check(times[shared[j]] === (x <= 50 ? 10 : 11) && pixels[j * 4 + 2] === times[shared[j]], "The nearest city supplies time and color");
}
check(!pixels[3] && Number.isNaN(times[shared[0]]), "A gap has neither color nor minutes");

const split = [{ ...cell(50), x: 40 }, { ...cell(50), x: 60 }];
const pair = ownership(101, 101, split);
check(pair[33 * 101 + 40] === 1 && pair[67 * 101 + 60] === 2, "Two halves of one parent keep their stored width");
const neighbor = ownership(101, 101, [...split, { ...cell(40, 40, 10), y: 7.2 }]);
for (let y = 8; y <= 50; y++)
  check(!!neighbor[y * 101 + 40], "A split parent leaves no wedge toward its real neighbor");

// Python H3 4.4.1, including a face crossing at Trondheim and a pentagon.
function corners(id: bigint, expected: Point[]) {
  const actual = h3Outline(travelIndex(travelKey(id)));
  check(expected.length === actual.length && expected.every(([lng, lat]) =>
    actual.some(([x, y]) => Math.hypot(x - lng, y - lat) < 1e-8)), "H3 corners for " + id.toString(16));
}
const cairo = 0x893e628ccc3ffffn;
corners(cairo, [
  [31.315191527, 29.987847096], [31.314952937, 29.985887370], [31.316778641, 29.984721260],
  [31.318842941, 29.985514842], [31.319081600, 29.987474546], [31.317255890, 29.988640689],
]);
corners(0x8908336337bffffn, [
  [9.438385311, 63.143694999], [9.435751414, 63.143150652], [9.435897726, 63.141660126],
  [9.438677708, 63.140713969], [9.441550988, 63.141618958], [9.441285112, 63.142929140], [9.440238672, 63.143064209],
]);
corners(0x830800fffffffffn, [
  [9.597145345, 64.528090380], [10.249885377, 64.310524647], [10.618774790, 64.263700106],
  [11.305775976, 64.459677872], [11.529258368, 64.595948612], [11.313362826, 64.939892762],
  [11.075818239, 65.073062456], [10.231496005, 65.087510313], [9.859998668, 65.030354819], [9.580475136, 64.694692917],
]);

// Cairo at zoom 13, relative to (760, 480). The weighted center is 16 pixels west of the true center.
const project = (id: bigint, left: number, top: number) => h3Outline(id).map(([lng, lat]): Point => {
  const merc = (a: number) => Math.asinh(Math.tan(a * Math.PI / 180));
  return [851 - left + (lng - 31.32) * 2 ** 22 / 360, 488.5 - top + (merc(29.99) - merc(lat)) * 2 ** 22 / (2 * Math.PI)];
});
const parentOf = parentIndex(8);
function fine(id: bigint, x: number, y: number, left: number, top: number) {
  const parent = parentOf(id);
  return { x, y, outline: project(id, left, top), parent: { id: parent, outline: () => project(parent, left, top) } };
}
const hourglass = ownership(101, 101, [fine(cairo, 40.22, 51.37, 760, 480)]);
check(hourglass[42 * 101 + 70] === 1 && hourglass[42 * 101 + 20] === 1, "The merged Cairo cell fills its own and its sibling's area");

// The straight edge of the large parent misses the zigzag edge of its neighbor's children.
const small = [
  fine(0x893e628c883ffffn, 113.75, 81.11, 960, 700),
  fine(0x893e628c88bffffn, 57.79, 95.43, 960, 700),
];
const large = { x: 94.75, y: 179.51, outline: project(0x883e628c81fffffn, 960, 700) };
const wedge = ownership(201, 201, [...small, large]);
check(wedge[115 * 201 + 78] === 2, "The nearer weighted center fills the wedge beside a large parent");
check(wedge[180 * 201 + 95] === 3, "The large outline keeps its own pixels");
check(!ownership(201, 201, small)[180 * 201 + 95], "A parent without a stored cell stays clear");

const parent = 0x883e62bb6dfffffn;
const outline = project(parent, 1250, 240);
const halves = ownership(151, 151, [{ x: 62, y: 108, outline }, { x: 72, y: 45, outline }]);
check(halves[108 * 151 + 62] === 1 && halves[45 * 151 + 72] === 2, "Both zones own their side of one H3 parent");
check(halves.slice(45 * 151, 109 * 151).every((v, j) => j % 151 !== 67 || !!v), "No gap between the two zones");
const input = BigUint64Array.of(parent, parent, cairo, 0x893e628ccc7ffffn);
const coarse = cellGroups(input, 8);
check(cellGroups(input, 9).count === 4 && coarse.count === 2 && [...coarse.indices][1] === 0x883e628ccdfffffn,
  "At the grouped level each parent's H3 index owns one area");

const box = { W: 101, H: 101, x0: 0, y0: 0, x1: 1, y1: 1 };
const ids = ["a", "b"];
const build = (rows: Float64Array[]) => ownership(box.W, box.H, rows.map(row => cell(row[0], row[3])));
function geometry(at: typeof box, res: number, cities: string[], answers: (Float64Array | undefined)[], old?: Geometry): Geometry {
  const shape = travelGeometry(at, res, cities, answers, old);
  return shape.areas ? shape as Geometry : { ...shape, areas: build(shape.parts) };
}
const first = geometry(box, 9, ids, parts);
const partial = geometry({ ...box }, 9, ids, [undefined, parts[1].slice()], first);
const complete = geometry(box, 9, ids, parts, partial);
check(first.areas === partial.areas && first.areas === complete.areas, "A late city never changes ownership on the next hover");
const next = Float64Array.of(70, 50, 35, 40);
const waiting = paint(partial, [undefined, next], m => m);
const a = 50 * 101 + 30, b = 50 * 101 + 70;
check(!waiting.pixels[4 * a + 3] && Number.isNaN(waiting.times[partial.areas[a]]), "A missing answer has no color or time");
check(waiting.pixels[4 * b + 2] === 35 && waiting.times[partial.areas[b]] === 35, "The other city keeps its own area numbers");
const remaining = geometry(box, 9, ["b"], [undefined], complete);
check(remaining.areas[a] === 0 && remaining.areas[b] === 1, "A city leaving preserves the remaining city's centers");
check(geometry(box, 8, ids, [undefined, parts[1]], complete).areas[a] === 0, "Another level drops stale centers");
check(geometry({ ...box, x0: -1 }, 9, ids, [undefined, parts[1]], complete).areas[a] === 0, "A pan drops stale centers");
check(geometry(box, 9, ids, [parts[0], next], first) === first, "Changed minutes only repaint");
const moved = Float64Array.of(80, 50, 35, 40);
check(geometry(box, 9, ids, [parts[0], moved], first).areas !== first.areas, "Changed centers rebuild ownership");
