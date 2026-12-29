// docs/ui-panels.md "Trouble list": each capacity mark follows the nearest station until the stations change.
import type { WorldView } from "../game/types";
import "../map/testLocation";

(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { document?: unknown }).document ??= { baseURI: "http://localhost/", documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};

const { itemsOf } = await import("./TroubleList");
const { lngLatToPack } = await import("../game/coords");
const { toLngLat } = await import("../map/geo");

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

const mark = { x: 0, y: 0, rho: 1.1, delayS: 10, kind: 4, tph: 10, held: false, why: 0 };
const marks = [mark, { ...mark, kind: 2, delayS: 8 }, { ...mark, x: 50000, delayS: 6 }];
const p = lngLatToPack(...toLngLat(0, 0));
let reads = 0;
function world(name: string) {
  const stations = [
    { id: "1", name: "West", x: p.x - 500, y: p.y },
    { id: "2", name, get x() { reads++; return p.x; }, y: p.y },
  ];
  return { save: { stations, lines: [] }, nodes: new Map(), capacity: [marks] } as unknown as WorldView;
}
const labels = (w: WorldView) => itemsOf(w, 0, null).map(row => row.label);
const w = world("Central"), first = labels(w);
assert(first.length === 3 && first[0].includes("Central") && first[1].includes("Central"), "junction and platform name the nearest station");
assert(!first[2].includes("Central"), "distant junction has no place name");
assert(reads === marks.length, "one pass per mark");
const again = labels(w);
assert(again.join("|") === first.join("|") && reads === marks.length, "cached marks read no station coordinates");
const renamed = labels(world("East"));
assert(renamed.join("|") === first.join("|").replaceAll("Central", "East"), "new station list updates both names");
