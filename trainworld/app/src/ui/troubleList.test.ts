// docs/ui-panels.md "Trouble list": each capacity mark follows the nearest station until the stations change.
import type { WorldView } from "../game/types";
import "../map/testLocation";

(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { document?: unknown }).document ??= { baseURI: "http://localhost/", documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};

const { itemsOf } = await import("./TroubleList");
const { lngLatToPack } = await import("../game/coords");
const { toLngLat } = await import("../map/geo");
const { selection } = await import("../game/ui");
const { scheduleShown } = await import("./inspector/SchedulePanel");

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

const mark = { x: 0, y: 0, rho: 1.1, delayS: 10, kind: 4, tph: 10, held: false, why: 0 };
const marks = [mark, { ...mark, kind: 2, delayS: 8 }, { ...mark, x: 50000, delayS: 6 }];
const p = lngLatToPack(...toLngLat(0, 0));
let reads = 0;
function world(name: string, lines: unknown[] = [], lineStats: Record<string, unknown> = {}, capacity = marks) {
  const stations = [
    { id: "1", name: "West", x: p.x - 500, y: p.y },
    { id: "2", name, get x() { reads++; return p.x; }, y: p.y },
  ];
  return { save: { stations, lines }, lineStats, nodes: new Map(), turnLimits: new Map(), capacity: [capacity] } as unknown as WorldView;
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

// a running line has one row exactly while a weekday or weekend row keeps a number full track took off it
const line = (id: number, stops = ["1", "2"]) => ({ id: String(id), num: id, name: "Line " + id, stops });
const stats = (status: string, was?: number[]) => ({ status, periods: 2, rows: { was } });
const cut = [-360, 0, 0, 0, 0];
const lines = [line(3, []), line(4), line(5), line(6), line(7), line(8), line(9), line(10)];
const net = world("Central", lines, {
  3: stats("running", cut), 4: stats("running", cut), 5: stats("running"), 6: stats("broken", cut), 7: stats("planned", cut),
  8: stats("running", [0, 0, 0, 12, 0]), 9: stats("running", [0, 0, 0, 0, 50]), 10: stats("running", cut),
}, []);
const keys = (day: Parameters<typeof itemsOf>[2]) => itemsOf(net, 0, day).map(row => row.key).join();
assert(keys(null) === "b6,w4,w8,w10,n3", "rows before the day's counts: " + keys(null));
const day = new Map([["10", { came: 100, leftBehind: 50, fullTrains: 1, trains: 10 }]]) as unknown as Parameters<typeof itemsOf>[2];
assert(keys(day) === "b6,l10,w4,w8,w10,n3", "crowded, then lowered, then no stations: " + keys(day));
const tips = new Map(itemsOf(net, 0, null).map(row => [row.key, row.tip]));
assert(tips.get("w4") === "" && tips.get("w8") === "Weekends", "only a weekend cut names its days");
// the line's panel has no weekend numbers, so that click opens the timetable window as well
const click = (key: string) => { scheduleShown.value = null; itemsOf(net, 0, null).find(row => row.key === key)!.go(); return [selection.value, scheduleShown.value]; };
assert(JSON.stringify(click("w4")) === '[{"kind":"line","line":"4"},null]', "a weekday cut selects the line");
assert(JSON.stringify(click("w8")) === '[{"kind":"line","line":"8"},{"kind":"line","line":"8"}]', "a weekend cut opens the timetable too");
