// docs/ui-building.md "Making and editing lines", The gap. A fault has the same advice on the map and in both panels.
(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};
const { brokenLineText, faultText, readFaults, REASON } = await import("./routeFaults");

function check(actual: string[], ...expected: string[]) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`Got ${actual}, expected ${expected}`);
}

const crossover = "Try: build a crossover next to the station";
const rebuild = "Try: rebuild the track, or change the line's stops";
const gap = { reason: REASON.gap, metres: 70 };
check(faultText(gap, "train", "Park"), "70 m of track missing near Park");
check(faultText(gap, "train"), "No track here for 70 m");
check(faultText({ ...gap, metres: 50 }, "train", "Park"), "Tracks near Park don't connect");
check(faultText({ ...gap, metres: 0 }, "train"), "These tracks don't connect");
check(faultText({ ...gap, reason: REASON.oneWay }, "train", "Park"), "One-way track runs the wrong way near Park", "Try: change track direction in Direction view");
check(faultText({ ...gap, reason: REASON.oneWay }, "tram"), "One-way track runs the wrong way", "Try: change track direction in Direction view");
check(faultText({ ...gap, reason: REASON.noTurn }, "tram", "Park"), "Trams can't turn back near Park", crossover);
check(faultText({ ...gap, reason: REASON.noTurn }, "train"), "Trains can't turn back here", crossover);
check(faultText({ ...gap, reason: REASON.noRoute }, "train", "Park"), "No route near Park", rebuild);
check(faultText({ ...gap, reason: REASON.byCrossover }, "train"), "No track here for 70 m", "Trains use a crossover to get around this");
check(faultText({ ...gap, reason: REASON.byReversal }, "train"), "No track here for 70 m", "Trains reverse to get around this");
check(faultText(undefined, "train", undefined, "NoWayBack"), "Trains can't turn back at the end of this line", crossover);
check(faultText(undefined, "train", undefined, "NoLapBack"), "This loop's track only goes around one way. Set the line to One way to run it.");
check(faultText(undefined, "train"), "No route between these stops", rebuild);
const w = {} as import("./types").WorldView;
const issue = { issue: "NoWayBack" };
const { lines } = readFaults(new Float64Array(), [1, 2], { 1: { status: "broken" }, 2: { status: "running" } }, null);
if (lines.get(1) !== null || lines.has(2)) throw new Error("Only broken lines get a fallback");
if (brokenLineText(w, issue, lines.get(2)) !== undefined) throw new Error("No reason before the answer");
check(brokenLineText(w, issue, lines.get(1)) ?? [], "Trains can't turn back at the end of this line", crossover);
const stops = { save: { stations: [{ id: "1", name: "Park" }, { id: "2", name: "Hill" }] }, lineStats: {} } as import("./types").WorldView;
const late = readFaults(new Float64Array([1, 7, 2, 1, 0, 1, 0, 0, 0]), [1], { 1: { status: "broken" } }, null).lines.get(1);
if (!late) throw new Error("Missing late hop");
check(brokenLineText(stops, issue, late) ?? [], "Trains would go over an hour out of their way from Hill to Park");
check(brokenLineText(stops, { ...issue, tram: true }, late) ?? [], "Trams would go over an hour out of their way from Hill to Park");
check(faultText(late, "train"), "Trains would go over an hour out of their way here");
check(faultText(late, "tram"), "Trams would go over an hour out of their way here");
export {};
