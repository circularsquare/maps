// T-8201: schedule headway text, limits, and typed minutes for sets = 1 (ordinary / ring) and sets = 2 (two-way end loop).
// Rule: docs/ui-inspectors.md "Schedule and trains"
// Run with: npm run test:ts --prefix trainworld/app src/ui/inspector/schedule.test.ts
(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { document?: unknown }).document ??= { baseURI: "http://localhost/", documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};

const { headway } = await import("../../game/format");
const { t, tNumber } = await import("../../i18n");
const { headwayFromTyped, headwaySets, headwayText, headwayTyped, limitText, Schedule } = await import("./schedule");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const eq = <T>(got: T, want: T, msg: string) =>
  assert(got === want, `${msg}: got ${JSON.stringify(got)}, wanted ${JSON.stringify(want)}`);

eq(headwaySets({}), 1, "ordinary line has 1 set");
eq(headwaySets({ loopMeet: true }), 2, "two-way end loop has 2 sets");

// Drawn headway under Headway mode (900 s per set = 15 min per set, 7.5 min shared)
eq(headwayText(900 / 1), "15 min", "sets=1 headwayText 900s");
eq(headwayText(900 / 2), "7.5 min", "sets=2 headwayText 900s");
eq(headwayText(60 / 1), "1 min", "sets=1 headwayText 60s");
eq(headwayText(60 / 2), "30s", "sets=2 headwayText 60s");
eq(headwayText(0 / 2), "none", "sets=2 headwayText 0s");

// Drawn headway under Trains mode (4 tph per set = 15 min per set, 7.5 min shared)
eq(headway(4 * 1), "15 min", "sets=1 headway 4 tph");
eq(headway(4 * 2), "7.5 min", "sets=2 headway 4 tph");
eq(headway(0 * 2), "none", "sets=2 headway 0 tph");

// Typed box text and round-trip without spurious edits
eq(headwayTyped(900 / 1), "15", "sets=1 typed text");
eq(headwayFromTyped(15, 900, 1), null, "sets=1 re-typing shown value is a no-op");
eq(headwayFromTyped(10, 900, 1), 10, "sets=1 typing new minutes sends minutes");

eq(headwayTyped(900 / 2), "7.5", "sets=2 typed text");
eq(headwayFromTyped(7.5, 900, 2), null, "sets=2 re-typing shown value is a no-op");
eq(headwayFromTyped(5, 900, 2), 10, "sets=2 typing new minutes sends 2x minutes");
eq(headwayFromTyped(0, 900, 2), 0, "sets=2 typing 0 sends 0");
eq(headwayFromTyped(0, 0, 2), null, "sets=2 re-typing 0 on none is a no-op");

// Non-exact seconds (500 s per set -> 250 s shown -> "4.17" min): re-typing "4.17" stays a no-op
eq(headwayTyped(500 / 2), "4.17", "sets=2 rounded typed text");
eq(headwayFromTyped(4.17, 500, 2), null, "sets=2 re-typing rounded text is a no-op");
eq(headwayFromTyped(4, 500, 2), 8, "sets=2 typing different minutes sends 2x");

// Track limit hover text
const lim = { s: 240, what: "Turning at West" };
eq(limitText(lim, "train", 1), "Turning at West takes one train every 4 min at most", "sets=1 limitText");
eq(limitText(lim, "train", 2), "Turning at West takes one train every 2 min at most", "sets=2 limitText");
eq(limitText({ s: Infinity, what: "Turning at West" }, "train", 2), "Turning at West is full", "sets=2 full limitText");

// The weekday query can finish before the weekend query.
const { toChildArray, isValidElement } = await import("preact");
const { startClock } = await import("../../game/clock");
startClock(0);
const schedule = Schedule({
  l: { id: "L", stops: ["west", "east"] } as import("../../game/types").LineInput,
  st: { rows: {} } as import("../../game/types").LineStats,
  weekends: true, limits: [lim], caps: [3],
});
const table = toChildArray(schedule.props.children).find(node => isValidElement(node) && node.type === "table");
assert(isValidElement(table), "schedule table");
const days = toChildArray(table.props.children).find(node => isValidElement(node) && "restLimits" in node.props);
assert(isValidElement(days), "weekday and weekend sections");
const rows = days.props as typeof days.props & Required<Pick<Parameters<typeof Schedule>[0], "limits" | "caps" | "restLimits" | "restCaps">>;
eq(rows.limits[0], lim, "weekday limit is available");
eq(rows.caps[0], 3, "weekday cap is available");
eq(rows.restLimits[0], null, "pending weekend limit is unknown");
eq(rows.restCaps[0], undefined, "pending weekend cap is unknown");

// Shift/Ctrl jump hover text
eq(t("widgets.jumpUnit", { shift: tNumber(5 / 1), ctrl: tNumber(20 / 1), unit: t("schedule.minUnit") }), "Shift-click for 5 min, Ctrl-click for 20 min", "sets=1 jumpUnit");
eq(t("widgets.jumpUnit", { shift: tNumber(5 / 2), ctrl: tNumber(20 / 2), unit: t("schedule.minUnit") }), "Shift-click for 2.5 min, Ctrl-click for 10 min", "sets=2 jumpUnit");

export {};
console.log("schedule ok");
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
