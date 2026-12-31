// The Effective time window's lines and lowest modes stay true when a rule changes. docs/ui-panels.md "Help"
Object.assign(globalThis, { location: { hash: "", search: "" }, document: { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} } });
export {};
const { CHOICE, COUNTS, ROAD_DETOUR } = await import("./effectiveTable");
const { exampleTrips, farCosts, farHalf, nearCosts, nearHalf, townShares } = await import("./effectiveTime");

const ok = (pass: boolean, what: string) => { if (!pass) throw new Error(what); };
const trips = exampleTrips();
const part = (trip: string, way: string, id: string) => trips.find((x) => x.id === trip)!.rows.find((r) => r.way === way)!.parts.find((p) => p.id === id);

ok(part("errand", "car", "space")!.min > part("errand", "car", "drive")!.min, "finding a space takes longer than the errand's drive");
ok(part("weekend", "plane", "airports")!.min > part("weekend", "plane", "flight")!.min, "the airports take longer than the flight");
ok(part("friends", "car", "parking") === undefined, "parking is free at the friends' town");
ok(part("commute", "car", "parking")!.min > 0, "parking costs something in the city center");

for (const x of trips) {
  const all = x.rows.reduce((s, r) => s + r.share, 0);
  ok(Math.abs(all - 1) < 1e-9, `${x.id}: the shares add to ${all}`);
  for (const r of x.rows) ok(Math.abs(r.parts.reduce((s, p) => s + p.min, 0) - r.total) < 1e-9, `${x.id} by ${r.way}: the parts add to the total`);
}
for (const h of [nearHalf(0.5, 25), farHalf(50, 2000)]) h.km.forEach((d, i) => {
  const all = Object.values(h.share).reduce((s, v) => s + v[i], 0);
  ok(Math.abs(all - 1) < 1e-9, `at ${d} km the shares add to ${all}`);
});

// wiki/how-people-choose.md's example: walking against a drive in the slowest streets, 4.7 min a km, with free parking and no transit
for (const [km, percent] of [[0.5, 67], [1, 52], [2, 23], [3, 8]]) {
  const min = km * 4.727, own = (COUNTS.carUsd + km * ROAD_DETOUR * COUNTS.carUsdPerKm) * COUNTS.carMinPerUsd;
  const { walk } = townShares(km, null, [{ id: "drive", kind: "move", min: min * COUNTS.drive + COUNTS.space + own, real: min }], { paidMin: 0, free: 1 });
  const willing = km > CHOICE.neverWalkKm ? 1 - CHOICE.neverWalk : 1;
  ok(Math.round((100 * walk) / willing) === percent, `at ${km} km ${(100 * walk) / willing}% of those willing walk, not ${percent}%`);
}

for (const km of [100, 500, 2000]) { const c = farCosts(km); ok(c.maglev < c.hsr, `maglev is under high speed at ${km} km: ${c.maglev} and ${c.hsr}`); }
{ const c = nearCosts(25); ok(c.train! < c.metro!, "the train is under the metro at 25 km"); }
