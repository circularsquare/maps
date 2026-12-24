// T-7505: what a save remembers of the trip workers' cities comes through a city's inactive spell
// (docs/track-and-service.md "6.5 Edits", Inactive cities).
// Run with: npm run test:ts --prefix trainworld/app src/game/inactiveCities.test.ts
import type { CityId } from "./cities";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };

const { activeBuilds, isActive, keepDemandCosts, keepDemandFine, setInactive } = await import("./inactiveCities");

function same(got: unknown, want: unknown, what: string) {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
}

interface Kept { demandFine: CityId[]; demandBuilt: CityId[][]; demandCosts: Record<string, number[]> }
const cost = (n: number) => [n, n, n, n, n];
const save = (demandBuilt: CityId[][]): Kept => ({ demandFine: ["tyo", "osa"], demandBuilt, demandCosts: { tyo: cost(1), osa: cost(2), kyo: cost(3) } });
/** the page's report of the cities it has, with `built` since */
const report = (s: Kept, built = activeBuilds(s.demandBuilt)): Kept => ({
  ...keepDemandFine(s, s.demandFine.filter(isActive), built),
  demandCosts: keepDemandCosts(s.demandCosts, Object.fromEntries(Object.entries(s.demandCosts).filter(([id]) => isActive(id)))),
});
const sorted = (s: Kept) => ({ fine: [...s.demandFine].sort(), built: s.demandBuilt.map((b) => [...b].sort()), costs: Object.entries(s.demandCosts).sort() });

for (const built of [[["tyo", "osa"], ["kyo"]], [["tyo"], ["kyo"]], [["kyo"], ["tyo"]], [["osa"], ["tyo", "kyo"]], [["tyo"]]]) {
  const before = save(built), name = JSON.stringify(built);
  setInactive(["tyo"]);
  same(activeBuilds(built).some((b) => !b.length || b.includes("tyo")), false, `${name}: the page is given no empty build and no inactive city`);
  const off = report(report(before));
  setInactive([]);
  same(sorted(off), sorted(before), `${name}: kept while inactive`);
  same(sorted(report(off)), sorted(before), `${name}: as it was once active again`);
}

// a build meanwhile is the latest, and the inactive city stays in the other of the two
setInactive(["tyo"]);
const later = report(save([["tyo", "osa"], ["kyo"]]), [["nag"], ["osa"]]);
same(later.demandBuilt, [["nag"], ["osa", "tyo"]], "a build meanwhile");

console.log("inactiveCities: ok");
