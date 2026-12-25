// docs/ui-panels.md "Cities tab" — a mixed box must leave its already inactive cities inactive.
import type { CityId } from "./cities";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};

const { togglePickedCities, isPicked } = await import("./pickCities");

function check(ids: CityId[], expected: CityId[]) {
  togglePickedCities(ids);
  const actual = ["tyo", "osa", "kyo"].filter(isPicked);
  if (actual.join() !== expected.join()) throw new Error(`Box [${ids}] left [${actual}] inactive, expected [${expected}]`);
}

check(["tyo", "osa"], ["tyo", "osa"]);
check([], ["tyo", "osa"]);
check(["osa", "kyo"], ["tyo", "osa", "kyo"]);
check(["osa", "kyo"], ["tyo"]);
check(["tyo"], []);
