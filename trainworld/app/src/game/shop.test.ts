// docs/ui-windows.md "Achievements" and docs/ui-map.md "Faces".
import { awards, changePurchase, hatAt, hats, knownPurchases, points } from "./shop";
import { regionStars } from "./goalRules";
import sizes from "./big-regions.json";
import registry from "./registry.json";

function check(ok: boolean, claim: string) {
  if (!ok) throw new Error(claim);
}

function steps(keys: Iterable<string>) {
  return { achievements: Object.fromEntries(Array.from(keys, k => [k, { at: 0 }])) };
}
const typical = steps(["circle", "cities:2", "trips:1000000", "line:500000", "line:1000000", "money", "station:500000", "bullet"]);
const big = steps([...Object.keys(typical.achievements), "trips:10000000", "city", "cities:10", "intercity", "cities:25", "continents", "border", "sea", "tramCity"]);
const bought = knownPurchases();
check(points(null, bought).total === 0, "before the money state arrives");
check(awards.size === 104 && points(steps(awards.keys()), bought).total === 1255, "all achievement awards");
const stars = Object.fromEntries(Array.from({ length: 19 }, (_, i) => [i, 0]));
check(points({ ...big, stars, goals: { 0: { 20: 1 }, 1: { 20: 2 } } }, bought).total === 123 + 23, "saved goals add to medals");
const region = { stars: { london: 0 }, goals: { london: { 20: 0, 30: 0, 40: 0, 50: 0 } } };
const owned = knownPurchases();
check(points(region, owned).total === 21, "all five goals");
for (const [id, total] of [[sizes.double.regions[0], 42], [sizes.triple.regions[0], 63]] as const) {
  check(points({ stars: { [id]: 0 }, goals: { [id]: region.goals.london } }, owned).total === total, `all five goals, ${total}`);
}
check(regionStars(sizes.double.regions[0], 30) === 12, "a double region at 30%");
const listed = [...sizes.double.regions, ...sizes.triple.regions];
check(new Set(listed).size === listed.length, "one size per big region");
const registered = new Set(registry.cities.map(c => c.id));
check(listed.every(id => registered.has(id)), "big regions are registered: run pipeline/big_regions.py");
check(changePurchase("normal", region, owned, "buy", "cat"), "buy with goals alone");
check(points(region, owned).unspent === 11 && points(region, owned).total === 21, "only unspent falls");
check(points(typical, bought).unspent === 40 && points(big, bought).unspent === 123, "older games with recorded steps");
check(!changePurchase("sandbox", typical, bought, "buy", "cat"), "sandbox cannot buy");
check(!changePurchase("normal", typical, bought, "buy", "crown"), "insufficient points");
check(changePurchase("normal", typical, bought, "buy", "wizard"), "exact price");
check(points(typical, bought).unspent === 0 && points(typical, bought).total === 40, "spending leaves total alone");
check(!changePurchase("normal", big, bought, "buy", "wizard"), "repeated buy with enough points");
const copy = knownPurchases([...bought, "wizard", "unknown"]);
check(copy.size === 1 && copy.has("wizard"), "distinct known purchases");
check(points(steps(["money"]), copy).unspent === 0 && copy.has("wizard"), "repricing preserves ownership");
check(!changePurchase("sandbox", typical, copy, "return", "wizard"), "sandbox cannot return");
check(changePurchase("normal", typical, copy, "return", "wizard"), "return");
check(!changePurchase("normal", typical, copy, "return", "wizard"), "repeated return");
check(points(typical, copy).unspent === 40 && bought.has("wizard"), "independent refund");

const all = hats.map(h => h.id);
check(points(steps(awards.keys()), new Set(all)).unspent === 1255 - 205, "all prices");
const starts = [0, 3, 5.5, 8, 10, 11.5, 12.75, 13.5];
for (const [i, id] of all.entries()) {
  const roll = starts[i];
  check(hatAt(roll, all)?.id === id && hatAt(roll, [id])?.id === id, id);
  check(!hatAt(roll, all.filter(k => k !== id)), "unowned " + id);
}
check(!hatAt(14, all), "fixed chances total 14%");
console.log("Achievement shop passed");
