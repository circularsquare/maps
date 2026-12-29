// docs/ui-windows.md "Achievements" and docs/ui-map.md "Faces".
import { awards, changePurchase, hatAt, hats, knownPurchases, points } from "./shop";

function check(ok: boolean, claim: string) {
  if (!ok) throw new Error(claim);
}

const typical = ["circle", "cities:2", "trips:1000000", "line:500000", "line:1000000", "money", "station:500000", "bullet"];
const big = [...typical, "trips:10000000", "city", "cities:10", "intercity", "cities:25", "continents", "border", "sea", "tramCity"];
const bought = knownPurchases();
check(awards.size === 91 && points(awards.keys(), bought).total === 1112, "all achievement awards");
check(points(typical, bought).unspent === 40 && points(big, bought).unspent === 123, "older games with recorded steps");
check(!changePurchase("sandbox", typical, bought, "buy", "cat"), "sandbox cannot buy");
check(!changePurchase("normal", typical, bought, "buy", "crown"), "insufficient points");
check(changePurchase("normal", typical, bought, "buy", "wizard"), "exact price");
check(points(typical, bought).unspent === 0 && points(typical, bought).total === 40, "spending leaves total alone");
check(!changePurchase("normal", big, bought, "buy", "wizard"), "repeated buy with enough points");
const copy = knownPurchases([...bought, "wizard", "unknown"]);
check(copy.size === 1 && copy.has("wizard"), "distinct known purchases");
check(points(["money"], copy).unspent === 0 && copy.has("wizard"), "repricing preserves ownership");
check(!changePurchase("sandbox", typical, copy, "return", "wizard"), "sandbox cannot return");
check(changePurchase("normal", typical, copy, "return", "wizard"), "return");
check(!changePurchase("normal", typical, copy, "return", "wizard"), "repeated return");
check(points(typical, copy).unspent === 40 && bought.has("wizard"), "independent refund");

const all = hats.map(h => h.id);
check(points(awards.keys(), new Set(all)).unspent === 1112 - 205, "all prices");
const starts = [0, 3, 5.5, 8, 10, 11.5, 12.75, 13.5];
for (const [i, id] of all.entries()) {
  const roll = starts[i];
  check(hatAt(roll, all)?.id === id && hatAt(roll, [id])?.id === id, id);
  check(!hatAt(roll, all.filter(k => k !== id)), "unowned " + id);
}
check(!hatAt(14, all), "fixed chances total 14%");
console.log("Achievement shop passed");
