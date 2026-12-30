// What the sandbox border setting does to longer trips, commutes and outings. docs/demand-rules.md "Between cities" (M165–M169)
Object.assign(globalThis, { location: { hash: "", search: "" }, document: { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} } });
export {};
const { ratioOf } = await import("./borderMults");
const { REGISTRY } = await import("./cities");
const { borderLong, namedAcross } = await import("./marketRule");

const sums = (out: number, back: number) => ({ out, back, commuters: 0, named: new Map<string, number>() });
function check(key: string, setting: number, out: number, back: number, want: (number | undefined)[]) {
  const [long, commute, named = {}] = ratioOf(key, setting, sums(out, back));
  [long, commute, named["jer|ram"]].forEach((got, i) => {
    if (got !== want[i] && !(Math.abs(got! - want[i]!) <= 1e-9)) throw new Error(`${key} at ${setting}, ${["longer trips", "commutes", "the listed pair"][i]}: ${got}, not ${want[i]}`);
  });
}

// Jerusalem and Ramallah are a listed pair, with a factor of their own above their border's
const key = "IL|PS", there = borderLong(key, sums(1, 0), 1), back = borderLong(key, sums(0, 1), 1);
const border = 1 / REGISTRY.market.national!.pairs[key], pair = 1 / namedAcross("IL", "PS")["jer|ram"];
const mean = (3 * there + back) / 4;
check(key, mean / 2, 3, 1, [0.5, 0.5, 0.5]);
check(key, 0.9, 0, 1, [0.9 / back, 0.9 / back, pair]);
check(key, 1, 3, 1, [1 / mean, border, pair]);
check(key, 50, 3, 1, [50 / mean, border, pair]);
check(key, 1, 0, 0, [1, border, pair]);   // no trips at factor one, so no mean
check("FI|RU", 1, 3, 1, [1 / ((3 * borderLong("FI|RU", sums(1, 0), 1) + borderLong("FI|RU", sums(0, 1), 1)) / 4), 1, undefined]);
