// T-5433: the load's cap lowering (game/capLoad.ts), which the clock worker runs before the load's first snapshot.
// Run with: npx vite-node src/game/capLoad.test.ts
import { LINE_INFO_STRIDE } from "../workers/infoRows";
import { lowerOverCap, loweredCounts, type CapApi } from "./capLoad";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: readonly number[] | null, b: readonly number[] | null) => JSON.stringify(a) === JSON.stringify(b);

/** a `line_held` answer of three rows: `cap` the capping headway per level, `limit` the line's limit (older answers) */
function held(cap: number[], limit: number[] = [0, 0, 0]): () => Float64Array {
  const d = new Float64Array(39);
  for (let lev = 0; lev < 3; lev++) { d[36 + lev] = cap[lev]; d[21 + 5 * lev] = limit[lev]; }
  return () => d;
}
const line = { loop: null, oneWay: false };
const trip = [3600, 3600, 3600];

// 3600 s round trip over a 300 s headway: 12 run, the cap is 13
let got = loweredCounts(line, [40, 13, 5], trip, held([300, 300, 300]));
assert(same(got, [13, 13, 5]), `over-cap level lowered, others kept: ${got}`);
got = loweredCounts(line, [13, 12, 5], trip, held([300, 300, 300]));
assert(got === null, `nothing over the cap: nothing to send (${got})`);
got = loweredCounts(line, [40, 40, 40], trip, held([0, 0, 0], [600, 0, 0]));
assert(same(got, [7, 40, 40]), `the line's limit stands in for an older answer; no limit, no cap: ${got}`);
got = loweredCounts(line, [1, 1, 0], trip, () => { throw new Error("line_held asked for a line of one train"); });
assert(got === null, `a line of one train or none is left alone, line_held not asked: ${got}`);
got = loweredCounts({ loop: "circle", oneWay: false }, [41, 8, 2], trip, held([300, 300, 300]));
assert(same(got, [14, 8, 2]), `a two-way loop's cap is even: ${got}`);

/** a model's lines for `lowerOverCap`: each with its counts, the share it derives from (-1: none) and its capping
 * headway; `set` records what was written */
type FakeLine = { id: number; trains: number[]; shareOf?: number; rows?: number; auto?: boolean; pairTotals?: number[]; capS?: number };
function fakeApi(lines: FakeLine[]) {
  const set = new Map<number, number[]>();
  const byId = new Map(lines.map((l) => [l.id, l]));
  const li = new Float64Array(lines.length * LINE_INFO_STRIDE);
  lines.forEach((l, k) => {
    const o = k * LINE_INFO_STRIDE;
    li[o] = l.id;
    li.set(trip, o + 10);
    li.set(l.trains, o + 13);
  });
  const api: CapApi = {
    lines_info: () => li,
    line_share_of: (id) => byId.get(id)!.shareOf ?? -1,
    line_period_count: (id) => byId.get(id)!.rows ?? 3,
    line_auto: (id) => new Float64Array(byId.get(id)!.auto ? 3 : 0),
    line_totals: (id) => new Float64Array(byId.get(id)!.pairTotals ?? []),
    line_loop: () => 0,
    line_one_way: () => false,
    line_held: (id) => { const s = byId.get(id)!.capS ?? 300; return held([s, s, s])(); },
    set_train_counts_unrecorded: (id, h, m, l) => (set.set(id, [h, m, l]), 0),
  };
  return { api, set };
}

// a pair's derived share with a tighter cap of its own is left to its whole line, which is lowered by its own cap
let f = fakeApi([
  { id: 1, trains: [40, 10, 5], pairTotals: [40, 10, 5, 0, 0, 0] },
  { id: 2, trains: [20, 5, 3], shareOf: 1, capS: 600 },
]);
assert(lowerOverCap(f.api), "the whole line over its cap is lowered");
assert(same(f.set.get(1) ?? null, [13, 10, 5]), `the whole line lowered to its cap: ${f.set.get(1)}`);
assert(!f.set.has(2), `a derived share is never written: ${f.set.get(2)}`);

// a model whose only over-cap line is a derived share lowers nothing
f = fakeApi([{ id: 1, trains: [8, 4, 2] }, { id: 2, trains: [20, 5, 3], shareOf: 1, capS: 600 }]);
assert(!lowerOverCap(f.api) && f.set.size === 0, `only a derived share over its cap: nothing lowered (${[...f.set.keys()]})`);

// rows lines and headway lines keep their counts
f = fakeApi([{ id: 1, trains: [40, 40, 40], rows: 4 }, { id: 2, trains: [40, 40, 40], auto: true }]);
assert(!lowerOverCap(f.api) && f.set.size === 0, `rows and headway lines left alone (${[...f.set.keys()]})`);

console.log("capLoad: ok");
