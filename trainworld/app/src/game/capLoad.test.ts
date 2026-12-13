// T-5433: the load's cap lowering (game/capLoad.ts), which the clock worker runs before the load's first snapshot.
// Run with: npx vite-node src/game/capLoad.test.ts
import { HELD_COL, HELD_STRIDE, LINE_COL, LINE_INFO_STRIDE } from "../workers/infoRows";
import { lowerOverCap, loweredCounts, type CapApi } from "./capLoad";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: readonly number[] | null, b: readonly number[] | null) => JSON.stringify(a) === JSON.stringify(b);

/** a `line_held` answer of three rows: `cap` the capping headway per level, `limit` the line's limit (older answers) */
function held(cap: number[], limit: number[] = [0, 0, 0]): () => Float64Array {
  const d = new Float64Array(3 * HELD_STRIDE);
  for (let lev = 0; lev < 3; lev++) {
    const o = lev * HELD_STRIDE;
    d[o + HELD_COL.capS] = cap[lev];
    d[o + HELD_COL.limitS] = limit[lev];
  }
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

/** a model's lines for `lowerOverCap`: each with its counts and its capping headway; `set` records what was written */
type FakeLine = { id: number; trains: number[]; rows?: number; auto?: boolean; daily?: boolean; capS?: number };
function fakeApi(lines: FakeLine[], refuse = false) {
  const calls: number[][] = [];
  let reads = 0;
  const set = new Map<number, number[]>();
  const byId = new Map(lines.map((l) => [l.id, l]));
  const li = new Float64Array(lines.length * LINE_INFO_STRIDE);
  lines.forEach((l, k) => {
    const o = k * LINE_INFO_STRIDE;
    li[o + LINE_COL.id] = l.id;
    li.set(trip, o + LINE_COL.roundTrip);
    li.set(l.trains, o + LINE_COL.trains);
  });
  const api: CapApi = {
    lines_info: () => { reads++; return li.slice(); },
    line_period_count: (id) => byId.get(id)!.rows ?? 3,
    line_daily_mode: (id) => !!byId.get(id)!.daily,
    line_auto: (id) => new Float64Array(byId.get(id)!.auto ? 3 : 0),
    line_loop: () => 0,
    line_one_way: () => false,
    line_held: (id) => { const s = byId.get(id)!.capS ?? 300; return held([s, s, s])(); },
    set_train_counts_unrecorded: (ids, counts) => {
      calls.push([...ids]);
      if (refuse) return 1;
      ids.forEach((id, i) => {
        const row = [...counts.slice(i * 3, i * 3 + 3)];
        const offset = lines.indexOf(byId.get(id)!) * LINE_INFO_STRIDE + LINE_COL.trains;
        assert(row.every((n, j) => n <= li[offset + j]), "no count rises");
        li.set(row, offset);
        set.set(id, row);
      });
      return 0;
    },
  };
  return { api, set, calls, get reads() { return reads; } };
}

let f = fakeApi([{ id: 1, trains: [40, 10, 5] }]);
assert(lowerOverCap(f.api), "a line over its cap is lowered");
assert(same(f.set.get(1) ?? null, [13, 10, 5]), `line lowered to its cap: ${f.set.get(1)}`);

f = fakeApi([{ id: 1, trains: [40, 10, 5] }, { id: 2, trains: [9, 20, 3] }]);
assert(lowerOverCap(f.api) && f.calls.length === 1 && same(f.calls[0], [1, 2]), "both lines lowered together");
assert(f.reads === 2 && same(f.set.get(2) ?? null, [9, 13, 3]), "second read finds no over-cap count");

f = fakeApi([{ id: 1, trains: [40, 10, 5] }, { id: 2, trains: [12, 6, 3] }]);
f.api.line_held = (id) => held(id === 2 && f.set.has(1) ? [600, 600, 600] : [300, 300, 300])();
assert(lowerOverCap(f.api) && f.calls.length === 2 && same(f.calls[0], [1]) && same(f.calls[1], [2]), "tightened cap needs another round");
assert(same(f.set.get(2) ?? null, [7, 6, 3]), "second line lowered to its new cap");

f = fakeApi([{ id: 1, trains: [40, 10, 5] }], true);
assert(!lowerOverCap(f.api) && f.calls.length === 1, "a refusal ends the load's lowering");

f = fakeApi([{ id: 1, trains: [40, 40, 40], daily: true }, { id: 2, trains: [20, 6, 3] }]);
assert(lowerOverCap(f.api) && f.calls.length === 1 && same(f.calls[0], [2]), "exact daily fleet excluded from lowering");

f = fakeApi([{ id: 1, trains: [40, 40, 40], rows: 4 }, { id: 2, trains: [40, 40, 40], auto: true }]);
assert(!lowerOverCap(f.api) && f.set.size === 0, `rows and headway lines left alone (${[...f.set.keys()]})`);

console.log("capLoad: ok");
