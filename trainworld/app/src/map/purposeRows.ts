import type { CellModes, PurposeTrips } from "../game/demand";
import { longerShare } from "../game/marketRule";
import { PERIODS } from "../game/periods";
import { isLong, shownKey, type PurposeKey } from "../game/purposes";

const NQ = PERIODS.length;
const zeros = () => [0, 1, 2].map(() => new Array<number>(NQ).fill(0));

/** Legs by rail, walking, driving and no route as the rows count them: Not traveling with driving. */
export const rowModes = ([r, w, d, u]: number[]): [number, number, number] => [r, w, d + u];

/** Each period's share of `rows`' legs, both directions apart, all modes together (null: none). */
function shape(rows: PurposeTrips[]): { out: number[]; back: number[] } | null {
  const out = new Array<number>(NQ).fill(0), back = new Array<number>(NQ).fill(0);
  let all = 0;
  for (const p of rows) for (let m = 0; m < 3; m++) for (let q = 0; q < NQ; q++) {
    (out[q] += p.outward[m][q]), (back[q] += p.returning[m][q]), (all += p.outward[m][q] + p.returning[m][q]);
  }
  if (!(all > 0)) return null;
  return { out: out.map((v) => v / all), back: back.map((v) => v / all) };
}

/** Match each purpose to its cell legs, including regional trips. Local trips supply the timing
 * for each mode. Long trips have their own timing and no local rows. */
export function purposeRows(local: PurposeTrips[], legsOf: (m: CellModes, key: PurposeKey) => [number, number, number],
  byPurpose: Map<PurposeKey, CellModes>, day: number): PurposeTrips[] {
  const rows = local.map((p) => ({ key: p.key, outward: p.outward.map((v) => v.slice()), returning: p.returning.map((v) => v.slice()) }));
  const whole = shape(rows);
  for (const [key, m] of byPurpose) {
    const target = legsOf(m, key);
    if (isLong(key)) {
      if (target[0] + target[1] + target[2] < 0.5) continue;
      const sh = PERIODS.map((_, q) => longerShare(day, q)), s = sh.reduce((a, b) => a + b, 0);
      if (s > 0) rows.push({ key, outward: target.map((v) => sh.map((x) => (v * x) / s)), returning: zeros() });
      continue;
    }
    let mine = rows.filter((p) => shownKey(p.key) === key);
    for (let k = 0; k < 3; k++) {
      let have = 0;
      for (const p of mine) for (let q = 0; q < NQ; q++) have += p.outward[k][q] + p.returning[k][q];
      if (have > 0) {
        const f = target[k] / have;
        for (const p of mine) for (let q = 0; q < NQ; q++) (p.outward[k][q] *= f), (p.returning[k][q] *= f);
        continue;
      }
      if (!(target[k] > 0)) continue;
      // none of this mode here before: the purpose's own timing, else the selection's
      const s = shape(mine) ?? whole;
      if (!s) continue;
      if (!mine.length) rows.push(...(mine = [{ key, outward: zeros(), returning: zeros() }]));
      for (let q = 0; q < NQ; q++) (mine[0].outward[k][q] += target[k] * s.out[q]), (mine[0].returning[k][q] += target[k] * s.back[q]);
    }
  }
  return rows;
}
