// Track extension arrows and platform buttons share the same minimum-spacing rule.

/** T-5231: positions along a node normal for track ends ordered left first (`proj` where each is drawn): as near
 * those as can be (least squares) with each at least `gap` left of the next. Pool-adjacent-violators on
 * `proj[i] + i * gap`, which the gap rule makes non-increasing. */
export function spreadApart(proj: number[], gap: number): number[] {
  const sums: number[] = [], counts: number[] = [];
  for (let i = 0; i < proj.length; i++) {
    let s = proj[i] + i * gap, c = 1;
    while (sums.length && sums[sums.length - 1] / counts[counts.length - 1] < s / c) (s += sums.pop()!), (c += counts.pop()!);
    sums.push(s), counts.push(c);
  }
  const out: number[] = [];
  for (let b = 0; b < sums.length; b++) for (let j = 0; j < counts[b]; j++) out.push(sums[b] / counts[b] - out.length * gap);
  return out;
}
