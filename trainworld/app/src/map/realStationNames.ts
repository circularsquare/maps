/** The reach for sharing a name: half a long platform from the real station's
 * point, and under the gap between neighbouring stations of different names almost everywhere (the
 * nearest such neighbour is under 150 m for 3% of Japan's stations, 4% of Germany's; notes/T-3570.md). */
export const NAME_M = 150;
const SHARE_M = 500;

type RealStop = { st: object; i: number };

export function canShareRealName(near: RealStop & { d: number }, gap: number, nearest: (reach: number) => RealStop | undefined) {
  if (near.d > NAME_M || gap > SHARE_M) return false;
  // The other station can be farther from the real one than a new station's naming reach.
  const closest = nearest(SHARE_M + NAME_M);
  return closest?.st === near.st && closest.i === near.i;
}
