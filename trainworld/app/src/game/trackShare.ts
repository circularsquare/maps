// What a piece's tracks cost against double track, by the ways they run, with the running side passed in rather than read
// from the page (T-5494), so the clock worker splits upkeep by the same rule.

/** T-4038, T-4024, T-5140, T-5186: the way (1 a to b, 2 b to a, 3 both) track `slot` of a piece of `n` tracks
 * runs by the running side (`rightHand`; the sim's `compile::default_way`): doubles side by side, 4 tracks grouped by
 * direction (`[W, W, E, E]`), and for odd `n >= 3` the middle track runs both ways. */
export function defaultWayFor(slot: number, n: number, rightHand: boolean): 1 | 2 | 3 {
  const right: 1 | 2 = rightHand ? 1 : 2;
  const left: 1 | 2 = right === 1 ? 2 : 1;
  if (n % 2 === 1) {
    const mid = Math.floor(n / 2);
    if (slot === mid) return 3;
    const idx = slot > mid ? slot - 1 : slot;
    return idx % 2 === 0 ? left : right;
  }
  if (n === 4) return slot < 2 ? left : right;
  const s = n - 1 - slot;
  return s % 2 === 0 ? right : left;
}

/** T-6069: the way (1 a to b, 2 b to a, 3 both) track `slot` of piece `e` runs, reading the sim's edge row:
 * single track by `oneWay` (else both), 2+ by `ways[slot]` else `defaultWayFor`. */
export function trackWay(e: { tracks?: number; oneWay?: number; ways?: readonly number[] }, slot: number, rightHand: boolean): 1 | 2 | 3 {
  const n = e.tracks ?? 1;
  if (n === 1) return e.oneWay === 1 || e.oneWay === 2 ? e.oneWay : 3;
  return (e.ways?.[slot] || defaultWayFor(slot, n, rightHand)) as 1 | 2 | 3;
}

/** T-6069: whether track `slot` of piece `e` was set by the player (R55) rather than automatic:
 * single track by `setWay` non-zero, 2+ by `setSlots` holding `slot`. */
export function trackIsSet(e: { tracks?: number; setWay?: number; setSlots?: readonly number[] }, slot: number): boolean {
  const n = e.tracks ?? 1;
  return n === 1 ? !!e.setWay : !!e.setSlots?.includes(slot);
}

/** T-6137: Direction-view look for track `slot` of piece `e`: way (1 a to b, 2 b to a, 3 both) plus 4 when player-set (R55). */
export function trackLook(
  e: { tracks?: number; oneWay?: number; ways?: readonly number[]; setWay?: number; setSlots?: readonly number[] },
  slot: number,
  rightHand: boolean,
): number {
  return trackWay(e, slot, rightHand) | (trackIsSet(e, slot) ? 4 : 0);
}

/** T-4024 (the sim's `cost::tracks_share`): what a piece's `n` tracks cost against double track: single track `single`
 * (0.6); else each track half a double beside a track running the other way (a two-way track counts as the other
 * way), `single` of one otherwise. `ways` are its own ways by slot (`TrackEdge.ways`), else the running side's. */
export function tracksShare(n: number, ways: readonly number[] | undefined, single: number, rightHand: boolean): number {
  if (n < 2) return single;
  const w = Array.from({ length: n }, (_, s) => ways?.[s] || defaultWayFor(s, n, rightHand));
  const other = (a: number, b: number) => (a | b) === 3;
  let sum = 0;
  for (let s = 0; s < n; s++) sum += (s > 0 && other(w[s - 1], w[s])) || (s + 1 < n && other(w[s], w[s + 1])) ? 0.5 : single;
  return sum;
}

/** T-4085 (the sim's `Network::built_share`): `tracksShare` of the tracks not in `planned` (slots still in the
 * blueprint on constructed track). */
export function builtShare(n: number, ways: readonly number[] | undefined, planned: readonly number[] | undefined, single: number, rightHand: boolean): number {
  if (!planned?.length) return tracksShare(n, ways, single, rightHand);
  const w = Array.from({ length: n }, (_, s) => ways?.[s] || defaultWayFor(s, n, rightHand)).filter((_, s) => !planned.includes(s));
  return tracksShare(w.length, w, single, rightHand);
}
