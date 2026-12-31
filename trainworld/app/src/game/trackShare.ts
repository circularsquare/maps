export type Bound = "east" | "west" | "north" | "south";

/** T-4085, T-5430: whether track `slot` of piece `e` (any slot: the piece) is constructed: a track added to constructed
 * track stays blueprint until Construct (`plannedSlots`). */
export function trackBuilt(e: { built: boolean; plannedSlots?: number[] }, slot?: number): boolean {
  return e.built && !(slot !== undefined && e.plannedSlots?.includes(slot));
}

/** The compass word of heading `h` (rad, counter-clockwise from east), the nearest of the four. */
export function compass(h: number): Bound {
  const a = ((h % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  return a < Math.PI / 4 || a >= 7 * Math.PI / 4 ? "east" : a < 3 * Math.PI / 4 ? "north" : a < 5 * Math.PI / 4 ? "west" : "south";
}

/** T-4038, T-4024, T-5140, T-5186: the way (1 a to b, 2 b to a, 3 both) track `slot` of a piece of `n` tracks
 * runs. Omit the setting when decoding saved tracks, where zero always means grouped directions on a quad. */
export function defaultWayFor(slot: number, n: number, rightHand: boolean, quadByDirection = true): 1 | 2 | 3 {
  const right: 1 | 2 = rightHand ? 1 : 2;
  const left: 1 | 2 = right === 1 ? 2 : 1;
  if (n % 2 === 1) {
    const mid = Math.floor(n / 2);
    if (slot === mid) return 3;
    const idx = slot > mid ? slot - 1 : slot;
    return idx % 2 === 0 ? left : right;
  }
  if (n === 4 && quadByDirection) return slot < 2 ? left : right;
  const s = n - 1 - slot;
  return s % 2 === 0 ? right : left;
}

export function stationSide(node: { anchor?: number; slotsOn?: number } | undefined, edges: ReadonlyMap<number, { side?: boolean }> | undefined, rightHand: boolean): boolean {
  const piece = node?.anchor ?? node?.slotsOn;
  const edge = piece === undefined ? undefined : edges?.get(piece);
  return edge?.side ?? rightHand;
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

// Keep the same arithmetic as cost::tracks_share for exact single and double prices.
export const TRACK_SHARE_PER = 0.4;

export function tracksShare(n: number, single: number): number {
  return n === 0 ? 0 : single + TRACK_SHARE_PER * (n - 1);
}

export function builtShare(n: number, plannedCount: number, single: number): number {
  return tracksShare(n - plannedCount, single);
}
