import { fifths, LEVEL_M } from "../game/types";

export const CABLE_NEAR_M = 20;

export function preferCableNode(stationDistance: number, otherDistance: number, looseEndGapM: number) {
  return stationDistance < otherDistance || (stationDistance < Infinity && looseEndGapM <= CABLE_NEAR_M);
}

// Only undo Float32 rounding of an offered level. A ramp can genuinely be between fifths.
function sampledLevel(z: number) {
  const offered = fifths(z);
  return Math.fround(offered) === z ? offered : z;
}

export function cableLevel(picked: number, lowest: number, reach: number, hit: number, nearby: number[]): number {
  // A wire or waypoint hit in pixels can lie outside the metre search at low zoom.
  const occupied = [hit, ...nearby].map(sampledLevel);
  // CrossKind::at allows one micrometre of height error.
  const free = (level: number) => occupied.every(z => Math.abs(level - z) * LEVEL_M >= LEVEL_M - 1e-6);
  if (free(picked)) return picked;
  for (let d = 1; picked + d <= reach || picked - d >= lowest; d++) {
    if (picked + d <= reach && free(picked + d)) return picked + d;
    if (picked - d >= lowest && free(picked - d)) return picked - d;
  }
  return picked;
}

/** Which ends of its own piece a station stands for. A station placed on open ground has both 20 m out, give or take
 * rounding, hence the half metre. */
export function ownEnds(at: number, length: number) {
  return { a: at <= CABLE_NEAR_M + 0.5, b: length - at <= CABLE_NEAR_M + 0.5 };
}

/** The loose end a cable is carried on from at a station; "both" leaves the side to the next point (draw.rs `branch_end`). */
export function openEnd(at: number, length: number, looseA: boolean, looseB: boolean, stations: number[]) {
  const own = ownEnds(at, length);
  const a = looseA && own.a && !stations.some(m => m < at);
  const b = looseB && own.b && !stations.some(m => m > at);
  return a && b ? "both" : a ? "a" : b ? "b" : null;
}
