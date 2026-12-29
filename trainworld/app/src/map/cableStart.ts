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

export function openEnd(at: number, length: number, looseA: boolean, looseB: boolean, stations: number[]) {
  const a = looseA && at <= CABLE_NEAR_M && !stations.some(m => m < at);
  const b = looseB && length - at <= CABLE_NEAR_M && !stations.some(m => m > at);
  return a && (!b || at <= length - at) ? "a" : b ? "b" : null;
}
