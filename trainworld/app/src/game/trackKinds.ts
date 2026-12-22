import { fifths, LEVEL_MAX } from "./types";
import { TRACK_SPECS, STATION_LEVEL_200 } from "./trackSpecs";
export { TRACK_SPECS, TRAM_STOP_UPKEEP } from "./trackSpecs";

export type TrackKind = keyof typeof TRACK_SPECS;
export type TrackSpec = typeof TRACK_SPECS[TrackKind];

const byId: readonly TrackSpec[] = Object.values(TRACK_SPECS);
type Piece = { kind?: number; hsr?: boolean };
export const kindOf = (e: Piece) => e.hsr ? TRACK_SPECS.highSpeed.id : e.kind ?? TRACK_SPECS.regular.id;
export function specOf(e: Piece | number): TrackSpec {
  const id = typeof e === "number" ? e : kindOf(e);
  const spec = byId[id];
  if (!spec || spec.id !== id) throw new Error(`Unknown track kind ${id}`);
  return spec;
}
export const joins = (a: TrackSpec, b: TrackSpec) => a.joinGroup === b.joinGroup;
export const isTram = (e: Piece) => specOf(e).family === TRACK_SPECS.tram.family;

// A busway shares tram strokes and design settings, but has its own joins and no street snap.
export const TRACK_TYPES = {
  2: { kind: TRACK_SPECS.regular, look: "rail", snaps: "rail", real: "rail", plain: false },
  hsr: { kind: TRACK_SPECS.highSpeed, look: "hsr", snaps: "rail", real: "rail", plain: false },
  tram: { kind: TRACK_SPECS.tram, look: "tram", snaps: "tram", real: "tram", plain: false },
  busway: { kind: TRACK_SPECS.busway, look: "tram", snaps: null, real: null, plain: true },
} as const;
export type TrackType = keyof typeof TRACK_TYPES;
export const drawingSpec = (type: TrackType, street = false) =>
  street && TRACK_TYPES[type].snaps === "tram" ? TRACK_SPECS.streetTram : TRACK_TYPES[type].kind;

const looks = byId.map(spec => Object.values(TRACK_TYPES).find(row => row.kind === spec)?.look
  ?? (spec.family === TRACK_SPECS.tram.family ? TRACK_TYPES.tram.look : TRACK_TYPES[2].look));
export const trackLook = (e: Piece) => looks[specOf(e).id];

/** T-4711: a table by level's value (-5 to +5, index level + 5) at any level: past its ends its outermost step again for
 * each level further (sim `at_level`). */
export const atLevel = (table: readonly number[], level: number) => {
  const whole = (l: number) => {
    const n = 2 * LEVEL_MAX;
    return l > LEVEL_MAX ? table[n] + (table[n] - table[n - 1]) * (l - LEVEL_MAX)
      : l < -LEVEL_MAX ? table[0] + (table[0] - table[1]) * (-LEVEL_MAX - l) : table[l + LEVEL_MAX];
  };
  return blendLevels(level, whole);
};
/** T-4754: a figure by whole level at any height: between two levels the two either side blended by height (sim `Lv::blend`). */
export const blendLevels = (level: number, by: (whole: number) => number) => {
  const lo = Math.floor(fifths(level)), t = fifths(level) - lo;
  return t === 0 ? by(lo) : by(lo) * (1 - t) + by(lo + 1) * t;
};
export const stationLevelPart = (level: number) => atLevel(STATION_LEVEL_200, level);
