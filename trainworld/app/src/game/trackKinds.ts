import type { MessageKey } from "../i18n";
import type { Icon } from "../map/icons";
import type { MODE_ICON_COLOURS } from "./palette";
import type { TransitMode } from "./transitModes";
import { fifths, LEVEL_MAX } from "./types";
import { TRACK_SPECS, STATION_LEVEL_200 } from "./trackSpecs";
export { TRACK_SPECS } from "./trackSpecs";

export type TrackKind = keyof typeof TRACK_SPECS;
export type TrackSpec = typeof TRACK_SPECS[TrackKind];

const byId: readonly TrackSpec[] = Object.values(TRACK_SPECS);
type Piece = { kind?: number; hsr?: boolean; ordinary?: number };
export const kindOf = (e: Piece) => e.hsr ? TRACK_SPECS.highSpeed.id : e.kind ?? TRACK_SPECS.regular.id;
export function specOf(e: Piece | number): TrackSpec {
  const id = typeof e === "number" ? e : kindOf(e);
  const spec = byId[id];
  if (!spec || spec.id !== id) throw new Error(`Unknown track kind ${id}`);
  return spec;
}
/** Track `slot` of a piece as a piece of its own kind: a high-speed piece's tracks marked in `ordinary` are ordinary
 * (the sim's `Tracks::kind_of`). */
export const trackAt = <P extends Piece>(e: P, slot: number): P => (((e.ordinary ?? 0) >> slot) & 1 ? { ...e, hsr: false, ordinary: 0 } : e);
/** A speed on a piece as an ordinary track of it can be run: the sim gives a mixed piece's speeds as high speed's. */
export const ordinaryKmh = (kmh: number) => Math.min(kmh, TRACK_SPECS.regular.vCapKmh);
export const trackKmh = (e: Piece, slot: number, kmh: number) => (((e.ordinary ?? 0) >> slot) & 1 ? ordinaryKmh(kmh) : kmh);
/** A piece as its tracks `slots` (a bit each, all by default) are, one for each kind among them. */
export function kindsOn<P extends Piece & { tracks: number }>(e: P, slots = -1): P[] {
  if (!e.ordinary) return [e];
  const out: P[] = [];
  for (let s = 0; s < e.tracks; s++) {
    if (!((slots >> s) & 1)) continue;
    const t = trackAt(e, s);
    if (!out.some((o) => kindOf(o) === kindOf(t))) out.push(t);
  }
  return out;
}
/** `mask` (tracks of a piece of `tracks`, a bit per slot) where it is only some of them, else undefined. */
export const partMask = (mask: number | undefined, tracks: number) => (mask === undefined || (mask & ((1 << tracks) - 1)) === (1 << tracks) - 1 ? undefined : mask);
/** The cap a piece's speed limit is kept under (`keptLimit`), km/h: street tram track's is tram track's, as it may
 * run raised (the sim's `piece_limit`, T-4438). */
export const limitCap = (e: Piece) => (specOf(e) === TRACK_SPECS.streetTram ? TRACK_SPECS.tram : specOf(e)).vCapKmh;
export const joins = (a: TrackSpec, b: TrackSpec) => a.joinGroup === b.joinGroup;
// Within the shared group, trams can use train track but trains can't use tram track (R26).
export const runsOn = (own: TrackSpec, at: TrackSpec) => joins(own, at) && at.family <= own.family;
/** A kind's upkeep a day per km of double track where ground rail's rate (`upkeepRateAt`) is `rate`, before the economy. */
export const flatRate = (spec: TrackSpec, rate: number) => rate * spec.upkeep - spec.upkeepCut;
export const isTram =(e: Piece) => specOf(e).family === TRACK_SPECS.tram.family;

// A busway shares tram strokes and design settings, but has its own joins and no street snap.
// `icon` and `colour` are keys, not values: workers read this file and must not pull in the icons or the palette.
export const TRACK_TYPES = {
  2: { type: 2, mode: "train", name: "toolBar.regular", priceTip: "toolBar.priceTip", icon: "train", colour: "rail", kind: TRACK_SPECS.regular, look: "rail", snaps: "rail", real: "rail", plain: false, ramps: true, startLevel: null },
  hsr: { type: "hsr", mode: "hsr", name: "toolBar.highSpeed", priceTip: "toolBar.priceTip", icon: "highSpeed", colour: "hsr", kind: TRACK_SPECS.highSpeed, look: "hsr", snaps: "rail", real: "rail", plain: false, ramps: true, startLevel: null },
  tram: { type: "tram", mode: "tram", name: "toolBar.tram", priceTip: "toolBar.priceTipTram", icon: "tram", colour: "tram", kind: TRACK_SPECS.tram, look: "tram", snaps: "tram", real: "tram", plain: false, ramps: true, startLevel: 0 },
  monorail: { type: "monorail", mode: "monorail", name: "toolBar.monorail", priceTip: "toolBar.priceTipMonorail", icon: "monorail", colour: "monorail", kind: TRACK_SPECS.monorail, look: "monorail", snaps: "rail", real: null, plain: false, ramps: true, startLevel: null },
  rubberTyred: { type: "rubberTyred", mode: "rubberTyred", name: "toolBar.rubberTyred", priceTip: "toolBar.priceTipRubberTyred", icon: "rubberTyred", colour: "rubberTyred", kind: TRACK_SPECS.rubberTyred, look: "rubberTyred", snaps: "rail", real: null, plain: false, ramps: true, startLevel: null },
  maglev: { type: "maglev", mode: "maglev", name: "toolBar.maglev", priceTip: "toolBar.priceTipMaglev", icon: "maglev", colour: "maglev", kind: TRACK_SPECS.maglev, look: "maglev", snaps: "rail", real: null, plain: false, ramps: true, startLevel: null },
  cable: { type: "cable", mode: "cable", name: "toolBar.cable", priceTip: "toolBar.priceTipCable", icon: "cable", colour: "cable", kind: TRACK_SPECS.cable, look: "cable", snaps: null, real: null, plain: true, ramps: true, startLevel: 3 },
  busway: { type: "busway", mode: "bus", name: "toolBar.busway", priceTip: "toolBar.priceTipBusway", icon: "brt", colour: "brt", kind: TRACK_SPECS.busway, look: "tram", snaps: null, real: null, plain: true, ramps: false, startLevel: 0 },
} as const satisfies Record<PropertyKey, {
  type: PropertyKey; mode: TransitMode; name: MessageKey; priceTip: MessageKey; icon: keyof typeof Icon; colour: keyof typeof MODE_ICON_COLOURS;
  kind: TrackSpec; look: string; snaps: string | null; real: string | null; plain: boolean; ramps: boolean; startLevel: number | null;
}>;
export type TrackType = keyof typeof TRACK_TYPES;
export const REBUILD_TO = {
  regular: "blueprintPick.toRegular",
  hsr: "blueprintPick.toHsr",
  tram: "blueprintPick.toTram",
  monorail: "blueprintPick.toMonorail",
  rubberTyred: "blueprintPick.toRubberTyred",
  maglev: "blueprintPick.toMaglev",
} as const satisfies Partial<Record<TrackType | "regular", MessageKey>>;
export type RebuildKind = keyof typeof REBUILD_TO;
/** Ordinary and high-speed track: one piece holds both, so some of its tracks can be rebuilt as either (the sim's
 * `per_track`). */
export const perTrack = (k: RebuildKind) => k === "regular" || k === "hsr";
export const rebuildType = (k: RebuildKind) => k === "regular" ? 2 as const : k;
export const rebuildCode = (k: RebuildKind) => TRACK_TYPES[rebuildType(k)].kind.id + 1;
export const rebuildSpec = (code: number) => specOf(code - 1);
export const modeTrack = (mode: TransitMode): TrackSpec | undefined => Object.values(TRACK_TYPES).find(row => row.mode === mode)?.kind;
export const drawingSpec = (type: TrackType, street = false) =>
  street && TRACK_TYPES[type].snaps === "tram" ? TRACK_SPECS.streetTram : TRACK_TYPES[type].kind;

// each kind of track's row in the bar; one with no row of its own goes with its family's
const rows = byId.map(spec => Object.values(TRACK_TYPES).find(row => row.kind === spec)
  ?? (spec.family === TRACK_SPECS.tram.family ? TRACK_TYPES.tram : TRACK_TYPES[2]));
export const trackLook = (e: Piece) => rows[specOf(e).id].look;
export const trackMode = (e: Piece) => rows[specOf(e).id].mode;
export function rebuildKindOf(e: Piece): RebuildKind | undefined {
  const type = rows[specOf(e).id].type;
  const k = type === 2 ? "regular" : type;
  return k in REBUILD_TO ? k as RebuildKind : undefined;
}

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
