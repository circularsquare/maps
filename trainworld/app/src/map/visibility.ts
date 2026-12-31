// T-3420: what the player hid on the map, as the renderer and the picks read it: lines (the Lines tab's
// toggles, game/lineVisibility.ts), track levels (Settings' Show levels) and kinds of line and track (Show modes,
// T-4400). A view setting only: hidden lines still run, hidden track still carries them. What is hidden is not
// drawn and is skipped by picks, snaps and the select tool (T-3560); a ramp fades out toward a hidden level.

import { kindsOn, trackAt, trackMode } from "../game/trackKinds";
import { trackBuilt } from "../game/trackShare";
import { LEVEL_MAX, type Level, type TrackEdge } from "../game/types";
import { levelOfCode } from "./levelCode";
import type { TransitMode } from "../game/transitModes";
import { BUSWAY_LOOK, F_HSR, F_LOOK, F_MONORAIL, F_RUBBER, F_MAGLEV, F_CABLE, F_TRAM } from "./networkTypes";

/** T-4400: a kind of line and track's bit in `hidden.modes`. */
export const MODE_BIT: Readonly<Record<TransitMode, number>> = { train: 1, hsr: 2, tram: 4, bus: 8, ferry: 16, monorail: 32, rubberTyred: 64, maglev: 128, cable: 256 };

/** Line numbers not drawn, the levels not drawn as bits (`1 << (level + LEVEL_MAX)`), the kinds
 * of line and track not drawn (`MODE_BIT`), and by id a station's and a node's level and kinds (`MODE_BIT`: a
 * station's own and its lines', a node's track's) and an edge's kind, for the picks, marks and station boxes. `v`
 * counts changes. */
export const hidden = {
  lines: new Set<number>(),
  levels: 0,
  modes: 0,
  stationLevel: (_id: string): Level | undefined => undefined,
  nodeLevel: (_id: number): Level | undefined => undefined,
  stationModes: (_id: string): number => 0,
  nodeModes: (_id: number): number => 0,
  edgeModes: (_id: number): number => 0,
  stationBuilt: (_id: string): boolean | undefined => undefined,
  nodeBuiltPorts: (_id: number): number | undefined => undefined,
  /** Settings' Show blueprints is off: every blueprint piece (track, lines, stations, BRT lanes) is not drawn or picked */
  blueprints: false,
  v: 0,
};

/** How the station and node lookups are answered (main.ts, from the world in hand). */
export interface HiddenLookups {
  stationLevel: (id: string) => Level | undefined;
  nodeLevel: (id: number) => Level | undefined;
  stationModes: (id: string) => number;
  nodeModes: (id: number) => number;
  edgeModes: (id: number) => number;
  stationBuilt: (id: string) => boolean | undefined;
  nodeBuiltPorts: (id: number) => number | undefined;
}

const blueprintHooks = new Set<() => void>();
/** `f` runs when blueprints are hidden or shown (the DOM marks, which no signal moves). */
export const onBlueprintsHidden = (f: () => void) => void blueprintHooks.add(f);

/** Hide or show every blueprint (view only); true when it changed. */
export function setBlueprintsHidden(on: boolean) {
  if (on === hidden.blueprints) return false;
  hidden.blueprints = on;
  hidden.v++;
  for (const f of blueprintHooks) f();
  return true;
}

export function setHidden(lines: Set<number>, levels: number, modes: number, look: HiddenLookups) {
  const same = levels === hidden.levels && modes === hidden.modes && lines.size === hidden.lines.size && [...lines].every((l) => hidden.lines.has(l));
  Object.assign(hidden, look);
  if (same) return false;
  hidden.lines = lines;
  hidden.levels = levels;
  hidden.modes = modes;
  hidden.v++;
  return true;
}

/** How much of a height (in levels, a ramp's between two) is drawn: 1 on a shown level, 0 on a hidden one, and
 * between them along a ramp, so a ramp fades out toward a hidden level. */
export function levelShown(z: number, mask = hidden.levels): number {
  if (!mask) return 1;
  const c = Math.max(-LEVEL_MAX, Math.min(LEVEL_MAX, z)), lo = Math.floor(c), f = c - lo;
  const on = (l: number) => (l > LEVEL_MAX || (mask & (1 << (l + LEVEL_MAX))) === 0 ? 1 : 0);
  return on(lo) * (1 - f) + on(lo + 1) * f;
}

/** Whether a whole level is hidden. */
export const levelHidden = (l: number, mask = hidden.levels) => (mask & (1 << (Math.max(-LEVEL_MAX, Math.min(LEVEL_MAX, Math.round(l))) + LEVEL_MAX))) !== 0;

/** T-6091: the kinds whose lines are not drawn (`MODE_BIT`): the hidden kinds, and buses and ferries with level 0, where
 * they run. Their track is not in it: a raised busway goes by its own level. */
export const lineModesOff = (modes = hidden.modes, levels = hidden.levels) => modes | (levelHidden(0, levels) ? MODE_BIT.bus | MODE_BIT.ferry : 0);

/** T-4400: whether every kind in `bits`(`MODE_BIT`) is hidden; false for none known. */
export const modesHidden = (bits: number) => bits !== 0 && (bits & ~hidden.modes) === 0;
/** The kind each stroke look (`F_LOOK` bits of its network.ts flags) is drawn for, a busway being the buses'; any
 * other is a train's */
const LOOK_MODES: Readonly<Record<number, TransitMode>> = { [F_HSR]: "hsr", [F_TRAM]: "tram", [BUSWAY_LOOK]: "bus", [F_MONORAIL]: "monorail", [F_RUBBER]: "rubberTyred", [F_MAGLEV]: "maglev", [F_CABLE]: "cable" };
/** A track stroke's kind as its `MODE_BIT` */
export const strokeMode = (flags: number) => MODE_BIT[LOOK_MODES[flags & F_LOOK] ?? "train"];
/** `strokeMode` in the shaders, of the int named `look` (`flags & F_LOOK`) */
export const strokeModeGlsl = (look: string) =>
  `(${Object.entries(LOOK_MODES).map(([bits, m]) => `${look} == ${bits} ? ${MODE_BIT[m]} : `).join("")}${MODE_BIT.train})`;
type ModeEdge = { hsr?: boolean; kind?: number; ordinary?: number; tracks: number };
/** A track edge's kinds as `MODE_BIT` bits: both of a piece with ordinary and high-speed track */
export const edgeMode = (e: ModeEdge) => kindsOn(e).reduce((m, t) => m | MODE_BIT[trackMode(t)], 0);

/** Whether station `id` is hidden: blueprint hidden, on a hidden level, or every kind of line and track at it hidden. */
export function stationOff(id: string, built?: boolean): boolean {
  if (hidden.blueprints && (built ?? hidden.stationBuilt(id)) === false) return true;
  if (hidden.levels) { const l = hidden.stationLevel(id); if (l !== undefined && levelHidden(l)) return true; }
  return !!hidden.modes && modesHidden(hidden.stationModes(id));
}
/** Whether node `id` (a junction, a track end, a flyover) is hidden: blueprint-only while blueprints are hidden, on a hidden level, or all its track of hidden kinds. */
export function nodeOff(id: number, builtPorts?: number): boolean {
  if (hidden.blueprints && (builtPorts ?? hidden.nodeBuiltPorts(id)) === 0) return true;
  if (hidden.levels) { const l = hidden.nodeLevel(id); if (l !== undefined && levelHidden(l)) return true; }
  return !!hidden.modes && modesHidden(hidden.nodeModes(id));
}
/** Whether track edge `e` is hidden: blueprint hidden, wholly on hidden levels, or of a hidden kind. */
export const edgeOff = (e: ModeEdge & { levelMin: number; levelMax: number; built?: boolean }) =>
  (hidden.blueprints && e.built === false) || (!!hidden.levels && levelHidden(e.levelMin) && levelHidden(e.levelMax)) || modesHidden(edgeMode(e));
export const slotHidden = (e: TrackEdge, slot: number) => (hidden.blueprints && !trackBuilt(e, slot)) || modesHidden(MODE_BIT[trackMode(trackAt(e, slot))]);
/** Whether a Park and Ride lot (named for station `stationId`) is hidden. */
export const lotOff = (stationId: string, built?: boolean): boolean => stationOff(stationId, built);

/** Whether a stroke segment with `levelCode` `code` (map/network.ts) is hidden: both its ends past half faded. */
export function codeHidden(code: number): boolean {
  if (!hidden.levels) return false;
  return Math.max(levelShown(levelOfCode(code, 0)), levelShown(levelOfCode(code, 1))) < 0.5;
}

/** Per stroke set (by its `seg` array), which segments a pick passes over: those not drawn. */
export const pickSkip = new WeakMap<Float32Array, (i: number) => boolean>();

/** Whether a whole level is hidden (as `levelHidden`), from `u_level_hide`. */
export const LEVEL_HIDDEN_GLSL = `bool levelHidden(float l) { return ((u_level_hide >> (clamp(int(round(l)), -${LEVEL_MAX}, ${LEVEL_MAX}) + ${LEVEL_MAX})) & 1) != 0; }`;

/** The shaders' share of a height drawn (as `levelShown`), from `u_level_hide`. */
export const LEVEL_SHOWN_GLSL = `float levelShown(float z) {
  if (u_level_hide == 0) return 1.0;
  float c = clamp(z, -${LEVEL_MAX}.0, ${LEVEL_MAX}.0), lo = floor(c);
  int a = int(lo) + ${LEVEL_MAX}, b = min(a + 1, ${2 * LEVEL_MAX});
  float sa = ((u_level_hide >> a) & 1) != 0 ? 0.0 : 1.0;
  float sb = ((u_level_hide >> b) & 1) != 0 ? 0.0 : 1.0;
  return mix(sa, sb, c - lo);
}`;
