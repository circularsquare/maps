// T-4479 (T-4334 stage G1): the single list of transit modes, in Type order (train, high speed, tram, bus, ferry).
// Plain mode lists across the UI (Show modes, Lines tab Type column and gear, Diagram mode buttons, Settings' Line
// shapes, route-mode shortcut keys) derive from here. Also holds `modesHad`, `modeChecked`, `setModeChecked` and
// `modeShown` for the Build tab's mode gear.

import { effect } from "@preact/signals";
import type { DiagramMode } from "../diagram/view";
import type { MessageKey } from "../i18n";
import { MODE_BIT } from "../map/visibility";
import { stationModes, trackModes } from "./lineVisibility";
import { MODE_ICON_COLOURS } from "./palette";
import type { TransitMode } from "./transitModes";
import type { WorldView } from "./types";
import { autoKind, buildModes, setTrackType, stationChoice, trackType, type StationKind, type TrackType } from "./ui";
import { modeOf, type Vehicle } from "./vehicle";
import { world } from "./world";

/** Icon key in `ui/widgets.tsx` `Icon` for a transit mode. */
export type ModeIconKey = "train" | "highSpeed" | "tram" | "bus" | "ferry";

/** Modes listed in the Build tab's mode gear (train and high speed are always shown). */
export type GearMode = "tram" | "bus" | "ferry";

export interface ModeSpec {
  id: TransitMode;
  name: MessageKey;
  icon: ModeIconKey;
  /** Station/track-tool mode colour (game/palette.ts `MODE_ICON_COLOURS`). */
  colour: string;
  /** Bit in `map/visibility.ts` `MODE_BIT`. */
  bit: number;
  /** Default checkbox state in the Build tab's mode gear; omitted for always-shown modes. */
  gear?: boolean;
  /** Route-mode shortcut key (lowercase), e.g. "u" for bus, "o" for ferry. */
  key?: string;
  /** Help panel Keys row label for `key`, e.g. "help.newBusLine". */
  keyHelp?: MessageKey;
  /** Diagram mode toggle entry; omitted for modes folded into another diagram mode (hsr into train). */
  diagram?: { mode: DiagramMode; tip: MessageKey };
  /** Vehicle key for Settings' Line shapes row; omitted for modes sharing another mode's shape (hsr). */
  vehicle?: Vehicle;
}

export const MODES: readonly ModeSpec[] = [
  { id: "train", name: "transitModes.train", icon: "train", colour: MODE_ICON_COLOURS.rail, bit: MODE_BIT.train, diagram: { mode: "train", tip: "diagramButton.showTrains" }, vehicle: "train" },
  { id: "hsr", name: "transitModes.hsr", icon: "highSpeed", colour: MODE_ICON_COLOURS.hsr, bit: MODE_BIT.hsr },
  { id: "tram", name: "transitModes.tram", icon: "tram", colour: MODE_ICON_COLOURS.tram, bit: MODE_BIT.tram, gear: true, diagram: { mode: "tram", tip: "diagramButton.showTrams" }, vehicle: "tram" },
  { id: "bus", name: "transitModes.bus", icon: "bus", colour: MODE_ICON_COLOURS.bus, bit: MODE_BIT.bus, gear: true, key: "u", keyHelp: "help.newBusLine", diagram: { mode: "bus", tip: "diagramButton.showBuses" }, vehicle: "bus" },
  { id: "ferry", name: "transitModes.ferry", icon: "ferry", colour: MODE_ICON_COLOURS.ferry, bit: MODE_BIT.ferry, gear: true, key: "o", keyHelp: "help.newFerryLine", diagram: { mode: "ferry", tip: "diagramButton.showFerries" }, vehicle: "boat" },
];

export const MODE_BY_ID: Readonly<Record<TransitMode, ModeSpec>> =
  Object.fromEntries(MODES.map((m) => [m.id, m])) as Record<TransitMode, ModeSpec>;

/** Index in `MODES` (the Lines tab's Type column sort order). */
export const MODE_RANK: Readonly<Record<TransitMode, number>> =
  Object.fromEntries(MODES.map((m, i) => [m.id, i])) as Record<TransitMode, number>;

/** Modes offered in the Build tab's mode gear, in display order. */
export const GEAR_MODES: readonly (ModeSpec & { id: GearMode; gear: boolean })[] =
  MODES.filter((m): m is ModeSpec & { id: GearMode; gear: boolean } => m.gear !== undefined);

/** Default checkbox state for each gear mode. */
export const GEAR_DEFAULTS: Readonly<Record<GearMode, boolean>> =
  Object.fromEntries(GEAR_MODES.map((m) => [m.id, m.gear])) as Record<GearMode, boolean>;

/** Route-mode shortcut keys (lowercase), by mode id. */
export const MODE_KEYS: Readonly<Partial<Record<TransitMode, string>>> =
  Object.fromEntries(MODES.filter((m) => m.key).map((m) => [m.id, m.key!]));

/** Lowercase route-mode shortcut key -> mode id. */
export const MODE_BY_KEY: Readonly<Record<string, TransitMode>> =
  Object.fromEntries(MODES.filter((m) => m.key).map((m) => [m.key!, m.id]));

/** All route-mode shortcut keys (lowercase). */
export const ROUTE_MODE_KEYS: readonly string[] =
  MODES.filter((m) => m.key).map((m) => m.key!);

/** Settings' Line shapes rows, one per vehicle, in mode order. */
export const SHAPE_MODES: readonly { mode: TransitMode; vehicle: Vehicle; name: MessageKey }[] =
  MODES.filter((m): m is ModeSpec & { vehicle: Vehicle } => m.vehicle !== undefined)
    .map((m) => ({ mode: m.id, vehicle: m.vehicle, name: m.name }));

const EMPTY_MODES: ReadonlySet<TransitMode> = new Set();
const modesHadMemo = new WeakMap<WorldView, ReadonlySet<TransitMode>>();

/** T-4479: the modes a world holds any piece of (built or blueprint, switched off included): track, stations or lines.
 * Kept bus stop points (T-4080) live outside `save.stations` and do not count. */
export function modesHad(w: WorldView | null | undefined): ReadonlySet<TransitMode> {
  if (!w) return EMPTY_MODES;
  let had = modesHadMemo.get(w);
  if (had) return had;
  let bits = trackModes(w).all;
  for (const b of stationModes(w).values()) bits |= b;
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (st) bits |= MODE_BIT[modeOf(st)];
  }
  const out = new Set<TransitMode>();
  for (const m of MODES) if ((bits & m.bit) !== 0) out.add(m.id);
  modesHadMemo.set(w, out);
  return out;
}

/** Whether gear mode `m` is ticked in this browser's Build tab gear. */
export function modeChecked(m: GearMode): boolean {
  return buildModes.value[m] ?? GEAR_DEFAULTS[m];
}

/** Set whether gear mode `m` is ticked in this browser's Build tab gear. */
export function setModeChecked(m: GearMode, on: boolean): void {
  if ((buildModes.peek()[m] ?? GEAR_DEFAULTS[m]) === on) return;
  buildModes.value = { ...buildModes.peek(), [m]: on };
}

/** Whether the Build tab's mode gear (and its mode-hiding) is shown (hidden for v0.5, T-5256). */
export const SHOW_MODES_GEAR = false;

/** Whether mode `m` is shown in build and setup UI: always for non-gear modes, otherwise ticked in the gear or present in `w`. */
export function modeShown(m: TransitMode, w: WorldView | null | undefined = world.value): boolean {
  if (!SHOW_MODES_GEAR) return true;
  const spec = MODE_BY_ID[m];
  if (spec.gear === undefined) return true;
  if (buildModes.value[m as GearMode] ?? spec.gear) return true;
  return modesHad(w).has(m);
}

/** Gear mode owning each track type (regular and high-speed are always shown). */
export const TRACK_TYPE_MODE: Readonly<Partial<Record<TrackType, TransitMode>>> = { tram: "tram", busway: "bus" };

/** Mode owning each station kind. */
export const STATION_KIND_MODE: Readonly<Record<StationKind, TransitMode>> = { rail: "train", tram: "tram", bus: "bus", port: "ferry" };

export function trackTypeShown(t: TrackType, w: WorldView | null | undefined = world.value): boolean {
  const m = TRACK_TYPE_MODE[t];
  return !m || modeShown(m, w);
}

export function stationKindShown(k: StationKind, w: WorldView | null | undefined = world.value): boolean {
  return modeShown(STATION_KIND_MODE[k], w);
}

// T-4481: when a mode becomes hidden (unticked with none in the world, or its last piece removed), a hidden track type
// falls back to Regular and a hidden station kind falls back to Train. Wait for a world to load so a saved choice for a
// mode present in the loaded save is not clobbered before `world` arrives.
effect(() => {
  const w = world.value;
  buildModes.value;
  if (!w) return;
  if (!trackTypeShown(trackType.value, w)) setTrackType(2);
  const choice = stationChoice.value;
  if (choice !== "auto" && !stationKindShown(choice, w)) stationChoice.value = "rail";
  if (!stationKindShown(autoKind.value, w)) autoKind.value = "rail";
});
