// MODE_BY_ID sets the display order for mode buttons and lists.
// Plain mode lists across the UI (Show modes, Diagram mode buttons, Settings' Line shapes, route-mode shortcut keys)
// derive from here, as do the line types (Lines tab Type column and gear). Also holds `modeChecked`, `setModeChecked` and `modeShown` for the
// Modes window (ui/ModesSheet.tsx).

import { effect, signal } from "@preact/signals";
import type { DiagramMode } from "../diagram/view";
import type { MessageKey } from "../i18n";
import type { Icon } from "../map/icons";
import { MODE_ICON_COLOURS } from "./palette";
import { TRACK_TYPES } from "./trackKinds";
import type { LineType, TransitMode } from "./transitModes";
import { autoKind, buildModes, setTrackType, STATION_KIND_IDS, STATION_TRACKS, stationChoice, trackType, type StationKind, type TrackType } from "./ui";
import type { ShapeMode } from "./lineShape";

/** Icon key in `map/icons.tsx` `Icon` for a transit mode. */
export type ModeIconKey = "train" | "highSpeed" | "tram" | "monorail" | "rubberTyred" | "maglev" | "cable" | "bus" | "ferry";

/** Modes with a box in the Modes window (train is always offered). */
export type GearMode = "hsr" | "tram" | "monorail" | "rubberTyred" | "maglev" | "cable" | "bus" | "ferry";

/** The Modes window's groups, in its order. `oneBox`: one box on the group's line instead of one per mode. */
export const MODE_GROUPS = [
  { id: "trains", name: "modesSheet.trains", oneBox: false },
  { id: "ownTrack", name: "modesSheet.ownTrack", oneBox: false },
  { id: "streets", name: "modesSheet.streets", oneBox: true },
  { id: "water", name: "modesSheet.water", oneBox: true },
] as const satisfies readonly { id: string; name: MessageKey; oneBox: boolean }[];

export interface ModeSpec {
  id: TransitMode;
  name: MessageKey;
  icon: ModeIconKey;
  group: (typeof MODE_GROUPS)[number]["id"];
  /** Station/track-tool mode colour (game/palette.ts `MODE_ICON_COLOURS`). */
  colour: string;
  /** Default checkbox state in the Modes window; omitted for always-offered modes. */
  gear?: boolean;
  /** Route-mode shortcut key (lowercase), e.g. "u" for bus, "o" for ferry. */
  key?: string;
  /** Help panel Keys row label for `key`, e.g. "help.newBusLine". */
  keyHelp?: MessageKey;
  /** Diagram mode toggle entry; omitted for modes folded into another diagram mode (hsr, monorail and rubber-tyred into train). */
  diagram?: { mode: DiagramMode; tip: MessageKey };
  /** Vehicle key for Settings' Line shapes row; omitted for modes sharing another mode's shape (hsr, monorail, rubber-tyred, cable). */
  vehicle?: ShapeMode;
}

export const MODE_BY_ID: { readonly [K in TransitMode]: ModeSpec & { id: K } } = {
  tram: { id: "tram", name: "transitModes.tram", icon: "tram", group: "ownTrack", colour: MODE_ICON_COLOURS.tram, gear: true, diagram: { mode: "tram", tip: "diagramButton.showTrams" }, vehicle: "tram" },
  train: { id: "train", name: "transitModes.train", icon: "train", group: "trains", colour: MODE_ICON_COLOURS.rail, diagram: { mode: "train", tip: "diagramButton.showTrains" }, vehicle: "train" },
  rubberTyred: { id: "rubberTyred", name: "transitModes.rubberTyred", icon: "rubberTyred", group: "ownTrack", colour: MODE_ICON_COLOURS.rubberTyred, gear: false },
  monorail: { id: "monorail", name: "transitModes.monorail", icon: "monorail", group: "ownTrack", colour: MODE_ICON_COLOURS.monorail, gear: false },
  hsr: { id: "hsr", name: "transitModes.hsr", icon: "highSpeed", group: "trains", colour: MODE_ICON_COLOURS.hsr, gear: true },
  maglev: { id: "maglev", name: "transitModes.maglev", icon: "maglev", group: "ownTrack", colour: MODE_ICON_COLOURS.maglev, gear: false },
  bus: { id: "bus", name: "transitModes.bus", icon: "bus", group: "streets", colour: MODE_ICON_COLOURS.bus, gear: true, key: "u", keyHelp: "help.newBusLine", diagram: { mode: "bus", tip: "diagramButton.showBuses" }, vehicle: "bus" },
  cable: { id: "cable", name: "transitModes.cable", icon: "cable", group: "ownTrack", colour: MODE_ICON_COLOURS.cable, gear: false },
  ferry: { id: "ferry", name: "transitModes.ferry", icon: "ferry", group: "water", colour: MODE_ICON_COLOURS.ferry, gear: true, key: "o", keyHelp: "help.newFerryLine", diagram: { mode: "ferry", tip: "diagramButton.showFerries" }, vehicle: "boat" },
};

export const MODES: readonly ModeSpec[] = Object.values(MODE_BY_ID);

export interface LineTypeSpec {
  id: LineType;
  name: MessageKey;
  icon: keyof typeof Icon;
  colour: string;
}

export const LINE_TYPE_BY_ID: Readonly<Record<LineType, LineTypeSpec>> = {
  ...MODE_BY_ID,
  metro: { id: "metro", name: "trainPicks.metro", icon: "metro", colour: MODE_ICON_COLOURS.metro },
  intercity: { id: "intercity", name: "trainPicks.intercity", icon: "intercity", colour: MODE_ICON_COLOURS.intercity },
};
export const LINE_TYPES: readonly LineTypeSpec[] = MODES.flatMap<LineTypeSpec>(m =>
  m.id === "train" ? [LINE_TYPE_BY_ID.metro, m, LINE_TYPE_BY_ID.intercity] : [m]);
/** Index in `LINE_TYPES`. */
export const LINE_TYPE_RANK: Readonly<Record<LineType, number>> =
  Object.fromEntries(LINE_TYPES.map((m, i) => [m.id, i])) as Record<LineType, number>;

export function inModeOrder<T>(rows: readonly T[], type: (row: T) => LineType): readonly T[] {
  return [...rows].sort((a, b) => LINE_TYPE_RANK[type(a)] - LINE_TYPE_RANK[type(b)]);
}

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
export const SHAPE_MODES: readonly { mode: TransitMode; vehicle: ShapeMode; name: MessageKey }[] =
  MODES.filter((m): m is ModeSpec & { vehicle: ShapeMode } => m.vehicle !== undefined)
    .map((m) => ({ mode: m.id, vehicle: m.vehicle, name: m.name }));

/** Whether mode `m`'s box is ticked in this browser. */
export function modeChecked(m: GearMode): boolean {
  return buildModes.value[m] ?? MODE_BY_ID[m].gear!;
}

export function setModeChecked(m: GearMode, on: boolean): void {
  if ((buildModes.peek()[m] ?? MODE_BY_ID[m].gear) === on) return;
  buildModes.value = { ...buildModes.peek(), [m]: on };
}

/** The modes the game has some of, as last counted (game/modesHeld.ts). */
export const modesHeld = signal<ReadonlySet<TransitMode>>(new Set());

/** Whether mode `m`'s build and setup controls are offered: while its box is ticked or the game already has some of it;
 * always for a mode with no box. A control describing what is active or picked now stays with it (the open bus or ferry tool, a pick holding tram or high-speed track). */
export function modeShown(m: TransitMode): boolean {
  return MODE_BY_ID[m].gear === undefined || modeChecked(m as GearMode) || modesHeld.value.has(m);
}

/** What the station tool places. */
export const STATION_KINDS: Readonly<Record<StationKind, (typeof STATION_TRACKS)[StationKind] & { mode: TransitMode; name: MessageKey; icon: keyof typeof Icon; colour: string }>> = {
  rail: { ...STATION_TRACKS.rail, mode: "train", name: "toolBar.kindRail", icon: "train", colour: MODE_ICON_COLOURS.rail },
  tram: { ...STATION_TRACKS.tram, mode: "tram", name: "toolBar.kindTram", icon: "tram", colour: MODE_ICON_COLOURS.tram },
  monorail: { ...STATION_TRACKS.monorail, mode: "monorail", name: "toolBar.monorailStation", icon: "monorail", colour: MODE_ICON_COLOURS.monorail },
  rubberTyred: { ...STATION_TRACKS.rubberTyred, mode: "rubberTyred", name: "toolBar.rubberTyredStation", icon: "rubberTyred", colour: MODE_ICON_COLOURS.rubberTyred },
  maglev: { ...STATION_TRACKS.maglev, mode: "maglev", name: "toolBar.maglevStation", icon: "maglev", colour: MODE_ICON_COLOURS.maglev },
  cable: { ...STATION_TRACKS.cable, mode: "cable", name: "toolBar.cableStation", icon: "cable", colour: MODE_ICON_COLOURS.cable },
  bus: { ...STATION_TRACKS.bus, mode: "bus", name: "stationInspector.brtStation", icon: "brt", colour: MODE_ICON_COLOURS.brt },
  port: { ...STATION_TRACKS.port, mode: "ferry", name: "stationInspector.port", icon: "anchor", colour: MODE_ICON_COLOURS.ferry },
};

export const TRACK_BUTTONS = inModeOrder(Object.values(TRACK_TYPES), row => row.mode);
export const STATION_BUTTONS = inModeOrder(STATION_KIND_IDS, k => STATION_KINDS[k].mode);

export function trackTypeShown(t: TrackType): boolean {
  return modeShown(TRACK_TYPES[t].mode);
}

export function stationKindShown(k: StationKind): boolean {
  return modeShown(STATION_KINDS[k].mode);
}

// When a mode is unticked (or a browser remembers a type whose mode is unticked), a hidden track type falls back to Regular and a hidden station kind to Train, as does Auto
// once Train is the only kind left (its button goes with the kind row).
effect(() => {
  if (!trackTypeShown(trackType.value)) setTrackType(2);
  const choice = stationChoice.value;
  const shown = choice === "auto" ? STATION_BUTTONS.some((k) => k !== "rail" && stationKindShown(k)) : stationKindShown(choice);
  if (!shown) stationChoice.value = "rail";
  if (autoKind.value && !stationKindShown(autoKind.value)) autoKind.value = null;
});
