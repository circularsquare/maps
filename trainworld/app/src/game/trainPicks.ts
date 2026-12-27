// The train types a player picks for a line at train stations, as the line panel's buttons show them. Apart from
// trainTypes.ts, which the workers read: `modeShown` brings the page's signals.

import type { MessageKey } from "../i18n";
import type { Icon } from "../map/icons";
import { MODE_BY_ID, modeShown } from "./modes";
import { MODE_ICON_COLOURS } from "./palette";
import { nextRules } from "./trackBuild";
import { TRAIN_TYPES } from "./trackSpecs";
import type { TrainType } from "./trainTypes";
import type { LineStats } from "./types";

/** The types `pickable` answers yes for, so the table below can't miss or add one. */
export type TrainPick = { [T in TrainType]: (typeof TRAIN_TYPES)[T]["pick"] extends true ? T : never }[TrainType];

/** In the buttons' order. */
export const TRAIN_PICKS: Readonly<Record<TrainPick, { name: MessageKey; icon: keyof typeof Icon; colour: string }>> = {
  metro: { name: "trainPicks.metro", icon: "metro", colour: MODE_ICON_COLOURS.metro },
  train: MODE_BY_ID.train,
  intercity: { name: "trainPicks.intercity", icon: "intercity", colour: MODE_ICON_COLOURS.intercity },
  highSpeed: MODE_BY_ID.hsr,
};

/** The most cars the trains of `type` can have where the shortest platform fits `platformCars` (sim `rail_line`). */
export const carsCap = (type: TrainType, platformCars: number): number => Math.min(platformCars, TRAIN_TYPES[type].maxCars);

/** The cars line `st` runs as `type`: as many as asked for, up to the cap. A line that runs fewer than that already stops
 * at a platform shorter than its stations' own, which holds any type. */
export function carsAs(st: Pick<LineStats, "type" | "cars" | "carsSet">, type: TrainType, platformCars: number): number {
  const run = (t: TrainType, fits: number) => Math.min(st.carsSet || Infinity, carsCap(t, fits));
  return run(type, st.cars < run(st.type!, platformCars) ? st.cars : platformCars);
}

/** The types offered to a line that runs `type`. */
export function picksFor(type: TrainType | undefined): TrainPick[] {
  if (!nextRules()) return ["train", "highSpeed"];
  return (Object.keys(TRAIN_PICKS) as TrainPick[]).filter((p) => p !== "highSpeed" || type === p || modeShown("hsr"));
}
