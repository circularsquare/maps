// The types of train a rail line runs, by the names of their rows in `TRAIN_TYPES` (sim params.rs `TrainType`). Boats have
// rows too (boats.ts `BOATS`), but a ferry line's type is none: it has its boat.

import { TRAIN_TYPES } from "./trackSpecs";
import type { LineType, TransitMode } from "./transitModes";

export type TrainType = keyof typeof TRAIN_TYPES;
export const holdsTrack = (type: TrainType | undefined) => !!type && TRAIN_TYPES[type].holdsTrack;

/** The kind of line a train or boat type makes. */
export const LINE_TYPE_OF: Readonly<Record<TrainType, LineType>> = {
  train: "train", highSpeed: "hsr", tram: "tram", monorail: "monorail", rubberTyred: "rubberTyred", maglev: "maglev", metro: "metro", intercity: "intercity",
  smallBoat: "ferry", mediumBoat: "ferry", largeBoat: "ferry", cabin: "cable",
};
export const modeOfLineType = (type: LineType): TransitMode => (type === "metro" || type === "intercity" ? "train" : type);

/** The sim's number for a type is its row's place. */
const ORDER = Object.keys(TRAIN_TYPES) as TrainType[];
export const trainForMode = (mode: Exclude<TransitMode, "bus" | "ferry">): TrainType =>
  ORDER.find((type) => LINE_TYPE_OF[type] === mode)!;
/** The type `TrackApi.line_type` answers, none for a bus or ferry line. */
export const trainTypeOf = (code: number): TrainType | undefined => ORDER[code];
export const trainTypeCode = (type: TrainType): number => ORDER.indexOf(type);

/** Whether the player picks this type for a line (sim `TrainType::PICKS`); any other comes from the line's stops. */
export const pickable = (type: TrainType | undefined): boolean => !!type && TRAIN_TYPES[type].pick;
/** The player's pick behind a line's type, "train" where the stops give the type. */
export const pickOf = (type: TrainType | undefined): TrainType | undefined => (type && !pickable(type) ? "train" : type);

/** The default headways a new line of this type takes (`NewHeadways`). */
export type HeadwayKind = "rail" | "fast" | "tram";
export const headwayKind = (type: TrainType | undefined): HeadwayKind => (type === "tram" ? "tram" : type === "highSpeed" || type === "maglev" ? "fast" : "rail");
