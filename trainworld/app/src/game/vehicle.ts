// What a line runs and the noun for it (T-3054): train, tram, bus, boat or cabin. Every panel and hover that
// names a line's vehicle takes the noun from here, so a tram or cable car is never called a train.

import { t } from "../i18n";
import { accountCars } from "./boarding";
import { TRACK_SPECS } from "./trackSpecs";
import { LINE_TYPE_OF, modeOfLineType } from "./trainTypes";
import type { LineStats, StationInput } from "./types";
import type { LineType, TransitMode } from "./transitModes";
import { VEHICLES, VEHICLE_GROUPS } from "./vehicleKinds";

export type Vehicle = (typeof VEHICLES)[number];

export const vehicleOf = (st: Partial<Pick<LineStats, "bus" | "tram" | "type">>): Vehicle => (st.bus?.ferry ? "boat" : st.bus ? "bus" : st.tram ? "tram" : st.type === "cabin" ? "cabin" : "train");

/** What stops at a station, by its kind: the text about people waiting there names the place from this (platforms,
 * stop, port), whether or not a line stops there yet. */
export const stationVehicle = (s: Pick<StationInput, "port" | "brt" | "tram" | "kind"> | undefined): Vehicle => (s?.port ? "boat" : s?.brt ? "bus" : s?.tram ? "tram" : s?.kind === TRACK_SPECS.cable.id ? "cabin" : "train");

/** Whether the line's vehicles are bought and reserved: every built line's, one that runs through an inactive city too (T-7505). */
export const ownsVehicles = (st: LineStats): boolean => st.status === "running" || st.status === "inactive";

/** The kind of line it is (T-3695, T-4400): a rail line's is its trains' (T-817), whatever track it runs on. */
export const lineTypeOf = (st: LineStats): LineType => (st.bus ? (st.bus.ferry ? "ferry" : "bus") : LINE_TYPE_OF[st.type!]);
export const modeOf = (st: LineStats): TransitMode => modeOfLineType(lineTypeOf(st));

/** A tram runs on rails and is sized in cars like a train, so the two share every rule except their noun. */
export const onRails = (v: Vehicle): boolean => (VEHICLE_GROUPS.rail as readonly Vehicle[]).includes(v);

/** A vehicle's size in train cars, for its seats, rated load and crush (`capacity`). */
export const vehicleCars = (st: LineStats): number => accountCars(st);

/** Other words a line's name may start with for its own mode, besides the player's language's noun. */
const MODE_WORDS: Record<Vehicle, string[]> = { train: ["train"], tram: ["tram"], bus: ["bus"], boat: ["boat", "ferry"], cabin: [] };

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** A line's name for a title or hover that ends in the vehicle's noun: when the name starts with its own
 * mode's word, in English or in the player's language ("Bus 53" on a bus, any case), the word goes and
 * the noun follows ("53 bus"). A name that is only that word stays whole. */
export function nameBeforeNoun(name: string, v: Vehicle): string {
  const words = [...MODE_WORDS[v], t("vehicle.noun", { vehicle: v })].filter(Boolean).map(escape);
  const m = new RegExp(`^(?:${words.join("|")})(?!\\p{L})[\\s\\-\\u2013:]*`, "iu").exec(name);
  const rest = m ? name.slice(m[0].length).trim() : name;
  return m && rest ? rest : name;
}
