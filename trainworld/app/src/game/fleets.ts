// The kinds of vehicle the network owns, one pool each (sim money.rs `FLEET_ROWS`): which pool a line draws on, and
// a pool's stock from the money state. Rail vehicles are counted in cars, buses and boats whole.

import type { MoneyState } from "../workers/protocol";
import { boatOf, boatStock, type Boat } from "./boats";
import { busSizeOf, busStock } from "./buses";
import { TRAIN_TYPES } from "./trackSpecs";
import type { TransitMode } from "./transitModes";
import type { TrainType } from "./trainTypes";
import type { LineStats } from "./types";

/** In the order the Money tab lists them. */
export const FLEETS = ["cars", "fastCars", "tramCars", "buses", "artBuses", "smallBoats", "mediumBoats", "largeBoats"] as const;
export type Fleet = (typeof FLEETS)[number];
const BOAT_FLEETS: Record<Boat, Fleet> = { 0: "smallBoats", 1: "mediumBoats", 2: "largeBoats" };
/** The pools of rail cars by the sim's fleet number. The money state doesn't carry the monorail's (8) yet, so it reads the
 * ordinary cars'. */
const RAIL_FLEETS: Record<(typeof TRAIN_TYPES)[TrainType]["fleet"], Fleet> = { 0: "cars", 1: "fastCars", 4: "tramCars", 8: "cars" };
export const trainFleet = (type: TrainType): Fleet => RAIL_FLEETS[TRAIN_TYPES[type].fleet];

/** The pool a line's vehicles come from. */
export function fleetKind(st: LineStats): Fleet {
  if (st.type) return trainFleet(st.type);
  if (st.bus?.ferry) return BOAT_FLEETS[boatOf(st.bus)];
  return busSizeOf(st.bus) === 1 ? "artBuses" : "buses";
}

/** Owned, needed by the built lines at their busiest, and the price of one, US$M. */
export interface Stock { owned: number; needed: number; price: number }
const TABLE: Record<Fleet, { mode: TransitMode; stock: (m: MoneyState) => Stock }> = {
  cars: { mode: "train", stock: (m) => ({ owned: m.fleet, needed: m.carsNeeded, price: m.carPrice }) },
  fastCars: { mode: "hsr", stock: (m) => ({ owned: m.fleetFast, needed: m.carsNeededFast, price: m.hsCarPrice }) },
  tramCars: { mode: "tram", stock: (m) => ({ owned: m.fleetTram, needed: m.tramsNeeded, price: m.tramPrice }) },
  buses: { mode: "bus", stock: (m) => busStock(m, 0) },
  artBuses: { mode: "bus", stock: (m) => busStock(m, 1) },
  smallBoats: { mode: "ferry", stock: (m) => boatStock(m, 0) },
  mediumBoats: { mode: "ferry", stock: (m) => boatStock(m, 1) },
  largeBoats: { mode: "ferry", stock: (m) => boatStock(m, 2) },
};
export const fleetStock = (m: MoneyState, f: Fleet): Stock => TABLE[f].stock(m);
export const fleetMode = (f: Fleet): TransitMode => TABLE[f].mode;
