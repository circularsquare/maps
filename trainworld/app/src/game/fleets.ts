// The kinds of vehicle the network owns, one pool each (sim money.rs `FLEET_ROWS`): which pool a line draws on, and
// a pool's stock from the money state. Rail vehicles are counted in cars, buses and boats whole.

import type { MoneyState } from "../workers/protocol";
import { BOATS, boatOf, type Boat } from "./boats";
import { busSizeOf, type BusSize } from "./buses";
import { BUS_TYPES, TRAIN_TYPES } from "./trackSpecs";
import type { TransitMode } from "./transitModes";
import type { TrainType } from "./trainTypes";
import type { LineStats } from "./types";

export const FLEETS = ["cars", "fastCars", "tramCars", "monorailCars", "rubberCars", "maglevCars", "cableCars", "buses", "artBuses", "doubleBuses", "smallBoats", "mediumBoats", "largeBoats"] as const;
export type Fleet = (typeof FLEETS)[number];
/** Each type's pool by the sim's fleet number. */
const TYPE_FLEETS = {
  0: "cars", 1: "fastCars", 2: "buses", 3: "mediumBoats", 4: "tramCars", 5: "smallBoats", 6: "largeBoats", 7: "artBuses",
  8: "monorailCars", 9: "rubberCars", 10: "cableCars", 11: "maglevCars", 12: "doubleBuses",
} as const satisfies Record<(typeof TRAIN_TYPES)[TrainType]["fleet"] | (typeof BUS_TYPES)[BusSize]["fleet"], Fleet>;
export const busFleet = (size: BusSize) => TYPE_FLEETS[BUS_TYPES[size].fleet];
export const trainFleet = (type: TrainType): Fleet => TYPE_FLEETS[TRAIN_TYPES[type].fleet];
export const boatFleet = (boat: Boat): Fleet => TYPE_FLEETS[BOATS[boat].fleet];

/** The pool a line's vehicles come from. */
export function fleetKind(st: LineStats): Fleet {
  if (st.type) return trainFleet(st.type);
  if (st.bus?.ferry) return boatFleet(boatOf(st.bus));
  return busFleet(busSizeOf(st.bus));
}

/** Owned, needed by the built lines at their busiest, and the price of one, US$M. */
export interface Stock { owned: number; needed: number; price: number }
/** `row` is the sim's fleet number: the pool's place in the money state's `fleets` and `fleetsNeeded`. */
const TABLE: Record<Fleet, { row: number; mode: TransitMode; price: (m: MoneyState) => number }> = {
  cars: { row: 0, mode: "train", price: (m) => m.carPrice },
  fastCars: { row: 1, mode: "hsr", price: (m) => m.hsCarPrice },
  tramCars: { row: 4, mode: "tram", price: () => TRAIN_TYPES.tram.carPrice },
  monorailCars: { row: 8, mode: "monorail", price: () => TRAIN_TYPES.monorail.carPrice },
  rubberCars: { row: 9, mode: "rubberTyred", price: () => TRAIN_TYPES.rubberTyred.carPrice },
  maglevCars: { row: TRAIN_TYPES.maglev.fleet, mode: "maglev", price: () => TRAIN_TYPES.maglev.carPrice },
  cableCars: { row: TRAIN_TYPES.cabin.fleet, mode: "cable", price: () => TRAIN_TYPES.cabin.carPrice },
  buses: { row: BUS_TYPES[0].fleet, mode: "bus", price: () => BUS_TYPES[0].price },
  artBuses: { row: BUS_TYPES[1].fleet, mode: "bus", price: () => BUS_TYPES[1].price },
  doubleBuses: { row: BUS_TYPES[2].fleet, mode: "bus", price: () => BUS_TYPES[2].price },
  smallBoats: { row: 5, mode: "ferry", price: (m) => m.smallBoatPrice },
  mediumBoats: { row: 3, mode: "ferry", price: (m) => m.boatPrice },
  largeBoats: { row: 6, mode: "ferry", price: (m) => m.largeBoatPrice },
};
export function fleetStock(m: MoneyState, f: Fleet): Stock {
  const { row, price } = TABLE[f];
  return { owned: m.fleets[row], needed: m.fleetsNeeded[row], price: price(m) };
}
export const fleetMode = (f: Fleet): TransitMode => TABLE[f].mode;
