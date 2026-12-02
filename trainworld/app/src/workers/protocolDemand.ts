// The network as demand sees it (T-025 -> T-026) and re-exports of the demand worker protocol.

import type { Level } from "../game/types";
import type { FrameSpec } from "../game/frame";
import type { FareArea } from "../game/fareCurve";

/**
 * The service demand runs on: what a passenger can ride. Built by the clock worker after every
 * service change (SPEC 6.5: a line's stops or frequency, a line starting or stopping running, or
 * a station-to-station time moving 5 s or more), debounced ~0.5 s, and delivered on the main
 * thread through `onNetworkSnapshot` in workers/clockClient.ts (the newest one is also in the
 * `networkSnapshot` signal there). notes/T-025.md.
 *
 * Only what carries trains is in it: constructed stations, and lines whose every edge and stop
 * is constructed (a line planned over blueprint track is left out until it runs).
 */
export interface NetworkSnapshot {
  /** increases with every snapshot; a newer one replaces an older one */
  version: number;
  city: string;
  /** the frame the stations' x, y are in (T-125): the loaded game's */
  frame: FrameSpec;
  stations: SnapshotStation[];
  lines: SnapshotLine[];
  /** The player's fare curve (game/fareCurve.ts): its first stretch as a base and rate, and its nodes. */
  fare?: { base: number; perKm: number; nodes?: [number, number][]; scales?: Record<string, number>; byCity?: boolean; cityScales?: Record<string, number>; zones?: FareArea[] };
  /** station pairs joined by a passage (T-1281), node ids; absent when there are none */
  passages?: [number, number][];
  /** T-4048: station pairs the player separated, node ids; absent when there are none */
  apart?: [number, number][];
}

export interface SnapshotStation {
  /** the track model's node id; stable while the station exists */
  id: number;
  name: string;
  /** world metres east and north of the frame's origin (the snapshot's `frame`, game/frame.ts) */
  x: number;
  y: number;
  level: Level;
  /** platform length, m */
  platform: number;
  /** its station complex among the snapshot's stations (T-161, game/complexes.ts with the
   * player's links): stations with the same number are one complex, and demand lets riders change
   * between any two of them on foot. Absent in snapshots made before T-161: no complexes. */
  complex?: number;
  /** its upgrades, `UPGRADE` bits (T-1281), only where it has any */
  upgrades?: number;
  /** T-3740: its fare zone's code (game/fareZones.ts), only where it has one and the fares have areas */
  fare?: number;
  /** T-1464: a bus stop that is no station (id from `bus::STOP_ID_BASE` up, platform 0), reached
   * only through its line's corridor (`SnapshotLine.catches`) */
  bus?: true;
  /** T-4041: a tram stop on street track at ground, where a trip pays no boarding cost */
  street?: true;
}

export interface SnapshotLine {
  /** the track model's line id; stable while the line exists */
  id: number;
  name: string;
  /** station ids in order, first to last (run 0); run 1 is the same stops reversed */
  stops: number[];
  /** T-3348: run 1's stations in `stops` order, where a stop's way back is at a platform beside it
   * (`TrackApi.line_back_stops`, one-way track); absent where every stop is the same both ways */
  backStops?: number[];
  /** T-3335, T-4986: a derived share row, the player line it belongs to (`TrackApi.line_share_of`) */
  shareOf?: number;
  /** trains an hour in each demand period (`PERIODS`, T-3542; SPEC 6.3) */
  tph: number[];
  /**
   * Per run (0 = stops in order, 1 = reversed), per demand period (`PERIODS`, T-3542):
   * seconds from leaving stop i to arriving at stop i + 1, capacity holds on the way included.
   * `hopS[run][period].length === stops.length - 1`; run 1's hops are in its own travel order.
   */
  hopS: number[][][];
  /** Actual track km per segment, in each run's travel order. Legacy snapshots omit it. */
  hopKm?: number[][];
  /** T-1626: high-speed trains, whose fares are times the high-speed multiplier */
  fast?: boolean;
  /** T-3758: its rides pay the distance fare where the game has fare zones; only while the fares have areas */
  fareDist?: boolean;
  /** T-3758: per run and hop (as `hopKm`), the fare zone codes of the stations it passes without stopping; only
   * while the fares have areas and some hop passes a station with a zone */
  passFares?: number[][][];
  /** T-2195: a ferry line, whose fares are times the ferry multiplier; its stops are ports */
  ferry?: boolean;
  /** T-3892: a ferry line's boat size when other than Medium (1), whose multiplier its fares take */
  boat?: 0 | 2;
  /** T-3915: a bus line on BRT, whose fares take the BRT multiplier in place of the bus one */
  brt?: boolean;
  /** T-2926: a line on tram track (`DemandApi.set_tram_lines`) */
  tram?: boolean;
  /** dwell at each stop, s, per run and period, in the run's own stop order (0 at both ends) */
  dwellS: number[][][];
  /** layover at each end, s */
  turnaroundS: number;
  /** a circle line (T-798): its last stop is its first and trains ride on round, standing this
   * long there, s; absent otherwise */
  wrapS?: number;
  /** cars per train (20 m each); a bus line's 0.5, its 80 riders at crush; a ferry line's its boat's (1, 2 or 8,
   * sim `ferry::Boat::cars`) */
  cars: number;
  /** T-1464, a bus line: per stop, the stretch of route whose homes walk to the route and ride
   * from that stop, x, y flat in the snapshot's frame (empty at a station) */
  catches?: number[][];
  /** T-842: per period, run and stop (`[(period * 2 + run) * n + k]`, each run's stops in its
   * travel order), the share of the period's riders there with a train due within their tolerance
   * (`TrackApi.line_span`); absent when it is 1 everywhere */
  span?: number[];
  /** T-4514: per period, run and stop as `span`, the factor on the evenly spaced wait of the shared stretch the stop
   * leaves on (`TrackApi.shared_gaps`: the real gaps between its lines' departures); absent when it is 1 everywhere */
  gaps?: number[];
  /** T-3978: per run and stop (`run * n + k`, as `span` without periods), the island platform id (0 for none) from
   * `TrackApi.demand_islands`; absent when no stop of the line is on an island */
  islands?: number[];
  /** T-4897: for an exact line whose two runs share no common stop order, run 1 in its travel order, packed by
   * demand as a second one-way line so trips are counted on both runs; absent for symmetric lines */
  backRun?: { stops: number[]; hopS: number[][]; dwellS: number[][]; hopKm: number[]; passFares?: number[][]; span?: number[]; gaps?: number[]; islands?: number[] };
}

// ---------- demand workers: a small pool per city (T-026), later one long-distance ----------
// Their messages are in workers/demandProtocol.ts; the main thread hands them each
// NetworkSnapshot through `submitNetwork` in workers/demandClient.ts. notes/T-026.md.

export type { DemandNetwork, FromDemand, ToDemand } from "./demandProtocol";
