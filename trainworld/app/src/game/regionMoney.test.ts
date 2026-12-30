// T-8415: a crossover laid on built track cuts it, and only what was newly laid is booked, where it lies.
// docs/track-and-service.md "Regions, points and stars"
// Run with: npm run test:ts --prefix trainworld/app src/game/regionMoney.test.ts
import type { TrackEdge, WorldView } from "./types";
import "./testBrowser";

function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error(msg); }

const { chargeShares } = await import("./regionMoney");
const { CITIES } = await import("./cities");
const { placeAt } = await import("./zonePlace");
// (no server here: with no outline in, the nearest city's centre places each piece)
globalThis.fetch = () => new Promise(() => {});

// a long built double from one city's centre to the nearest other's
const [from, to] = CITIES.flatMap((a, i) => CITIES.slice(i + 1).map((b) => [a.center, b.center] as const))
  .sort((p, q) => Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]) - Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]))[0];
const at = (f: number) => ({ lng: from[0] + (to[0] - from[0]) * f, lat: from[1] + (to[1] - from[1]) * f });
const here = placeAt(...from)!, there = placeAt(...to)!;
assert(here && there && here !== there, `two cities: ${here} ${there}`);
const F = [0, 0.1, 0.11, 0.6, 0.9, 1], nodes = new Map(F.map((f, i) => [i, at(f)]));
const piece = (id: number, a: number, b: number, more: Partial<TrackEdge> = {}) =>
  ({ id, a, b, tracks: 2, built: true, lengthM: (F[b] - F[a]) * 50_000, cost: (F[b] - F[a]) * 1e9, ...more }) as TrackEdge;
const world = (...edges: TrackEdge[]) => ({ edges, nodes, save: { stations: [], lines: [] }, lineStats: {} }) as unknown as WorldView;
const xo = piece(9, 1, 2, { tracks: 1, crossover: true, cost: 2e7 });
const whole = world(piece(1, 0, 5)), cut = world(piece(1, 0, 1), piece(7, 1, 2), piece(8, 2, 5), xo);
const booked = (a: WorldView, b: WorldView) => JSON.stringify(chargeShares(a, b).build);

const mine = JSON.stringify([[here, 1]]);
assert(placeAt(at(0.555).lng, at(0.555).lat) === there, "the longer half's middle is in the other city");
assert(booked(whole, cut) === mine, `the crossover's city takes its price: ${booked(whole, cut)}`);
assert(booked(whole, world(...[...cut.edges].reverse())) === mine, "and with the pieces in any order");
// the undo's price comes back there too
const { ChargeShareTracker } = await import("../workers/clockShares");
const back = new ChargeShareTracker<WorldView>().onEdited({ seq: 1, ok: true, charge: -20 }, 1, cut, whole)!;
assert(back.before && booked(back.before, back.after) === mine, "the undo pays back where it was spent");
assert(booked(world(...cut.edges.slice(0, 3), { ...xo, built: false }), cut) === mine, "a planned crossover constructed");
// the crossover laid elsewhere, the track cut there joined again
const moved = world(piece(1, 0, 3), piece(7, 3, 4), piece(8, 4, 5), piece(10, 3, 4, { ...xo, id: 10, a: 3, b: 4 }));
assert(booked(cut, moved) === JSON.stringify([[there, 1]]), `a crossover moved: ${booked(cut, moved)}`);
// a station paid for as its place cuts the track is booked by its own city
const placed = { ...world(...cut.edges.slice(0, 3)), save: { stations: [{ id: "2", num: 2, built: true, ...at(1) }], lines: [] } } as unknown as WorldView;
assert(booked(whole, placed) === JSON.stringify([[there, 1]]), `a station on cut track: ${booked(whole, placed)}`);
// track newly laid is booked where it lies
assert(booked(world(piece(1, 0, 1)), world(piece(1, 0, 1), piece(2, 4, 5))) === JSON.stringify([[there, 1]]), "new track");

console.log("regionMoney.test.ts: all assertions passed");
