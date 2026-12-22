// The check injects everyday pairs into Boston's market pack in memory so the control keeps the original data.
import { marketPacks, lineService, demandLine } from './lib.mjs';
import { makeFrame } from '../app/src/game/frame.ts';
import { PURPOSE_KEYS } from '../app/src/game/purposeTable.ts';

export const KINDS = [0, 1, 2], TRIPS = [3000, 1000, 500], WALK = [0.3, 0.1, 0.0];
/** the everyday kinds' keys, by kind */
export const NAMES = PURPOSE_KEYS.slice(1, -1);

export function pairData(homeId, awayId) {
  const homeMarket = JSON.parse(marketPacks([homeId])[0].pack), awayMarket = JSON.parse(marketPacks([awayId])[0].pack);
  // the zone nearest the pack's centre among the big ones, so a view there belongs to the pack
  const biggest = (m) => {
    const top = Math.max(...m.zone_ng), d = (z) => Math.hypot(m.zones[z][0] + 0.5, m.zones[z][1] + 0.5);
    return m.zones.map((_, z) => z).filter((z) => m.zone_ng[z] >= 0.7 * top).sort((x, y) => d(x) - d(y))[0];
  };
  const [hz, az] = [biggest(homeMarket), biggest(awayMarket)];
  // a zone's middle: pack metres to lon, lat
  const lonLat = (m, z) => {
    const [i, j] = m.zones[z], x = (i + 0.5) * m.zone_m, y = (j + 0.5) * m.zone_m;
    return makeFrame({ ...m.frame, kind: 'equirect' }).toLonLat(x, y);
  };
  const [from, to] = [lonLat(homeMarket, hz), lonLat(awayMarket, az)];
  // a station in the middle of each zone, and one a km east of it
  const east = ([lon, lat]) => makeFrame({ kind: 'equirect', lon, lat }).toLonLat(1000, 0);
  const lngLat = [from, east(from), to, east(to)];
  /** the home pack's market with the made-up pairs written in */
  const withPairs = () => {
    const v = structuredClone(homeMarket);
    v.everyday_home = KINDS.map(() => hz);
    v.everyday_place = KINDS.map(() => awayMarket.place);
    v.everyday_zone = KINDS.map(() => az);
    v.everyday_kind = KINDS;
    v.everyday_trips = TRIPS;
    v.everyday_walk = WALK;
    return v;
  };
  return { homeMarket, awayMarket, hz, az, lngLat, withPairs };
}

/** the line joining the four stations in the world frame, as the worker takes a network */
export function lineNet(lngLat) {
  const { pts, km } = demandLine(lngLat);
  const hops = [120, Math.round(km[1] * 60 * 0.8), 120]; // seconds, the long hop at 75 km/h
  const m = pts.length, { times, tph } = lineService(hops, [12, 10, 6]);
  return { stXY: new Float32Array(pts.flat()), complex: new Uint32Array(m).map((_, i) => i), lineN: new Uint32Array([m]), stops: new Uint32Array(m).map((_, i) => i), times: new Float32Array(times), tph: new Float32Array(tph), cars: new Float32Array([6]), fare: { base: 2.9, perKm: 0.1 }, hopKm: new Float32Array([...km, 0, ...km.slice().reverse(), 0]) };
}
