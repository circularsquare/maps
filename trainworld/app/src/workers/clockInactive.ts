// T-7505: the clock worker's side of the inactive cities (game/inactiveCities.ts): the list a game opens with, given to the
// track model and the page before either reads the network.

import { set_inactive_cities } from "../wasm/track/sim";
import { cityById, isCity, zoneBox, zonesTouching, ZONE_REACH_M, type CityId } from "../game/cities";
import { inactiveAt, setInactive } from "../game/inactiveCities";
import { flushZonesIn } from "../game/zonePlace";
import { footprintOf, loadFootprints } from "./cityReach";
import { packLngLat, send } from "./clockState";

export function putInactive(ids: readonly CityId[]) {
  setInactive(ids);
  set_inactive_cities(ids.length ? { at: (x: number, y: number) => inactiveAt(...packLngLat(x, y)) !== null } : undefined);
  send({ kind: "inactiveCities", ids: [...ids] });
}

/** The list of a game being opened, before its network loads. The outlines of every city a place near an inactive one could
 * be in come first: a line asks once, as it is built, and the nearest city's centre would stand in for a missing one. */
export async function openInactive(saved: unknown) {
  const ids = Array.isArray(saved) ? [...new Set(saved.filter((x): x is string => typeof x === "string" && isCity(x)))] : [];
  if (ids.length) {
    await loadFootprints(new Set(ids.flatMap((id) => zonesTouching(...zoneBox(cityById(id)), 2 * ZONE_REACH_M).map((c) => c.id))));
    flushZonesIn();
  }
  putInactive(ids);
}

/** An inactive city with nothing left in it (`here`: the cities something is in) leaves the list. */
export function dropEmpty(ids: readonly CityId[], here: ReadonlySet<CityId | null>) {
  const left = ids.filter((id) => here.has(id) || !footprintOf(id));
  if (left.length < ids.length) putInactive(left);
}
