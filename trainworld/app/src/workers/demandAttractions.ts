// T-4696: the page fetches the attractions file once and posts the list to each demand worker it makes
// (the page and every worker used to download it: 1.15 MB each).

import { loadAttractions } from "../game/attractions";
import { cityById, widenBox, zoneBox, type CityId } from "../game/cities";
import { boxHolds } from "../game/frame";
import type { ToDemand } from "./demandProtocol";

export function postAttractions(w: Worker): void {
  void loadAttractions().then((a) => w.postMessage({ kind: "attractions", rows: { n: a.n, lng: a.lng, lat: a.lat, visitors: a.visitors, shares: a.shares } } satisfies ToDemand));
}

/** How far from a zone's homes and jobs an attraction can be and still get visits: `ATTRACTION_REACH_M` (sim/src/demand/trip.rs). */
const REACH_M = 3000;

/** The attractions a zone opens with, as rows of the world's list: those in or near its box. One near a zone line goes to the zone
 * on each side, which sends its share of the visitors (`visitorsFrom`). */
export async function zoneAttractions(id: CityId): Promise<Uint32Array> {
  const { n, lng, lat } = await loadAttractions();
  const box = widenBox(zoneBox(cityById(id)), REACH_M), near: number[] = [];
  for (let i = 0; i < n; i++) if (boxHolds(box, lng[i], lat[i])) near.push(i);
  return Uint32Array.from(near);
}
