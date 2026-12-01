// T-4696: the page fetches the attractions file once and posts the list to each demand worker it makes
// (the page and every worker used to download it: 1.15 MB each).

import { loadAttractions } from "../game/attractions";
import type { ToDemand } from "./demandProtocol";

export function postAttractions(w: Worker): void {
  void loadAttractions().then((a) => w.postMessage({ kind: "attractions", rows: { n: a.n, lng: a.lng, lat: a.lat, visitors: a.visitors } } satisfies ToDemand));
}
