// Each registered city's exact footprint, `packs/<id>.boundary.geojson`, fetched once per page
// (T-172): the demand pool's reach test (workers/cityReach.ts), the map's outlines and the focused
// city's shade (map/cityBoundaries.ts) all read the same files, which were fetched two or three
// times each at startup. The clock worker's zone placing reads them too, from the page's download
// (game/dataFiles.ts). A failed fetch is forgotten, so the next caller tries again.

import type { FeatureCollection, MultiPolygon, Polygon } from "geojson";
import { dataFile } from "./dataFiles";
import { keepUnlessRejected } from "../workers/patientFetch";

export type Boundary = FeatureCollection<Polygon | MultiPolygon>;

const cache = new Map<string, Promise<Boundary>>();

export function cityBoundary(id: string): Promise<Boundary> {
  return keepUnlessRejected(cache, id, async () => JSON.parse(await (await dataFile(`${id}.boundary.geojson`)).text()) as Boundary);
}
