// regions.json (about 1.5 MB, the outlines of noritetsu's regions), fetched once for the page and the
// real-route worker, which gets the outlines in a message (T-2575).
import { noritetsuBases } from "../game/rings";
import { PUBLISHED } from "../game/dataBase";
import { keepUnlessRejected, patientFetch } from "../workers/patientFetch";

export interface RegionsJson {
  /** the base that served it, which serves the regions' pmtiles too */
  base: string;
  regions: Record<string, { parts: [number, number][][] }>;
}

const regionsCache = new Map<number, Promise<RegionsJson>>();

/** Base URL for the extra real-network archives and extra stations (`?realExtra=<url prefix>` for tests). */
export const realExtraBase = (base: string) => new URLSearchParams(location.search).get("realExtra") ?? `${base}data/`;

const extraManifestCache = new Map<number, Promise<Record<string, unknown>>>();
/** `extra.json` manifest (fetched once, shared by realNetwork.ts and realStations.ts): region -> pmtiles size,
 * and optional `_stations`: region -> extra station count (T-4853). 404 resolves `{}` and is kept; transient
 * failures reject and are forgotten so callers retry. */
export function realExtraManifest(base: string): Promise<Record<string, unknown>> {
  return keepUnlessRejected(extraManifestCache, 0, async () => {
    const r = await patientFetch(`${realExtraBase(base)}extra.json`);
    if (r.status === 404) return {};
    if (!r.ok) throw new Error(`${r.status}`);
    return await r.json();
  });
}

export function regionsJson(): Promise<RegionsJson | null> {
  // T-4724: a failed load rejects and is forgotten, so the next caller asks again
  return keepUnlessRejected(regionsCache, 0, async () => {
    for (const base of noritetsuBases(document.baseURI, PUBLISHED)) {
      try {
        const r = await patientFetch(base + "regions.json"); // T-3314: a held request gives up, and the next base is tried
        const j = r.ok ? await r.json() : null;
        if (j?.regions) return { base, regions: j.regions };
      } catch {
        // not there, or not JSON: try the next
      }
    }
    throw new Error("regions.json unreachable");
  }).catch(() => null);
}
