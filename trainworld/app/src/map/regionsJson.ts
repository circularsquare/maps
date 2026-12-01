// regions.json (about 1.5 MB, the outlines of noritetsu's regions), fetched once for the page and the
// real-route worker, which gets the outlines in a message (T-2575).
import { noritetsuBases } from "../game/rings";
import { PUBLISHED } from "../game/dataBase";
import { patientFetch } from "../workers/patientFetch";

export interface RegionsJson {
  /** the base that served it, which serves the regions' pmtiles too */
  base: string;
  regions: Record<string, { parts: [number, number][][] }>;
}

let loading: Promise<RegionsJson | null> | null = null;

/** Base URL for the extra real-network archives and extra stations (`?realExtra=<url prefix>` for tests). */
export const realExtraBase = (base: string) => new URLSearchParams(location.search).get("realExtra") ?? `${base}data/`;

let extraManifestP: Promise<Record<string, unknown>> | null = null;
/** `extra.json` manifest (fetched once, shared by realNetwork.ts and realStations.ts): region -> pmtiles size,
 * and optional `_stations`: region -> extra station count (T-4853). */
export const realExtraManifest = (base: string): Promise<Record<string, unknown>> =>
  (extraManifestP ??= fetch(`${realExtraBase(base)}extra.json`).then((r) => (r.ok ? r.json() : {}), () => ({})).catch(() => ({})));

export function regionsJson(): Promise<RegionsJson | null> {
  if (loading) return loading;
  const p: Promise<RegionsJson | null> = (async () => {
    for (const base of noritetsuBases(document.baseURI, PUBLISHED)) {
      try {
        const r = await patientFetch(base + "regions.json"); // T-3314: a held request gives up, and the next base is tried
        const j = r.ok ? await r.json() : null;
        if (j?.regions) return { base, regions: j.regions };
      } catch {
        // not there, or not JSON: try the next
      }
    }
    return null;
  })();
  loading = p;
  // T-4724: a failed load is forgotten, so the next caller asks again (the real stations ask on every pan)
  void p.then((j) => { if (!j && loading === p) loading = null; });
  return p;
}
