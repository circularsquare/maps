// Zone display names and search aliases (T-825, docs/zones.md "Names"). The registry's names come
// from the pipeline (GHSL urban centres, NUTS units, official areas) and are rewritten by every
// join, so the names shown sit beside it: zone-names.json (hand-edited) gives a zone's name and
// extra aliases, zone-shown.json and zone-aliases.json (both pipeline/zone_aliases.py) the everyday
// name of a zone whose registry name isn't one, and the biggest cities and towns in its place list.
// The registry's own name and its parts always stay aliases.

import overrides from "./zone-names.json";
import shown from "./zone-shown.json";
import { aliases as generated } from "./registryData";

interface Override { name?: string; aliases?: string[] }
const HAND = overrides as Record<string, Override>;
const SHOWN = shown as Record<string, string>;
const AUTO = generated as Record<string, string[]>;

/** The pieces of a compound registry name, each an alias: "Grevena, Kozani", "Lancaster and
 * Wyre", "Rotterdam [The Hague]". */
function parts(raw: string): string[] {
  return raw.split(/\s*(?:\[|\]|,|\/| - | and | & | e | y )\s*/).map((s) => s.trim()).filter((s) => s.length > 1);
}

export function zoneName(id: string, raw: string): string {
  return HAND[id]?.name ?? SHOWN[id] ?? raw;
}

/** Whether `name` is the zone's registry name or one of its hand-set ones: what it may have been
 * shown as before. */
export function wasNamed(id: string, raw: string, name: string): boolean {
  return raw === name || !!HAND[id]?.aliases?.includes(name);
}

/** Every other name a zone is found by, display name excluded, duplicates dropped (by `key`). */
export function zoneAliases(id: string, raw: string, key: (s: string) => string): string[] {
  const name = zoneName(id, raw);
  const seen = new Set([key(name)]);
  const out: string[] = [];
  for (const a of [...(HAND[id]?.aliases ?? []), raw, ...parts(raw), ...(AUTO[id] ?? [])]) {
    const k = key(a);
    if (!k || seen.has(k)) continue;
    seen.add(k);
    out.push(a);
  }
  return out;
}
