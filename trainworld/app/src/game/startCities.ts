// T-728, T-8705: the five cities a new game suggests (docs/ui-windows.md "A new game").

import { CITIES, type CityId } from "./cities";

/** Suggested to everyone; the first is lit to begin with */
const ALWAYS: CityId[] = ["nyc", "lon", "tyo"];
/** For a player whose country has fewer than two others, or is unknown */
const FILL: CityId[] = ["par", "gua"];
const COUNT = 5;

/** The two a person there would call their biggest, where many play or where the size of a zone, which holds a
 * whole conurbation, says otherwise (Germany's Ruhr). */
export const NAMED: Record<string, CityId[]> = {
  AR: ["bue", "cor"], AT: ["vie", "grx"], AU: ["syd", "mel"], BD: ["dha", "cha"], BE: ["bru", "ant"],
  BR: ["sao", "rio"], CA: ["tor", "mon"], CH: ["zur", "gee"], CL: ["san", "vlp"], CN: ["sha", "bei"],
  CO: ["bog", "mee"], CZ: ["pra", "jio"], DE: ["ber", "mun"], DK: ["cop", "sty"], EG: ["cai", "ale"],
  ES: ["mad", "bar"], FI: ["hel", "pir"], FR: ["par", "mar"], GB: ["man", "bir"], GR: ["ath", "the"],
  ID: ["jak", "sur"], IN: ["mum", "ned"], IR: ["teh", "mas"], IT: ["rom", "mil"], JP: ["osa", "ngo"],
  KR: ["seo", "bus"], MX: ["mex", "gud"], MY: ["kua", "joo"], NL: ["ams", "rot"], NO: ["osl", "vea"],
  NZ: ["auc", "cri"], PE: ["lim", "are"], PH: ["mai", "ceb"], PK: ["kar", "lah"], PL: ["war", "kra"],
  PT: ["lis", "pot"], RU: ["mos", "sai"], SA: ["riy", "jed"], SE: ["sto", "vag"], TH: ["ban", "mug"],
  TR: ["ist", "ank"], TW: ["tai", "kao"], UA: ["kyi", "kha"], US: ["lsn", "cic"], VN: ["hoc", "hao"],
  ZA: ["joh", "cap"],
};

/** A country's zones, biggest first by the size the search ranks by. */
const bySize = (country: string) =>
  CITIES.filter((c) => c.country === country).sort((a, b) => (b.localTrips ?? 0) - (a.localTrips ?? 0)).map((c) => c.id);

/** `country`: ISO alpha-2, either case, or "". */
export function startCities(country: string): CityId[] {
  const code = country.toUpperCase();
  const own = (NAMED[code] ?? bySize(code)).filter((id) => !ALWAYS.includes(id)).slice(0, COUNT - ALWAYS.length);
  return [...new Set([...ALWAYS, ...own, ...FILL])].slice(0, COUNT);
}
