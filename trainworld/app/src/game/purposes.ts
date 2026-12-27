import { lowerWord, t } from "../i18n";
import { PURPOSE_KEYS } from "./purposeTable";
// Trip purposes as the map's purpose filter (T-158) and the purpose pie (T-143) name and colour
// them. Plain data: the demand workers import it too.
//
// Work is every city's local commutes (`DemandApi`), the seven everyday purposes are each city's
// everyday layer's (`EverydayApi`, in its purpose order; every registered city since T-142), and longer trips are the regional
// market (`IntercityApi`), which has no purposes of its own. The keys and their order are the sim's
// (purposeTable.ts, generated from sim/src/demand/purpose.rs); the rest of this file is how the app shows them.

export type ModelPurpose = (typeof PURPOSE_KEYS)[number];
/** The model's purposes, and (T-7842) "holidays", which the app alone knows: the model's longer trips are shown as
 * Holidays and, the rest of them, Long trips (`longer`). */
export type PurposeKey = ModelPurpose | "holidays";
/** The two parts of the model's longer trips. */
export type LongKey = "longer" | "holidays";
export const isLong = (key: PurposeFilter): key is LongKey => key === "longer" || key === "holidays";
/** `filter` for figures holding `holidays` and `longer` riders. Long trips with no Holidays among them were not split
 * (a network over the sim's station limit), so under Holidays they are all Long trips. */
export const splitFilter = <F extends PurposeFilter>(filter: F, holidays: number, longer: number): F | "longer" =>
  filter === "holidays" && holidays === 0 && longer > 0 ? "longer" : filter;
/** What a count of `long` longer trips, `holidays` of them holidays, is called (T-7990): by what it holds, so that
 * "long trips" alone means what it does under the Long trips filter. The Holidays filter names them holidays even
 * when the count is under one trip. */
export function longKind(long: number, holidays: number, filter?: LongKey): "holidays" | "mixed" | "long" {
  if (filter === "holidays") return "holidays";
  if (holidays < 0.5) return "long";
  return long - holidays < 0.5 ? "holidays" : "mixed";
}
/** The map's filter: one purpose, or every purpose together. */
export type PurposeFilter = PurposeKey | "all";
/** The purposes a bubble is coloured by under the Purpose scheme (T-2886): work and school, errands and leisure, and the rest. */
export const PURPOSE_CLASS: Partial<Record<PurposeFilter, "work" | "errands">> = { work: "work", school: "work", university: "work", errands: "errands", social: "errands" };

/** The market holds a longer trip one way. Everywhere a pair's or a selection's trips are counted it is two legs, there
 * and back, as a commute or an everyday outing is, so the kinds add up. (A station's riders are boardings, not this.) */
export const LONG_LEGS = 2;

/** `EverydayApi`'s purpose kinds in its own order (an index here is the sim's kind): every purpose but work and the longer trips. */
export const EVERYDAY_KEYS: PurposeKey[] = PURPOSE_KEYS.slice(1, -1);
/** The airport's kind (`EverydayApi`'s terminals, the regional layer's airport draw). */
export const AIRPORT_KIND = EVERYDAY_KEYS.indexOf("airport");

/** The model's purposes the player sees as another one (T-192, Anita: merge school and
 * university). The model keeps them apart, as their homes, places and timing differ; the filter,
 * the purpose pie and split, the timing charts and every tooltip show them as one, "school". */
const SHOWN_AS: Partial<Record<PurposeKey, PurposeKey>> = { university: "school" };
/** The purpose a model purpose is shown as. */
export const shownKey = (key: PurposeKey): PurposeKey => SHOWN_AS[key] ?? key;
/** The model purposes a shown purpose counts: itself and any shown as it. */
export const membersOf = (key: PurposeKey): PurposeKey[] => [key, ...(Object.keys(SHOWN_AS) as PurposeKey[]).filter((k) => SHOWN_AS[k] === key)];

/** Shown purposes, in the filter's order. */
export const PURPOSES: { key: PurposeKey; name: string }[] = [
  { key: "work", get name() { return t("purposes.work"); } },
  { key: "school", get name() { return t("purposes.school"); } },
  { key: "errands", get name() { return t("purposes.errands"); } },
  { key: "social", get name() { return t("purposes.leisure"); } },
  { key: "medical", get name() { return t("purposes.medical"); } },
  { key: "airport", get name() { return t("purposes.airports"); } },
  { key: "attractions", get name() { return t("purposes.attractions"); } },
  { key: "holidays", get name() { return t("purposes.holidays"); } },
  { key: "longer", get name() { return t("purposes.intercity"); } },
];

export const asFilter = (v: string): PurposeFilter => PURPOSES.find((p) => p.key === v)?.key ?? "all";

export const purposeName = (key: PurposeFilter): string => (key === "all" ? t("purposes.all") : PURPOSES.find((p) => p.key === key)?.name ?? key);

/** "work", "errands", "airport": the purpose inside a sentence, before "trips". */
export const purposeWords = (key: PurposeKey): string => {
  if (key === "airport") return t("purposes.airportWord");
  if (key === "longer") return t("purposes.longWord");
  if (key === "holidays") return t("purposes.holidayWord");
  return lowerWord(purposeName(key));
};

// Purpose colours are independent of the UI theme.
const COLOUR: Record<PurposeKey, string> = {
  work: "#3978c6",
  school: "#168b91",
  university: "#168b91",
  social: "#9460b4",
  errands: "#d94a53",
  airport: "#a8a032",
  medical: "#e98abd",
  attractions: "#d9822b",
  holidays: "#f0c808",
  longer: "#2f6b3a",
};

/** A purpose's colour by its key. */
export const purposeColour = (key: PurposeKey): string => COLOUR[key];
