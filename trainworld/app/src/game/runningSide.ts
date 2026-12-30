// T-3297: sources for railway running sides in notes/T-3297.md.

import { cityById, isCity, zoneCountry } from "./cities";

/** Countries (ISO 3166 alpha-2) whose roads and railways both keep left. */
const LEFT_BOTH = [
  "AG", "AI", "AU", "BB", "BD", "BM", "BN", "BS", "BT", "BW", "CC", "CK", "CX", "CY", "DM", "FJ", "FK", "GB", "GD",
  "GG", "GY", "HK", "IE", "IM", "IN", "JE", "JM", "JP", "KE", "KI", "KN", "KY", "LC", "LK", "LS", "MO", "MS", "MT",
  "MU", "MV", "MW", "MY", "MZ", "NA", "NF", "NP", "NR", "NU", "NZ", "PG", "PK", "PN", "SB", "SC", "SG", "SH", "SR",
  "SZ", "TC", "TH", "TK", "TL", "TO", "TT", "TV", "TZ", "UG", "VC", "VG", "VI", "WS", "ZA", "ZM", "ZW",
];
/** Those whose roads keep right but railways left (British-built networks, Wikipedia "Left- and right-hand traffic",
 * Rail traffic; Sweden kept left in 1967; mainland China's and South Korea's mainline). */
const LEFT_RAIL_ONLY = [
  "AR", "BE", "BO", "BR", "CH", "CN", "EG", "FR", "IL", "IQ", "IT", "KH", "KR", "LA", "MA", "MC", "MM", "NG", "PE",
  "PT", "SE", "SI", "SM", "SN", "TN", "TW", "UY", "VA", "VE",
];
const LEFT_RAIL = new Set([...LEFT_BOTH, ...LEFT_RAIL_ONLY]);
/** Indonesia's roads keep left, its railways right. */
const LEFT_ROAD = new Set([...LEFT_BOTH, "ID"]);

/** Whether railways in a country keep right (true for an unknown one). */
export function countryRightHand(country: string | null | undefined): boolean {
  return !country || !LEFT_RAIL.has(country);
}

/** T-8405: whether roads in a country keep right. */
export function roadRightHand(country: string): boolean {
  return !LEFT_ROAD.has(country);
}

/** T-8405: whether buses keep to the other side than trains (`SaveHeader.busesOpposite`) in a save opened with its
 * trains on `right`: as the save says, and one begun from a real network that doesn't say yet takes its start country's
 * road side. Undefined in every other game, whose buses keep to the game's side. */
export function busesOppositeOf(h: { busesOpposite?: boolean; lineage?: { real?: string }; start?: string }, right: boolean): boolean | undefined {
  if (typeof h.busesOpposite === "boolean") return h.busesOpposite;
  const country = h.lineage?.real ? zoneCountry(h.start) : null;
  return country ? roadRightHand(country) !== right : undefined;
}

/** Empty starts use the country's railways, falling back to the player's country on the world map. */
export function startRightHand(start: string | null | undefined, home?: string | null): boolean {
  return countryRightHand(start && isCity(start) ? cityById(start).country : home?.toUpperCase());
}
