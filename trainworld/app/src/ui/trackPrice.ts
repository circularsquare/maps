// The track tool's price at a level and its level buttons' hovers (T-2271), for the track bar (T-2282).

import { distUnit, levelName, levelUpkeepLine, millions, perDistance } from "../game/format";
import type { MoneyState } from "../workers/protocol";
import { edgeUpkeep } from "../game/regionMoney";
import type { Level } from "../game/types";
import { kindLevelMult, TRACK_SPECS } from "../game/trackKinds";
import { tracksShare } from "../game/trackShare";
import { rightHand } from "../game/world";
import { snapRealTram, snapStreets, type TrackType } from "../game/ui";
import { levelKeyName } from "./toolKeys";
import { t, tNumber } from "../i18n";
import { tipKeys } from "./tip";

// SPEC 6.4. A display copy: the track model (sim/src/track/params.rs) owns the real price list;
// cargo tests assert these match `params.rs`.
export const BASE_M_PER_KM = 75;
/** Single track's cost multiple (T-3093); its upkeep is the money state's `upkeepSingle`. */
export const SINGLE_TRACK_COST = 0.6;
export const STATION_FIXED_M = 50;
export const SINGLE_STATION_COST = 0.7;
export const HSR_TRACK_COST = 1.5;
export const WATER_COST = 2;

/** The cost multiplier at a level for `tracks` side by side as the track tool lays them, high-speed track's included: each
 * track half a double's (T-3968, `tracksShare`; 4 tracks two doubles', T-2931), single 0.6x. */
export const trackMult = (l: Level, t: TrackType, tracks = 2, ways?: readonly number[]) =>
  kindLevelMult(t === "busway" ? "busway" : t === "tram" ? tramKind() : t === "hsr" ? "highSpeed" : "regular", l) * tracksShare(tracks, ways, SINGLE_TRACK_COST, rightHand.peek());
/** T-2927: the tram track the tool lays: on streets while the street snap is on */
export const tramKind = () => (snapStreets.value && !snapRealTram.value ? "streetTram" : "tram") as "streetTram" | "tram";
/** "1.0x", "1.50x" for high-speed track */
const multOf = (v: number, t: TrackType) => tNumber(v, { minimumFractionDigits: t === "hsr" ? 2 : 1, maximumFractionDigits: t === "hsr" ? 2 : 1 }) + "x";   // i18n-ignore
export const multText = (l: Level, t: TrackType, tracks = 2, ways?: readonly number[]) => multOf(trackMult(l, t, tracks, ways), t);
/** The price in US$M per shown distance unit, to a tenth. */
export const unitPrice = (l: Level, t: TrackType, tracks = 2, ways?: readonly number[]) => Math.round(perDistance(BASE_M_PER_KM * trackMult(l, t, tracks, ways)) * 10) / 10;

/** T-2676: a level's upkeep as a multiple of a viaduct's (ordinary double track at +1, the level
 * whose cost multiple is 1.0x too), high-speed track's included: 0.7x on the ground, 2.0x in cut and
 * cover, 2.6x in a bored tunnel at T-2619's rates. */
export function upkeepMult(l: Level, t: TrackType, m: Parameters<typeof edgeUpkeep>[1], tracks = 2): number {
  const at = (lev: Level, hsr: boolean, n = 2) => edgeUpkeep({ built: true, tracks: n, hsr, lengthM: 1000, levelMin: lev, levelMax: lev }, m);
  const base = at(1, false);
  return base > 0 ? (at(l, t === "hsr", tracks) / base) * (t === "busway" ? TRACK_SPECS.busway.upkeep : t === "tram" ? TRACK_SPECS[tramKind()].upkeep : 1) : 1;
}
/** "0.7x upkeep" ("1.50x" for high-speed track, as the cost multiple), or "" before the money has come. */
export function upkeepAt(l: Level, t: TrackType, m: MoneyState | null, tracks = 2): string {
  return m ? levelUpkeepLine(multOf(upkeepMult(l, t, m, tracks), t)) : "";
}

/** A level button's hover: "Viaduct (Shift+3)", "1.0x cost, $75M per km", "1.0x upkeep". */
export function levelTip(l: Level, tt: TrackType, m: MoneyState | null, tracks = 2, ways?: readonly number[]): string {
  const key = levelKeyName(l);
  return [key ? tipKeys(`${levelName(l)} (${key})`) : levelName(l), t("trackPrice.cost", { mult: multText(l, tt, tracks, ways), price: millions(unitPrice(l, tt, tracks, ways)), unit: distUnit() }), upkeepAt(l, tt, m, tracks)].filter(Boolean).join("\n");
}
