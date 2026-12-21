// The track tool's price at a level and its level buttons' hovers (T-2271), for the track bar (T-2282).

import { distUnit, levelName, levelUpkeepLine, millions, perDistance } from "../game/format";
import type { MoneyState } from "../workers/protocol";
import { edgeUpkeep } from "../game/regionMoney";
import type { Level } from "../game/types";
import { atLevel, drawingSpec, TRACK_SPECS } from "../game/trackKinds";
import { BASE_M_PER_KM, SINGLE_TRACK_COST } from "../game/trackSpecs";
import { tracksShare } from "../game/trackShare";
import { snapRealTram, snapStreets, type TrackType } from "../game/ui";
import { levelKeyName } from "./toolKeys";
import { t, tNumber } from "../i18n";
import { tipKeys } from "./tip";

export const priceSpec = (t: TrackType) => drawingSpec(t, snapStreets.value && !snapRealTram.value);

export function trackMult(l: Level, t: TrackType, tracks = 2) {
  const spec = priceSpec(t);
  return atLevel(spec.levelMult, l) * spec.priceScale * tracksShare(tracks, SINGLE_TRACK_COST);
}
/** "1.0x", "1.50x" for high-speed track */
const multOf = (v: number, t: TrackType) => tNumber(v, { minimumFractionDigits: t === "hsr" ? 2 : 1, maximumFractionDigits: t === "hsr" ? 2 : 1 }) + "x";   // i18n-ignore
export const multText = (l: Level, t: TrackType, tracks = 2) => multOf(trackMult(l, t, tracks), t);
/** The price in US$M per shown distance unit, to a tenth. */
export const unitPrice = (l: Level, t: TrackType, tracks = 2) => Math.round(perDistance(BASE_M_PER_KM * trackMult(l, t, tracks)) * 10) / 10;

/** T-2676: a level's upkeep as a multiple of a viaduct's (ordinary double track at +1, the level
 * whose cost multiple is 1.0x too), high-speed track's included: 0.7x on the ground, 2.0x in cut and
 * cover, 2.6x in a bored tunnel at T-2619's rates. */
export function upkeepMult(l: Level, t: TrackType, m: Parameters<typeof edgeUpkeep>[1], tracks = 2): number {
  const at = (lev: Level, kind: number, n = 2) => edgeUpkeep({ built: true, tracks: n, kind, lengthM: 1000, levelMin: lev, levelMax: lev }, m);
  const base = at(1, TRACK_SPECS.regular.id);
  return base > 0 ? at(l, priceSpec(t).id, tracks) / base : 1;
}
/** "0.7x upkeep" ("1.50x" for high-speed track, as the cost multiple), or "" before the money has come. */
export function upkeepAt(l: Level, t: TrackType, m: MoneyState | null, tracks = 2): string {
  return m ? levelUpkeepLine(multOf(upkeepMult(l, t, m, tracks), t)) : "";
}

/** A level button's hover: "Viaduct (Shift+3)", "1.0x cost, $75M per km", "1.0x upkeep". */
export function levelTip(l: Level, tt: TrackType, m: MoneyState | null, tracks = 2): string {
  const key = levelKeyName(l);
  return [key ? tipKeys(`${levelName(l)} (${key})`) : levelName(l), t("trackPrice.cost", { mult: multText(l, tt, tracks), price: millions(unitPrice(l, tt, tracks)), unit: distUnit() }), upkeepAt(l, tt, m, tracks)].filter(Boolean).join("\n");
}
