// The track tool's price at a level and its level buttons' hovers (T-2271), for the track bar (T-2282), and the
// upkeep hovers of track on the map.

import { distUnit, levelName, levelUpkeepLine, millions, money, perDistance, smallMoney, trackRate, wearRate } from "../game/format";
import type { MoneyState } from "../workers/protocol";
import { edgeUpkeep } from "../game/regionMoney";
import { stationUpkeep, upkeepRateAt } from "../game/regionRules";
import type { Level, TrackEdge } from "../game/types";
import { atLevel, drawingSpec, flatRate, isTram, specOf, TRACK_SPECS, trackLook, type TrackSpec } from "../game/trackKinds";
import { nextRules } from "../game/trackBuild";
import { BASE_M_PER_KM, SINGLE_TRACK_COST } from "../game/trackSpecs";
import { builtShare, tracksShare } from "../game/trackShare";
import { snapRealTram, snapStreets, type TrackType } from "../game/ui";
import { levelKeyName } from "./toolKeys";
import { t, tNumber } from "../i18n";
import { tipKeys } from "./tip";

export const priceSpec = (t: TrackType) => drawingSpec(t, snapStreets.value && !snapRealTram.value);

export function trackMult(l: Level, t: TrackType, tracks = 2) {
  const spec = priceSpec(t);
  return atLevel(spec.levelMult, l) * spec.priceScale * tracksShare(tracks, SINGLE_TRACK_COST);
}
const times = (v: number, digits = 1) => tNumber(v, { minimumFractionDigits: digits, maximumFractionDigits: digits }) + "x";   // i18n-ignore
/** "1.0x", "1.50x" for high-speed track */
const multOf = (v: number, t: TrackType) => times(v, t === "hsr" ? 2 : 1);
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

/** A kind's name at the start of an upkeep hover's line. */
function kindName(spec: TrackSpec): string {
  return spec === TRACK_SPECS.tram ? t("trackInspector.nameTram") : spec === TRACK_SPECS.streetTram ? t("trackInspector.nameStreetTram")
    : spec === TRACK_SPECS.busway ? t("trackInspector.nameBusway") : t("trackInspector.name", { kind: trackLook({ kind: spec.id }) });
}

/** The upkeep hover's lines about these pieces of track, each distinct one once: the base price per level present,
 * then what the kind and the number of tracks multiply it by; under the next rules, where no kind is a multiple of another
 * at every level (`flatRate`), each kind's own price per level in place of the kinds' multiples. `added` are tracks planned
 * on constructed pieces, whose upkeep is no whole multiple for the count. */
export function trackUpkeepLines(edges: readonly TrackEdge[], m: MoneyState, added: readonly TrackEdge[] = []): string[] {
  // gathered before any is written: a blueprint can hold thousands of pieces
  const bases = new Map<string, [string, number, TrackSpec]>(), kinds = new Set<TrackSpec>(), counts = new Map<number, number>();
  const own = nextRules();
  for (const list of [edges, added]) for (const e of list) {
    const { rate, level } = upkeepRateAt(e, m), band = Math.round(level), spec = specOf(e), of = own ? spec : TRACK_SPECS.regular;
    const kind = band > 0 ? "viaduct" : band === 0 ? "ground" : band === -1 ? "cut" : "bored";
    bases.set(`${of.id} ${kind} ${rate}`, [kind, rate, of]);
    if (!own && spec.upkeep !== 1) kinds.add(spec);
  }
  for (const e of edges) {
    const planned = e.plannedSlots?.length ?? 0, share = builtShare(e.tracks, planned, m.upkeepSingle);
    if (share !== 1) counts.set(e.tracks - planned, share);
  }
  return [...new Set([
    ...[...bases.values()].map(([level, rate, spec]) => {
      const v = { level, price: own ? trackRate(flatRate(spec, rate), m) : money(perDistance(rate * m.economy)), unit: distUnit() };
      return spec === TRACK_SPECS.regular ? t("trackInspector.upkeepBase", v) : t("trackInspector.upkeepKind", { ...v, name: kindName(spec) });
    }),
    ...[...kinds].map((spec) => t("trackInspector.upkeepMult", { name: kindName(spec), mult: times(spec.upkeep) })),
    ...[...counts].map(([count, share]) => t("trackInspector.upkeepCount", { count, mult: times(share) })),
  ])];
}

/** The upkeep hover's lines about the lines on a piece of track: how they share it and what their trains pay on top. */
export function lineUpkeepLines(e: TrackEdge, m: MoneyState): string[] {
  if (specOf(e) === TRACK_SPECS.busway) return [t("trackInspector.buswayUpkeepShare")];
  const kind = isTram(e) ? "tram" : "train", price = wearRate(kind, m);
  return [t("trackInspector.upkeepShare"), ...(price ? [t("trackInspector.upkeepWear", { price, unit: distUnit(), kind })] : [])];
}

/** The blueprint total's line for a station that pays the usual station price (not a tram stop, bus station or port). */
export function stationUpkeepLine(level: number, m: MoneyState): string {
  const under = Math.round(level) < 0, price = money(stationUpkeep(m, level));
  return m.upkeepRider > 0
    ? t(under ? "trackInspector.upkeepStationUnderRiders" : "trackInspector.upkeepStationRiders", { price, rider: smallMoney(m.upkeepRider * m.economy) })
    : t(under ? "trackInspector.upkeepStationUnder" : "trackInspector.upkeepStation", { price });
}
