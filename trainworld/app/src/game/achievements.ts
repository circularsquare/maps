// T-2124 (notes/T-2124.md; docs/ui-panels.md "Achievements"): goals for the whole game. Four tiered
// ones, each a ladder of tiers, and firsts earned once. The page works out the figures (network ones as
// the world changes, demand ones and profits only once trips are calculated) and posts each step met to the clock worker, which keeps it in the save with the game
// second it landed. Never taken back. A sandbox earns none.

import { tiers, tierKey } from "./shop";
export { tierKey } from "./shop";
import { complexTitle } from "./complexLead";
import { attractionPoints } from "./attractions";
import { metresBetween } from "./frame";
import { attractionsNear, OCTUPLE, placeFeats } from "./placeFeats";
import { edgesById, linesAtMap } from "./stops";
import type { TransitMode } from "./transitModes";
import { run0Stop, runsOf, stretchIndex } from "./lineRuns";
import { computed, effect, signal } from "@preact/signals";
import { CITIES, cityById, cityOfRecord, type City, type CityId } from "./cities";
import { complexes } from "./complexView";
import { continentLabel, continentOf } from "./continents";
import { CROSSINGS, crossingsOnPath, type CrossingId } from "./crossings";
import { WEEKDAY_LONG } from "./days";
import { settledDemand, demandUpdating, lineFiguresIn, zoneViews, type Corridors, type DayDemand, type DemandView } from "./demand";
import { bigDistance, clockTime, dayOf, millions, money, shorten, speed } from "./format";
import { t, tCountry, tList, tNumber } from "../i18n";
import { tPlace } from "../i18n/places";

import { stationZone } from "./listScope";
import { playedSeconds, TRAINSFAN_HOURS, trainsfanReached } from "./hoursPlayed";
import { aDay, incomeByDay, moneyState } from "./money";
import { moneyCaughtUp } from "./demandFeed";
import { figuresCurrent } from "./lineFigures";
import { lineRunningADay } from "./profitEstimate";
import { upkeepToday } from "./today";
import { weekdayOf } from "./days";
import { stationsById, world } from "./world";
import { activeBuiltOf, RIDES_PER_PERSON, sumModes } from "./worldTotals";
import { placeAt, zonesLoaded } from "./zones";
import { modeOf } from "./vehicle";
import type { LineInput, LineStats, StationInput, TrackEdge, WorldView } from "./types";
import type { Complexes } from "./complexes";
import { checkPatches, freshly, PerLine, sameBuilt } from "./worldDiff";
import { gameStamp, postAchievements, queryClock } from "../workers/clockClient";
import type { Achieved } from "../workers/saveFile";
import { laterTask } from "../workers/yieldNow";

export type Detail = Omit<Achieved, "at">;

/** Three significant figures, trailing zeros dropped, for a goal (exact, so no ".0"): 17.2M, 669k, 1B, 300M; 100万 in Japanese. */
export const short = (n: number): string => shorten(n, (v) => String(Number(v.toPrecision(3))));

export type TieredId = "cities" | "trips" | "station" | "line";
export interface Tiered { id: TieredId; name: string; tiers: number[] }

/** Anita, 2026-11-03: the first tier not had with a first line, the top one only by going far. */
export const TIERED: Tiered[] = [
  { id: "cities", get name() { return t("achievements.nameCities"); }, tiers: Object.keys(tiers.cities).map(Number) },
  { id: "trips", get name() { return t("achievements.nameTrips"); }, tiers: Object.keys(tiers.trips).map(Number) },
  { id: "station", get name() { return t("achievements.nameStation"); }, tiers: Object.keys(tiers.station).map(Number) },
  { id: "line", get name() { return t("achievements.nameLine"); }, tiers: Object.keys(tiers.line).map(Number) },
];

/** A tier's step in words: with what earned it (`a`), else the rule ("at one station"); `toast`, under
 * the achievement's name, where "served" would repeat it. */
export function tierText(id: TieredId, tier: number, a?: Achieved | Detail, toast = false): string {
  if (id === "cities") return t(toast ? "achievements.citiesToast" : "achievements.citiesServed", { n: tier });
  if (id === "trips") return t("achievements.tripsDay", { n: short(tier) });
  if (id === "station") return t("achievements.stationBoardings", { n: short(tier), of: a?.of ?? t("achievements.oneStation") });
  return t("achievements.lineRiders", { n: short(tier), of: a?.of ?? t("achievements.oneLine") });
}

/** The firsts in the panel's order. */
export type CorridorId = "allJapan" | "orient" | "transcon" | "siberian" | "andean" | "cape" | "ghan" | "silk";
export type NationCode = "JP" | "US" | "ES" | "GB" | "IT" | "DE" | "KR" | "TW" | "CN" | "ID" | "MX" | "BR" | "AU" | "TR"
  | "SG" | "RU" | "IN" | "VN" | "PH" | "AR" | "MY";
export type FirstId = "border" | "continents" | "sea" | "long" | "pearls" | "money" | "bullet" | "circle" | "change" | CityStepId | "busCity" | "tramCity" | "waterCity" | "intercity" | "yacht" | "sleeper" | "trainsfan"
  | "moneyPit" | "scenic" | "tourist" | "equator" | "town" | "oneSeat" | "everything" | "octuple" | "cableCity" | "stairs" | "oneLine" | "stationsWorld" | "grandCentral"
  | CorridorId | "europe" | `nation:${NationCode}` | `crossing:${CrossingId}`;
export interface First { id: FirstId; name: string; rule?: () => string; text: (a: Achieved | Detail) => string;
  /** the figure now, for the hover of a step not yet earned; "" while unknown */
  now?: () => string;
  /** T-3037: not listed until earned */
  hidden?: boolean }

export const SEA_M = 10_000;
export const LONG_M = 5_000_000;
export const PEARLS_M = 3_000_000;
export const MONEY_USD = 200e6;
const LOSS_USD = 50e6, SCENIC = 3, SCENIC_MIN_M = 20_000, TOURIST = 100;
const TOWN_TRIPS = 1e6, TOWN_SHARE = 20, ONE_SEAT = 0.2, ONE_SEAT_TRIPS = 10e6;
const STAIRS = 5, ONE_LINE_TRIPS = 3e6, STATIONS_WORLD = 1000, GRAND_CENTRAL = 10;
export const BULLET_KMH = 300;
export const CIRCLE_STOPS = 10;
export const CHANGES_PER_TRIP = 1;
export const CHANGE_MIN_TRIPS = 100e3;
/** % of a city's trips within it by transit for each city step (20 is the city's 20% goal); the best city earns each it reaches */
type CityStepId = "city" | "city50";
const CITY_STEPS: { id: CityStepId; share: number; name: () => string }[] = [
  { id: "city", share: 20, name: () => t("achievements.nameCity") },
  { id: "city50", share: 50, name: () => t("achievements.nameCity50") },
];
/** % of a city's trips to other places by train */
export const INTERCITY_SHARE = 20;
/** trips a day to and from other places a city needs before its share counts */
export const INTERCITY_MIN_TRIPS = 100e3;
/** T-4708: the share of a city's trips a day that boardings at its stops of one kind of line equal, as a percent: bus 10, tram 10, ferry 2 (Anita, 11-29) */
export const BUS_SHARE = 10, TRAM_SHARE = 10, FERRY_SHARE = 2;
/** T-4708: a ferry line's profit over the past 24 hours, US$ (Anita, 11-29: "over 5M daily profit") */
export const YACHT_USD = 5e6;
/** T-4049, T-4536: transit trips a day (every kind of line) to, from and within a city for it to count as served (her "about 1,000 rides", read per day like the other thresholds) */
export const CITY_MIN_RIDES = 1000;
export const SLEEPER_S = 12 * 3600;
/** riders a day who must be on one train that long */
export const SLEEPER_RIDERS = 1;

/** T-3037: the share of a region's rides a day that trains carry, as a percent, that earns its achievement.
 * Japan's 10 and Europe's 5 are Anita's. The rest are about twice what one strong metro reaches: the real
 * New York save carries 1.2% of the US's rides, the Tokyo save's Seoul and Busan 5.1% of Korea's (its Japan
 * 3.1%), so a country needs several cities of that size, more where it is small (notes/T-3037.md). The countries
 * are those with the most play (Anita's playtime map). `people`: the region's population, the zone populations
 * summed, at `RIDES_PER_PERSON` rides each, as the world's share is (T-1301). */
export const EUROPE_SHARE = 5, EUROPE_PEOPLE = 709_948_408;
export const NATIONS: { cc: NationCode; share: number; people: number }[] = [
  { cc: "JP", share: 10, people: 126_117_819 }, { cc: "US", share: 2, people: 327_534_599 }, { cc: "ES", share: 3, people: 45_649_934 },
  { cc: "GB", share: 4, people: 66_408_930 }, { cc: "IT", share: 3, people: 59_366_251 }, { cc: "DE", share: 4, people: 83_346_335 },
  { cc: "KR", share: 10, people: 51_205_458 }, { cc: "TW", share: 10, people: 23_752_850 }, { cc: "CN", share: 2, people: 1_412_121_555 },
  { cc: "ID", share: 2, people: 267_744_927 }, { cc: "MX", share: 2, people: 126_014_694 }, { cc: "BR", share: 2, people: 201_987_873 },
  { cc: "AU", share: 4, people: 24_664_377 }, { cc: "TR", share: 2, people: 87_720_246 }, { cc: "SG", share: 25, people: 5_896_085 },
  { cc: "RU", share: 2, people: 145_126_919 }, { cc: "IN", share: 2, people: 1_397_393_815 }, { cc: "VN", share: 4, people: 96_080_799 },
  { cc: "PH", share: 4, people: 111_462_984 }, { cc: "AR", share: 3, people: 44_672_917 }, { cc: "MY", share: 4, people: 31_702_053 },
];

/** A built station of a running line, as a corridor's ends read it. */
interface Where { zone: CityId | null; cc: string | undefined; lng: number; lat: number }
/** Hokkaido: Japan from the Tsugaru Strait north (Honshu's Shimokita reaches 41.55N east of 140.7E). */
const inHokkaido = (p: Where) => p.cc === "JP" && p.lat >= 41.3 && !(p.lng >= 140.7 && p.lat < 41.65);
/** Shikoku: its box, minus the Hiroshima and Okayama coast and the Shimanami islands (Honshu, north of 34.12N west of 133.2E). */
const inShikoku = (p: Where) => p.cc === "JP" && p.lng >= 132 && p.lng <= 134.85 && p.lat >= 32.7 && p.lat <= 34.42 && !(p.lng < 133.2 && p.lat > 34.12);
const WEST_EUROPE = new Set("GB IE FR BE NL LU DE CH AT LI MC ES PT IT AD".split(" "));
/** Russia from Irkutsk (104.3E) east. */
const EAST_RUSSIA_LNG = 104;
const zoneIs = (id: CityId) => (p: Where) => p.zone === id;
export const CORRIDORS: { id: CorridorId; from: (p: Where) => boolean; to: (p: Where) => boolean }[] = [
  { id: "allJapan", from: inHokkaido, to: inShikoku },
  { id: "orient", from: zoneIs("par"), to: zoneIs("ist") },
  { id: "transcon", from: zoneIs("nyc"), to: zoneIs("snf") },
  { id: "siberian", from: (p) => WEST_EUROPE.has(p.cc ?? ""), to: (p) => p.cc === "RU" && p.lng >= EAST_RUSSIA_LNG },
  { id: "andean", from: zoneIs("san"), to: zoneIs("bue") },
  { id: "cape", from: zoneIs("cap"), to: zoneIs("cai") },
  { id: "ghan", from: zoneIs("ade"), to: zoneIs("daw") },
  { id: "silk", from: zoneIs("ist"), to: zoneIs("xia") },
];
const corridorName: Record<CorridorId, () => string> = {
  allJapan: () => t("achievements.nameAllJapan"), orient: () => t("achievements.nameOrient"), transcon: () => t("achievements.nameTranscon"),
  siberian: () => t("achievements.nameSiberian"), andean: () => t("achievements.nameAndean"), cape: () => t("achievements.nameCape"),
  ghan: () => t("achievements.nameGhan"), silk: () => t("achievements.nameSilk"),
};

/** A record keeps the city's Latin name; shown in the language now set. */
const shownAs = (c: City | undefined, name: string | undefined) => (c ? tPlace(c.id, c.name) : name);
const cityShown = (name: string | undefined) => shownAs(name ? cityOfRecord(name) : undefined, name);
/** A corridor's ends are station names, so only a city's shown name counts: an old name or an
 * alias of one city can be a station's name in another. */
const stationShown = (name: string | undefined) => shownAs(CITIES.find((x) => x.name === name), name);
const shareText = (v: number | undefined) => decimals(v ?? 0, 1) + "%";
const pct = (v: number) => `${Math.floor(v)}%`;
const decimals = (v: number, dp: number) => tNumber(v, { minimumFractionDigits: dp, maximumFractionDigits: dp });
/** The countries of a Over-the-border record: new ones store ISO codes, older saves the English names. */
const placeName = (s: string) => (/^[A-Z]{2}$/.test(s) ? tCountry(s) : s);
export const FIRSTS: First[] = [
  { id: "border", get name() { return t("achievements.nameBorder"); }, rule: () => t("achievements.ruleBorder"), text: (a) => t("achievements.textBorder", { of: a.of, places: tList((a.in ?? []).map(placeName)) }) },
  { id: "continents", get name() { return t("achievements.nameContinents"); }, rule: () => t("achievements.ruleContinents"), text: (a) => t("achievements.textContinents", { of: a.of, places: tList((a.in ?? []).map(continentLabel)) }) },
  { id: "sea", get name() { return t("achievements.nameSea"); }, rule: () => t("achievements.ruleSea", { length: bigDistance(SEA_M) }), text: (a) => t("achievements.textSea", { of: a.of, length: bigDistance(a.v ?? 0) }) },
  { id: "long", get name() { return t("achievements.nameLong"); }, rule: () => t("achievements.ruleLong", { length: bigDistance(LONG_M) }), text: (a) => t("achievements.textLong", { of: a.of, length: bigDistance(a.v ?? 0) }) },
  { id: "pearls", get name() { return t("achievements.namePearls"); }, rule: () => t("achievements.rulePearls", { length: bigDistance(PEARLS_M) }), text: (a) => t("achievements.textPearls", { of: a.of, length: bigDistance(a.v ?? 0) }) },
  { id: "money", get name() { return t("achievements.nameMoney"); }, rule: () => t("achievements.ruleMoney", { amount: money(MONEY_USD) }), text: (a) => t("achievements.textMoney", { of: a.of, amount: money(a.v ?? 0) }) },
  { id: "bullet", get name() { return t("achievements.nameBullet"); }, rule: () => t("achievements.ruleBullet", { speed: speed(BULLET_KMH) }), text: (a) => t("achievements.textBullet", { of: a.of, speed: speed(a.v ?? 0) }) },
  { id: "circle", get name() { return t("achievements.nameCircle"); }, rule: () => t("achievements.ruleCircle", { n: CIRCLE_STOPS }), text: (a) => t("achievements.textCircle", { of: a.of, n: a.v ?? 0 }) },
  { id: "change", get name() { return t("achievements.nameChange"); }, rule: () => t("achievements.ruleChange", { trips: short(CHANGE_MIN_TRIPS) }), text: (a) => t("achievements.textChange", { n: decimals(a.v ?? 0, 2) }),
    now: () => { const v = shownDemandFigures.value?.transfersPerTrip; return v === undefined ? "" : t("achievements.nowChange", { n: decimals(v, 2) }); } },
  ...CITY_STEPS.map((c): First => ({ id: c.id, get name() { return c.name(); }, rule: () => t("achievements.ruleCity", { share: c.share }), text: (a) => t("achievements.textCity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) })),
  { id: "busCity", get name() { return t("achievements.nameBusCity"); }, rule: () => t("achievements.ruleBusCity", { share: BUS_SHARE }), text: (a) => t("achievements.textBusCity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "tramCity", get name() { return t("achievements.nameTramCity"); }, rule: () => t("achievements.ruleTramCity", { share: TRAM_SHARE }), text: (a) => t("achievements.textTramCity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "waterCity", get name() { return t("achievements.nameWaterCity"); }, rule: () => t("achievements.ruleWaterCity", { share: FERRY_SHARE }), text: (a) => t("achievements.textWaterCity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "intercity", get name() { return t("achievements.nameIntercity"); }, rule: () => t("achievements.ruleIntercity", { share: INTERCITY_SHARE }), text: (a) => t("achievements.textIntercity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "yacht", get name() { return t("achievements.nameYacht"); }, rule: () => t("achievements.ruleYacht", { amount: millions(YACHT_USD / 1e6) }), text: (a) => t("achievements.textYacht", { of: a.of, amount: money(a.v ?? 0) }) },
  { id: "sleeper", get name() { return t("achievements.nameSleeper"); }, rule: () => t("achievements.ruleSleeper", { hours: SLEEPER_S / 3600 }), text: (a) => t("achievements.textSleeper", { hours: decimals(a.v ?? 0, 1), of: a.of }) },
  { id: "moneyPit", get name() { return t("achievements.nameMoneyPit"); }, rule: () => t("achievements.ruleMoneyPit", { amount: money(LOSS_USD) }), text: (a) => t("achievements.textMoneyPit", { of: a.of, amount: money(a.v ?? 0) }) },
  { id: "scenic", get name() { return t("achievements.nameScenic"); }, rule: () => t("achievements.ruleScenic", { n: SCENIC }), text: (a) => t("achievements.textScenic", { of: a.of, n: decimals(a.v ?? 0, 1) }) },
  { id: "tourist", get name() { return t("achievements.nameTourist"); }, rule: () => t("achievements.ruleTourist", { n: TOURIST }), text: () => t("achievements.ruleTourist", { n: TOURIST }) },
  { id: "equator", get name() { return t("achievements.nameEquator"); }, rule: () => t("achievements.ruleEquator"), text: (a) => t("achievements.textEquator", { of: a.of }) },
  { id: "town", get name() { return t("achievements.nameTown"); }, rule: () => t("achievements.ruleTown", { trips: short(TOWN_TRIPS), share: TOWN_SHARE }), text: (a) => t("achievements.textCity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "oneSeat", get name() { return t("achievements.nameOneSeat"); }, rule: () => t("achievements.ruleOneSeat", { n: decimals(ONE_SEAT, 1), trips: short(ONE_SEAT_TRIPS) }), text: (a) => t("achievements.textChange", { n: decimals(a.v ?? 0, 2) }) },
  { id: "everything", get name() { return t("achievements.nameEverything"); }, rule: () => t("achievements.ruleEverything"), text: (a) => t("achievements.textEverything", { of: a.of }) },
  { id: "octuple", get name() { return t("achievements.nameOctuple"); }, rule: () => t("achievements.ruleOctuple", { n: OCTUPLE }), text: () => t("achievements.ruleOctuple", { n: OCTUPLE }) },
  { id: "cableCity", get name() { return t("achievements.nameCableCity"); }, rule: () => t("achievements.ruleCableCity", { share: MODE_SHARE.cable }), text: (a) => t("achievements.textCableCity", { share: pct(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "stairs", get name() { return t("achievements.nameStairs"); }, rule: () => t("achievements.ruleStairs", { n: STAIRS }), text: (a) => t("achievements.textStairs", { of: a.of, n: a.v ?? 0 }) },
  { id: "oneLine", get name() { return t("achievements.nameOneLine"); }, rule: () => t("achievements.ruleOneLine", { trips: short(ONE_LINE_TRIPS) }), text: (a) => t("achievements.textOneLine", { trips: short(a.v ?? 0), of: a.of }) },
  { id: "stationsWorld", get name() { return t("achievements.nameStationsWorld"); }, rule: () => t("achievements.ruleStationsWorld", { n: tNumber(STATIONS_WORLD) }), text: (a) => t("achievements.textStationsWorld", { n: tNumber(a.v ?? 0), of: cityShown(a.of) }) },
  { id: "grandCentral", get name() { return t("achievements.nameGrandCentral"); }, rule: () => t("achievements.ruleGrandCentral", { n: GRAND_CENTRAL }), text: (a) => t("achievements.textGrandCentral", { n: a.v ?? 0, of: a.of }) },
  // T-3520: hours played in this browser (game/hoursPlayed.ts); the figure is kept as hours
  { id: "trainsfan", get name() { return t("achievements.nameTrainsfan"); }, rule: () => t("achievements.ruleTrainsfan", { hours: TRAINSFAN_HOURS }), text: (a) => t("achievements.textTrainsfan", { hours: decimals(a.v ?? 0, 0) }),
    now: () => t("achievements.nowTrainsfan", { n: decimals(Math.min(playedSeconds.value / 3600, TRAINSFAN_HOURS), 1) }) },
  // T-3037: hidden until earned, so no rule to show
  ...CORRIDORS.map((c): First => ({ id: c.id, hidden: true, get name() { return corridorName[c.id](); }, text: (a) => t("achievements.textCorridor", { from: stationShown(a.of), to: stationShown(a.in?.[0]) }) })),
  { id: "europe", hidden: true, get name() { return t("achievements.nameEurope"); }, text: (a) => t("achievements.textShare", { share: shareText(a.v), place: continentLabel("Europe") }) }, // i18n-ignore: code id
  ...NATIONS.map((n): First => ({ id: `nation:${n.cc}`, hidden: true, get name() { return t("achievements.nameNation", { cc: n.cc, country: tCountry(n.cc) }); }, text: (a) => t("achievements.textShare", { share: shareText(a.v), place: tCountry(n.cc) }) })),
  // T-2200: named crossings, hidden until a running rail line crosses one
  ...CROSSINGS.map((c): First => ({ id: `crossing:${c.id}`, hidden: true, get name() { return t("achievements.nameCrossing", { id: c.id }); }, text: (a) => t("achievements.textCrossing", { of: a.of }) })),
];

/** "Monday, day 406, at 14:08" on the game clock. */
export function when(at: number): string {
  const m = Math.floor(at / 60), d = dayOf(m);
  return t("achievements.when", { weekday: WEEKDAY_LONG[weekdayOf(d)], day: d, time: clockTime(m) });
}

/** Rail lines with trains set at some level; a blueprint and a line with no trains never count. Buses and ferries
 * (`bus`, T-4708) are listed apart for steps that include them. */
function runningLines(w: WorldView, bus = false): { l: LineInput; st: LineStats }[] {
  const out: { l: LineInput; st: LineStats }[] = [];
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (st && !!st.bus === bus && st.status === "running" && (l.tph.high > 0 || l.tph.medium > 0 || l.tph.low > 0)) out.push({ l, st });
  }
  return out;
}

/** What the figures read of the world: the stations and the running lines. The same object while
 * neither changes (clockClient.ts keeps a station's, line's and line's stats' objects while their rows
 * stay), so an edit to track alone leaves the figures as they were (T-2403). */
interface AchWorld { w: WorldView; stations: readonly StationInput[]; readonly byId: Map<string, StationInput>; running: { l: LineInput; st: LineStats }[]; buses: { l: LineInput; st: LineStats }[] }
let lastAch: AchWorld | null = null;
const achWorld = computed<AchWorld | null>(() => {
  const w = world.value;
  if (!w) return (lastAch = null);
  const running = runningLines(w), buses = runningLines(w, true), was = lastAch;
  const same = (a: typeof running, b: typeof running) => a.length === b.length && a.every((x, i) => x.l === b[i].l && x.st === b[i].st);
  if (was && was.stations === w.save.stations && same(was.running, running) && same(was.buses, buses)) return was;
  return (lastAch = { w, stations: w.save.stations, get byId() { return stationsById(w); }, running, buses });
});

/** T-4150 stage 2: what one running line gives the network's figures, kept while neither it nor its stations change */
type NetPart = { zones: CityId[]; countries: string[]; continents: string[]; top: number; circle: number; scenic: number; equator: boolean; crossings: CrossingId[] };
const netParts = new PerLine<NetPart>();
function netPartOf(l: LineInput, st: LineStats, byId: Map<string, StationInput>, edgeById: ReadonlyMap<number, TrackEdge>, nodes: WorldView["nodes"], had: Record<string, Achieved> | undefined): NetPart {
  const zones = new Set<CityId>(), countries = new Set<string>(), continents = new Set<string>();
  let start: StationInput | undefined, end: StationInput | undefined;
  for (const id of l.stops) {
    const s = byId.get(id);
    if (!s?.built) continue;
    start ??= s;
    end = s;
    const z = stationZone(s);
    if (!z) continue;
    zones.add(z);
    const cc = cityById(z)?.country;
    if (!cc) continue;
    countries.add(cc);
    const c = continentOf(cc, s.lng, s.lat);
    if (c) continents.add(c);
  }
  // T-3128: a whole circle only: no turnaround partway (a stem or a loop-back) and no stop visited twice
  const stops = l.stops.length - 1;
  const circle = st.loop === "circle" && !st.bus && !st.reversals?.length && new Set(l.stops).size === stops ? stops : 0;
  const direct = !had?.scenic && !st.loop && start && end && start !== end ? metresBetween(start.lng, start.lat, end.lng, end.lat) : 0;
  let north = false, south = false;
  const crossesEquator = (step: number) => {
    const edge = edgeById.get(step >> 1);
    if (!edge) return false;
    const a = nodes.get(edge.a)?.lat ?? 0, b = nodes.get(edge.b)?.lat ?? 0;
    north ||= a > 0 || b > 0;
    south ||= a < 0 || b < 0;
    return north && south;
  };
  return {
    zones: [...zones], countries: [...countries], continents: [...continents],
    scenic: direct >= SCENIC_MIN_M ? st.km * 1000 / direct : 0,
    equator: !had?.equator && (st.path.some(crossesEquator) || !!st.back?.some(crossesEquator)),
    top: Math.max(0, ...st.stretches.map((x) => x.reached)), circle,
    crossings: crossingsOnPath(st.path, edgeById, nodes),
  };
}
function netFigures(w: AchWorld, zl: number) {
  netParts.start(w.w, [zl, gameStamp.peek()]);
  const had = moneyState.peek()?.achievements;
  const served = new Set<CityId>();
  const firsts = new Map<FirstId, Detail>();
  let sea: Detail | null = null, long: Detail | null = null, bullet: Detail | null = null, circle: Detail | null = null;
  for (const { l, st } of w.running) {
    const p = netParts.get(l.id, () => netPartOf(l, st, w.byId, edgesById(w.w), w.w.nodes, had));
    for (const z of p.zones) served.add(z);
    if (!had?.scenic && p.scenic >= SCENIC && p.scenic > (firsts.get("scenic")?.v ?? 0)) firsts.set("scenic", { of: l.name, v: p.scenic });
    if (!had?.equator && p.equator && !firsts.has("equator")) firsts.set("equator", { of: l.name });
    if (p.countries.length > 1 && !firsts.has("border")) firsts.set("border", { of: l.name, in: [...p.countries] });
    if (p.continents.length > 1 && !firsts.has("continents")) firsts.set("continents", { of: l.name, in: [...p.continents] });
    for (const c of p.crossings) if (!firsts.has(`crossing:${c}`)) firsts.set(`crossing:${c}`, { of: l.name });
    if (st.waterM >= SEA_M && (!sea || st.waterM > sea.v!)) sea = { of: l.name, v: st.waterM };
    const m = st.km * 1000;
    if (m >= LONG_M && (!long || m > long.v!)) long = { of: l.name, v: m };
    if (p.top >= BULLET_KMH && (!bullet || p.top > bullet.v!)) bullet = { of: l.name, v: p.top };
    if (p.circle >= CIRCLE_STOPS && (!circle || p.circle > circle.v!)) circle = { of: l.name, v: p.circle };
  }
  netParts.end();
  if (sea) firsts.set("sea", sea);
  if (long) firsts.set("long", long);
  if (bullet) firsts.set("bullet", bullet);
  if (circle) firsts.set("circle", circle);
  return { zones: [...served], firsts, running: w.running.length + w.buses.length };
}

/** The figures that come from the network alone. */
export const networkFigures = computed(() => {
  const w = achWorld.value;
  const zl = zonesLoaded.value; // boundaries arriving re-place the stations
  if (!w) return null;
  const out = netFigures(w, zl);
  if (checkPatches() && !sameBuilt(out, freshly(() => netFigures(w, zl)))) console.error("T-4150 check: the network's achievement figures kept per line differ from a whole build");
  return out;
});

/** T-4150 stage 2: a running line's built stops as the corridors read them: each with the corridors whose start (bit k
 * of `from`, CORRIDORS[k]) or end it is in, kept while neither the line nor its stations change */
type CorridorStop = { id: string; name: string; from: number; to: number };
const corridorParts = new PerLine<{ ids: string[]; ends: CorridorStop[]; from: number; to: number }>();
let corridorZl = NaN;
function corridorPartOf(l: LineInput, byId: Map<string, StationInput>) {
  const ids: string[] = [], ends: CorridorStop[] = [];
  for (const id of l.stops) {
    const s = byId.get(id);
    if (!s?.built) continue;
    ids.push(id);
    const zone = stationZone(s);
    const at: Where = { zone, cc: zone ? cityById(zone)?.country : undefined, lng: s.lng, lat: s.lat };
    let from = 0, to = 0;
    CORRIDORS.forEach((c, k) => { if (c.from(at)) from |= 1 << k; if (c.to(at)) to |= 1 << k; });
    if (from || to) ends.push({ id, name: s.name || (zone ? cityById(zone).name : ""), from, to });
  }
  // (T-4284: the corridors it has a start or an end of)
  let from = 0, to = 0;
  for (const e of ends) { from |= e.from; to |= e.to; }
  return { ids, ends, from, to };
}
function corridorsMet(w: AchWorld, zl: number, cx: Complexes) {
  corridorParts.begin(w.w, zl === corridorZl);
  corridorZl = zl;
  // stations joined where they share a station or a complex: by complex number (a station of none by an own number after them)
  const own = new Map<string, number>();
  const keyOf = (id: string) => { const c = cx.of.get(id); return c !== undefined ? c : (own.get(id) ?? own.set(id, -1 - own.size).get(id)!); };
  const parts = w.running.map(({ l }) => corridorParts.get(l.id, () => corridorPartOf(l, w.byId)));
  corridorParts.end();
  const out = new Map<FirstId, Detail>();
  // T-4284: only a corridor with a built station at each end on some line can be met; with none such, no network is joined
  let from = 0, to = 0;
  for (const p of parts) { from |= p.from; to |= p.to; }
  const live = from & to;
  if (!live) return { firsts: out };
  // (a complex's number is a node number, T-4300: kept in a map)
  const up = new Map<number, number>();
  const find = (k: number): number => { let r = k; while (up.get(r) !== r) r = up.get(r)!; while (up.get(k) !== r) { const nx = up.get(k)!; up.set(k, r); k = nx; } return r; };
  for (const p of parts) {
    let first: number | undefined;
    for (const id of p.ids) {
      const k = keyOf(id);
      if (!up.has(k)) up.set(k, k);
      if (first === undefined) first = k; else { const a = find(k), b = find(first); if (a !== b) up.set(a, b); }
    }
  }
  const ends = new Map<number, { from?: string; to?: string }>();
  CORRIDORS.forEach((c, k) => {
    ends.clear();
    const bit = 1 << k;
    if (!(live & bit)) return;
    for (const p of parts) for (const s of p.ends) {
      if (!((s.from | s.to) & bit)) continue;
      const root = find(keyOf(s.id)), e = ends.get(root) ?? {};
      if (!e.from && s.from & bit) e.from = s.name;
      if (!e.to && s.to & bit) e.to = s.name;
      ends.set(root, e);
      if (e.from && e.to) { out.set(c.id, { of: e.from, in: [e.to] }); return; }
    }
  });
  return { firsts: out };
}

/** T-3037: the corridors with service. Lines are joined where they share a station or a complex (the
 * places a rider changes at); a corridor is met when one such network holds a built station at each end.
 * Worked out when the running lines or the stations change, not with the clock. */
export const corridorFigures = computed(() => {
  const w = achWorld.value;
  const zl = zonesLoaded.value;
  const cx = complexes.value;
  if (!w) return null;
  const out = corridorsMet(w, zl, cx);
  if (checkPatches() && !sameBuilt(out, freshly(() => corridorsMet(w, zl, cx)))) console.error("T-4150 check: the corridors kept per line differ from a whole build");
  return out;
});

/** The longest a rider is sure to stay on one of the line's trains, s, among riders at least
 * `SLEEPER_RIDERS` a day: of the riders on stretch b, all but those who boarded at the stops since
 * stop a were already aboard leaving a (the line's loads and boardings say no more of who rides how far). */
function longestRide(l: LineInput, st: LineStats, loads: Float32Array[], board: Float32Array[] | undefined): number {
  const n = l.stops.length, t0 = st.fromStartS;
  if (!board || n < 2 || t0.length !== n || t0[n - 1] < SLEEPER_S) return 0;
  if (board.some((p) => p.length !== n + (st.backRun?.length ?? n)) || board.length !== loads.length) return 0;
  const T = t0[n - 1];
  let best = 0;
  for (let r = 0; r < 2; r++) {
    const count = r === 0 ? n : st.backRun?.length ?? n;
    const times = r === 0 ? t0 : Array.from({ length: count }, (_, m) => {
      const k = run0Stop(l.stops, st.backRun, m);
      return k < 0 ? NaN : T - t0[k];
    });
    // boardings up to each stop of this run, per period
    const upTo = board.map((p) => { const s = new Float64Array(count); let a = 0; for (let k = 0; k < count; k++) s[k] = a += p[r * n + k]; return s; });
    for (let a = 0; a < count - 1; a++) {
      for (let b = a; b < count - 1; b++) {
        const dur = times[b + 1] - times[a];
        if (!(dur >= SLEEPER_S && dur > best)) continue;
        let sure = 0;
        for (let p = 0; p < loads.length; p++) sure += Math.max(0, loads[p][stretchIndex(n, r, b)] - (upTo[p][b] - upTo[p][a]));
        if (sure >= SLEEPER_RIDERS) best = dur;
      }
    }
  }
  return best;
}

/** Each place's trips to and from other places and those by rail, over the corridors touching any of
 * `places`, kept for the last corridors and places (a demand result's, T-2403). */
let corridorMemo: { corr: Corridors; key: string; sums: Map<number, { all: number; rail: number }> } | null = null;
function corridorSums(corr: Corridors, places: ReadonlyMap<number, CityId>): Map<number, { all: number; rail: number }> {
  const key = [...places.keys()].sort((a, b) => a - b).join(",");
  if (corridorMemo?.corr === corr && corridorMemo.key === key) return corridorMemo.sums;
  // T-2136: all trips from the market's book, rail from the rows with rail (summed in another order than the
  // rows', so equal to theirs within rounding); no rows asked, which on a big save would be millions
  const sums = new Map<number, { all: number; rail: number }>();
  const b = corr.book.totals;
  for (const p of places.keys()) if (3 * p + 1 < b.length) sums.set(p, { all: b[3 * p] * corr.longerScale + b[3 * p + 1] * corr.commuteScale, rail: 0 });
  for (let k = 0; k < corr.railAt.length; k++) {
    const from = corr.railFrom[k], to = corr.railTo[k], r = corr.longerRail[k] + corr.commuteRail[k];
    if (from === to) continue;
    for (const p of [from, to]) { const e = sums.get(p); if (e) e.rail += r; }
  }
  corridorMemo = { corr, key, sums };
  return sums;
}

/** The average day once trips are calculated for the network as it stands, null while they are being calculated or wait
 * for a paused game to run: every figure from trips, riders or money that can earn a step is read through it. */
const finalDay = computed(() => figuresCurrent.value ? settledDemand.value : null);
/** Whether the world has come since the last game was loaded (the last game's stands until then). */
export const worldSinceLoad = signal(false);
let worldAtLoad: unknown = null;
effect(() => { void gameStamp.value; worldAtLoad = world.peek(); worldSinceLoad.value = false; });
effect(() => { const w = world.value; if (w && w !== worldAtLoad) worldSinceLoad.value = true; });

/** Only whole finals count, including coarse zones (T-4117). */
export const demandFigures = signal<ReturnType<typeof demandFiguresOf> | null>(null);
/** Rings and the Transfers hover keep their figures during an edit. Awards always read demandFigures. */
export const shownDemandFigures = signal<typeof demandFigures.value>(null);
type TrackCheck = (w: WorldView, running: ReadonlyMap<string, TransitMode>) => boolean;
const drawn = signal<{ game: number; version: number; check: TrackCheck } | null>(null);
export function setTrackCheck(check: TrackCheck, version: number) {
  if (!canEarn.peek() || moneyState.peek()?.achievements?.octuple) return;
  drawn.value = { game: gameStamp.peek(), version, check };
}

const canEarn = computed(() => {
  const m = moneyState.value;
  return !!m && m.mode !== "sandbox";
});
// A rename, recolour or blueprint replaces the world without replacing its final trip result.
const result = computed(() => {
  const day = canEarn.value && worldSinceLoad.value ? finalDay.value : null;
  if (!day?.view) return null;
  const w = world.peek(), had = moneyState.peek()?.achievements;
  if (!w) return null;
  return { day, game: gameStamp.value, version: w.version, tracks: !had?.octuple && w.edges.length > 0, tourist: !had?.tourist };
});
const drawnForResult = computed(() => {
  const r = result.value;
  if (!r?.tracks) return null;
  const net = drawn.value;
  return net && net.game === r.game && net.version >= r.version ? net.check : null;
});
let last: { day: WeakRef<DayDemand>; tracks: boolean; tourist: boolean } | null = null;
effect(() => { gameStamp.value; last = null; shownDemandFigures.value = null; });
effect(() => {
  const r = result.value;
  if (!r) {
    laterTask("demandFigures", null);
    demandFigures.value = null;
    return;
  }
  const check = drawnForResult.value;
  const points = r.tourist ? attractionPoints.value : null;
  // A held result can become current again. Only a missing input arriving warrants another pass.
  if (last?.day.deref() === r.day && (last.tracks || !check) && (last.tourist || !points?.n)) {
    demandFigures.value = shownDemandFigures.peek();
    return;
  }
  demandFigures.value = null;
  laterTask("demandFigures", () => {
    const w = achWorld.peek(), net = networkFigures.peek();
    if (!w || !net) return;
    const had = moneyState.peek()?.achievements;
    const needs = (id: FirstId) => !had?.[id];
    const cx = complexes.peek();
    const build = () => demandFiguresOf(w, r.day, r.day.view!, cx, net.zones, needs, check);
    const out = build();
    if (checkPatches() && !sameBuilt(out, freshly(build))) console.error("T-4150 check: the demand achievement figures differ from a whole build");
    last = { day: new WeakRef(r.day), tracks: !!check || !needs("octuple"), tourist: !!points?.n || !needs("tourist") };
    shownDemandFigures.value = demandFigures.value = out;
  });
});
/** T-4708: the kinds of line that have a city step, and the share (%) of the city's trips a day each needs */
const MODE_SHARE = { bus: BUS_SHARE, tram: TRAM_SHARE, ferry: FERRY_SHARE, cable: 6 };
type Mode = keyof typeof MODE_SHARE;
const MODE_ID: Record<Mode, FirstId> = { bus: "busCity", tram: "tramCity", ferry: "waterCity", cable: "cableCity" };
const MODES = Object.keys(MODE_SHARE) as Mode[];
/** T-4708: boardings a day at each city's stops, by the kind of line they are on (a trip that changes lines boards twice,
 * the demand figures keep no riders per kind of line). A bus or ferry line's stops are its `bus.stops`, a tram's its stations. */
function boardingsByMode(w: AchWorld, v: DemandView, running: ReadonlyMap<string, TransitMode>, wanted: Mode[]) {
  const out = new Map<CityId, Record<Mode, number>>();
  const add = (z: CityId | null, m: Mode, n: number) => {
    if (!z || !(n > 0)) return;
    let e = out.get(z);
    if (!e) out.set(z, (e = { bus: 0, tram: 0, ferry: 0, cable: 0 }));
    e[m] += n;
  };
  for (const { l, st } of [...w.buses, ...w.running]) {
    const m = running.get(l.id) as Mode;
    if (!wanted.includes(m)) continue;
    const board = v.lines.get(l.id)?.boardings;
    if (!board) continue;
    if (st.bus) {
      if (board.length === st.bus.stops.length) st.bus.stops.forEach((s, k) => add(placeAt(s.lng, s.lat), m, board[k]));
    } else {
      const stops = runsOf(l.stops, st);
      if (board.length === stops.length) stops.forEach((id, k) => { const s = w.byId.get(id); if (s?.built) add(stationZone(s), m, board[k]); });
    }
  }
  return out;
}
function demandFiguresOf(w: AchWorld, d: DayDemand, v: DemandView, cx: Complexes, served: CityId[],
  needs: (id: FirstId) => boolean, checkTracks: TrackCheck | null) {
  const run = w.running;
  const firsts = new Map<FirstId, Detail>();
  // The four progress rings show today's figures even after a tier has been earned.
  const built = [...activeBuiltOf(w.w).keys()];
  const zones = zoneViews(d);
  const views = built.map((id) => zones.get(id)).filter((x) => x?.final);
  const trips = sumModes(views)?.rides.train ?? 0;
  const cities = served.filter((id) => { const z = zones.get(id); return z?.final && z.railTripsPerDay >= CITY_MIN_RIDES; }).length;
  const countTransfers = needs("change") || needs("oneSeat");
  const groups = new Map<number | string, { total: number; top: number; name: string }>();
  let transfers = 0;
  for (const [id, sd] of v.stations) {
    // Roadside bus stops have transfers but cannot win Busiest station.
    if (countTransfers) transfers += sd.transfers ?? 0;
    const s = w.byId.get(id);
    if (!s) continue;
    const key = cx.of.get(id) ?? id;
    const group = groups.get(key);
    if (!group) groups.set(key, { total: sd.boardings, top: sd.boardings, name: complexTitle(s) });
    else {
      group.total += sd.boardings;
      if (sd.boardings > group.top) { group.top = sd.boardings; group.name = complexTitle(s); }
    }
  }
  let station: Detail | null = null;
  for (const { total, name } of groups.values()) {
    if (!station || total > station.v!) station = { of: name || undefined, v: total };
  }
  let line: Detail | null = null, sleeper: Detail | null = null;
  let covered = true;
  const checkSleeper = needs("sleeper");
  for (const { l, st } of [...run, ...w.buses]) {
    const dm = v.lines.get(l.id);
    if (!dm || !lineFiguresIn(v, l.id, st.bus?.stops.length ?? l.stops.length, st.backRun?.length)) { covered = false; continue; }
    if (st.bus) continue;
    if (!line || dm.ridersPerDay > line.v!) line = { of: l.name, v: dm.ridersPerDay };
    if (!checkSleeper) continue;
    const s = longestRide(l, st, dm.loads, dm.board);
    if (s >= SLEEPER_S && (!sleeper || s / 3600 > sleeper.v!)) sleeper = { of: l.name, v: s / 3600 };
  }
  if (sleeper) firsts.set("sleeper", sleeper);
  const transfersPerTrip = countTransfers && v.railTripsPerDay > 0 ? transfers / v.railTripsPerDay : undefined;
  if (transfersPerTrip !== undefined) {
    if (needs("change") && v.railTripsPerDay >= CHANGE_MIN_TRIPS && transfersPerTrip >= CHANGES_PER_TRIP) firsts.set("change", { v: transfersPerTrip });
    if (needs("oneSeat") && v.railTripsPerDay >= ONE_SEAT_TRIPS && transfersPerTrip < ONE_SEAT) firsts.set("oneSeat", { v: transfersPerTrip });
  }
  if (needs("oneLine") && run.length + w.buses.length === 1 && trips >= ONE_LINE_TRIPS) {
    firsts.set("oneLine", { of: (run[0] ?? w.buses[0]).l.name, v: trips });
  }
  const placesWanted = {
    tourist: needs("tourist") && attractionPoints.peek().n > 0, stationsWorld: needs("stationsWorld"),
    stairs: needs("stairs"), grandCentral: needs("grandCentral"), everything: needs("everything"),
  };
  const modesWanted = MODES.filter(m => needs(MODE_ID[m]));
  const checkAcross = checkTracks && needs("octuple");
  const byLine = placesWanted.tourist || placesWanted.stationsWorld || placesWanted.grandCentral || placesWanted.everything;
  const running = new Map<string, TransitMode>();
  if (byLine || checkAcross || modesWanted.length) {
    for (const { l, st } of [...run, ...w.buses]) running.set(l.id, modeOf(st));
  }
  if (byLine || placesWanted.stairs) {
    const p = placeFeats(w.stations, byLine ? linesAtMap(w.w) : new Map(), running, cx.of, stationZone, placesWanted);
    if (p.region && p.count >= STATIONS_WORLD) firsts.set("stationsWorld", { of: cityById(p.region)?.name, v: p.count });
    if (p.levels && p.levels.levels.size >= STAIRS) firsts.set("stairs", { of: p.levels.name, v: p.levels.levels.size });
    if (p.lines && p.lines.lines.size >= GRAND_CENTRAL) firsts.set("grandCentral", { of: p.lines.name, v: p.lines.lines.size });
    if (p.modes?.modes.size === 5) firsts.set("everything", { of: p.modes.name });
    if (placesWanted.tourist && attractionsNear(p.served, attractionPoints.peek(), TOURIST) >= TOURIST) firsts.set("tourist", { v: TOURIST });
  }
  if (checkAcross && checkTracks(w.w, running)) firsts.set("octuple", { v: OCTUPLE });
  const citySteps = CITY_STEPS.filter(c => needs(c.id));
  const town = needs("town"), intercity = needs("intercity"), europe = needs("europe");
  const nations = NATIONS.filter(n => needs(`nation:${n.cc}`));
  const modes = modesWanted.length ? boardingsByMode(w, v, running, modesWanted) : null;
  const places = new Map<number, CityId>(), railIn = new Map<string, number>();
  let railEurope = 0;
  const best = (id: FirstId, name: string | undefined, share: number) => {
    if (share > (firsts.get(id)?.v ?? 0)) firsts.set(id, { of: name, v: share });
  };
  for (const id of built) {
    const c = cityById(id);
    if (!c) continue;
    if (intercity) places.set(c.place, id);
    const cv = zones.get(id);
    if (!cv?.final) continue;
    for (const step of citySteps) if (cv.split.train >= step.share) best(step.id, c.name, cv.split.train);
    if (town && cv.tripsPerDay < TOWN_TRIPS && cv.split.train >= TOWN_SHARE) best("town", c.name, cv.split.train);
    const b = modes?.get(id);
    if (b && cv.tripsPerDay > 0) {
      for (const m of modesWanted) {
        const share = (100 * b[m]) / cv.tripsPerDay;
        if (share >= MODE_SHARE[m]) best(MODE_ID[m], c.name, share);
      }
    }
    if (!c.country) continue;
    if (nations.length) railIn.set(c.country, (railIn.get(c.country) ?? 0) + cv.railTripsPerDay);
    if (europe && continentOf(c.country, c.center[0], c.center[1]) === "Europe") railEurope += cv.railTripsPerDay;
  }
  const corr = d.intercity?.corridors;
  if (corr && places.size) {
    for (const [p, e] of corridorSums(corr, places)) {
      if (e.all < INTERCITY_MIN_TRIPS) continue;
      const share = 100 * e.rail / e.all;
      if (share >= INTERCITY_SHARE) best("intercity", cityById(places.get(p)!)?.name, share);
    }
  }
  const shareOf = (rail: number, people: number) => (100 * rail) / (RIDES_PER_PERSON * people);
  if (europe && shareOf(railEurope, EUROPE_PEOPLE) >= EUROPE_SHARE) firsts.set("europe", { v: shareOf(railEurope, EUROPE_PEOPLE) });
  for (const n of nations) {
    const share = shareOf(railIn.get(n.cc) ?? 0, n.people);
    if (share >= n.share) firsts.set(`nation:${n.cc}`, { v: share });
  }
  return { trips, cities, station, line, firsts, covered, transfersPerTrip };
}

const allProfitsEarned = computed(() => {
  const had = moneyState.value?.achievements;
  return !!(had?.moneyPit && had.money && had.pearls && had.yacht);
});
/** What the profits of one final result change with: the game hour and the clock worker's inputs (fares, prices). */
const profitKey = computed(() => {
  const m = moneyState.value, hour = m?.hours.at(-1)?.hour;
  if (!m || !canEarn.value || hour === undefined || allProfitsEarned.value) return null;
  return `${hour}|${m.inputs}`;
});
/** Profits over the past 24 hours (the Lines tab's Money figure): the best rail line's, the best ferry line's, and the
 * longest rail line (m) of at least PEARLS_M in profit. Asked of the clock worker with each final result and as each game
 * hour turns, once the worker's fares are made from that result; null while trips are calculated and until the first
 * answer. `day` and `key`: what the answer was for. */
export const profitFigures = signal<{ day: DayDemand; key: string; worst: Detail | null; best: Detail | null; ferry: Detail | null; pearl: Detail | null } | null>(null);
effect(() => { gameStamp.value; profitFigures.value = null; });
let profitAsks = 0;
effect(() => {
  const day = finalDay.value, key = profitKey.value, paid = moneyCaughtUp.value, ask = ++profitAsks;
  if (!day || key === null) { profitFigures.value = null; return; }
  const had = profitFigures.peek();
  if (!paid || (had?.day === day && had.key === key)) return;
  void queryClock({ what: "pastFares" }).then((d) => {
    const w = world.peek();
    if (!d || !w || ask !== profitAsks) return;
    const fares = new Map<string, number>();
    for (let i = 0; i + 1 < d.length; i += 2) fares.set(String(d[i]), d[i + 1] * 1e6);
    const weekday = incomeByDay.peek()[0];
    const m = moneyState.peek(), today = m?.ledger.at(-1)?.day, earned = m?.achievements;
    let best: Detail | null = null, pearl: Detail | null = null, ferry: Detail | null = null, worst: Detail | null = null;
    const lines = achWorld.peek();
    if (!lines) return;
    for (const { l, st } of [...lines.buses, ...lines.running]) {
      if (earned?.moneyPit && (st.bus ? !st.bus.ferry || earned.yacht : earned.money && earned.pearls)) continue;
      const f = fares.get(l.id);
      if (f === undefined) continue;
      const net = f - lineRunningADay(l) - upkeepToday(l, st, aDay(weekday?.lines.get(l.id)?.use));
      const first = earned?.moneyPit ? undefined : m?.lineDays[l.id]?.[0];
      if (first !== undefined && today !== undefined && first <= today - 2 && (!worst || net < worst.v!)) worst = { of: l.name, v: net };
      if (st.bus) {
        if (!earned?.yacht && st.bus.ferry && (!ferry || net > ferry.v!)) ferry = { of: l.name, v: net };
        continue;
      }
      if (!earned?.money && (!best || net > best.v!)) best = { of: l.name, v: net };
      const long = st.km * 1000;
      if (!earned?.pearls && net > 0 && long >= PEARLS_M && (!pearl || long > pearl.v!)) pearl = { of: l.name, v: long };
    }
    profitFigures.value = { day, key, best, ferry, pearl, worst };
  });
});

/** Every step met now, by key, with what met it, and whether every figure is in for a quiet working-out. */
export const metNow = computed(() => {
  const nf = networkFigures.value, df = demandFigures.value, pf = profitFigures.value, cf = corridorFigures.value;
  const out: Record<string, Detail> = {};
  if (!nf) return { met: out, ready: false };
  const tier = (id: TieredId, v: number | undefined, d: Detail) => {
    for (const t of TIERED.find((x) => x.id === id)!.tiers) if (v !== undefined && v >= t) out[tierKey(id, t)] = d;
  };
  for (const [k, d] of nf.firsts) out[k] = d;
  if (cf) for (const [k, d] of cf.firsts) out[k] = d;
  if (df) {
    tier("cities", df.cities, { v: df.cities });
    tier("trips", df.trips, { v: df.trips });
    if (df.station) tier("station", df.station.v, df.station);
    if (df.line) tier("line", df.line.v, df.line);
    for (const [k, d] of df.firsts) out[k] = d;
  }
  if (pf?.best && pf.best.v! >= MONEY_USD) out.money = pf.best;
  if (pf?.worst && pf.worst.v! <= -LOSS_USD) out.moneyPit = { of: pf.worst.of, v: -pf.worst.v! };
  if (pf?.pearl) out.pearls = pf.pearl;
  if (pf?.ferry && pf.ferry.v! >= YACHT_USD) out.yacht = pf.ferry;
  if (trainsfanReached.value) out.trainsfan = { v: TRAINSFAN_HOURS };
  const ready = worldSinceLoad.value && !demandUpdating.value && (nf.running === 0 || !!df?.covered)
    && (!!pf || allProfitsEarned.value);
  return { met: out, ready };
});

/** How many steps there are, and how many this game has earned. */
export const STEP_KEYS = new Set([...TIERED.flatMap((t) => t.tiers.map((x) => tierKey(t.id, x))), ...FIRSTS.map((f) => f.id)]);
const HIDDEN_KEYS = new Set<string>(FIRSTS.filter((f) => f.hidden).map((f) => f.id));
/** The steps listed: the hidden ones count only once earned. */
export const STEPS = computed(() => STEP_KEYS.size - HIDDEN_KEYS.size + Object.keys(moneyState.value?.achievements ?? {}).filter((k) => HIDDEN_KEYS.has(k)).length);
export const earned = computed(() => Object.keys(moneyState.value?.achievements ?? {}).filter((k) => STEP_KEYS.has(k)).length);

type StepShower = (keys: string[], got: Record<string, Achieved>) => void;
let showSteps: StepShower | undefined;
export function setStepShower(show: StepShower) { showSteps = show; }

// The worker can confirm an opening step after play has begun. Decide whether to show it when posted.
const pending = new Map<string, boolean>();
let opened = false;
effect(() => { void gameStamp.value; pending.clear(); opened = false; });
effect(() => {
  const m = moneyState.value, game = gameStamp.value;
  if (!m || m.game !== game || m.mode === "sandbox" || !worldSinceLoad.value) return;
  const { met, ready } = metNow.value;
  const had = m.achievements;
  if (had && pending.size) {
    const fresh: string[] = [];
    for (const [key, notify] of pending) if (key in had) {
      if (notify) fresh.push(key);
      pending.delete(key);
    }
    if (fresh.length) showSteps?.(fresh, had);
  }
  if (!had && !ready) return;
  const got: Record<string, Detail> = {};
  for (const [k, d] of Object.entries(met)) if (!had?.[k] && !pending.has(k)) {
    got[k] = d;
    pending.set(k, opened);
  }
  // Even an empty first result initializes the list in an older save.
  if (Object.keys(got).length || (!had && !opened)) postAchievements(got);
  if (ready) opened = true;
});
