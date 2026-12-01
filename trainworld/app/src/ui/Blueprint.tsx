import { useEffect, useMemo, useState } from "preact/hooks";
import { lowerWord, t, tNumber, tSeries, type MessageKey } from "../i18n";
import { inkOn, levelColour } from "../game/palette";
import type { Level, TrackEdge } from "../game/types";
import { distUnit, distance, levelLabel, levelName, millions, money, moneyCash, perDistance, speed, unitShort, upkeepText } from "../game/format";
import { edgeUpkeep, nodeUpkeepOf } from "../game/regionMoney";
import { bpPicked, clearBpPicked, dropPicked, addTrackPicked, addTrackPieces, enableAll, limitPieces, oneWayPicked, oneWayPieces, reversePicked, kindPicked, levelPicked, offTotals, pickedState, pickedTrack, pickedTracks, oneWayTracks, reverseTracks, tracksOneWay, removePicked, switchPicked, tracksPicked, setTracks, autoTracks } from "../game/blueprintPick";
import { TrackPicture, useAddTrack } from "./TrackPicture";
import { canRebuild, type RebuildKind, rebuildKind, rebuildLevel, rebuildPicked, rebuildQuote, rebuildTip, rebuildTracks } from "../game/rebuild";
import { busUpkeepDay, liveMoney, moneyState } from "../game/money";
import { tool } from "../game/ui";
import { modeShown } from "../game/modes";
import type { BlueprintItem } from "../game/types";
import { constructBlueprints } from "../game/lineActions";
import { edit, say, world } from "../game/world";
import { setOneWays } from "../game/oneWay";
import { purposeLines, purposeTracks, setTrackPurpose, sharedPurpose } from "../game/trackPurpose";
import { mapBearing } from "../map/live";
import { tipGrid } from "./tip";
import { heldPlatformVersion, useBlueprintPieces, useBlueprintQuote, useMovePlanGroups, type MovePlanGroupInfo } from "../game/quotes";
import { blueprintParts, bpHover, switchRow, type BpPart } from "../game/blueprintStretches";
import { locateNodes } from "./locate";
import { copying } from "../game/clips";
import { savesOpen } from "./SavesPanel";
import { redo, undo } from "../game/fareUndo";
import { Icon, LevelButtons, Stepper, TrackCountButtons } from "./widgets";
import { usePieceLimit } from "./inspector/PieceLimit";
import { withShown } from "../game/pieceAhead";
import { SWITCH_PICK_KEY } from "./toolKeys";
import { TERRAIN_NAMES, TERRAIN_SURCHARGES, WATER_SURCHARGE } from "../game/terrain";
import { kindLevelMult, stationLevelPart, TRACK_SPECS } from "../game/trackKinds";
import { BASE_M_PER_KM, HSR_TRACK_COST, SINGLE_STATION_COST, SINGLE_TRACK_COST, STATION_FIXED_M, WATER_COST } from "./trackPrice";

// 6 T-1270's terrain, 7 T-1929's roads crossed at ground level, 8 and 9 T-1281's, 10 and 11 T-1464's
// bus routes and buses
const KINDS: MessageKey[] = ["blueprint.kindTrack", "blueprint.kindStations", "blueprint.kindJunctions", "blueprint.kindFlyovers", "blueprint.kindFlatCrossings", "blueprint.kindTrains", "blueprint.kindTerrain", "blueprint.kindRoadCrossings", "blueprint.kindStationUpgrades", "blueprint.kindPassages", "blueprint.kindBusRoutes", "blueprint.kindBuses"];
/** a quote row's track count for high-speed track (sim `HSR_ROW`, T-817) */
const HSR_ROW = 3;
/** a single-track row of high-speed, tram or street tram is that kind's row plus this (sim `SINGLE_ROW_OFFSET`, T-3352) */
const SINGLE_ROW_OFFSET = 3;
/** and for tram track (sim `TRAM_ROW`, T-2926), priced by the tram table */
const TRAM_ROW = 4;
/** and for street tram track (sim `STREET_TRAM_ROW`, T-2927) */
const STREET_TRAM_ROW = 5;
/** and for a busway (sim `BUSWAY_ROW`, T-3378), always double */
const BUSWAY_ROW = 9;
/** the quote row of tram cars (sim `blueprint_cost_items`; 14 is a ferry route) */
const TRAM_CARS = 15;
/** T-3907: and of bus routes' BRT, road metres; T-3378: and of BRT stations, a count; T-4864: pending built moves */
const BRT = 16, BRT_STATIONS = 17, TRACK_MOVES = 18;

const NOUN = ["track", "station", "junction", "flyover", "flatCrossing", "car", "ground", "roadCrossing", "stationUpgrade", "passage", "route", "bus", "port", "boat", "ferryRoute", "tram car"]; // i18n-ignore: noun id
/** "3 stations", "2 new cars": a counted noun by its id, the plural chosen in the message */
const counted = (noun: string, count: number) => t("blueprint.count", { noun, count });
const levelWords = (r: BlueprintItem) => `${lowerWord(levelName(r.level))} (${levelLabel(r.level)})`;

/** T-1839: a quote row as it reads in the list, "3.7 km viaduct (+2)"; the price's factors are in `rowTip`. */
function rowName(r: BlueprintItem) {
  if (r.kind === 5) return counted("newCar", r.quantity);
  if (r.kind === 10 || r.kind === BRT) return distance(r.quantity);
  if (r.kind === 11) return counted("newBus", r.quantity);
  // T-2193: ports, boats and a ferry route's metres (free)
  if (r.kind === 12) return counted("port", r.quantity);
  if (r.kind === BRT_STATIONS) return t("blueprint.brtStations", { count: r.quantity });
  if (r.kind === 13) return counted("newBoat", r.quantity);
  if (r.kind === 14) return t("blueprint.ferryRoute", { distance: distance(r.quantity) });
  if (r.kind === TRAM_CARS) return t("blueprint.newTramCars", { count: r.quantity });
  if (r.kind === TRACK_MOVES) return t("blueprint.trackMoves", { count: r.quantity });
  if (r.kind === 9) return counted("passage", r.quantity);
  if (r.kind === 7) return counted("roadCrossing", r.quantity);
  if (r.kind === 0 && (r.tracks === TRAM_ROW || r.tracks === TRAM_ROW + SINGLE_ROW_OFFSET)) return t("blueprint.lengthLevelTram", { distance: distance(r.quantity), level: levelWords(r) });
  if (r.kind === 0 && (r.tracks === STREET_TRAM_ROW || r.tracks === STREET_TRAM_ROW + SINGLE_ROW_OFFSET)) return t("blueprint.lengthLevelStreetTram", { distance: distance(r.quantity), level: levelWords(r) });
  if (r.kind === 0 && r.tracks === BUSWAY_ROW) return t("blueprint.lengthLevelBusway", { distance: distance(r.quantity), level: levelWords(r) });
  if (r.kind === 0) return t("blueprint.lengthLevel", { distance: distance(r.quantity), level: levelWords(r) });
  return t("blueprint.withLevel", { what: counted(NOUN[r.kind] || "item", r.quantity), level: levelWords(r) });
}

/** the level a flying junction's flyover sits at (sim `junction_cost`) */
const awayLevel = (l: Level): Level => (l >= 3 ? l - 1 : l <= -3 ? l + 1 : l >= 0 ? l + 1 : l - 1) as Level;
const num = (v: number) => tNumber(v, { maximumFractionDigits: 2 });
const mil = millions;
/** "3.7 km" */
const withUnit = (value: number) => t("blueprint.amountUnit", { value: num(value), unit: unitShort() });

/** T-1839: a row's hover is its price worked out: the base price, one line per factor that is not 1,
 * then the total, as in the trip inspector's "label × weight" lines. */
function rowTip(r: BlueprintItem) {
  const level = r.level as Level, n = r.quantity;
  const factors: [string, string, number][] = []; // [name, shown amount, multiplier]
  const lenKm = (km: number) => [withUnit(km / perDistance(1)), km / perDistance(1)] as const;
  let base: string;
  const water = r.wet ? WATER_COST : 1;
  const wet = () => { if (r.wet) factors.push([t("blueprint.overWater"), "", WATER_COST]); };
  const one = r.kind === 0 && r.tracks >= SINGLE_ROW_OFFSET + HSR_ROW && r.tracks !== BUSWAY_ROW;
  const row = one ? r.tracks - SINGLE_ROW_OFFSET : r.tracks;
  const mult = (l: Level) => (r.kind === 0 && row === BUSWAY_ROW ? kindLevelMult("busway", l) : r.kind === 0 && row === TRAM_ROW ? kindLevelMult("tram", l) : r.kind === 0 && row === STREET_TRAM_ROW ? kindLevelMult("streetTram", l) : kindLevelMult("regular", l));
  const lvl = (l: Level) => { if (mult(l) !== 1) factors.push([levelName(l), "", mult(l)]); };
  if (r.kind === 0) {
    const [shown] = lenKm(n / 1000);
    base = t("blueprint.baseCostDist", { price: mil(perDistance(BASE_M_PER_KM)), unit: distUnit() });
    factors.push([t("blueprint.length"), shown, 1]);
    // T-1890: terrain and water add to the level's multiplier: "Ground level 0.5", "Mountains + 2.5",
    // "Cost factor × 3"
    // (tram track pays a share of each, T-2928, T-3004)
    const adds: [string, number][] = [];
    const spec = row === BUSWAY_ROW ? TRACK_SPECS.busway : row === STREET_TRAM_ROW ? TRACK_SPECS.streetTram : row === TRAM_ROW ? TRACK_SPECS.tram : TRACK_SPECS.regular;
    if (r.ground > 0) adds.push([TERRAIN_NAMES[r.ground] ?? t("blueprint.roughGround"), (TERRAIN_SURCHARGES[r.ground] ?? 0) * spec.terrain]);
    if (r.wet) adds.push([t("blueprint.overWater"), WATER_SURCHARGE * spec.water]);
    if (adds.length) {
      factors.push([levelName(level), "=", mult(level)], ...adds.map(([a, m]): [string, string, number] => [a, "+", m]));
      factors.push([t("blueprint.costFactor"), "", adds.reduce((s, [, m]) => s + m, mult(level))]);
    } else lvl(level);
    if (r.tracks === 1 || one) factors.push([t("blueprint.singleTrack"), "", SINGLE_TRACK_COST]);
    if (row === HSR_ROW) factors.push([t("blueprint.hsrTrack"), "", HSR_TRACK_COST]);
  } else if (r.kind === 1) {
    const b = STATION_FIXED_M + stationLevelPart(level);
    base = t("blueprint.baseCostStation", { price: mil(b), level: lowerWord(levelName(level)) });
    if (n !== 1) factors.push([t("blueprint.stationsFactor"), String(n), 1]);
    const fixed = n * b * (r.tracks === 1 ? SINGLE_STATION_COST : 1) * water;
    const p = r.cost / 1e6 / fixed;
    if (Math.abs(p - 1) > 0.005) factors.push([t("blueprint.platformLength"), "", p]);
    if (r.tracks === 1) factors.push([t("blueprint.singleTrack"), "", SINGLE_STATION_COST]);
    wet();
  } else if (r.kind === 2 || r.kind === 3 || r.kind === 4) {
    const km = r.kind === 2 ? 0.25 : r.kind === 3 ? 0.6 : 0.1;
    const l = r.kind === 3 ? awayLevel(level) : level;
    base = t("blueprint.baseCostDist", { price: mil(perDistance(BASE_M_PER_KM)), unit: distUnit() });
    factors.push([r.kind === 2 ? t("blueprint.junctionTrack") : r.kind === 3 ? t("blueprint.flyoverTrack") : t("blueprint.crossingTrack"), withUnit(n * km / perDistance(1)), 1]);
    lvl(l);
    wet();
  } else if (r.kind === 10 || r.kind === BRT) {
    // the sim's price a road-km (T-3856 made a bus route's a token)
    const m = moneyState.peek();
    base = t("blueprint.baseCostDist", { price: mil(perDistance((r.kind === BRT ? m?.brtRouteKm : m?.busRouteKm) ?? 0)), unit: distUnit() });
    factors.push([t("blueprint.length"), withUnit(n / 1000 / perDistance(1)), 1]);
  } else if (r.kind === BRT_STATIONS) {
    base = t("blueprint.baseCostBrtStation", { price: money(r.cost / Math.max(1, n)) });
    if (n !== 1) factors.push([t("blueprint.stationsFactor"), String(n), 1]);
  } else if (r.kind === 14) {
    base = t("blueprint.ferryFree");
  } else if (r.kind === TRACK_MOVES) {
    base = t("blueprint.trackMovesTip");
  } else {
    // cars, buses, upgrades and passages: the average price of one, times how many
    base = t("blueprint.baseCostPer", { price: money(r.cost / Math.max(1, n)), noun: NOUN[r.kind] || "item" });
    if (n !== 1) factors.push([t("blueprint.factorName", { noun: NOUN[r.kind] || "item" }), String(n), 1]);
  }
  const lines = [base, ...factors.map(([name, shown, m]) => (shown === "+" ? t("blueprint.factorAdd", { name, amount: num(m) }) : shown === "=" ? t("blueprint.factorSet", { name, amount: num(m) }) : shown && m === 1 ? t("blueprint.factorTimes", { name, amount: shown }) : t("blueprint.factorTimes", { name, amount: num(m) })))];
  lines.push(t("blueprint.sum", { money: money(r.cost) }));
  return lines.join("\n");
}

/** Build's quote and undo controls. Every item is priced by the clock worker's track model. */
export function BlueprintControls() {
  const w = world.value;
  const items = useBlueprintQuote();
  const total = items.reduce((sum, r) => sum + r.cost, 0);
  const m = moneyState.value;
  // T-867: what the blueprint will cost a day once constructed, the pieces switched off left out
  let upkeep = 0;
  if (w && m && total > 0) {
    for (const e of w.edges) if (!e.built && !e.off) upkeep += edgeUpkeep({ ...e, built: true }, m);
    // T-4085: and the tracks still in the blueprint on constructed track
    else if (e.plannedSlots) upkeep += edgeUpkeep({ ...e, plannedSlots: undefined }, m) - edgeUpkeep(e, m);
    // T-2194: a port's upkeep is its own, a fifth of a station's
    for (const s of w.save.stations) if (!s.built && !s.off) upkeep += nodeUpkeepOf(m, s);
    for (const st of Object.values(w.lineStats)) if (st.bus && !st.bus.built && !st.bus.ferry) upkeep += busUpkeepDay(m, st.bus) * m.economy;
  }
  return (
    <div class="blueprint-controls">
      <div class="blueprint-head">
        <span class="b">{t("blueprint.title")}</span>
        <span class="bp-total">
          <b class={"num" + (m?.mode !== "sandbox" && total > liveMoney.value.cash * 1e6 ? " bad" : "")} data-tip={t("blueprint.totalTip")}>{money(total)}</b>
          <OffCost items={items} />
        </span>
        <div class="group">
          <button class="btn icon" data-tip={t("blueprint.undoTip")} aria-label={t("blueprint.undo")} disabled={!w?.canUndo} onClick={() => void undo()}><Icon.undo /></button>
          <button class="btn icon" data-tip={t("blueprint.redoTip")} aria-label={t("blueprint.redo")} disabled={!w?.canRedo} onClick={() => void redo()}><Icon.redo /></button>
        </div>
      </div>
      {m && upkeep > 0 && (
        <p class="small money-neg blueprint-upkeep" data-tip={upkeepText(m, t("blueprint.upkeepLead"))}>
          {t("blueprint.upkeepDay", { money: money(upkeep) })}
        </p>
      )}
      <BlueprintBreakdown items={items} />
      <button class="btn text blueprint-construct" data-guide="construct" data-tip={t("blueprint.constructTip", { key: "C" })} disabled={!items.length && heldPlatformVersion.value !== w?.version} onClick={() => void constructBlueprints()}>{t("blueprint.construct")}<span class="key muted">C</span></button>
    </div>
  );
}

const pieces = (e: number, st: number) => tSeries([e ? t("blueprint.trackPieces", { count: e }) : "", st ? counted("station", st) : ""].filter(Boolean));

/** T-1296: what the disabled blueprint would cost, beside the total: everything unbuilt
 * (`blueprintCost`, disabled pieces in it) less the quote's rows other than new cars. */
function OffCost({ items }: { items: BlueprintItem[] }) {
  const w = world.value, off = offTotals.value;
  if (!w || !(off.edges + off.stations)) return null;
  const on = items.reduce((sum, r) => sum + (r.kind === 5 || r.kind === 11 || r.kind === 13 || r.kind === TRAM_CARS || r.kind === TRACK_MOVES ? 0 : r.cost), 0);
  const cost = w.money.blueprintCost - on;
  if (!(cost >= 0.5e6)) return null;
  return <span class="small muted num off-cost" onDblClick={() => void enableAll()} data-tip={t("blueprint.offTip", { pieces: pieces(off.edges, off.stations), cost: moneyCash(cost) })}>{t("blueprint.offCost", { money: money(cost) })}</span>;
}

/** How many blueprint pieces are switched off (T-333), whatever the tool, since Construct and the
 * total leave them out. Selecting, disabling and enabling are in the map's BlueprintBar (T-353). */
export function BlueprintPick() {
  const off = offTotals.value;
  const offN = off.edges + off.stations;
  if (!offN) return null;
  return (
    <div class="blueprint-pick">
      <p class="small muted" data-tip={t("blueprint.offPiecesTip", { pieces: pieces(off.edges, off.stations) })}>{t("blueprint.offCount", { count: tNumber(offN) })}</p>
    </div>
  );
}

/** The way a one-way piece runs, as an arrow turned to where its direction points on screen (its a-to-b bearing minus the map's). */
function WayArrow({ e }: { e: TrackEdge }) {
  const nodes = world.value?.nodes, a = nodes?.get(e.a), b = nodes?.get(e.b);
  if (!a || !b) return null;
  const [from, to] = e.oneWay === 2 ? [b, a] : [a, b];
  const north = (to.lat - from.lat), east = (to.lng - from.lng) * Math.cos((from.lat * Math.PI) / 180);
  const deg = (Math.atan2(east, north) * 180) / Math.PI - mapBearing.value;
  return <span class="way-arrow" aria-hidden="true" style={{ transform: `rotate(${deg}deg)` }}><Icon.arrowUp /></span>;
}

/** T-3101: the one-way switch and Reverse for the picked single-track pieces; T-3746: for one piece too, with
 * its way as an arrow, and Use automatic way (T-3137) for the pieces pinned against the way their run gives. */
function PickOneWay() {
  const p = bpPicked.value, w = world.value;
  const pieces = withShown(useMemo(() => oneWayPieces(p), [p, w]));
  // T-4038: one track of double track (or a traced one) picked: the switch and Reverse act on that track
  const tracks = pickedTracks(p);
  if (tracks) {
    const { all, some } = tracksOneWay(tracks);
    // T-4775: tracks of 3+ whose way the player set take theirs from what they connect to again
    const set = setTracks(tracks);
    return (
      <div class="group">
        <button class={"btn text" + (all ? " on" : "")} aria-pressed={all} onClick={() => void oneWayTracks(tracks)}>{t("trackInspector.oneWay")}</button>
        {some && <button class="btn text" onClick={() => void reverseTracks(tracks)}>{t("trackInspector.reverse")}</button>}
        {set.length > 0 && <button class="btn text" onClick={() => void autoTracks(set)}>{t("trackInspector.autoWay")}</button>}
      </div>
    );
  }
  if (!pieces.length) return null;
  const all = pieces.every((e) => e.oneWay), some = pieces.some((e) => e.oneWay);
  const pinned = pieces.filter((e) => !!e.setWay && (e.setWay === 3 ? 0 : e.setWay) !== (e.autoWay ?? 0));
  const auto = all && pieces.every((e) => !e.setWay);
  return (
    <div class="group">
      <button class={"btn text" + (all ? " on" : "")} data-tip={auto ? t("trackInspector.oneWayAutoTip") : undefined} onClick={() => void oneWayPicked(pieces)}>{t("trackInspector.oneWay")}</button>
      {pieces.length === 1 && pieces[0].oneWay ? <WayArrow e={pieces[0]} /> : null}
      {some && <button class="btn text" onClick={() => void reversePicked(pieces)}>{t("trackInspector.reverse")}</button>}
      {pinned.length > 0 && <button class="btn text" onClick={() => void setOneWays(pinned.map((e) => ({ edge: e.id, dir: 0 })))}>{t("trackInspector.autoWay")}</button>}
    </div>
  );
}

/** T-3973: the picked tracks open only to some lines: a switch, and the game's rail lines to tick, those running there now
 * first. Switching on keeps the lines there now, so it moves none; switching off opens the tracks to any line. */
function PickPurpose() {
  const p = bpPicked.value, w = world.value;
  const [forced, setForced] = useState(false);
  const tracks = useMemo(() => purposeTracks(), [p, w]);
  const lines = useMemo(() => purposeLines(tracks), [tracks]);
  useEffect(() => setForced(false), [p]);
  if (!tracks.length || !lines.length) return null;
  const shared = sharedPurpose(tracks);
  const on = forced || shared !== null;
  const ticked = new Set(shared ?? []);
  const flip = () => {
    if (on) {
      setForced(false);
      return void setTrackPurpose(tracks, [], true);
    }
    const here = lines.filter((l) => l.here).map((l) => l.num);
    if (!here.length) return setForced(true);
    void setTrackPurpose(tracks, here, false);
  };
  const tick = (num: number) => {
    const now = ticked.has(num) ? [...ticked].filter((x) => x !== num) : [...ticked, num];
    void setTrackPurpose(tracks, now, now.length === 0);
  };
  return (
    <>
      <div class="group">
        <button class={"btn text" + (on ? " on" : "")} aria-pressed={on} onClick={flip}>{t("trackPurpose.toggle")}</button>
      </div>
      {on && (
        <div class="group purpose-lines">
          {lines.map((l) => (
            <button key={l.num} class={"btn text" + (ticked.has(l.num) ? " on" : "")} aria-pressed={ticked.has(l.num)} onClick={() => tick(l.num)}>{l.name}</button>
          ))}
        </div>
      )}
    </>
  );
}

/** T-3746, T-4864: Add point for a pick of one piece (blueprint or built), plus Construct for a blueprint piece. */
function PickOnePiece() {
  const p = bpPicked.value, w = world.value;
  const e = p.edges.length === 1 && !p.stations.length ? w?.edges.find((x) => x.id === p.edges[0]) : undefined;
  if (!w || !e) return null;
  const cost = e.cost;
  const construct = async () => {
    const a = await edit({ op: "construct", edges: [e.id], stations: [] });
    if (a.ok) say(t("trackInspector.constructed", { price: money(a.charge * 1e6) }));
  };
  return (
    <>
      <button class="btn icon" data-tip={t("trackInspector.addPointTip")} aria-label={t("trackInspector.addPoint")} onClick={() => void edit({ op: "addPoint", edge: e.id })}>
        <Icon.addPoint />
      </button>
      {!e.built && <button class="btn text" onClick={() => void construct()}>{t("trackInspector.construct", { price: money(cost) })}</button>}
    </>
  );
}

/** T-3525: the speed limit for every picked piece but a crossover, one edit and one undo; T-3746: while plain
 * selecting too, one piece included, since the track panel has no controls. */
function PickLimit() {
  const p = bpPicked.value, w = world.value;
  const pieces = withShown(useMemo(() => limitPieces(p), [p, w]));
  const { value, on, toggle, step } = usePieceLimit(pieces);
  if (!pieces.length) return null;
  const label = t("blueprint.speedLimit");
  return (
    <span class="bp-limit">
      <button class={"btn text" + (on ? " on" : "")} aria-pressed={on} onClick={toggle}>{label}</button>
      {on && <Stepper wide label={label} value={value === null ? t("blueprint.limitMixed") : speed(value)} onStep={step} />}
    </span>
  );
}

/** T-353, T-815, T-829: while the pick holds anything, a bar at the map's top centre, the selection's
 * inspector and the one place its track is changed (T-3746: the track panel only informs): how many pieces
 * and how much track, then for blueprint the elevation buttons, regular or high-speed track (T-1898, for its
 * double track), Disable and Enable; Remove and Clear for either kind. Appears and goes in one step. */
export function BlueprintBar() {
  const s = pickedState.value;
  const n = s.edges + s.stations;
  const [levels, setLevels] = useState(false);
  useEffect(() => { if (n === 0) setLevels(false); }, [n]);
  const addPieces = useMemo(() => addTrackPieces(bpPicked.value), [bpPicked.value, world.value]);
  const add = useAddTrack(addPieces, 0);
  // T-2283, T-3746: plain selecting's pick is the track clicked and Shift+clicked (game/blueprintPick.ts)
  if ((tool.value !== "blueprint" && tool.value !== "select") || n === 0) return null;
  // T-3950: the count and length by the shared pick (4 tracks picked whole: one piece, its stretch's length)
  const shown = s.places + s.stations;
  const piece = t("blueprint.piece", { built: s.built, pieces: pieces(s.places, s.stations) });
  const levelTip = (l: Level) => t("blueprint.levelTip", { level: lowerWord(levelName(l)), label: levelLabel(l) });
  const canLevel = s.edges > 0;
  // T-3059: a built pick only chooses; the Rebuild button spends (game/rebuild.ts)
  const chosenLevel = s.built ? rebuildLevel.value ?? s.level : s.level;
  const pickLevel = (l: Level) => { if (s.built) rebuildLevel.value = l; else void levelPicked(l); };
  const q = rebuildQuote.value;
  // T-3088, T-3108: tram track can become rail and rail tram, built (Rebuild) or blueprint (at once)
  const trams = s.tram;
  const typeOn = (k: RebuildKind) => s.built && rebuildKind.value ? rebuildKind.value === k
    : k === "tram" ? trams > 0 && s.hsr + s.regular === 0 : trams === 0 && (k === "hsr" ? s.regular : s.hsr) === 0;
  const pickType = (k: RebuildKind) => { if (s.built) rebuildKind.value = k; else void kindPicked(k); };
  // T-3321: the track count as the track tool's icons, the pick's own count on (none when it has both or 3+); picking
  // what the rail track has already keeps it. T-5009: 1 and 2 work on pieces of 3+ tracks (greyed only on legacy
  // paired doubles, `s.fours`). T-4024: Add a track beside them takes any count one more
  const ownTracks = s.ones && !s.twos ? 1 : s.twos && !s.ones && !s.fours && !s.many ? 2 : null;
  const chosenTracks = s.built ? rebuildTracks.value ?? ownTracks : ownTracks;
  const pickTracks = (n: 1 | 2) => {
    if (s.built) rebuildTracks.value = n === ownTracks ? null : n;
    else if (n !== ownTracks) void tracksPicked(n);
  };
  // T-2397: E acts on the pick with the Select tool only (map/blueprintBox.ts); Delete and Esc in both (T-3746)
  const keys = tool.value === "blueprint";
  const switchKey = SWITCH_PICK_KEY.toUpperCase();
  // T-3746: the picked track's upkeep, once built for blueprint, in the length's hover (the track panel's summed upkeep)
  const m = moneyState.value, w = world.value;
  let upkeep = 0;
  if (m && w && s.edges > 0) {
    const picked = new Set(bpPicked.value.edges);
    for (const e of w.edges) if (picked.has(e.id)) upkeep += edgeUpkeep({ ...e, built: true, plannedSlots: undefined }, m);
  }
  const lengthTip = m ? `${t("blueprint.lengthTip")}\n${tipGrid([[t("trackInspector.upkeep"), t("inspector.perDay", { value: money(upkeep) })]])}` : t("blueprint.lengthTip");
  return (
    <>
      <div class={"blueprint-bar" + (keys ? " under-bar" : "")} role="group" aria-label={t("blueprint.selection")}>
        <span class="count" data-tip={t("blueprint.selectedTip", { piece })}><span class="bp-ico"><Icon.marquee /></span><span class="bp-short">{tNumber(shown)}</span><span class="bp-label">{t("blueprint.selected", { count: tNumber(shown) })}</span></span>
        {s.edges > 0 && <span class="num" data-tip={lengthTip}>{distance(s.placeM)}</span>}
        <TrackPicture />
        {canLevel && <div class="bp-levels"><LevelButtons value={chosenLevel} tip={levelTip} onPick={pickLevel} /></div>}
        {canLevel && (
          <button class={"btn bp-level" + (s.level === null ? "" : " lv on")} style={s.level === null ? undefined : { "--lc": levelColour(s.level), "--lk": inkOn(levelColour(s.level)) }}
            data-tip={s.level === null ? t("blueprint.levelMixed") : levelName(s.level)} aria-label={t("blueprint.level")} aria-expanded={levels}
            onClick={() => setLevels(!levels)}>{s.level === null ? <Icon.autoLevel /> : levelLabel(s.level)}</button>
        )}
      {s.hsr + s.regular + trams > 0 && (
        <div class="group" role="group" aria-label={t("blueprint.trackType")}>
          <button class={"btn" + (typeOn("regular") ? " on" : "")} onClick={() => pickType("regular")}>{t("blueprint.regular")}</button>
          <button class={"btn" + (typeOn("hsr") ? " on" : "")} data-tip={t("blueprint.hsrTip", { factor: HSR_TRACK_COST })} onClick={() => pickType("hsr")}>{t("blueprint.highSpeed")}</button>
          {modeShown("tram") && <button class={"btn" + (typeOn("tram") ? " on" : "")} onClick={() => pickType("tram")}>{t("toolBar.tram")}</button>}
        </div>
      )}
      {s.ones + s.twos > 0 && !pickedTrack(bpPicked.value) && <TrackCountButtons value={chosenTracks} onPick={pickTracks} fewerOff={s.fours > 0} />}
      {addPieces.length > 0 && !pickedTrack(bpPicked.value) && (
        <button class="btn text" data-tip={add.tip ?? undefined} disabled={!add.ok} onClick={() => void addTrackPicked(addPieces, 0, add.counts)}>
          <Icon.addTrack /><span class="bp-label">{t("blueprint.addTrack")}</span>
        </button>
      )}
      {s.built && (
        <button class="btn text" data-tip={rebuildTip(q)} disabled={!canRebuild(q)} onClick={() => rebuildPicked()}><Icon.wrench /><span class="bp-label">{t("blueprint.rebuild")}</span></button>
      )}
      <PickOnePiece />
      {!s.built && (
        <div class="group">
          <button class="btn text" data-tip={t("blueprint.disableTip", { keyed: keys && !s.off, key: switchKey })} disabled={!s.on} onClick={() => void switchPicked(true)}><Icon.switchOff /><span class="bp-label">{t("blueprint.disable")}</span></button>
          <button class="btn text" data-tip={t("blueprint.enableTip", { keyed: keys, key: switchKey })} disabled={!s.off} onClick={() => void switchPicked(false)}><Icon.switchOn /><span class="bp-label">{t("blueprint.enable")}</span></button>
        </div>
      )}
      <PickOneWay />
      <PickPurpose />
      <PickLimit />
      <button class="btn text" data-tip={t("blueprint.copyTip")} onClick={() => { copying.value = bpPicked.peek(); savesOpen.value = true; }}><Icon.copy /><span class="bp-label">{t("blueprint.copy")}</span></button>
      <button class="btn text" data-tip={t("blueprint.removeTip", { keyed: true })} data-tip-muted={t("common.shiftSkip")} onClick={(e) => void removePicked(e.shiftKey)}><Icon.bin /><span class="bp-label">{t("blueprint.remove")}</span></button>
      <button class="btn text" data-tip={t("blueprint.clearTip")} onClick={() => (keys ? clearBpPicked() : dropPicked())}><Icon.cross /><span class="bp-label">{t("blueprint.clear")}</span></button>
      </div>
      {canLevel && levels && (
        <div class="blueprint-levels touch-levels">
          <LevelButtons value={chosenLevel} tip={levelTip} onPick={pickLevel} close={() => setLevels(false)} />
        </div>
      )}
    </>
  );
}

/** The quote's rows of the kinds in `only`, under their kinds' headings, each with its price worked out. */
function KindRows({ items, only }: { items: BlueprintItem[]; only?: Set<number> }) {
  return (
    <>
      {[...KINDS.map((kind, k): [MessageKey, number] => [kind, k]), ["blueprint.kindTramCars", TRAM_CARS] as [MessageKey, number], ["blueprint.kindBrt", BRT] as [MessageKey, number], ["blueprint.kindTrackMoves", TRACK_MOVES] as [MessageKey, number]].map(([kind, k]) => {
        const rows = items.filter((r) => r.kind === k && (!only || only.has(k)));
        if (!rows.length) return null;
        return (
          <div class="blueprint-category">
            <div class="small b">{t(kind)}</div>
            <ul class="rows blueprint-items">
              {rows.map((r) => (
                <li>
                  <span class="what" data-tip={rowTip(r)}>{rowName(r)}</span>
                  <span class="val" data-tip={rowTip(r)}>{money(r.cost)}</span>
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </>
  );
}

/** the quote's kinds that are no piece of track or station: trains, bus routes and buses, ports, boats, ferry routes */
const NOT_TRACK = new Set([5, 10, 11, 12, 13, 14, TRAM_CARS, BRT]);

const levelsText = (r: { levelMin: Level; levelMax: Level }) =>
  r.levelMin === r.levelMax ? `${levelName(r.levelMin)} (${levelLabel(r.levelMin)})` : t("blueprint.levels", { from: levelLabel(r.levelMin), to: levelLabel(r.levelMax) });

/** A row's or a part's off switch, a checkbox ticked while any of its pieces is on. */
function OffSwitch({ on, what, flip }: { on: boolean; what: "joined" | "stretch" | "station" | "move"; flip: () => void }) {
  const tip = t("blueprint.switchTip", { on, what });
  return (
    <span class="check bp-switch" onClick={(e) => e.stopPropagation()}>
      <input type="checkbox" checked={on} aria-label={tip} data-tip={tip} onChange={() => flip()} />
    </span>
  );
}

const hover = (edges: number[]) => ({ onPointerEnter: () => (bpHover.value = edges), onPointerLeave: () => (bpHover.value = []) });

/** Label for one pending MovePlan group in the Cost breakdown (T-4864). */
function moveGroupLabel(g: MovePlanGroupInfo): string {
  const w = world.peek();
  const stByNum = new Map<number, string>();
  if (w) for (const s of w.save.stations) stByNum.set(s.num, s.name);
  const stNums = new Set<number>(g.anchors);
  for (const n of g.nodes) if (stByNum.has(n)) stNums.add(n);
  if (g.edges.length === 0 && stNums.size === 1) {
    const name = stByNum.get([...stNums][0]);
    if (name) return t("blueprint.moveStation", { name });
  }
  const summary = pieces(g.edges.length, stNums.size);
  return summary ? t("blueprint.movePieces", { pieces: summary }) : t("blueprint.moveGroup");
}

/** T-2269: the blueprint by part joined by track, each part's stations and stretches in track order;
 * a click puts the camera on it, the pointer over it highlights it on the map. Then pending moves
 * (T-4864), trains, buses and ferries, and the whole quote by kind. Collapsed until opened. */
function BlueprintBreakdown({ items }: { items: BlueprintItem[] }) {
  const [open, setOpen] = useState(false);
  const pieces = useBlueprintPieces(open);
  const moveGroups = useMovePlanGroups(open);
  const w = world.value;
  const parts = useMemo(() => (open && w && pieces ? blueprintParts(w, pieces) : []), [open, w, pieces]);
  // T-2339: each part one line until its chevron opens it, kept by its first piece across edits
  const [unfolded, setUnfolded] = useState<ReadonlySet<string>>(new Set());
  const partKey = (p: BpPart) => (p.edges.length ? `e${Math.min(...p.edges)}` : `s${p.stations[0]}`);
  const fold = (k: string) => setUnfolded((was) => { const s = new Set(was); s.has(k) ? s.delete(k) : s.add(k); return s; });
  useEffect(() => () => { bpHover.value = []; }, []);
  // the switched-off blueprint and pending moves count, so an all-off plan can be switched back on here
  if (!items.length && !(w && w.money.blueprintCost > 0) && !w?.movePlan) return null;
  return (
    <details class="blueprint-breakdown" open={open} onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary>{t("blueprint.breakdown")}</summary>
      <div class="bp-breakdown-list">
        {parts.map((p) => {
          const k = partKey(p), many = p.rows.length > 1 || p.junctions > 0, isOpen = many && unfolded.has(k);
          return (
          <div class="bp-part">
            <ul class="rows pick blueprint-items">
              <li class={"bp-part-head" + (p.on ? "" : " bp-off")} {...hover(p.edges)} onClick={() => locateNodes(p.nodes)}
                data-tip={tSeries([p.stationCount ? counted("station", p.stationCount) : "", p.lengthM ? distance(p.lengthM) : ""].filter(Boolean))}>
                {many ? (
                  <button class={"btn icon mini chevron" + (isOpen ? " open" : "")} aria-label={isOpen ? t("blueprint.fold") : t("blueprint.unfold")} aria-expanded={isOpen}
                    onClick={(e) => { e.stopPropagation(); fold(k); }}><Icon.chevron /></button>
                ) : <span class="bp-fold-gap" />}
                <OffSwitch on={p.on} what="joined" flip={() => void switchRow(p)} />
                <span class="grow">{p.label}</span>
                <span class="val">{money(p.on ? p.onCost : p.cost)}</span>
              </li>
              {isOpen && p.rows.map((r) => (
                <li class={"bp-sub" + (r.on ? "" : " bp-off")} {...hover(r.edges)} onClick={() => locateNodes(r.nodes)}
                  data-tip={r.kind === "stretch" ? [levelsText(r), r.crossings ? t("blueprint.crossingsTip", { count: r.crossings, money: money(r.crossingCost) }) : ""].filter(Boolean).join("\n") : undefined}>
                  <OffSwitch on={r.on} what={r.kind === "stretch" ? "stretch" : "station"} flip={() => void switchRow(r)} />
                  <span class="grow">{r.label}</span>
                  {r.kind === "stretch" && <span class="val muted">{distance(r.lengthM)}</span>}
                  <span class="val">{money(r.on ? r.onCost : r.cost)}</span>
                </li>
              ))}
              {isOpen && p.junctions > 0 && (
                <li class={"bp-sub bp-fixed" + (p.junctionOnCost > 0 || !p.junctionCost ? "" : " bp-off")} {...hover(p.edges)}>
                  <span class="grow">{counted("junction", p.junctions)}</span>
                  <span class="val">{money(p.junctionOnCost > 0 ? p.junctionOnCost : p.junctionCost)}</span>
                </li>
              )}
            </ul>
          </div>
          );
        })}
        {moveGroups.map((g) => {
          const plan = w?.movePlan;
          const hoverEdges = g.edges.length ? g.edges : g.anchors.map((m) => plan?.anchors.get(m)?.piece).filter((e): e is number => e !== undefined);
          const locNodes = g.nodes.length || g.anchors.length
            ? [...g.nodes, ...g.anchors]
            : g.edges.flatMap((id) => { const e = w?.edges.find((x) => x.id === id); return e ? [e.a, e.b] : []; });
          return (
            <div class="bp-part" key={`mp-${g.root}`}>
              <ul class="rows pick blueprint-items">
                <li class={"bp-part-head" + (g.off ? " bp-off" : "")} {...hover(hoverEdges)} onClick={() => locateNodes(locNodes)}>
                  <span class="bp-fold-gap" />
                  <OffSwitch on={!g.off} what="move" flip={() => void edit({ op: "movePlanOff", root: g.root, off: !g.off })} />
                  <span class="grow">{moveGroupLabel(g)}</span>
                  <span class="val">{money(g.cost)}</span>
                  <button class="btn icon mini" data-tip={t("movePlan.discard")} aria-label={t("movePlan.discard")}
                    onClick={(e) => { e.stopPropagation(); void edit({ op: "discardMoveGroup", root: g.root }); }}><Icon.cross /></button>
                </li>
              </ul>
            </div>
          );
        })}
        <KindRows items={items} only={NOT_TRACK} />
        {items.length > 0 && (
          <details class="bp-by-kind">
            <summary>{t("blueprint.byKind")}</summary>
            <KindRows items={items} />
          </details>
        )}
      </div>
    </details>
  );
}
