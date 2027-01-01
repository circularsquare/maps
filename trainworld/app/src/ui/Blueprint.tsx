import { useEffect, useMemo, useState } from "preact/hooks";
import { language, lowerWord, t, tNumber, tSeries, type MessageKey } from "../i18n";
import { inkOn, levelColour } from "../game/palette";
import type { Level } from "../game/types";
import { distUnit, distance, levelLabel, levelName, millions, money, moneyCash, perDistance, speed, unitShort, upkeepHereLines } from "../game/format";
import { busUpkeepHere, edgeUpkeepHere, nodeUpkeepHere } from "../game/regionMoney";
import { edgeZone } from "../game/regionRules";
import { zoneCountry } from "../game/cities";
import { stationZone } from "../game/zonePlace";
import { barPick, bpPicked, constructAllKeyed, type ConstructSelection, enableAll, limitPieces, kindPicked, levelPicked, offTotals, pickWorld, removePicked, switchPicked, typeFits } from "../game/blueprintPick";
import { TrackPicture } from "./TrackPicture";
import { canRebuild, type RebuildKind, rebuildKind, rebuildLevel, rebuildPicked, rebuildQuote, rebuildTip, kindOffered } from "../game/rebuild";
import { moneyState } from "../game/money";
import { Price } from "./MoneyText";
import { tool } from "../game/ui";
import type { BlueprintItem, StationInput, TrackEdge } from "../game/types";
import { constructBlueprints, constructPick } from "../game/lineActions";
import { edit, world } from "../game/world";
import { shown } from "../game/pending";
import { tipGrid, tipKeys } from "./tip";
import { heldPlatformVersion, quoteMoney, useConstructQuote, useBlueprintPieces, useBlueprintQuote, useMovePlanGroups, type MovePlanGroupInfo } from "../game/quotes";
import { blueprintParts, bpHover, switchRow, type BpPart } from "../game/blueprintStretches";
import { locateNodes } from "./locate";
import { copying } from "../game/clips";
import { savesOpen } from "./SavesPanel";
import { redo, undo } from "../game/fareUndo";
import { Icon, LevelButtons, ModeIcons, Stepper, trackTypeIcons, WholeOnly } from "./widgets";
import { usePieceLimit } from "./inspector/PieceLimit";
import { stationUpkeepLine, trackUpkeepLines } from "./trackPrice";
import { withShown } from "../game/pieceAhead";
import { pickTool, POINT_KEY, SWITCH_PICK_KEY } from "./toolKeys";
import { TERRAIN_NAMES, TERRAIN_SURCHARGES, WATER_SURCHARGE } from "../game/terrain";
import { atLevel, perTrack, REBUILD_TO, stationLevelPart, trackLook, TRACK_SPECS, TRACK_TYPES, type TrackSpec } from "../game/trackKinds";
import { BASE_M_PER_KM, SINGLE_STATION_COST, SINGLE_TRACK_COST, STATION_FIXED_M, WATER_COST } from "../game/trackSpecs";

const quoteRows = new Map<number, TrackSpec>();
for (const spec of Object.values(TRACK_SPECS)) for (const row of spec.quoteRows) quoteRows.set(row, spec);
function quoteSpec(row: number) {
  const spec = quoteRows.get(row);
  if (!spec) throw new Error(`Unknown track quote row ${row}`);
  return spec;
}
/** a track row's words by its kind of track; train track's name none */
const LENGTH_ROW: Record<TrackSpec["name"], MessageKey> = {
  regular: "blueprint.lengthLevel", highSpeed: "blueprint.lengthLevel", tram: "blueprint.lengthLevelTram",
  streetTram: "blueprint.lengthLevelStreetTram", busway: "blueprint.lengthLevelBusway", monorail: "blueprint.lengthLevelMonorail",
  rubberTyred: "blueprint.lengthLevelRubberTyred", maglev: "blueprint.lengthLevelMaglev", cable: "blueprint.lengthLevelCable",
};
// Zero in a station row's track column denotes a flat price (net/costs.rs).
const FLAT_STATION = 0;
const BRT = 16, BRT_STATIONS = 17, TRACK_MOVES = 18;
/** "3 stations", "2 new cars": a counted noun by its id, the plural chosen in the message */
const counted = (noun: string, count: number) => t("blueprint.count", { noun, count });
const levelWords = (r: BlueprintItem) => `${lowerWord(levelName(r.level))} (${levelLabel(r.level)})`;

const withLevel = (noun: string) => (r: BlueprintItem) =>
  t("blueprint.withLevel", { what: counted(noun, r.quantity), level: levelWords(r) });

interface QuoteKind {
  heading: MessageKey;
  name: (r: BlueprintItem) => string;
  noun?: string;
  apart?: boolean; // Not included in the track parts or move groups.
}

const QUOTE_KINDS = new Map<number, QuoteKind>([
  [0, { heading: "blueprint.kindTrack", name: r => t(LENGTH_ROW[quoteSpec(r.tracks).name], { distance: distance(r.quantity), level: levelWords(r) }) }],
  [1, { heading: "blueprint.kindStations", name: withLevel("station") }],
  [2, { heading: "blueprint.kindJunctions", name: withLevel("junction") }],
  [3, { heading: "blueprint.kindFlyovers", name: withLevel("flyover") }],
  [4, { heading: "blueprint.kindFlatCrossings", name: withLevel("flatCrossing") }],
  [5, { heading: "blueprint.kindTrains", name: r => counted("newCar", r.quantity), noun: "car", apart: true }],
  [7, { heading: "blueprint.kindRoadCrossings", name: r => counted("roadCrossing", r.quantity), noun: "roadCrossing" }],
  [8, { heading: "blueprint.kindStationUpgrades", name: withLevel("stationUpgrade"), noun: "stationUpgrade" }],
  [9, { heading: "blueprint.kindPassages", name: r => counted("passage", r.quantity), noun: "passage" }],
  [10, { heading: "blueprint.kindBusRoutes", name: r => distance(r.quantity), apart: true }],
  [11, { heading: "blueprint.kindBuses", name: r => counted("newBus", r.quantity), noun: "bus", apart: true }],
  [BRT_STATIONS, { heading: "blueprint.kindBusStations", name: r => t("blueprint.brtStations", { count: r.quantity }), apart: true }],
  [12, { heading: "blueprint.kindPorts", name: r => counted("port", r.quantity), noun: "port", apart: true }],
  [13, { heading: "blueprint.kindBoats", name: r => counted("newBoat", r.quantity), noun: "boat", apart: true }],
  [14, { heading: "blueprint.kindFerryRoutes", name: r => t("blueprint.ferryRoute", { distance: distance(r.quantity) }), apart: true }],
  [15, { heading: "blueprint.kindTramCars", name: r => t("blueprint.newTramCars", { count: r.quantity }), noun: "car", apart: true }],
  [19, { heading: "blueprint.kindCabins", name: r => t("blueprint.newCabins", { count: r.quantity }), noun: "cabin", apart: true }],
  [BRT, { heading: "blueprint.kindBrt", name: r => distance(r.quantity), apart: true }],
  [TRACK_MOVES, { heading: "blueprint.kindTrackMoves", name: r => t("blueprint.trackMoves", { count: r.quantity }) }],
]);

function quoteKind(k: number) {
  const kind = QUOTE_KINDS.get(k);
  if (!kind) throw new Error(`Unknown blueprint quote kind ${k}`);
  return kind;
}

/** the level a flying junction's flyover sits at (sim `junction_cost`) */
const awayLevel = (l: Level): Level => (l >= 3 ? l - 1 : l <= -3 ? l + 1 : l >= 0 ? l + 1 : l - 1) as Level;
const num = (v: number) => tNumber(v, { maximumFractionDigits: 2 });
const mil = millions;
/** "3.7 km" */
const withUnit = (value: number) => t("blueprint.amountUnit", { value: num(value), unit: unitShort() });

/** T-1839: a row's hover is its price worked out: the base price, one line per factor that is not 1,
 * then the total, as in the trip inspector's "label × weight" lines. */
function rowTip(r: BlueprintItem, noun = "item") {
  const level = r.level as Level, n = r.quantity;
  const factors: [string, string, number][] = []; // [name, shown amount, multiplier]
  const lenKm = (km: number) => [withUnit(km / perDistance(1)), km / perDistance(1)] as const;
  let base: string;
  const water = r.wet ? WATER_COST : 1;
  const wet = () => { if (r.wet) factors.push([t("blueprint.overWater"), "", WATER_COST]); };
  const spec = r.kind === 0 ? quoteSpec(r.tracks) : TRACK_SPECS.regular;
  const mult = (l: Level) => atLevel(spec.levelMult, l);
  const lvl = (l: Level) => { if (mult(l) !== 1) factors.push([levelName(l), "", mult(l)]); };
  if (r.kind === 0) {
    const [shown] = lenKm(n / 1000);
    base = t("blueprint.baseCostDist", { price: mil(perDistance(BASE_M_PER_KM)), unit: distUnit() });
    factors.push([t("blueprint.length"), shown, 1]);
    // T-1890: terrain and water add to the level's multiplier: "Ground level 0.5", "Mountains + 2.5",
    // "Cost factor × 3"
    // (tram track pays a share of each, T-2928, T-3004)
    const adds: [string, number][] = [];
    if (r.ground > 0 && spec.terrain) adds.push([TERRAIN_NAMES[r.ground] ?? t("blueprint.roughGround"), (TERRAIN_SURCHARGES[r.ground] ?? 0) * spec.terrain]);
    if (r.wet && spec.water) adds.push([t("blueprint.overWater"), WATER_SURCHARGE * spec.water]);
    if (adds.length) {
      factors.push([levelName(level), "=", mult(level)], ...adds.map(([a, m]): [string, string, number] => [a, "+", m]));
      factors.push([t("blueprint.costFactor"), "", adds.reduce((s, [, m]) => s + m, mult(level))]);
    } else lvl(level);
    if (r.tracks !== spec.quoteRows[0]) factors.push([t("blueprint.singleTrack"), "", SINGLE_TRACK_COST]);
    if (spec.priceScale !== 1) {
      const name = spec === TRACK_SPECS.highSpeed ? t("blueprint.hsrTrack") : t("trackInspector.name", { kind: trackLook({ kind: spec.id }) });
      factors.push([name, "", spec.priceScale]);
    }
  } else if (r.kind === 1 && r.tracks === FLAT_STATION) {
    base = t("blueprint.baseCostStation", { price: money(r.cost / n), level: lowerWord(levelName(level)) });
    if (n !== 1) factors.push([t("blueprint.stationsFactor"), String(n), 1]);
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
    base = t("blueprint.baseCostPer", { price: money(r.cost / Math.max(1, n)), noun });
    if (n !== 1) factors.push([t("blueprint.factorName", { noun }), String(n), 1]);
  }
  const lines = [base, ...factors.map(([name, shown, m]) => (shown === "+" ? t("blueprint.factorAdd", { name, amount: num(m) }) : shown === "=" ? t("blueprint.factorSet", { name, amount: num(m) }) : shown && m === 1 ? t("blueprint.factorTimes", { name, amount: shown }) : t("blueprint.factorTimes", { name, amount: num(m) })))];
  lines.push(t("blueprint.sum", { money: money(r.cost) }));
  return lines.join("\n");
}

export function ConstructTotal({ total, estimate }: { total: number; estimate: boolean }) {
  const tip = t("blueprint.totalTip") + (estimate ? "\n" + t("quote.estimateTip") : "");
  return <b class="num" data-tip={tip}><Price dollars={total}>{quoteMoney(total, estimate)}</Price></b>;
}

const constructTip = (name: string) => tipKeys(t("dock.tabTip", { name, key: "C" }));

/** Build's quote and undo controls. Every item is priced by the clock worker's track model. */
export function BlueprintControls() {
  const keyed = constructAllKeyed.value;
  const tip = t("blueprint.constructTip");
  const w = world.value;
  const quote = useBlueprintQuote(), items = quote?.items ?? [];
  const total = items.reduce((sum, r) => sum + r.cost, 0);
  const m = moneyState.value;
  // T-867: what the blueprint will cost a day once constructed, the pieces switched off left out
  let upkeep = 0;
  // the pieces and station levels counted, for the hover, and the regions they are in
  const paying: TrackEdge[] = [], added: TrackEdge[] = [], stationRates = new Map<string, StationInput>(), regions = new Set<string | null>();
  if (w && m && total > 0) {
    for (const e of w.edges) {
      if (!e.built && !e.off) {
        const u = edgeUpkeepHere(w, { ...e, built: true }, m);
        upkeep += u;
        if (u > 0) paying.push(e);
      } else if (e.plannedSlots) {
        // T-4085: and the tracks still in the blueprint on constructed track
        const u = edgeUpkeepHere(w, { ...e, plannedSlots: undefined }, m) - edgeUpkeepHere(w, e, m);
        upkeep += u;
        if (u > 0) added.push(e);
      }
    }
    // T-2194: a port's upkeep is its own, a fifth of a station's
    for (const s of w.save.stations) if (!s.built && !s.off) {
      const u = nodeUpkeepHere(m, s);
      upkeep += u;
      if (u > 0 && !s.tram && !s.brt && !s.port) { stationRates.set(`${s.kind}:${s.level}`, s); regions.add(stationZone(s)); }
    }
    for (const e of [...paying, ...added]) regions.add(edgeZone(w, e));
    for (const [id, { bus }] of Object.entries(w.lineStats)) {
      if (!bus || bus.ferry || (bus.built && !bus.plannedBuswayM)) continue;
      upkeep += busUpkeepHere(w, id, m, true) - (bus.built ? busUpkeepHere(w, id, m) : 0);
    }
  }
  const upkeepLines = m ? [...trackUpkeepLines(paying, m, added), ...new Set([...stationRates.values()].map((s) => stationUpkeepLine(s, m))), ...upkeepHereLines([...regions].map(zoneCountry))] : [];
  return (
    <div class="blueprint-controls">
      <div class="blueprint-head">
        <span class="b">{t("blueprint.title")}</span>
        <span class="bp-total">
          {quote && <><ConstructTotal total={total} estimate={quote.estimate} /><OffCost cost={quote.offCost} /></>}
        </span>
        <div class="group">
          <button class="btn icon" data-tip={tipKeys(t("blueprint.undoTip"))} aria-label={t("blueprint.undo")} disabled={!shown("history", "canUndo", w?.canUndo)} onClick={() => void undo()}><Icon.undo /></button>
          <button class="btn icon" data-tip={tipKeys(t("blueprint.redoTip"))} aria-label={t("blueprint.redo")} disabled={!shown("history", "canRedo", w?.canRedo)} onClick={() => void redo()}><Icon.redo /></button>
        </div>
      </div>
      {m && upkeep > 0 && (
        <p class="small money-neg blueprint-upkeep" data-tip={upkeepLines.length ? [t("trackInspector.upkeepOnce"), ...upkeepLines].join("\n") : undefined}>
          {t("blueprint.upkeepDay", { money: money(upkeep) })}
        </p>
      )}
      <BlueprintBreakdown items={items} />
      <button class="btn text blueprint-construct" data-guide="construct" data-tip={keyed ? constructTip(tip) : tip} disabled={!items.length && heldPlatformVersion.value !== w?.version} onClick={() => void constructBlueprints()}>{t("blueprint.construct")}{keyed && <span class="key muted">C</span>}</button>
    </div>
  );
}

const pieces = (e: number, st: number) => tSeries([e ? t("blueprint.trackPieces", { count: e }) : "", st ? counted("station", st) : ""].filter(Boolean));

function OffCost({ cost }: { cost: number }) {
  const off = offTotals.value;
  // the Build tab's one sign that anything is switched off (T-333), so it shows however little that costs
  if (!(off.edges + off.stations)) return null;
  return <span class="small muted num off-cost" onDblClick={() => void enableAll()} data-tip={t("blueprint.offTip", { pieces: pieces(off.edges, off.stations), cost: moneyCash(cost) })}>{t("blueprint.offCost", { money: money(cost) })}</span>;
}

function ConstructPick({ pick }: { pick: ConstructSelection }) {
  const q = useConstructQuote({ kind: "pick", ...pick }, true);
  const price = q && quoteMoney(q.total, q.estimate);
  const label = t("constructButton.plain");
  return (
    <button class="btn text" data-tip={constructTip(price ? t("trackInspector.construct", { price }) : label)} onClick={() => void constructPick(pick)}>
      <Icon.wrench /><span class="bp-label">{label}{q && price && <> <Price dollars={q.total}>{price}</Price></>}</span>
    </button>
  );
}

/** T-3525: the speed limit for every picked piece but a crossover, one edit and one undo; T-3746: while plain
 * selecting too, one piece included, since the track panel has no controls. */
function PickLimit() {
  const p = bpPicked.value, w = pickWorld.value;
  const pieces = withShown(useMemo(() => limitPieces(p), [p, w]));
  const { value, on, toggle, step } = usePieceLimit(pieces);
  if (!pieces.length) return null;
  const label = t("blueprint.speedLimit");
  return (
    <span class="bp-limit">
      <button class={"btn icon" + (on ? " on" : "")} aria-label={label} aria-pressed={on} data-tip={label} onClick={toggle}><Icon.speedLimit /></button>
      {on && <Stepper wide label={label} value={value === null ? t("blueprint.limitMixed") : speed(value)} onStep={step} />}
    </span>
  );
}

/** T-353, T-815, T-829: while the pick holds anything, a two-row bar at the map's top centre, the selection's
 * inspector and the one place its track is changed (T-3746: the track panel only informs). Appears and goes in one step. */
export function BlueprintBar() {
  const s = barPick.value;
  const n = s ? s.edges + s.stations : 0;
  const [levels, setLevels] = useState(false);
  useEffect(() => { if (n === 0) setLevels(false); }, [n]);
  if (!s || !n) return null;
  // T-3950: the count and length by the shared pick (4 tracks picked whole: one piece, its stretch's length)
  const shown = s.tracks || s.places + s.stations;
  const piece = t("blueprint.piece", { built: s.built, pieces: pieces(s.places, s.stations) });
  const levelTip = (l: Level) => t("blueprint.levelTip", { level: lowerWord(levelName(l)), label: levelLabel(l) });
  const canLevel = s.edges > 0;
  // T-3059: a built pick only chooses; the Rebuild button spends (game/rebuild.ts)
  const chosenLevel = s.built ? rebuildLevel.value ?? s.level : s.level;
  const pickLevel = (l: Level) => { if (s.built) rebuildLevel.value = l; else void levelPicked(l); };
  const q = rebuildQuote.value;
  const typeOn = (k: RebuildKind) => s.built && rebuildKind.value ? rebuildKind.value === k
    : s.kinds.size === 1 && s.kinds.has(k);
  const pickType = (k: RebuildKind) => { if (s.built) rebuildKind.value = k; else void kindPicked(k); };
  const icons = trackTypeIcons();
  const someTracksCan = [...s.kinds].every(perTrack) && kindOffered("hsr");
  const typeOptions = (Object.keys(REBUILD_TO) as RebuildKind[]).filter(kindOffered).map(value => {
    const o = icons.find(o => o.kind === value)!;
    const factor = TRACK_TYPES[o.value].kind.priceScale;
    // some tracks of a piece change only between ordinary and high-speed track
    const off = !typeFits(value, s);
    const more = off ? [t("blueprint.wholeTypeTip"), someTracksCan && t("blueprint.someTracksTip")]
      : [factor > 1 && t("blueprint.hsrTip", { factor })];
    return { ...o, value, off, tip: [o.label, ...more].filter(Boolean).join("\n") };
  });
  // T-2397: E acts on the pick with the Select tool only (map/blueprintBox.ts); Delete and Esc in both (T-3746)
  const keys = tool.value === "blueprint";
  const switchKey = SWITCH_PICK_KEY.toUpperCase();
  // T-3746: the picked track's upkeep, once built for blueprint, in the length's hover (the track panel's summed upkeep)
  const m = moneyState.value, w = world.value;
  let upkeep = 0;
  if (m && w && s.edges > 0) {
    for (const e of limitPieces(bpPicked.value)) upkeep += edgeUpkeepHere(w, { ...e, built: true, plannedSlots: undefined }, m);
  }
  const lengthTip = m ? `${t("blueprint.lengthTip")}\n${tipGrid([[t("trackInspector.upkeep"), t("inspector.perDay", { value: money(upkeep) })]])}` : t("blueprint.lengthTip");
  return (
    <>
      <div ref={watchSelectionHeight} class={"blueprint-bar" + (keys ? " under-bar" : "")} role="group" aria-label={t("blueprint.selection")}>
        <div class="bp-row">
          <span class="count" data-tip={t("blueprint.selectedTip", { piece })}><span class="bp-ico"><Icon.marquee /></span><span class="bp-short">{tNumber(shown)}</span><span class="bp-label">{s.tracks ? t("blueprint.selectedTracks", { count: s.tracks }) : t("blueprint.selected", { count: tNumber(shown) })}</span></span>
          {s.edges > 0 && <span class="num" data-tip={lengthTip}>{distance(s.placeM)}</span>}
          <TrackPicture />
          <WholeOnly off={s.partly}>
            {canLevel && <div class="bp-levels"><LevelButtons value={chosenLevel} lowest={s.lowest} tip={levelTip} onPick={pickLevel} /></div>}
            {canLevel && (
              <button class={"btn bp-level" + (s.level === null ? "" : " lv on")} style={s.level === null ? undefined : { "--lc": levelColour(s.level), "--lk": inkOn(levelColour(s.level)) }}
                data-tip={s.level === null ? t("blueprint.levelMixed") : levelName(s.level)} aria-label={t("blueprint.level")} aria-expanded={levels}
                onClick={() => setLevels(!levels)}>{s.level === null ? <Icon.autoLevel /> : levelLabel(s.level)}</button>
            )}
          </WholeOnly>
          {s.kinds.size > 0 && typeOptions.length > 1 && (
            <ModeIcons options={typeOptions} isOn={typeOn} onPick={pickType} label={t("toolBar.trackType")} cls="bp-type" />
          )}
          {bpPicked.value.edges.length > 0 && (
            <button class="btn icon" data-tip={t("dock.tabTip", { name: t("trackInspector.addPointTip"), key: POINT_KEY.toUpperCase() })} aria-label={t("trackInspector.addPoint")} onClick={() => pickTool("point")}>
              <Icon.addPoint />
            </button>
          )}
          <WholeOnly off={s.partly}>
            <PickLimit />
            <button class="btn text" data-tip={t("blueprint.copyTip")} onClick={() => { copying.value = bpPicked.peek(); savesOpen.value = true; }}><Icon.copyToSave /><span class="bp-label">{t("blueprint.copy")}</span></button>
          </WholeOnly>
        </div>
        <div class="bp-row bp-actions">
          {s.construct && <WholeOnly off={s.partly}><ConstructPick pick={s.construct} /></WholeOnly>}
          {s.built && (
            <button class="btn text" data-tip={rebuildTip(q)} disabled={!canRebuild(q)} onClick={() => rebuildPicked()}><Icon.wrench /><span class="bp-label">{t("blueprint.rebuild")}</span></button>
          )}
          <WholeOnly off={s.partly}>
            {!s.built && (s.off > 0 ? (
              <button class="btn text" data-tip={tipKeys(t("blueprint.enableTip", { keyed: keys, key: switchKey }))} onClick={() => void switchPicked(false)}><Icon.switchOn /><span class="bp-label">{t("blueprint.enable")}</span></button>
            ) : (
              <button class="btn text" data-tip={tipKeys(t("blueprint.disableTip", { keyed: keys, key: switchKey }))} onClick={() => void switchPicked(true)}><Icon.switchOff /><span class="bp-label">{t("blueprint.disable")}</span></button>
            ))}
          </WholeOnly>
          <button class="btn text" data-tip={tipKeys(t("blueprint.removeTip", { keyed: true }))} data-tip-muted={t("common.shiftSkip")} onClick={(e) => void removePicked(e.shiftKey)}><Icon.bin /><span class="bp-label">{t("blueprint.remove")}</span></button>
        </div>
      </div>
      {canLevel && levels && !s.partly && (
        <div class="blueprint-levels touch-levels">
          <LevelButtons value={chosenLevel} lowest={s.lowest} tip={levelTip} onPick={pickLevel} close={() => setLevels(false)} />
        </div>
      )}
    </>
  );
}

// The track picture can be taller than the other controls. The phone's notices live outside the map.
export function watchSelectionHeight(bar: HTMLDivElement | null) {
  const main = bar?.closest<HTMLElement>("#main");
  if (!bar || !main) return;
  const observer = new ResizeObserver(() => main.style.setProperty("--selection-height", bar.offsetHeight + "px"));
  observer.observe(bar, { box: "border-box" });
  return () => {
    observer.disconnect();
    main.style.removeProperty("--selection-height");
  };
}

function KindRows({ items, apart }: { items: BlueprintItem[]; apart?: boolean }) {
  const groups = new Map<QuoteKind, BlueprintItem[]>();
  for (const r of items) {
    const kind = quoteKind(r.kind);
    if (apart && !kind.apart) continue;
    const rows = groups.get(kind);
    if (rows) rows.push(r);
    else groups.set(kind, [r]);
  }
  return <>{[...QUOTE_KINDS.values()].map((kind) => {
    const rows = groups.get(kind);
    if (!rows) return null;
    return (
      <div class="blueprint-category" key={kind.heading}>
        <div class="small b">{t(kind.heading)}</div>
        <ul class="rows blueprint-items">
          {rows.map((r) => {
            const tip = rowTip(r, kind.noun);
            return (
              <li>
                <span class="what" data-tip={tip}>{kind.name(r)}</span>
                <span class="val" data-tip={tip}>{money(r.cost)}</span>
              </li>
            );
          })}
        </ul>
      </div>
    );
  })}</>;
}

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
  const stNums = new Set([...g.anchors, ...g.nodes].filter((n) => stByNum.has(n)));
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
  const parts = useMemo(() => (open && w && pieces ? blueprintParts(w, pieces) : []), [open, w, pieces, language.value]);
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
        <KindRows items={items} apart />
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
