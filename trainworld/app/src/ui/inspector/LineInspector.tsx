// The line inspector (SPEC 6.3, 8).

import { LineSub } from "./ConstructButton";
import type { ComponentChildren } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { applyRowGuesses } from "../../game/stopRowGuess";
import { limitWhat, nearestStation } from "../../game/places";
import { lineSeconds } from "../../game/clock";
import { count, distance, duration, forecast, length, money, runCostLineFactor, speed, trainCostLine, trainKind } from "../../game/format";
import { sayConstructed } from "../../game/lineActions";
import { lineRunFactor } from "../../game/regionMoney";
import { t as tr, tList, tListRich, tNumber, tRich, tSeries, type MessageKey } from "../../i18n";
import { tipKeys } from "../tip";
import { mobileDevice } from "../../workers/deviceMemory";
import { peakLoadText, today, useToday } from "../../game/today";
import { accountCars, capacity, CAR_M, type CrowdedStretch } from "../../game/boarding";
import { specOf } from "../../game/trackKinds";
import { holdsTrack, pickable } from "../../game/trainTypes";
import { carsAs, carsCap, picksFor, TRAIN_PICKS, type TrainPick } from "../../game/trainPicks";
import { fleetKind, trainFleet } from "../../game/fleets";
import { describeIssues } from "../../game/issues";
import { complexOf } from "../../game/complexView";
import { MAX_TYPED_VEHICLES, loopHalves, type LineInput, type LineStats, type StationInput } from "../../game/types";
import { display, inClickOrder, lineDraft, purposeFilter, relatedLines, selection, setDisplay, shownDayPhrase, tool } from "../../game/ui";
import { purposeBeforeTrips } from "../../game/tripText";
import { dailyRiders } from "../../map/trackHover";
import { CROWD_LOAD_FROM, CROWD_LOAD_STRONG, FULL_FLOOR } from "../../map/rendererShaders";
import { carsCost, liveMoney, moneyState } from "../../game/money";
import { Price } from "../MoneyText";
import { atStation, fullParts, fullTip, fullTitle, heldText, heldTip, heldTrains } from "../../game/capacityKinds";
import { addPassedStops, queueLineStopEdit, toggleEditStops } from "../../game/lineActions";
import { idleWhy, inactiveText } from "../../game/lineRunning";
import { repeatedEdge } from "../../game/repeatTrack";
import { brokenLineText, detourText, lineDetours, routeFaults, showFault } from "../../game/routeFaults";
import { locatePoints } from "../locate";
import { HELD_COL, HELD_STRIDE } from "../../workers/infoRows";
import { shown as pendingShown } from "../../game/pending";
import { noteHeadwayLimits, edit, linesAt, refusalText, say, stationNames, stationsById, stationsByNum, setLineCars, stepLineCars, pendingCars, world, linesById, linesByNum, rowCount, fleetOf } from "../../game/world";
import { CUTS_DEFAULT, periodAt, rowAt } from "../../game/periods";
import { linesStoppingAt } from "../../game/placeLineOrder";
import { live } from "../../map/live";
import { setListHot } from "../../map/hovered";
import { Alert, Chip, Icon, ModeIcons, Row, Segmented, shakeEl, Stepper, SwapLabel } from "../widgets";
import { PurposeSplit } from "./PurposeSplit";
import { DotHit, oneWayClass, oneWaySide, oneWayTip, SplitStopDot, stopMarkClass } from "./stopOnly";
import { RelatedStops, useTightTimes } from "./RelatedStops";
import { RenameStops } from "./RenameStops";
import { ROUND_MAX, TALL_MAX } from "../../game/relatedLayout";
import { BusInspector } from "./BusInspector";
import { locateStation } from "../locate";
import { demandView, purposeOnLine } from "../../game/demand";
import { useClockQuery } from "../useClockQuery";
import { ownsVehicles, type Vehicle } from "../../game/vehicle";
import { drawnReversed } from "../../game/northUp";
import { runStops } from "../../game/lineRuns";
import { loopDirStop, partwayReversals, turnedLine, type TurnHop, type TurnRow } from "../../game/turnedLine";
import { ScheduleButton } from "./SchedulePanel";
import { CrowdingButton } from "./CrowdingPanel";
import { LineProfile } from "./LineProfile";
import { LineTopSpeed } from "./LineTopSpeed";
import { LineFare, LineMoney } from "./LineMoney";
import type { EditOp } from "../../workers/protocol";
import { hasUpgrade, UPGRADE } from "../../game/upgrades";
import { AverageSpeed, carsBought, carsText, type Limit, rowLabel, NO_LIMITS, PastDay, Schedule, useLinePeriods, vehicleOf } from "./schedule";
import { LineTitle, useLineTitle } from "./LineTitle";
import { marksFrom, markTip, type RouteMark } from "./lineMarks";
import { StopChip, StopChipPop, stopPicksOf } from "./StopChip";
import { ExactStops, ExactToggle, RowRemoveButton, useRailRows } from "./ExactStops";
import { displayedStopCount } from "../../game/exactRows";
import { indexOfRef, refAt, withoutStop } from "./stopEdits";
import { TRACK_SPECS, TRAIN_TYPES } from "../../game/trackSpecs";

const stationsNow = (): ReadonlyMap<number, StationInput> => (world.value ? stationsByNum(world.value) : new Map());

/** Where a line waits, in words (T-031): from `TrackApi.line_delays_in`. `behind`: the part of its
 * delay spent following slower trains on shared track (kind 11, T-1924); `waits`: standing at
 * passing tracks for faster trains (kind 13, T-2231), whose places come from `lineWaits`; the rest
 * is waiting at busy track. */
interface Spot { text: string; s: number; single?: boolean }
interface Spots { spots: Spot[]; behindSpots: Spot[]; behind: number; waits: number }
function spotsFrom(d: Float64Array, v: Vehicle): Spots {
  const busy: Spot[] = [], following: Spot[] = [];
  const st = stationsNow();
  const lines = world.value ? linesByNum(world.value) : new Map<number, LineInput>();
  let behind = 0, waits = 0;
  for (let i = 0; i + 4 < d.length; i += 5) {
    const [kind, node, x, y, s] = [d[i], d[i + 1], d[i + 2], d[i + 3], d[i + 4]];
    if (kind === 13) { waits += s; continue; }
    const near = nearestStation(x, y)?.name;
    const at = node >= 0 ? st.get(node)?.name : undefined;
    if (kind === 11) behind += s;
    const ahead = kind === 11 && node >= 0 ? lines.get(node)?.name : undefined;
    const text =
      kind === 11
        ? ahead ? tr("lineInspector.behindLine", { line: ahead, vehicle: v }) : tr("lineInspector.behindSlower", { vehicle: v })
        : atStation(kind) && at
          ? tr("lineInspector.spotAt", { name: at })
          : kind === 1
            ? tr("lineInspector.spotSingle", { hasNear: !!near, near: near ?? "" })
            : tr("lineInspector.spotPlace", { kind: kind === 4 ? "junction" : kind === 5 ? "crossing" : kind === 12 ? "merge" : "track", hasNear: !!near, near: near ?? "" });
    const out = kind === 11 ? following : busy;
    const same = out.find((o) => o.text === text); // both directions, or two stretches by one station
    if (same) same.s += s;
    else out.push({ text, s, single: kind === 1 });
  }
  return { spots: busy, behindSpots: following, behind, waits };
}
const NO_SPOTS: Spots = { spots: [], behindSpots: [], behind: 0, waits: 0 };

/** T-2232: the stations a line stands at for faster trains, from `TrackApi.line_waits_in`' triples,
 * both directions summed: "At E, for Express trains". */
function waitSpotsFrom(d: Float64Array, v: Vehicle): Spot[] {
  const st = stationsNow();
  const lines = world.value ? linesByNum(world.value) : new Map<number, LineInput>();
  const by = new Map<number, { s: number; faster: string[] }>();
  for (let i = 0; i + 2 < d.length; i += 3) {
    const x = by.get(d[i]) ?? { s: 0, faster: [] };
    const name = lines.get(d[i + 1])?.name;
    if (name && !x.faster.includes(name)) x.faster.push(name);
    x.s += d[i + 2];
    by.set(d[i], x);
  }
  return [...by].map(([node, x]) => ({ text: tr("lineInspector.waitSpot", { name: st.get(node)?.name ?? "", faster: x.faster.length > 0, list: tList(x.faster), vehicle: v }), s: x.s }));
}

/** Where full track holds a line's fleet back, per row (T-517): from `TrackApi.line_row_held`. */
/** `row`: its row (T-3542: of `rows`, 3 to 5; high, medium, low for three) */
interface Held { row: number; rows: number; wait: number; place: string; head: string; name: string; tail: string; at: { id: string; lng: number; lat: number } | null; tip: string }
const rowsIn = (v: Float64Array) => Math.round(v.length / HELD_STRIDE);
function heldFrom(v: Float64Array, vehicle: Vehicle): Held[] {
  const st = stationsNow();
  const out: Held[] = [], rows = rowsIn(v);
  for (let lev = 0; lev < rows; lev++) {
    const o = lev * HELD_STRIDE;
    const wait = v[o + HELD_COL.wait];
    if (!(wait > 0)) continue;
    const kind = v[o + HELD_COL.kind];
    const node = v[o + HELD_COL.node];
    const x = v[o + HELD_COL.x];
    const y = v[o + HELD_COL.y];
    const most = v[o + HELD_COL.most];
    const cross = v[o + HELD_COL.cross];
    const s = (node >= 0 ? st.get(node) : undefined) ?? nearestStation(x, y);
    const name = s?.name ?? "";
    out.push({ row: lev, rows, wait, place: fullTitle(kind, name, vehicle), ...fullParts(kind, name, vehicle), name, at: s ? { id: s.id, lng: s.lng, lat: s.lat } : null, tip: fullTip(kind, most, vehicle, hasUpgrade(node >= 0 ? st.get(node)?.upgrades : undefined, UPGRADE.terminal), cross > 0, v[o + HELD_COL.why]) });
  }
  return out;
}

export function capsFrom(v: Float64Array): number[] {
  return Array.from({ length: rowsIn(v) }, (_, row) => (v[row * HELD_STRIDE + HELD_COL.limitS] > 0 ? v[row * HELD_STRIDE + HELD_COL.cap] : MAX_TYPED_VEHICLES));
}

/** What limits a line per row (T-679, `Limit`); null where nothing does. From `TrackApi.line_row_held`. */
export function limitsFrom(v: Float64Array, vehicle: Vehicle): (Limit | null)[] {
  const n = rowsIn(v);
  return Array.from({ length: n }, (_, lev) => {
    const o = lev * HELD_STRIDE;
    const s = v[o + HELD_COL.limitS];
    if (!(s > 0)) return null;
    const kind = v[o + HELD_COL.limitKind];
    if (kind === -1) return { s, what: null };
    const node = v[o + HELD_COL.limitNode];
    const x = v[o + HELD_COL.limitX];
    const y = v[o + HELD_COL.limitY];
    return { s, what: limitWhat(kind, node, x, y, vehicle) };
  });
}

/** The marks of one gap between stops, spread evenly down it: the diagram is not to scale. */
function RouteMarks({ marks }: { marks: RouteMark[] }) {
  return (
    <>
      {marks.map((m, k) => (
        <span class={"route-mark " + (m.crossing ? "crossing" : "junction")} style={{ "--at": (k + 1) / (marks.length + 1) }} data-tip={markTip(m)} />
      ))}
    </>
  );
}

function LoopDirection({ num, oneWay }: { num: number; oneWay: boolean }) {
  return (
    <li>
      <span class="grow">{tr("lineInspector.direction")}</span>
      <Segmented<boolean>
        options={[[true, <span data-tip={tr("lineInspector.oneWayTip")}>{tr("lineInspector.oneWay")}</span>], [false, tr("lineInspector.bothWays")]]}
        value={pendingShown(`line:${num}`, "oneWay", oneWay)}
        onChange={(next) => { if (next !== oneWay) void edit({ op: "lineOneWay", line: num, oneWay: next }); }}
      />
    </li>
  );
}

/** The round trip at the level in force, split into running, dwell, turnaround, delay (T-031) and the waits at the
 * ends, and where the delay is. `ends`: the names of the line's last and first stop, as `RowFigs.endWaits`. */
export function RoundTrip({ num, st, lev, spots: { spots: busy, behindSpots, behind: behindAll, waits: waitsAll } = NO_SPOTS, waitSpots = [], standing, ends = ["", ""] }: { num: number; st: LineStats; lev: number; spots?: Spots; waitSpots?: Spot[]; standing?: number; ends?: [string, string] }) {
  // T-798: a loop shows its lap, one way round (run both ways, the longer way's, half its round
  // trip); a circle stands the dwell at its first stop and turns nowhere, a balloon turns there
  const runs = st.loop ? 1 : 2;
  const halves = loopHalves(st) ? 2 : 1;
  const total = (st.roundTripByLevel[lev] ?? st.roundTripS) / halves;
  const turnEnds = st.turnEnds / halves;
  // T-797: a stop where trains reverse stands the turnaround both ways, not the dwell
  const reversals = st.reversals?.length ?? 0;
  // T-2919: a bus line gives its own standing time (its dwell is stood at train stations only)
  const dwell = standing ?? st.stopDwellS / halves;
  // T-3538: a loop run out and back turns at its far end as at an end of the line
  const partway = partwayReversals(st).length;
  const turn = (turnEnds + runs * (reversals - partway)) * st.turnaroundS;
  // and so does a bare track end it reverses at (B3), which is no stop
  const reversing = runs * (partway + (st.endTurns?.length ?? 0)) * st.turnaroundS;
  const delay = (st.delayS[lev] ?? 0) / halves;
  // T-1924: following slower trains, apart from waiting at busy track
  const behind = Math.min(delay, behindAll / halves);
  // T-2232: and standing at passing tracks for faster ones
  const forFaster = Math.min(delay - behind, waitsAll / halves);
  const waiting = delay - behind - forFaster;
  const endWaits = st.rows.endWaits[lev] ?? [0, 0];
  const atEnds = endWaits[0] + endWaits[1];
  const running = Math.max(0, total - dwell - turn - reversing - delay - atEnds);
  // T-2232: each delay row with its own places right under it, the largest three
  // the label is worded only for a row that shows: a bus line has none of the rail rows
  const delayRow = (key: MessageKey, v: number, places: Spot[]) => v >= 0.5 && (
    <>
      <ul class="rows"><Row label={tr(key, { vehicle: vehicleOf(st) })}>{duration(v)}</Row></ul>
      <ul class="rows sub-rows">
        {places.filter((p) => p.s >= 0.5).sort((a, b) => b.s - a.s).slice(0, 3).map((p) => (
          <Row label={p.text}>
            <span class="muted">{duration(p.s)}</span>
          </Row>
        ))}
      </ul>
    </>
  );
  return (
    <>
      <ul class="rows">
        {st.loop && <LoopDirection num={num} oneWay={st.oneWay} />}
        <Row label={tr(st.loop ? "lineInspector.lap" : "lineInspector.roundTrip")} bold>
          {duration(total)}
        </Row>
        <Row label={tr("lineInspector.running")}>{duration(running)}</Row>
        <Row label={tr("lineInspector.dwell")}>{duration(dwell)}</Row>
        {turn > 0 && <Row label={tr(st.loop ? "lineInspector.turnEnd" : "lineInspector.turnEnds")}>{duration(turn)}</Row>}
        {reversing > 0 && <Row label={tr("lineInspector.reversing")}>{duration(reversing)}</Row>}
      </ul>
      {delayRow(busy.reduce((n, p) => n + (p.single ? p.s : -p.s), 0) > 0 ? "lineInspector.busySingleTrack" : "lineInspector.busyTrack", waiting, busy)}
      {delayRow("lineInspector.behindSlower", behind, behindSpots)}
      {delayRow("lineInspector.fasterTrains", forFaster, waitSpots)}
      {delayRow("lineInspector.endWaits", atEnds, ends.map((name, i) => ({ text: tr("lineInspector.spotAt", { name }), s: endWaits[i] })))}
    </>
  );
}

/** Bullets shown at a transfer stop; the rest sit behind a "+". */
const STOP_CHIPS = 2;

/** T-1391: the line stops at stop `i`'s complex again further along or before (not the next or
 * previous stop, nor a loop's first stop at its end), so it is a transfer to itself there. */
function selfTransfer(l: LineInput, i: number): boolean {
  const members = new Set(complexOf(l.stops[i]));
  const n = l.stops.length, loop = n > 2 && l.stops[0] === l.stops[n - 1];
  const seam = (a: number, b: number) => loop && a === 0 && b === n - 1;
  return l.stops.some((s, j) => Math.abs(j - i) > 1 && members.has(s) && !seam(i, j) && !seam(j, i));
}

/** The lines stopping at stop `i`'s complex (T-549, in `linesStoppingAt`'s order), the line itself where it comes back
 * there (T-1391), leaving out `drawn` (line numbers drawn beside the line there, T-1168). */
export function transferLines(l: LineInput, i: number, drawn?: ReadonlySet<number>, noSelf = false): LineInput[] {
  const w = world.value;
  if (!w) return [];
  return linesStoppingAt(w, complexOf(l.stops[i]), (o) => !drawn?.has(o.num) && (o.id !== l.id || (!noSelf && selfTransfer(l, i))));
}

/** T-1786: bullets in two rows, the first row the longer; T-2016: each row on its own, so a pill above a
 * circle leaves no gap beside the circle. */
export function TwoRows({ lines }: { lines: LineInput[] }) {
  const k = Math.ceil(lines.length / 2);
  return (
    <span class="stop-chips2">
      <span>{lines.slice(0, k).map((o) => <Chip line={o} size="sm" />)}</span>
      <span>{lines.slice(k).map((o) => <Chip line={o} size="sm" />)}</span>
    </span>
  );
}

/** The busiest two as bullets, then `extra` (lines drawn beside it whose bullet shows at this row,
 * T-1391), the rest behind a "+" whose hover names them. */
export function StopTransfers({ l, i, drawn, extra = [], tall, noSelf }: { l: LineInput; i: number; drawn?: ReadonlySet<number>; extra?: LineInput[]; tall?: boolean; noSelf?: boolean }) {
  const others = [...transferLines(l, i, drawn, noSelf), ...extra];
  if (!others.length) return null;
  // T-1786: a tall row of the related-lines view has its bullets in two rows, in the bars' order
  const shown = others.slice(0, tall ? TALL_MAX : STOP_CHIPS), rest = others.slice(shown.length);
  return (
    <>
      {tall
        ? <TwoRows lines={shown} />
        : <span class="bullets">{shown.map((o) => <Chip line={o} size="sm" />)}</span>}
      {rest.length > 0 && <span class="stop-more" data-tip={[...new Set(rest.map((o) => o.name))].join("\n")}>+</span>}
    </>
  );
}

/** T-1272: in the Traffic view, the stops diagram's stretch widths, px: riders a day against the
 * line's own busiest stretch, so a quiet line varies as much as a busy one. */
const STRETCH_MIN_PX = 2, STRETCH_MAX_PX = 14;

/** One stretch of the stops diagram in the Traffic view: its width, px, the strength of its
 * crowding mark (0 for none, as the map's, `FULL_FLOOR`), and its hover. */
interface StretchLook { w: number; full: number; tip: string }

/** The map's crowding marks on line `num` (T-2236, `Renderer.fullStretch`), null for none. They
 * change with the boarding account's hour, so they are read again every half second and the panel
 * re-renders only when one changes. */
function useCrowded(num: number, stretches: number, on: boolean): (CrowdedStretch | null)[] {
  const read = () => Array.from({ length: on ? Math.max(0, stretches) : 0 }, (_, k) => live.overlay?.renderer.fullStretch(num, k) ?? null);
  const [crowded, setCrowded] = useState<(CrowdedStretch | null)[]>(read);
  useEffect(() => {
    let key = "";
    const tick = () => {
      const w = read(), k = w.map((x) => (x ? `${x.load.toFixed(3)}@${x.hour}` : "")).join(",");
      if (k !== key) { key = k; setCrowded(w); }
    };
    tick();
    if (!on) return;
    const h = setInterval(tick, 500);
    return () => clearInterval(h);
  }, [num, stretches, on]);
  return crowded;
}

/** The stretches' looks in the Traffic view, or null outside it or before demand has riders for the
 * line (the plain bar then). */
export function stretchLooks(l: LineInput, names: string[], crowded: (CrowdedStretch | null)[]): StretchLook[] | null {
  const n = l.stops.length, purpose = purposeFilter.value, dv = demandView.value;
  if (n < 2) return null;
  const day: number[] = [];
  for (let k = 0; k < n - 1; k++) {
    const v = dailyRiders(dv, l.id, l.stops, k, purpose);
    if (v === null) return null;
    day.push(v);
  }
  const most = Math.max(...day);
  const per = shownDayPhrase.value;
  const named = purposeOnLine(dv, l.id, purpose);
  return day.map((v, k) => {
    const c = crowded[k] ?? null;
    const full = c ? FULL_FLOOR + (1 - FULL_FLOOR) * Math.min(1, Math.max(0, (c.load - CROWD_LOAD_FROM) / (CROWD_LOAD_STRONG - CROWD_LOAD_FROM))) : 0;
    const tip = tr("lineInspector.stretch", { from: names[k], to: names[k + 1], count: v < 0.5 ? "0" : forecast(v), phrase: per, filtered: purpose !== "all", purpose: named === "all" ? "" : purposeBeforeTrips(named) })
      + (c ? `\n${peakLoadText(c)}` : "");
    return { w: STRETCH_MIN_PX + (STRETCH_MAX_PX - STRETCH_MIN_PX) * (most > 0 ? v / most : 0), full, tip };
  });
}

/** One half of a stretch of the diagram, below a stop's dot (`down`) or above the next one's. */
export function StretchHalf({ s, down }: { s: StretchLook; down: boolean }) {
  // the red edges start at PANEL_MARK_FLOOR, not the map's FULL_FLOOR: with no casing to mix from,
  // a 15% edge on the panel's background cannot be seen
  const edge = s.full > 0 ? PANEL_MARK_FLOOR + ((1 - PANEL_MARK_FLOOR) * (s.full - FULL_FLOOR)) / (1 - FULL_FLOOR) : 0;
  return <span class={"stretch " + (down ? "down" : "up") + (s.full > 0 ? " full" : "")} style={{ "--w": `${s.w.toFixed(1)}px`, "--f": s.full.toFixed(3), "--e": edge.toFixed(3) }} data-tip={s.tip} />;
}
const PANEL_MARK_FLOOR = 0.5;

/** One stop's boardings in the past 24 hours (T-446), in the stops list. */
export function StopToday({ line, i }: { line: string; i: number | number[] }) {
  const d = today.value.get(line);
  const n = d ? (Array.isArray(i) ? i : [i]).reduce((a, k) => a + (d.stops[k] ?? 0), 0) : 0;
  return <span class="n num" data-tip={d ? tr("stationInspector.boardings24", { count: count(n) }) : undefined}>{d ? count(n) : ""}</span>;
}

/** The plain stops strip; a loop's bar goes on past its ends and curves round (T-1391). */
function PlainStops({ looks, colour, loop, ends, onDblClick, children }: { looks: boolean; colour: string; loop: boolean; ends?: [boolean, boolean]; onDblClick: (e: MouseEvent) => void; children: ComponentChildren }) {
  const ul = useRef<HTMLUListElement>(null);
  useTightTimes(ul);
  return (
    <ul ref={ul} class={"stops" + (looks ? " traffic" : "") + (loop ? " loop" : "") + (ends ? " turned" : "")} style={{ "--c": colour }} onDblClick={onDblClick}>
      {(loop || ends?.[0]) && <li class="loop-end top" aria-hidden="true" />}
      {children}
      {(loop || ends?.[1]) && <li class="loop-end bottom" aria-hidden="true" />}
    </ul>
  );
}

/** The stations line `l` stops at. */
function linePlatforms(l: LineInput): StationInput[] {
  const stations = world.value ? stationsById(world.value) : new Map<string, StationInput>();
  return l.stops.map((s) => stations.get(s)).filter((s) => s !== undefined);
}
/** The one of them with the shortest platform, and the cars it fits. */
function shortestPlatform(plats: StationInput[]) {
  const short = plats.reduce((a, b) => (b.length < a.length ? b : a));
  return { short, platCap: Math.max(1, Math.floor(short.length / CAR_M)) };
}

/** Train length (T-733): 1 car up to what the line's shortest platform fits and its type's longest train. At the cap the
 * line stores 0, the most that fits, so it follows the platforms as a new line does. */
function TrainLength({ l, st }: { l: LineInput; st: LineStats }) {
  const [want, setWant] = useState<{ line: string; cars: number } | null>(null);
  const plats = linePlatforms(l);
  if (!plats.length || !st.cars) return null;
  const { short, platCap } = shortestPlatform(plats), typeCap = TRAIN_TYPES[st.type!].maxCars;
  if (typeCap <= 1) return null;
  const longest = Math.floor(Math.min(...plats.map((s) => specOf(s).platform[1])) / CAR_M);
  // the most cars now, and with the platforms as long as their track allows
  const cap = carsCap(st.type!, platCap), most = carsCap(st.type!, longest);
  const now = carsAs(st, st.type!, platCap), cars = pendingCars.value.get(l.id)?.to ?? now;
  const capText = typeCap < longest && platCap >= typeCap
    ? tr("lineInspector.typeCars", { kind: st.type, cars: carsText(typeCap) })
    : tr("lineInspector.fits", { length: length(short.length), name: short.name, cars: carsText(platCap), vehicle: vehicleOf(st) });
  // T-1893: the number between the buttons carries the hover; the buttons have none
  const m = moneyState.value;
  // T-2669: a line priced off the world list says by how much
  const rf = lineRunFactor(l.num), rfText = Math.abs(rf - 1) >= 0.005 ? "\n" + runCostLineFactor(rf) : "";
  const { rated, crush } = capacity(accountCars({ ...st, cars }));
  const tip = tr("lineInspector.carry", { cars: carsText(cars), rated: tNumber(rated), crush: tNumber(crush) }) + (m && st.type ? "\n" + trainCostLine(trainKind(m, st.type)) + rfText : "");
  // T-751: a + at the cap offers to lengthen the platforms that stop it
  const step = (d: number) => {
    const r = stepLineCars(l.id, now, cap, d);
    if (r === true) setWant(null);
    else if (d > 0 && r === false && cap < most) setWant({ line: l.id, cars: cap + 1 });
    return r;
  };
  // T-1894: a typed length past the platforms' cap goes to the cap and offers to expand them for it
  const typed = (v: number) => {
    const to = Math.round(v);
    void setLineCars(l.id, now, cap, to);
    setWant(to > cap && cap < most ? { line: l.id, cars: Math.min(to, most) } : null);
  };
  // the type can change while the offer is open
  const asked = want?.line === l.id ? Math.min(want.cars, most) : 0, offer = asked > cap ? asked : 0;
  return (
    <ul class="rows">
      <li>
        <span class="grow" data-tip={capText}>{tr("lineInspector.trainLength", { vehicle: vehicleOf(st) })}</span>
        <Stepper value={carsText(cars)} wide label={tr("lineInspector.trainLengthLabel", { vehicle: vehicleOf(st) })} onStep={step} tipValue={tip} type={{ text: String(cars), set: typed, tip }} />
      </li>
      {offer > 0 && <LongerPlatforms l={l} st={st} stations={plats} cars={cars} to={offer} onDone={() => setWant(null)} />}
    </ul>
  );
}

/** A station's name that moves the camera there and selects the station. */
function StationPlace({ at, name }: { at: { id: string; lng: number; lat: number }; name: string }) {
  return <span class="place-link" onClick={() => { locateStation(at.lng, at.lat); selection.value = { kind: "station", station: at.id }; }}>{name}</span>;
}

/** How many of `n` stations a shortened list names before "and 12 more". */
const namesShown = (n: number) => (n > 4 ? 3 : n);

/** The stations whose platforms have no room to be longer, all of them once "and 12 more" is clicked. */
function NoRoom({ stations }: { stations: StationInput[] }) {
  const [all, setAll] = useState(false);
  const n = stations.length, shown = all ? n : namesShown(n);
  const link = (i: number) => <StationPlace at={stations[i]} name={stations[i].name} />;
  const [before, after] = tr("lineInspector.andMore", { list: "\u0000", count: n - shown }).split("\u0000");
  const more = (words: string) => {
    const [, lead, text, end] = /^(\s*)(.*?)(\s*)$/.exec(words)!;
    return text && <>{lead}<span class="place-link" onClick={() => setAll(true)}>{text}</span>{end}</>;
  };
  const list = shown === n
    ? <>{tListRich(stations.map((s) => s.name), link)}</>
    : <>{more(before)}{stations.slice(0, shown).map((_, i) => <>{i > 0 && tSeries(["", ""])}{link(i)}</>)}{more(after)}</>;
  return <span class="grow">{tRich("lineInspector.noRoomToExpand", { list })}</span>;
}

/** T-751: under a train length refused for short platforms, the stops that cannot take `to` cars and
 * one button that lengthens their platforms (each a station edit, paid at once for a built station)
 * and then the trains. Refused for want of cash before anything is changed; the longer trains need every
 * station, so while any has no room the row names those and there is no button. */
function LongerPlatforms({ l, st, stations, cars, to, onDone }: { l: LineInput; st: LineStats; stations: StationInput[]; cars: number; to: number; onDone: () => void }) {
  const metres = to * CAR_M;
  const short = [...new Map(stations.filter((s) => s.length < metres).map((s) => [s.id, s])).values()];
  const [busy, setBusy] = useState(false);
  // any edit can make or take the room; the row's own are asked about once they are all in
  const quote = useClockQuery(short.length && !busy ? { what: "platformCost", nodes: short.map((s) => s.num), platform: metres } : null,
    [short.map((s) => s.num).join(","), metres, world.value?.version, busy], (d) => ({ price: d[0], noRoom: new Set(d.slice(1)) }), true);
  const btn = useRef<HTMLButtonElement>(null);
  const m = moneyState.value;
  const carsPrice = carsCost(l.id, (to - st.cars) * fleetOf(st));
  if (!short.length) return null;
  const n = short.length;
  const price = quote && quote.price;
  const need = (price ?? 0) + carsPrice;
  const minimumCash = need - 1e-6; // The car purchase allows a dollar of rounding.
  const noRoom = short.filter((s) => quote?.noRoom.has(s.num));
  const names = namesShown(n) < n ? tr("lineInspector.andMore", { list: tSeries(short.slice(0, namesShown(n)).map((s) => s.name)), count: n - namesShown(n) }) : tList(short.map((s) => s.name));
  const go = async () => {
    const have = liveMoney.value.cash;
    if (m && m.mode !== "sandbox" && need > 1e-9 && minimumCash > have) {
      // i18n-ignore
      say(describeIssues([`Money:${need.toFixed(1)}:${have.toFixed(1)}`]), true);
      shakeEl(btn.current);
      return;
    }
    setBusy(true);
    try {
      for (let i = 0; i < short.length; i++) {
        const s = short[i];
        const op: EditOp = { op: "stationProps", node: s.num, platform: metres, name: s.name };
        const a = await edit(op, true, i > 0);
        if (!a.ok) {
          // each had room alone, so one before it took this one's; the row then names it too
          if (a.issues.length) say(a.issues.some((x) => x.startsWith("Money:")) ? refusalText(op, a.issues) : tr("lineInspector.noRoomToExpand", { list: s.name }), true);
          return;
        }
      }
      // the cash was checked above, and the platform edits may have bought the cars already
      setLineCars(l.id, cars, to, to, false);
      onDone();
    } finally {
      setBusy(false);
    }
  };
  // i18n-ignore: a yes/no for the message
  const label = <span>{tRich("lineInspector.expand", { one: n === 1, priced: price !== null && price > 1e-9,
    price: price === null ? "" : <Price dollars={minimumCash * 1e6}>{money(price * 1e6)}</Price> })}</span>;
  const tip = tr("lineInspector.expandTip", { count: n, names, length: length(metres), cars: carsText(to), vehicle: vehicleOf(st) })
    + (price !== null && price <= 1e-9 ? "\n" + tr("lineInspector.free") : "")
    + (carsPrice > 0 ? "\n" + tr("lineInspector.extraCars", { price: money(carsPrice * 1e6) }) : "");
  return (
    <li class="offer">
      <span class="grow">{tr("lineInspector.tooShort", { count: n, to, vehicle: vehicleOf(st) })}</span>
      {noRoom.length > 0
        ? <NoRoom stations={noRoom} />
        : <button ref={btn} class="btn text" disabled={!quote} data-tip={tip} onClick={() => void go()} onAnimationEnd={() => btn.current?.classList.remove("shake")}>{label}</button>}
    </li>
  );
}

/** What a type of train does, on its button (T-7984). */
function trainPickTip(type: TrainPick): string {
  const { topKmh, dwellS } = TRAIN_TYPES[type];
  return [
    tr(TRAIN_PICKS[type].name),
    tr("lineInspector.typeSpeed", { speed: speed(topKmh), dwell: tNumber(dwellS) }),
    ...(type === "highSpeed" ? [tr("lineInspector.typeNormalTrack", { speed: speed(TRACK_SPECS.regular.vCapKmh) })] : []),
    tr("lineInspector.typeRiders", { riders: tNumber(capacity(accountCars({ type, cars: 1 })).rated) }),
  ].join("\n");
}

/** T-817: the line's type of train and its average speed (T-1159). A switch buys the cars the line needs as
 * that type, beyond those it has of the same pool and the spare ones; the cars it leaves stay in the depot. */
function TrainType({ l, st, lev }: { l: LineInput; st: LineStats; lev: number }) {
  const m = moneyState.value, now = pendingShown(`line:${l.num}`, "type", st.type);
  const plats = linePlatforms(l);
  const buys = (type: TrainPick) => {
    if (!m || !ownsVehicles(st) || !plats.length) return "";
    const has = trainFleet(type) === fleetKind(st) ? st.cars : 0;
    const need = fleetOf(st) * (carsAs(st, type, shortestPlatform(plats).platCap) - has);
    return need > 0 ? "\n" + carsBought(trainKind(m, type), need) : "";
  };
  const pick = (type: LineStats["type"]) => { if (type && type !== st.type) void edit({ op: "lineType", line: l.num, type }); };
  const label = tr("lineInspector.trains", { vehicle: vehicleOf(st) }), picks = picksFor(st.type);
  return (
    <ul class="rows">
      {pickable(st.type) && (
        <li>
          <span class="grow">{label}</span>
          <ModeIcons label={label} isOn={(type) => type === now} onPick={pick}
            options={picks.map((type) => ({ value: type, label: tr(TRAIN_PICKS[type].name), icon: Icon[TRAIN_PICKS[type].icon], colour: TRAIN_PICKS[type].colour, tip: trainPickTip(type) + buys(type) }))} />
        </li>
      )}
      {l.stops.length >= 2 && <AverageSpeed st={st} lev={lev} />}
    </ul>
  );
}

/** The hover on a stop's time: how fast the trains run from the stop before, and what holds them. */
function stretchTip(s: { reached: number; limit: number; why: number } | undefined, tram = false): string | undefined {
  const vehicle: Vehicle = tram ? "tram" : "train";
  if (!s) return undefined;
  const lim = speed(s.limit);
  // T-2927: on a tram line the track's cap is street tram track's 60 km/h or tram track's 80
  const track = !tram ? "track" : s.limit <= TRACK_SPECS.streetTram.vCapKmh + 0.5 ? "street" : "tram";
  // i18n-ignore: select option names; T-3405: 4 is a piece's own speed limit
  // T-3027: 5 is a ramp
  const why = s.why === 4 ? tr("lineInspector.whyLimit", { speed: lim, vehicle }) : s.why === 5 ? tr("lineInspector.whyRamp", { speed: lim, vehicle }) : tr("lineInspector.why", { why: s.why === 0 ? "top" : s.why === 1 ? track : "curve", speed: lim, vehicle }); // i18n-ignore: select option ids
  return tr("lineInspector.reach", { speed: speed(s.reached), vehicle }) + "\n" + why + (s.reached < s.limit - 1 ? "\n" + tr("lineInspector.tooClose") : "");
}

/** The schedule and crowding panel buttons beside the Schedule heading (T-3543, T-3456). */
export function ScheduleButtons({ l, st }: { l: LineInput; st: LineStats }) {
  return (
    <span class="sched-copy">
      <ScheduleButton l={l} st={st} />
      <CrowdingButton l={l} st={st} />
    </span>
  );
}

function RailLineInspector({ id }: { id: string }) {
  const w = world.value;
  const [copying, setCopying] = useState(false);
  const l = w ? linesById(w).get(id) : undefined;
  const title = useLineTitle(id, l);
  // T-3542: the line reads its row now (`lev` indexes its rows' figures, by its own hours) and asks its delays by the
  // period now, in the line's own local time (T-309), whose slot its trains run in
  const own = w?.lineStats[id], rv: Vehicle = own ? vehicleOf(own) : "train";
  const period = periodAt(lineSeconds(own));
  const lev = rowAt(own?.hours ?? CUTS_DEFAULT, rowCount(own), lineSeconds(own));
  // where it loses time to busy track, asked again after every edit and when the period turns
  const spots = useClockQuery(l ? { what: "lineDelays", line: l.num, period } : null, [l?.num, w?.version, period, rv], (d) => spotsFrom(d, rv)) ?? NO_SPOTS;
  const waitSpots = useClockQuery(l ? { what: "lineWaits", line: l.num, period } : null, [l?.num, w?.version, period, rv], (d) => waitSpotsFrom(d, rv)) ?? [];
  const heldAnswer = useClockQuery(l ? { what: "lineHeld", line: l.num } : null, [l?.num, w?.version, rv], (d) => ({ held: heldFrom(d, rv), limits: limitsFrom(d, rv), caps: capsFrom(d) }));
  const held = heldAnswer?.held ?? [], limits = heldAnswer?.limits ?? NO_LIMITS;
  if (l && heldAnswer) noteHeadwayLimits(l.id, limits.map((x) => x?.s ?? 0));
  const marks = useClockQuery(l ? { what: "lineMarks", line: l.num } : null, [l?.num, w?.version], marksFrom) ?? [];
  const showMarks = display.value.flatMarks;
  const { kind, periods } = useLinePeriods(id, l);
  const editingStops = tool.value === "line" && !!l && lineDraft.value.line === l.num;
  const plain = own?.exact && own.visits?.length ? null : l;
  const stopPicks = useClockQuery(
    plain ? { what: "lineStopPicks", line: plain.num } : null,
    [plain?.num, w?.version],
    (d) => ({ line: plain!.num, stops: plain!.stops, byIndex: stopPicksOf(d) }),
  );
  const { waypointRows } = useRailRows(plain?.num ?? -1, plain?.stops.length ?? 0, own?.vias, editingStops);
  // A gap index only holds for the world version it was picked in.
  const [pendingAt, setPendingAt] = useState<{ v: number; gap: number; gaps: number[] } | null>(null);
  useEffect(() => setPendingAt(null), [l?.num, editingStops]);
  // T-3962: the stop whose track chip's list is open
  const [chipAt, setChipAt] = useState<number | null>(null);
  useEffect(() => setChipAt(null), [l?.num]);
  // T-4259, T-7402: the stations' names typed in boxes over the stops list, until Rename or Cancel; closed when the line changes or stop editing starts
  const [renaming, setRenaming] = useState(false);
  useEffect(() => setRenaming(false), [l?.num]);
  useEffect(() => { if (editingStops) setRenaming(false); }, [editingStops]);
  // T-3089: a row's station is lit on the map while the pointer is on it; a row that goes takes the light with it
  useEffect(() => () => setListHot(null), [l?.num, w?.version]);
  // T-3232: a stop click's guessed row goes with the world that holds it
  useLayoutEffect(applyRowGuesses, [w?.version]);
  // its day so far (T-293), kept fresh while the panel is open
  useToday();
  // T-1272: the Traffic view draws the stops diagram by load, with the map's crowding marks
  const traffic = display.value.trackColour === "traffic" && !editingStops;
  const crowded = useCrowded(l?.num ?? -1, (l?.stops.length ?? 1) - 1, traffic && display.value.fullMarks);
  if (!w || !l) return null;
  const st0 = w.lineStats[l.id];
  // T-3542: the round trip and delay at the row now (`lev`)
  const st = { ...st0, roundTripByLevel: st0.rows.roundTrip as LineStats["roundTripByLevel"], delayS: st0.rows.delay as LineStats["delayS"] };
  const name = stationNames(w);
  const looks = traffic && st.status === "running" ? stretchLooks(l, l.stops.map((s) => name.get(s) ?? ""), crowded) : null;
  const times = st.fromStartByLevel[lev] ?? st.fromStartS;
  const hops = st.stretches;
  const hasFigures = st.status !== "broken" && st.status !== "owed";
  const hasTrip = l.stops.length >= 2 && hasFigures;

  const build = async () => {
    const a = await edit({ op: "constructLine", line: l.num }, false, false, "click");
    if (a.ok) sayConstructed(a, tr("lineInspector.constructed", { name: l.name, price: money(a.charge * 1e6), vehicle: vehicleOf(st) }));
  };
  const passed = editingStops ? st.passed : [];
  const pending = pendingAt?.v === w.version ? pendingAt : null;
  const sendStops = (build: (cur: string[]) => EditOp | null) => queueLineStopEdit(id, build);
  const setStops = (build: (cur: string[]) => number[] | null) =>
    sendStops((cur) => { const stops = build(cur); return stops && { op: "setStops", line: l.num, stops }; });
  const addPassed = (gaps: number[]) => {
    setPendingAt(null);
    const refs = gaps.map((gap) => [refAt(l.stops, gap), refAt(l.stops, gap + 1)] as const);
    const gapSet = new Set(gaps);
    const picked = new Set(passed.filter((p) => gapSet.has(p.gap)).map((p) => p.node));
    return addPassedStops(id, (cur, current) => {
      // Earlier edits can split a gap. A stop elsewhere on the line still counts as a pass here.
      const spans = refs.map(([from, to]) => [indexOfRef(cur, from), indexOfRef(cur, to)] as const).filter(([s, e]) => s >= 0 && e > s);
      return current.filter((p) => spans.some(([s, e]) => s <= p.gap && p.gap < e) && picked.has(p.node));
    });
  };
  const stationsText = (n: number) => tr("inspector.stations", { count: n });
  // a loop's closing row opens it: a turned line goes back to its way out (T-3021)
  // T-3122: a loop stops at every pass of a station, so the station goes with all its visits, as from the map
  const removeStop = (i: number) => {
    if (!st.loop) return stopEditAt(i, "dropStop");
    if (i > 0 && i === l.stops.length - 1) return stopEdit({ op: "openLoop", line: l.num });
    const at = refAt(l.stops, i);
    return setStops((cur) => withoutStop(cur, at));
  };
  const stopEditAt = (i: number, op: "dropStop" | "endLineAt") => {
    const at = refAt(l.stops, i);
    return sendStops((cur) => {
      const index = indexOfRef(cur, at);
      return index < 0 ? null : { op, line: l.num, index };
    });
  };
  const stopEdit = (op: EditOp) => sendStops(() => op);
  // T-2919: no question, since an undo brings the line back (track and stations stay)
  const remove = () => {
    // T-4114: gone from the map at the click, back if refused (map/lineToolAhead.ts)
    void edit({ op: "removeLine", line: l.num }, false, false, "click").then(a => {
      if (!a.ok) return;
      if (lineDraft.peek().line === l.num) live.tools?.exit();
      const selected = selection.peek();
      if (selected?.kind === "line" && selected.line === l.id) selection.value = null;
    });
  };
  const copy = async () => {
    if (copying) return;
    setCopying(true);
    try {
      const a = await edit({ op: "copyLine", line: l.num });
      if (!a.ok || a.line === undefined) return;
      // T-1894: the copy's own panel opens with its stops being edited
      const made = world.peek()?.save.lines.find((x) => x.num === a.line);
      if (made) toggleEditStops(made);
    } finally { setCopying(false); }
  };

  const shown = title.shown;
  const nStops = l.stops.length;
  // T-3025: a line turned round a loop is one row per station, its stops being edited or not (T-3109)
  const byId = stationsById(w);
  const turned = turnedLine(l.stops, st, (a, b) => !drawnReversed(byId.get(a), byId.get(b)));
  // T-1894: north (or for an east-west line, west) end on top; a loop as built
  const exactFlip = drawnReversed(byId.get(l.stops[0]), byId.get(l.stops[nStops - 1]), !!st.loop);
  const flip = !turned && exactFlip;
  // T-1894: while stops are edited a click on a stop's dot takes it out keeping the path, Shift-click
  // ends the line there, as in the group view; a stop the line needs has no click
  const takeOut = (row: TurnRow) => {
    const gone = row.occ.map((k) => refAt(l.stops, k));
    return setStops((cur) => {
      const out = new Set(gone.map((r) => indexOfRef(cur, r)));
      const left = cur.filter((_, k) => !out.has(k));
      // T-3050: a loop's first station going takes the closing stop too; the line closes again on its new first stop
      if (left.length && left[0] !== left[left.length - 1]) left.push(left[0]);
      return left.map(Number);
    });
  };
  const dotClick = (i: number, row?: TurnRow): { tip: string; click: (e: MouseEvent) => void } | null => {
    if (row) {
      if (!editingStops || turned!.rows.length <= 2 || st.reversals?.some((k) => row.occ.includes(k))) return null;
      return { tip: tr("busInspector.removeStop", { name: name.get(l.stops[i]) ?? "" }), click: () => void takeOut(row) };
    }
    const end = i === 0 || i === nStops - 1, loop = !!st.loop;
    if (!editingStops || nStops <= 2 || st.reversals?.includes(i) || (loop && (end || nStops <= 3))) return null;
    const here = name.get(l.stops[i]) ?? "";
    const again = loop && l.stops.filter((s) => s === l.stops[i]).length > 1;
    return {
      tip: tr("busInspector.removeStop", { name: here }) + (end || loop || nStops < 3 || mobileDevice() ? "" : "\n" + tr("lineInspector.shiftEnd")),
      click: (e) => {
        if (again) return void removeStop(i);
        void stopEditAt(i, e.shiftKey && !end && !loop ? "endLineAt" : "dropStop");
      },
    };
  };
  // the station the line passes at a side line's stop (related lines while stops are edited)
  const adder = (station: string): number | null => {
    const members = new Set(complexOf(station));
    return passed.find((x) => members.has(String(x.node)))?.node ?? null;
  };
  // T-1168: stop `i`'s row; `drawn` (in the related-lines view) are the lines drawn beside the line
  // there, `bullets` those of them whose bullet shows here
  const stopRow = (i: number, drawn?: ReadonlySet<number>, bullets?: LineInput[], row?: TurnRow) => {
    const s = l.stops[i];
    // T-4178: a turn partway is marked only where it limits the line, with the trains an hour it lets it run
    const revs = partwayReversals(st);
    const revTph = (row ? row.occ.some((k) => revs.includes(k)) : revs.includes(i)) ? world.value?.turnLimits.get(l.id)?.get(Number(s)) : undefined;
    const xfer = complexOf(s).some((m) => linesAt(m).some((o) => o.id !== l.id)) || (!row && selfTransfer(l, i));
    const tall = !!drawn && transferLines(l, i, drawn).length > ROUND_MAX;
    // the stretches above and below the row, and the time from the stop on top
    let above = flip ? (i < nStops - 1 ? i : -1) : i - 1, below = flip ? i - 1 : (i < nStops - 1 ? i : -1);
    const total = times[nStops - 1] ?? 0;
    let t = flip ? (i < nStops - 1 && times[i] !== undefined ? total - times[i] : undefined) : i > 0 ? times[i] : undefined;
    // a turned line's rows follow its walk from the first pass: the stretch above a row is the one into its first pass
    if (row) {
      above = row.first ? -1 : i > 0 ? i - 1 : nStops - 2;
      below = row.last ? -1 : i;
      t = i > 0 ? times[i] : undefined;
      // T-3050: a loop above the stem puts the walk's start partway down the list: times run from the top row
      if (times.length && turned?.start !== undefined) {
        const at = (k: number) => (k <= nStops - 1 ? times[k] : total + (times[k - nStops + 1] ?? 0)) ?? 0;
        const pos = (k: number) => (k >= turned.start! ? k : k + nStops - 1);
        t = row.first ? undefined : at(pos(i)) - at(turned.start);
      }
    }
    const dot = dotClick(i, row);
    const only = st.stopOnly?.[s] ?? 0;
    const runs = st.stopRuns?.[s] ?? 3;
    const oneWay = oneWaySide(st, s, flip);
    // while stops are edited a click on the dot takes the stop out instead
    const canSplit = !editingStops && runs !== 0;
    const dirLabels: [string, string] = st.loop
      ? [
          tr("schedulePanel.via", { station: name.get(loopDirStop(l.stops, runStops(l.stops, st.backRun, 0), st)) ?? "" }),
          tr("schedulePanel.via", { station: name.get(loopDirStop(l.stops, runStops(l.stops, st.backRun, 1), st)) ?? "" }),
        ]
      : [tr("schedulePanel.to", { station: name.get(l.stops[nStops - 1] ?? "") ?? "" }), tr("schedulePanel.to", { station: name.get(l.stops[0] ?? "") ?? "" })];
    const pickIdx = row ? row.occ.find((k) => stopPicks?.byIndex[k]) ?? i : i;
    const picks = stopPicks && stopPicks.line === l.num && stopPicks.stops[pickIdx] === s ? stopPicks.byIndex[pickIdx] : undefined;
    const chipName = (m: string) => name.get(m) ?? "";
    return (
      <li class={(xfer ? "xfer" : "") + (tall ? " tall" : "") + stopMarkClass(only, canSplit) + oneWayClass(oneWay)} data-r={drawn ? true : undefined}
        data-stop={i} data-station={s} onMouseEnter={() => setListHot({ stations: complexOf(s) })} onMouseLeave={() => setListHot(null)}>
        {row?.arc && <i class={"arc " + row.arc} aria-hidden="true" />}
        {row?.arc === "end" && st.oneWay && <i class="dir" aria-hidden="true" />}
        {looks && !drawn && above >= 0 && looks[above] && <StretchHalf s={looks[above]} down={false} />}
        {looks && !drawn && below >= 0 && looks[below] && <StretchHalf s={looks[below]} down />}
        <SplitStopDot packed={only} flip={flip} runs={runs} editable={canSplit} dirLabels={dirLabels} oneWay={oneWayTip(st, oneWay)}
          onSet={(run, kind) => void stopEdit({ op: "stopOnly", line: l.num, station: Number(s), run, kind })} />
        {/* the split control's halves carry the one-way hover where it shows; otherwise the hit area does */}
        {(dot || !(canSplit || only)) && <DotHit oneWay={oneWayTip(st, oneWay)} tip={dot?.tip} onClick={dot?.click} />}
        <span class="grow">
          <span class="stop-name" onClick={() => { selection.value = { kind: "station", station: s }; }}>
            {name.get(s)}
          </span>
          {picks && <StopChip p={picks} stop={s} colour={shown} name={chipName} byId={(m) => byId.get(m)} open={chipAt === i} onOpen={(o) => setChipAt(o ? i : null)} />}
          {t !== undefined && <span class="t muted num" data-tip={stretchTip(hops[above], st.tram)}>{duration(t)}</span>}
          {revTph !== undefined && (
            <span class="rev-stop" data-tip={tr("lineInspector.reverseTip", { time: duration(st.turnaroundS), vehicle: vehicleOf(st), n: Math.floor(revTph * 10) / 10 })}>
              <Icon.uturn />
            </span>
          )}
        </span>
        {picks && chipAt === i && (
          <StopChipPop p={picks} stop={s} colour={shown} name={chipName} byId={(m) => byId.get(m)} onClose={() => setChipAt(null)}
            pick={(heading, at) => void stopEdit({ op: "stopPick", line: l.num, station: Number(s), heading, at: Number(at) })} />
        )}
        <StopTransfers l={l} i={i} drawn={drawn} extra={bullets} tall={tall} noSelf={!!row} />
        <StopToday line={l.id} i={row ? row.occ : i} />
        {showMarks && (
          <RouteMarks marks={(row ? row.gaps : [{ gap: flip ? i - 1 : i, reverse: flip }]).flatMap(({ gap, reverse }) => {
            const ms = marks.filter((m) => m.gap === gap);
            return reverse ? ms.reverse() : ms;
          })} />
        )}
        {editingStops && row?.turn && (
          <button class="btn icon mini" data-tip={tr("lineInspector.openLoop")} aria-label={tr("lineInspector.openLoop")} onClick={() => void stopEdit({ op: "openLoop", line: l.num })}>
            <Icon.uturn />
          </button>
        )}
        {editingStops && (
          <RowRemoveButton name={name.get(s) ?? ""} tip={!row && st.loop && i > 0 && i === nStops - 1 ? tr("lineInspector.openLoop") : undefined}
            onClick={() => (row ? void takeOut(row) : removeStop(i))} />
        )}
      </li>
    );
  };
  // T-4896: an exact line is a plain numbered list in running order, with no related lines or flat junction marks
  const exact = plain ? null : st.visits;
  const related = relatedLines.value && nStops >= 2 && !exact;
  // T-1391: a loop shows each station once, its bar going on past both ends; while its stops are
  // edited the last row stays, holding the button that opens the loop
  const loopOnce = !!st.loop && !editingStops && nStops > 2;
  // T-646, T-4984: after stop `i` (or turned row), the line's waypoints in its hop(s) (always) and, while stops are
  // edited, the stations the line passes before the next
  const afterStop = (target: number | TurnRow, inArc = false) => {
    const drop = (index: number) => void stopEdit({ op: "dropVia", line: l.num, index });
    const isRow = typeof target !== "number";
    const key = isRow ? target.i : target;
    const rowHops: TurnHop[] = isRow ? target.gaps : [{ gap: target, reverse: flip }];
    if (!rowHops.length) return null;
    const gaps = rowHops.map((h) => h.gap);
    const viaRows = rowHops.flatMap(({ gap, reverse }) => {
      const forward = waypointRows(0, gap, reverse, inArc, drop);
      const back = gap + 1 < nStops ? waypointRows(1, nStops - 2 - gap, !reverse, inArc, drop) : [];
      return reverse ? back.concat(forward) : forward.concat(back);
    });
    // T-3007: a station a side line stops at counts too, though it also has its own row in related lines
    const rawHere = editingStops
      ? rowHops.flatMap(({ gap, reverse }) => {
          const ps = passed.filter((p) => p.gap === gap);
          return reverse ? ps.reverse() : ps;
        })
      : [];
    const seen = new Set<number>();
    const here = rawHere.filter((p) => !seen.has(p.node) && (seen.add(p.node), true));
    const hasHop = gaps.some((g) => g + 1 < nStops);
    const passedRows = (!here.length || !hasHop) ? null : (() => {
      // Add and Cancel take the clicked row's place, Add stretched over where the pointer is, so a double
      // click lands on Add; the stations are listed below (T-1489)
      return pending?.gap === key
        ? <>
          <li class="passed confirm">
            {inArc && <i class="arc mid" aria-hidden="true" />}
            <button class="btn text mini grow" onClick={() => void addPassed(gaps)}>{tr("lineInspector.add", { stations: stationsText(here.length) })}</button>
            <button class="btn text mini" onClick={() => setPendingAt(null)}>{tr("lineInspector.cancel")}</button>
          </li>
          {here.map((p) => (
            <li class="adding">{inArc && <i class="arc mid" aria-hidden="true" />}<span class="grow"><span class="stop-name">+ {name.get(String(p.node)) ?? ""}</span></span></li>
          ))}
        </>
        : pending === null && (
          <li class="passed">
            {inArc && <i class="arc mid" aria-hidden="true" />}
            <button class="btn text mini" data-tip={tr("lineInspector.addTip", { names: tList(here.map((p) => name.get(String(p.node)) ?? "")) })} onClick={() => setPendingAt({ v: w.version, gap: key, gaps })} onDblClick={() => void addPassed(gaps)}>
              <Icon.plus />{tr("lineInspector.passed", { stations: stationsText(here.length) })}
            </button>
          </li>
        );
    })();
    if (!viaRows.length && !passedRows) return null;
    return <>{viaRows}{passedRows}</>;
  };
  const onListDblClick = (e: MouseEvent) => { if (pending !== null && (e.target as Element).closest("li.adding")) void addPassed(pending.gaps); };
  const openRename = () => {
    if (!editingStops) return setRenaming(true);
    inClickOrder(() => {
      if (tool.peek() !== "line" || lineDraft.peek().line !== l.num) return;
      live.tools?.exit();
      setRenaming(true);
    });
  };
  // T-670: the stops editor sits at the top while stops are being edited, else after the day's figures
  const stopsBlock = (
    <>
      <div class="h divided">
        {tr("lineInspector.stops")}
        {nStops >= 2 && !renaming && !exact && (
          <button class={"btn icon mini related-toggle" + (related ? " on" : "")} data-tip={tr(related ? "lineInspector.hideRelated" : "lineInspector.showRelated")}
            aria-label={tr(related ? "lineInspector.hideRelated" : "lineInspector.showRelated")} aria-pressed={related} onClick={() => (relatedLines.value = !relatedLines.value)}>
            <Icon.related />
          </button>
        )}
        {marks.length > 0 && !renaming && !exact && (
          <button class={"btn icon mini related-toggle" + (showMarks ? " on" : "")} data-tip={tr(showMarks ? "lineInspector.hideMarks" : "lineInspector.showMarks")}
            aria-label={tr(showMarks ? "lineInspector.hideMarks" : "lineInspector.showMarks")} aria-pressed={showMarks} onClick={() => setDisplay("flatMarks", !showMarks)}>
            <Icon.routeMarks />
          </button>
        )}
        {!renaming && l.stops.length > 0 && (
          <button class="btn icon mini rename-toggle" data-tip={tr("lineInspector.renameStations") + "\n" + tr("lineInspector.renamePaste")} aria-label={tr("lineInspector.renameStations")} onClick={openRename}>
            <Icon.rename />
          </button>
        )}
        {holdsTrack(st.type) && (editingStops || st.exact) && !renaming && <ExactToggle line={l.num} on={!!st.exact} send={stopEdit} />}
        {!renaming && !(editingStops && exact) && <span class="right muted small">{tr("cityDetails.boardingsToday")}</span>}
      </div>
      {renaming ? (
        <RenameStops colour={shown} onClose={() => setRenaming(false)}
          order={(turned ? turned.rows.map((row) => row.i) : flip ? l.stops.map((_, k) => nStops - 1 - k) : l.stops.map((_, i) => i)).map((i) => l.stops[i])} />
      ) : exact ? (
        <ExactStops line={l.id} lineNum={l.num} visits={exact} flip={exactFlip} colour={shown} name={name} editing={editingStops} vias={st.vias}
          onDropVia={(index) => void stopEdit({ op: "dropVia", line: l.num, index })}
          onDropStop={(run, index) => void stopEdit({ op: "dropExactStop", line: l.num, run, index })} />
      ) : related ? (
        <div class={turned ? "turned-rel" : ""} onDblClick={onListDblClick}>
          <RelatedStops l={l} stopS={st.stopS[0]} colour={shown} loop={loopOnce && !turned} flip={flip} rows={turned?.rows}
            lRow={turned ? (k, drawn, marks) => stopRow(turned.rows[k].i, drawn, marks, turned.rows[k]) : stopRow}
            after={(editingStops || !!st.vias?.length) ? (turned ? (k) => afterStop(turned.rows[k], turned.rows[k].arc === "start" || turned.rows[k].arc === "mid") : afterStop) : undefined}
            adder={editingStops ? adder : undefined} onAdd={(node) => void stopEdit({ op: "stopPassed", line: l.num, station: node })}
            transfers={(i, drawn) => (turned ? transferLines(l, turned.rows[i].i, drawn, true) : transferLines(l, i, drawn))} />
        </div>
      ) : <PlainStops looks={!!looks} colour={shown} loop={loopOnce && !turned} ends={turned ? [turned.tipTop, turned.tipBottom] : undefined} onDblClick={onListDblClick}>
        {turned
          ? turned.rows.map((row) => <>{stopRow(row.i, undefined, undefined, row)}{afterStop(row, row.arc === "start" || row.arc === "mid")}</>)
          : flip
          ? l.stops.map((_, k) => { const i = nStops - 1 - k; return <>{stopRow(i)}{i > 0 && afterStop(i - 1)}</>; })
          : l.stops.map((_, i) => (loopOnce && i === nStops - 1 ? null : <>
            {stopRow(i)}
            {afterStop(i)}
          </>))}
      </PlainStops>}
    </>
  );

  const why = idleWhy(l.id);
  const broken = why?.kind === "broken";
  const fault = broken ? routeFaults.value.get(l.num) : undefined;
  const problem = broken && brokenLineText(w, st, fault);
  const detours = lineDetours.value;

  return (
    <>
      <LineTitle l={l} t={title} />
      <LineSub flush construct={why?.kind === "notBuilt" ? { num: l.num, build, kind: st.tram ? "tram" : "line" } : null}>
        <span class="line-summary">{tr(hasFigures ? "lineInspector.sub" : "lineInspector.brokenSub", { kind: st.type, count:displayedStopCount(l, st), distance: distance(st.km * 1000) })}</span>
      </LineSub>
      {!broken && detours?.line === l.num && detours.rows.map(d => (
        <div class="sub muted flush">
          <button class="btn icon mini fault-locate" data-tip={tr("lineTitle.show")} aria-label={tr("lineTitle.show")} onClick={() => locatePoints(d.points, 15)}><Icon.locate /></button>
          {detourText(w, d, st.tram)}
        </div>
      ))}
      {why?.kind === "inactive" && <div class="sub muted">{inactiveText(w, l)}</div>}
      {problem && (
        <>
          <ul class="alerts"><Alert>
            {fault && <button class="btn icon mini fault-locate" data-tip={tr("lineTitle.show")} aria-label={tr("lineTitle.show")} onClick={() => showFault(fault)}><Icon.locate /></button>}
            <span class="crowd-bad">{problem[0]}</span>
            {problem[1] && <div class="detail"><small>{problem[1]}</small></div>}
          </Alert></ul>
          {st.issue === "NoLapBack" && <ul class="rows"><LoopDirection num={l.num} oneWay={false} /></ul>}
        </>
      )}

      {st.status !== "broken" && repeatedEdge(st) !== null && (
        <ul class="alerts"><Alert tip={tr("lineInspector.repeatTrackTip", { vehicle: vehicleOf(st) })}>{tr("lineInspector.repeatTrack")}</Alert></ul>
      )}

      <div class="line-stop-actions">
        <button class={"btn text" + (editingStops ? " on" : "")} data-guide={editingStops ? undefined : "stops"} data-tip={tipKeys(tr(editingStops ? "lineInspector.finishTip" : "lineInspector.editTip"))} onClick={() => toggleEditStops(l)}><Icon.pencil /><SwapLabel on={editingStops} off={tr("lineInspector.editStops")} onText={tr("lineInspector.stopEditing")} /></button>
        <button class="btn text" onClick={() => void copy()} disabled={copying}>{tr("busInspector.copy")}</button>
        <button class="btn text danger" onClick={remove}>{tr("busInspector.deleteYes")}</button>
      </div>
      {editingStops && stopsBlock}

      <Schedule l={l} st={st} limits={limits} caps={heldAnswer?.caps} crowd={periods} canAuto={hasTrip} copy={<ScheduleButtons l={l} st={st} />} />
      {st.status !== "broken" && <TrainType l={l} st={st} lev={lev} />}
      {st.status !== "broken" && <TrainLength l={l} st={st} />}
      {st.status === "running" && held.length > 0 && (
        <ul class="alerts">
          {[...new Set(held.map((h) => h.place))].map((place) => {
            const hs = held.filter((h) => h.place === place), h0 = hs[0];
            return (
              <Alert tip={h0.tip}>
                {h0.head}{h0.at ? <StationPlace at={h0.at} name={h0.name} /> : <span>{h0.name}</span>}{h0.tail}
                {hs.filter((h) => heldTrains(h.wait) > 0).map((h) => <div class="detail" data-tip={h.tip + "\n" + heldTip(vehicleOf(st))}>{tr("lineInspector.heldLevel", { level: rowLabel(h.rows, h.row), text: heldText(h.wait, vehicleOf(st)) })}</div>)}
              </Alert>
            );
          })}
        </ul>
      )}

      {st.status === "running" && <div class="line-day"><PastDay l={l} st={st} periods={periods} kind={kind} extra={<PurposeSplit scope={[{ line: l.id }]} unit={tr("lineInspector.ridersUnit")} />} /></div>}

      {!editingStops && stopsBlock}
      {hasTrip && <RoundTrip num={l.num} st={st} lev={lev} spots={spots} waitSpots={waitSpots} ends={[name.get(l.stops[l.stops.length - 1]) ?? "", name.get(l.stops[0]) ?? ""]} />}
      {hasTrip && <LineTopSpeed l={l} st={st} />}
      {hasTrip && <LineProfile l={l} version={w.version} />}
      {st.status !== "broken" && <LineFare l={l} />}
      {st.status === "running" && <LineMoney num={l.num} vehicle={vehicleOf(st)} />}
    </>
  );
}

/** A bus line (T-1464) has its own, shorter panel; a rail line's is above. */
export function LineInspector({ id }: { id: string }) {
  return world.value?.lineStats[id]?.bus ? <BusInspector id={id} /> : <RailLineInspector id={id} />;
}
