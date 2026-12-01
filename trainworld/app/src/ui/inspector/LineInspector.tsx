// The line inspector (SPEC 6.3, 8).

import { ConstructButton } from "./ConstructButton";
import type { ComponentChildren } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { applyRowGuesses } from "./stopRowGuess";
import { nearestStation } from "../../game/places";
import { demandAt, lineSeconds } from "../../game/clock";
import { count, distance, duration, forecast, length, money, runCostLineFactor, speed, trainCostLine, trainKind } from "../../game/format";
import { lineRunFactor } from "../../game/regionMoney";
import { t as tr, tList, tNumber, tSeries } from "../../i18n";
import { mobileDevice } from "../../workers/deviceMemory";
import { peakLoadText, today, useToday } from "../../game/today";
import { CAR_M, CRUSH_PER_CAR, PLATFORM_MAX_M, RATED_PER_CAR, type CrowdedStretch } from "../../game/boarding";
import { describeIssues } from "../../game/issues";
import { oneEach, stationNodes } from "../../game/links";
import { complexOf } from "../../game/complexView";
import { DEMAND_INDEX, loopHalves, planStopsOf, type LineInput, type LineStats, type StationInput } from "../../game/types";
import { display, lineDraft, purposeFilter, relatedLines, selection, setDisplay, shownDayPhrase, tool, TRAM_PLATFORM } from "../../game/ui";
import { purposeName } from "../../game/purposes";
import { dailyRiders } from "../../map/trackHover";
import { CROWD_LOAD_FROM, CROWD_LOAD_STRONG, FULL_FLOOR } from "../../map/rendererShaders";
import { liveMoney, moneyState } from "../../game/money";
import { fullParts, fullTip, fullTitle, heldText, heldTip, heldTrains } from "../../game/capacityKinds";
import { toggleEditStops } from "../../game/lineActions";
import { repeatedEdge } from "../../game/repeatTrack";
import { runsAgainstOneWay } from "../../game/oneWay";
import { gameStamp, queryClock } from "../../workers/clockClient";
import { shown as pendingShown } from "../../game/pending";
import { noteHeadwayLimits, edit, linesAt, say, stationNames, stationsById, stationsByNum, stepLineCars, pendingCars, world, linesById, linesByNum, queueStopEdit, rowCount, fleetOf, lineIndicesAt } from "../../game/world";
import { CUTS_DEFAULT, periodAt, rowAt } from "../../game/periods";
import { live } from "../../map/live";
import { setListHot } from "../../map/hovered";
import { Alert, Check, Chip, Icon, Row, Segmented, shakeEl, Stepper, SwapLabel } from "../widgets";
import { PurposeSplit } from "./PurposeSplit";
import { SplitStopDot } from "./stopOnly";
import { RelatedStops, useTightTimes } from "./RelatedStops";
import { RenameStops } from "./RenameStops";
import { ROUND_MAX, TALL_MAX } from "../../game/relatedLayout";
import { BusInspector } from "./BusInspector";
import { locateStation } from "../locate";
import { demandView } from "../../game/demand";
import { useClockQuery } from "../useClockQuery";
import type { Vehicle } from "../../game/vehicle";
import { drawnReversed } from "../../game/northUp";
import { partwayReversals, turnedLine, type TurnRow } from "../../game/turnedLine";
import { ScheduleButton } from "./SchedulePanel";
import { CrowdingButton } from "./CrowdingPanel";
import { LineProfile } from "./LineProfile";
import { LineTopSpeed } from "./LineTopSpeed";
import { LineFare, LineMoney } from "./LineMoney";
import type { EditOp } from "../../workers/protocol";
import { hasUpgrade, UPGRADE, upgradeUpkeep } from "../../game/upgrades";
import { AverageSpeed, carsBought, carsText, type Limit, rowLabel, NO_LIMITS, PastDay, Schedule, useLinePeriods, vehicleOf } from "./schedule";
import { LineTitle, useLineTitle } from "./LineTitle";
import { StopChip, StopChipPop } from "./StopChip";
import { exactRows, ExactStops, ExactToggle } from "./ExactStops";
import { TRACK_SPECS } from "../../game/trackKinds";

const stationsNow = (): ReadonlyMap<number, StationInput> => (world.value ? stationsByNum(world.value) : new Map());

/** Where a line waits, in words (T-031): from `TrackApi.line_delays`. `behind`: the part of its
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
        : (kind === 2 || kind === 3 || kind === 6 || kind === 8 || kind === 9 || kind === 10 || kind === 14) && at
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

/** T-2232: the stations a line stands at for faster trains, from `TrackApi.line_waits`' triples,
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

/** Where full track holds a line's fleet back, per level (T-517): from `TrackApi.line_held`. */
/** `row`: its row (T-3542: of `rows`, 3 to 5; high, medium, low for three) */
interface Held { row: number; rows: number; wait: number; place: string; head: string; name: string; tail: string; at: { id: string; lng: number; lat: number } | null; tip: string }
/** T-3542: `line_held` holds 13 numbers a row (`line_row_held` for four or five rows). */
const rowsIn = (v: Float64Array) => Math.round(v.length / 13);
function heldFrom(v: Float64Array, vehicle: Vehicle): Held[] {
  const st = stationsNow();
  const out: Held[] = [], rows = rowsIn(v);
  for (let lev = 0; lev < rows; lev++) {
    const [wait, kind, node, x, y, , most] = v.subarray(7 * lev, 7 * lev + 7);
    if (!(wait > 0)) continue;
    const s = (node >= 0 ? st.get(node) : undefined) ?? nearestStation(x, y);
    const name = s?.name ?? "";
    out.push({ row: lev, rows, wait, place: fullTitle(kind, name, vehicle), ...fullParts(kind, name, vehicle), name, at: s ? { id: s.id, lng: s.lng, lat: s.lat } : null, tip: fullTip(kind, most, vehicle, hasUpgrade(node >= 0 ? st.get(node)?.upgrades : undefined, UPGRADE.terminal)) });
  }
  return out;
}

/** What limits a line per row (T-679, `Limit`); null where nothing does. From the tail of
 * `TrackApi.line_held` (`line_row_held`). */
export function limitsFrom(v: Float64Array, vehicle: Vehicle): (Limit | null)[] {
  const st = stationsNow(), n = rowsIn(v);
  return Array.from({ length: n }, (_, lev) => {
    const [s, kind, node, x, y] = v.subarray(7 * n + 5 * lev, 7 * n + 5 + 5 * lev);
    if (!(s > 0)) return null;
    const name = ((node >= 0 ? st.get(node) : undefined) ?? nearestStation(x, y))?.name ?? "";
    const capS = v[12 * n + lev];
    return { s, what: fullParts(kind, name, vehicle).head + name, capS: capS > 0 ? capS : s };
  });
}

/** A flat junction or flat crossing on the route (T-629): `TrackApi.line_marks`, after the stop
 * `gap` and drawn on the stops diagram between it and the next. */
interface RouteMark { crossing: boolean; gap: number; near: string; others: string[] }
function marksFrom(d: Float64Array): RouteMark[] {
  const lines = world.value ? linesByNum(world.value) : new Map<number, LineInput>();
  const out: RouteMark[] = [];
  for (let i = 0; i + 5 < d.length; ) {
    const n = d[i + 5];
    const others = Array.from(d.subarray(i + 6, i + 6 + n), (o) => lines.get(o)?.name ?? tr("lineInspector.lineNum", { num: o }));
    out.push({ crossing: d[i] === 5, gap: d[i + 1], near: nearestStation(d[i + 3], d[i + 4])?.name ?? "", others });
    i += 6 + n;
  }
  return out;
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

function markTip(m: RouteMark): string {
  return tr(m.crossing ? "lineInspector.flatCrossing" : "lineInspector.flatJunction", { hasNear: !!m.near, near: m.near, hasOthers: m.others.length > 0, list: tSeries(m.others) });
}

/** The round trip at the level in force, split into running, dwell, turnaround and delay (T-031),
 * and where the delay is. */
export function RoundTrip({ num, st, lev, stops, spots: { spots: busy, behindSpots, behind: behindAll, waits: waitsAll } = NO_SPOTS, waitSpots = [], standing }: { num: number; st: LineStats; lev: number; stops: number; spots?: Spots; waitSpots?: Spot[]; standing?: number }) {
  // T-798: a loop shows its lap, one way round (run both ways, the longer way's, half its round
  // trip); a circle stands the dwell at its first stop and turns nowhere, a balloon turns there
  const runs = st.loop ? 1 : 2;
  const halves = loopHalves(st) ? 2 : 1;
  const total = (st.roundTripByLevel[lev] ?? st.roundTripS) / halves;
  // T-797: a stop where trains reverse stands the turnaround both ways, not the dwell
  const reversals = st.reversals?.length ?? 0;
  // T-2919: a bus line gives its own standing time (its dwell is stood at train stations only)
  const dwell = standing ?? runs * Math.max(0, stops - 2 - reversals) * st.dwellS + (st.loop === "circle" ? st.dwellS : 0);
  // T-3538: a loop run out and back turns at its far end as at an end of the line
  const partway = partwayReversals(st).length;
  const turn = (st.loop === "circle" ? 0 : st.loop === "balloon" ? st.turnaroundS : 2 * st.turnaroundS) + runs * (reversals - partway) * st.turnaroundS;
  // and so does a bare track end it reverses at (B3), which is no stop
  const reversing = runs * (partway + (st.endTurns?.length ?? 0)) * st.turnaroundS;
  const delay = (st.delayS[lev] ?? 0) / halves;
  // T-1924: following slower trains, apart from waiting at busy track
  const behind = Math.min(delay, behindAll / halves);
  // T-2232: and standing at passing tracks for faster ones
  const forFaster = Math.min(delay - behind, waitsAll / halves);
  const waiting = delay - behind - forFaster;
  const running = Math.max(0, total - dwell - turn - reversing - delay);
  // T-2232: each delay row with its own places right under it, the largest three
  const delayRow = (label: string, v: number, places: Spot[]) => v >= 0.5 && (
    <>
      <ul class="rows"><Row label={label}>{duration(v)}</Row></ul>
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
        {st.loop && (
          <li>
            <span class="grow">{tr("lineInspector.direction")}</span>
            <Segmented<boolean>
              options={[[true, <span data-tip={tr("lineInspector.oneWayTip")}>{tr("lineInspector.oneWay")}</span>], [false, tr("lineInspector.bothWays")]]}
              value={pendingShown(`line:${num}`, "oneWay", st.oneWay)}
              // T-3835: one-way track takes this loop round one way only
              disabled={(v) => !v && !!st.oneWayByTrack}
              tips={(v) => (!v && st.oneWayByTrack ? tr("lineInspector.oneWayTrack") : undefined)}
              onChange={(oneWay) => { if (oneWay !== st.oneWay) void edit({ op: "lineOneWay", line: num, oneWay }); }}
            />
          </li>
        )}
        <Row label={tr(st.loop ? "lineInspector.lap" : "lineInspector.roundTrip")} bold>
          {duration(total)}
        </Row>
        <Row label={tr("lineInspector.running")}>{duration(running)}</Row>
        <Row label={tr("lineInspector.dwell")}>{duration(dwell)}</Row>
        {turn > 0 && <Row label={tr(st.loop ? "lineInspector.turnEnd" : "lineInspector.turnEnds")}>{duration(turn)}</Row>}
        {reversing > 0 && <Row label={tr("lineInspector.reversing")}>{duration(reversing)}</Row>}
      </ul>
      {delayRow(tr(busy.reduce((n, p) => n + (p.single ? p.s : -p.s), 0) > 0 ? "lineInspector.busySingleTrack" : "lineInspector.busyTrack"), waiting, busy)}
      {delayRow(tr("lineInspector.behindSlower", { vehicle: vehicleOf(st) }), behind, behindSpots)}
      {delayRow(tr("lineInspector.fasterTrains", { vehicle: vehicleOf(st) }), forFaster, waitSpots)}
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

/** The lines stopping at stop `i`'s complex (T-549), busiest there first by their boardings in the
 * past 24 hours, the line itself where it comes back there (T-1391), leaving out `drawn` (line
 * numbers drawn beside the line there, T-1168). */
export function transferLines(l: LineInput, i: number, drawn?: ReadonlySet<number>, noSelf = false): LineInput[] {
  const w = world.value;
  const members = new Set(complexOf(l.stops[i]));
  const d = today.value;
  const riders = (o: LineInput) => o.stops.reduce((n, s, k) => n + (members.has(s) ? (d.get(o.id)?.stops[k] ?? 0) : 0), 0);
  if (!w) return [];
  // T-4125: the lines stopping in the complex from the stations' index, in the save's order (as a scan of every line)
  const at = lineIndicesAt(w), idx = new Set<number>();
  for (const s of members) for (const k of at.get(s) ?? []) idx.add(k);
  const self = w.save.lines.findIndex((o) => o.id === l.id);
  if (self >= 0) idx.add(self);
  return [...idx].sort((a, b) => a - b).map((k) => w.save.lines[k])
    .filter((o) => !drawn?.has(o.num) && (o.id === l.id ? !noSelf && selfTransfer(l, i) : o.stops.some((s) => members.has(s))))
    .map((o) => ({ o, n: riders(o) })).sort((a, b) => b.n - a.n).map((x) => x.o);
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
  return day.map((v, k) => {
    const c = crowded[k] ?? null;
    const full = c ? FULL_FLOOR + (1 - FULL_FLOOR) * Math.min(1, Math.max(0, (c.load - CROWD_LOAD_FROM) / (CROWD_LOAD_STRONG - CROWD_LOAD_FROM))) : 0;
    const tip = tr("lineInspector.stretch", { from: names[k], to: names[k + 1], count: v < 0.5 ? "0" : forecast(v), phrase: per, filtered: purpose !== "all", purpose: purpose === "all" ? "" : purposeName(purpose) })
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
function PlainStops({ looks, colour, loop, ends, order, onDblClick, children }: { looks: boolean; colour: string; loop: boolean; ends?: [boolean, boolean]; order: string; onDblClick: (e: MouseEvent) => void; children: ComponentChildren }) {
  const ul = useRef<HTMLUListElement>(null);
  useTightTimes(ul);
  return (
    <ul ref={ul} class={"stops" + (looks ? " traffic" : "") + (loop ? " loop" : "") + (ends ? " turned" : "") + order} style={{ "--c": colour }} onDblClick={onDblClick}>
      {(loop || ends?.[0]) && <li class="loop-end top" aria-hidden="true" />}
      {children}
      {(loop || ends?.[1]) && <li class="loop-end bottom" aria-hidden="true" />}
    </ul>
  );
}

/** Train length (T-733): 1 car up to what the line's shortest platform fits. At the cap the line
 * stores 0, the most that fits, so it follows the platforms as a new line does. */
/** T-3333: the switch that runs the line's trains on both pairs of quad track, shown where it can or
 * while it is on, and why it runs on one pair while the switch is on and it cannot. */
function LinePairs({ l, st }: { l: LineInput; st: LineStats }) {
  const w = world.value;
  const ans = useClockQuery({ what: "linePairs", line: l.num }, [l.num, w?.version], (d) => ({ ok: d[0] === 1, why: d.length >= 3 ? [d[1], d[2]] as const : null }));
  if (!w || (!st.pairs && !ans?.ok)) return null;
  const name = (k: number) => stationNames(w).get(l.stops[k]) ?? "";
  const why = st.pairs === 2 && ans?.why;
  const notice = !why ? null
    : why[0] === 1 ? tr("lineInspector.pairsStop", { station: name(why[1]) })
    : why[0] === 2 ? tr("lineInspector.pairsHop", { from: name(why[1]), to: name(why[1] + 1) })
    : why[0] === 4 ? tr("lineInspector.pairsUnbuilt")
    : tr("lineInspector.pairsRoute");
  return (
    <>
      <ul class="rows">
        <li>
          <Check checked={!!pendingShown(`line:${l.num}`, "pairs", st.pairs)} onChange={(on) => void edit({ op: "linePairs", line: l.num, on })}>{tr("lineInspector.pairs")}</Check>
        </li>
      </ul>
      {notice && <ul class="alerts"><Alert>{notice}</Alert></ul>}
    </>
  );
}

function TrainLength({ l, st }: { l: LineInput; st: LineStats }) {
  const [want, setWant] = useState<{ line: string; cars: number } | null>(null);
  const stations = world.value ? stationsById(world.value) : new Map<string, StationInput>();
  const plats = l.stops.map((s) => stations.get(s)).filter((s) => s !== undefined);
  if (!plats.length || !st.cars) return null;
  const short = plats.reduce((a, b) => (b.length < a.length ? b : a));
  const cap = Math.max(1, Math.floor(short.length / CAR_M));
  const maxM = st.tram ? TRAM_PLATFORM.max : PLATFORM_MAX_M;
  const cars = pendingCars.value.get(l.id)?.to ?? Math.min(st.cars, cap);
  const capText = tr("lineInspector.fits", { length: length(short.length), name: short.name, cars: carsText(cap), vehicle: vehicleOf(st) });
  // T-1893: the number between the buttons carries the hover; the buttons have none
  const m = moneyState.value;
  // T-2669: a line priced off the world list says by how much
  const rf = lineRunFactor(l.num), rfText = Math.abs(rf - 1) >= 0.005 ? "\n" + runCostLineFactor(rf) : "";
  const tip = tr("lineInspector.carry", { cars: carsText(cars), rated: tNumber(cars * RATED_PER_CAR), crush: tNumber(cars * CRUSH_PER_CAR) }) + (m ? "\n" + trainCostLine(trainKind(m, st.fast, st.tram)) + rfText : "");
  // T-751: a + at the cap offers to lengthen the platforms that stop it
  const step = (d: number) => {
    const r = stepLineCars(l.id, Math.min(st.cars, cap), cap, d);
    if (r === true) setWant(null);
    else if (d > 0 && r === false && cap < maxM / CAR_M) setWant({ line: l.id, cars: cap + 1 });
    return r;
  };
  // T-1894: a typed length past the platforms' cap goes to the cap and offers to expand them for it
  const typed = (v: number) => {
    const to = Math.max(1, Math.round(v));
    if (to !== cars) void stepLineCars(l.id, Math.min(st.cars, cap), cap, to - cars);
    setWant(to > cap && cap < maxM / CAR_M ? { line: l.id, cars: Math.min(to, Math.floor(maxM / CAR_M)) } : null);
  };
  const offer = want && want.line === l.id && want.cars > cap ? want.cars : 0;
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

/** T-751: under a train length refused for short platforms, the stops that cannot take `to` cars and
 * one button that lengthens their platforms (each a station edit, paid at once for a built station)
 * and then the trains. Refused for want of cash before anything is changed. */
function LongerPlatforms({ l, st, stations, cars, to, onDone }: { l: LineInput; st: LineStats; stations: StationInput[]; cars: number; to: number; onDone: () => void }) {
  const metres = to * CAR_M;
  const short = [...new Map(stations.filter((s) => s.length < metres).map((s) => [s.id, s])).values()];
  const key = short.map((s) => s.num).join(",");
  const cost = useClockQuery(short.length ? { what: "platformCost", nodes: short.map((s) => s.num), platform: metres } : null, [key, metres], (d) => d[0]);
  const btn = useRef<HTMLButtonElement>(null);
  const busy = useRef(false);
  const m = moneyState.value;
  const k = m && trainKind(m, st.fast, st.tram);
  const trains = fleetOf(st);
  const carsPrice = k && st.status === "running" ? Math.max(0, (to - cars) * trains - k.spare) * k.carPrice : 0;
  if (!short.length) return null;
  const n = short.length;
  const price = cost === null ? null : cost;
  const names = short.length > 4 ? tr("lineInspector.andMore", { list: tSeries(short.slice(0, 3).map((s) => s.name)), count: short.length - 3 }) : tList(short.map((s) => s.name));
  const go = async () => {
    if (busy.current) return;
    const have = liveMoney.value.cash, need = (price ?? 0) + carsPrice;
    if (m && m.mode !== "sandbox" && need > 1e-9 && need > have + 1e-6) {
      // i18n-ignore
      say(describeIssues([`Money:${need.toFixed(1)}:${have.toFixed(1)}`]), true);
      shakeEl(btn.current);
      return;
    }
    busy.current = true;
    try {
      for (let i = 0; i < short.length; i++) {
        const s = short[i];
        const a = await edit({ op: "stationProps", node: s.num, platform: Math.max(s.length, metres), name: s.name }, false, i > 0);
        if (!a.ok) return;
      }
      // the cash was checked above, and the platform edits may have bought the cars already
      stepLineCars(l.id, cars, to, 1, false);
      onDone();
    } finally {
      busy.current = false;
    }
  };
  // i18n-ignore: a yes/no for the message
  const label = tr("lineInspector.expand", { one: n === 1, priced: price !== null && price > 1e-9, price: price === null ? "" : money(price * 1e6) });
  const tip = tr("lineInspector.expandTip", { count: n, names, length: length(metres), cars: carsText(to), vehicle: vehicleOf(st) })
    + (price !== null && price <= 1e-9 ? "\n" + tr("lineInspector.free") : "")
    + (carsPrice > 0 ? "\n" + tr("lineInspector.extraCars", { price: money(carsPrice * 1e6) }) : "");
  return (
    <li class="offer">
      <span class="grow">{tr("lineInspector.tooShort", { count: n, to, vehicle: vehicleOf(st) })}</span>
      <button ref={btn} class="btn text" data-tip={tip} onClick={() => void go()} onAnimationEnd={() => btn.current?.classList.remove("shake")}>{label}</button>
    </li>
  );
}

/** T-2232: under the round trip, one button that adds passing tracks at every station where the
 * line's trains get passed or pass a slower line's (`TrackApi.passing_spots`), in one edit; built
 * stations pay at once, blueprint ones join the blueprint. Gone once none is missing. */
function PassingTracks({ l, version, vehicle }: { l: LineInput; version: number; vehicle: Vehicle }) {
  const spots = useClockQuery({ what: "passingSpots", line: l.num }, [l.num, version], (d) => {
    const out: { num: number; price: number }[] = [];
    for (let i = 0; i + 1 < d.length; i += 2) out.push({ num: d[i], price: d[i + 1] });
    return out;
  });
  const btn = useRef<HTMLButtonElement>(null);
  const busy = useRef(false);
  const byNum = stationsNow();
  const at = (spots ?? []).map((x) => ({ ...x, s: byNum.get(x.num) })).filter((x): x is { num: number; price: number; s: StationInput } => !!x.s);
  if (!at.length) return null;
  const built = at.filter((x) => x.s.built);
  const price = built.reduce((a, x) => a + x.price, 0);
  const n = tr("inspector.stations", { count: at.length });
  const names = at.length > 8 ? tr("lineInspector.andMore", { list: tSeries(at.slice(0, 7).map((x) => x.s.name)), count: at.length - 7 }) : tList(at.map((x) => x.s.name));
  const go = async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      const a = await edit({ op: "stationUpgrade", nodes: at.map((x) => x.num), bit: UPGRADE.passing, on: true });
      if (!a.ok) { shakeEl(btn.current); return; }
      // the edit also buys the trains a slower line now needs for its headway
      const trains = a.charge - price;
      say(price > 1e-9
        ? tr("lineInspector.passingBuilt", { stations: tr("inspector.stations", { count: built.length }), price: money(price * 1e6), extra: trains > 0.05, trains: money(trains * 1e6), vehicle })
        : tr("lineInspector.passingAdded", { stations: n }));
    } finally {
      busy.current = false;
    }
  };
  return (
    <button ref={btn} class="btn text improve" data-tip={withUpkeep(tr("lineInspector.passingTip", { names }), at.reduce((a, x) => a + x.price, 0))} onClick={() => void go()} onAnimationEnd={() => btn.current?.classList.remove("shake")}>
      {tr("lineInspector.passingButton")}
      {price > 1e-9 && <small class="improve-price">{money(price * 1e6)}</small>}
    </button>
  );
}

/** T-3922: a buy button's hover and the upkeep of what it buys, `priceM` US$M of upgrades, on a line under it. */
function withUpkeep(tip: string, priceM: number): string {
  const m = moneyState.value;
  return m && priceM > 0 ? `${tip}\n${tr("common.upkeepDay", { amount: money(upgradeUpkeep(priceM, m)) })}` : tip;
}

/** T-2692: parking lots (the station upgrade `parkRide`) at the line's end stations, or at every
 * station of it that lacks one: the existing per-station upgrade, one edit for all. Disabled once
 * none is missing. */
function ParkingButtons({ l, version }: { l: LineInput; version: number }) {
  const all = world.value ? stationsById(world.value) : new Map<string, StationInput>();
  // T-3964: a joined station once, its price every stop node's
  const uniq = oneEach([...new Set(l.stops)].map((id) => all.get(id)).filter((s): s is StationInput => !!s));
  // (an end stop is its station's first stop node on the line, so its price is in `nums` below)
  const endKeys = new Set([l.stops[0], l.stops[l.stops.length - 1]].map((id) => stationNodes(id)[0]));
  const ends = uniq.filter((s) => endKeys.has(stationNodes(s.id)[0]));
  const missing = (list: StationInput[]) => list.filter((s) => !hasUpgrade(s.upgrades, UPGRADE.parkRide));
  const endsMissing = missing(ends), allMissing = missing(uniq);
  const nums = allMissing.map((s) => s.num);
  const costs = useClockQuery({ what: "upgradeCosts", nodes: nums, bit: UPGRADE.parkRide }, [l.num, version, nums.join(",")], (d) => Array.from(d));
  const priceOf = (list: StationInput[]) => list.reduce((a, s) => a + (s.built ? costs?.[nums.indexOf(s.num)] ?? 0 : 0), 0);
  const busy = useRef(false);
  const endsBtn = useRef<HTMLButtonElement>(null), allBtn = useRef<HTMLButtonElement>(null);
  const show = (list: StationInput[]) => {
    const names = list.map((s) => s.name);
    return list.length > 8 ? tr("lineInspector.andMore", { list: tSeries(names.slice(0, 7)), count: list.length - 7 }) : tList(names);
  };
  const go = async (list: StationInput[], btn: { current: HTMLButtonElement | null }) => {
    if (busy.current || !list.length) return;
    busy.current = true;
    try {
      const a = await edit({ op: "stationUpgrade", nodes: list.map((s) => s.num), bit: UPGRADE.parkRide, on: true });
      if (!a.ok) { shakeEl(btn.current); return; }
      const built = list.filter((s) => s.built);
      say(a.charge > 1e-9
        ? tr("lineInspector.parkingBuilt", { stations: tr("inspector.stations", { count: built.length }), price: money(a.charge * 1e6) })
        : tr("lineInspector.parkingAdded", { stations: tr("inspector.stations", { count: list.length }) }));
    } finally {
      busy.current = false;
    }
  };
  const one = (list: StationInput[], btn: { current: HTMLButtonElement | null }, label: string, done: string) => {
    const price = priceOf(list);
    return (
      <button ref={btn} class="btn text improve" disabled={!list.length} data-tip={list.length ? withUpkeep(tr("lineInspector.parkingTip", { names: show(list) }), list.reduce((a, s) => a + (costs?.[nums.indexOf(s.num)] ?? 0), 0)) : done}
        onClick={() => void go(list, btn)} onAnimationEnd={() => btn.current?.classList.remove("shake")}>
        {label}
        {price > 1e-9 && <small class="improve-price">{money(price * 1e6)}</small>}
      </button>
    );
  };
  // with only end stations on the line the second button would repeat the first
  const sameSet = uniq.length <= ends.length;
  return (
    <>
      {one(endsMissing, endsBtn, tr("lineInspector.parkingEndsButton"), tr("lineInspector.parkingEndsDone"))}
      {!sameSet && one(allMissing, allBtn, tr("lineInspector.parkingAllButton"), tr("lineInspector.parkingAllDone"))}
    </>
  );
}

/** T-2692: the foot of the line view, under one heading. */
function LineImprovements({ l, version, vehicle }: { l: LineInput; version: number; vehicle: Vehicle }) {
  return (
    <>
      <div class="h">{tr("lineInspector.improvements")}</div>
      <div class="improvements">
        <PassingTracks l={l} version={version} vehicle={vehicle} />
        <ParkingButtons l={l} version={version} />
      </div>
    </>
  );
}

/** T-817: the line's kind of train, normal or high speed, and its average speed (T-1159). A
 * switch buys the line's cars of the other kind beyond that kind's spares; the cars it leaves
 * stay in the depot. */
function TrainType({ l, st, lev }: { l: LineInput; st: LineStats; lev: number }) {
  const m = moneyState.value;
  const tip = (fast: boolean) => {
    const k = m && trainKind(m, fast);
    let t = tr(fast ? "lineInspector.fastTip" : "lineInspector.normalTip");
    const need = fleetOf(st) * st.cars;
    if (k && fast !== st.fast && st.status === "running" && need > 0) t += "\n" + carsBought(k, need);
    return t;
  };
  return (
    <ul class="rows">
      {!st.tram && (
        <li>
          <span class="grow">{tr("lineInspector.trains", { vehicle: vehicleOf(st) })}</span>
          <Segmented<boolean>
            options={[
              [false, <span data-tip={tip(false)}>{tr("lineInspector.normal")}</span>],
              [true, <span data-tip={tip(true)}>{tr("lineInspector.highSpeed")}</span>],
            ]}
            value={pendingShown(`line:${l.num}`, "fast", st.fast)}
            onChange={(fast) => { if (fast !== st.fast) void edit({ op: "lineFast", line: l.num, fast }); }}
          />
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

/** A stop named by its station and which visit of it (a loop passes some twice), so an edit still points at it after
 * the edits queued before it changed the list. */
type StopRef = { s: string; n: number };
const refAt = (stops: readonly string[], i: number): StopRef => ({ s: stops[i], n: stops.slice(0, i).filter((x) => x === stops[i]).length });
const indexOfRef = (stops: readonly string[], r: StopRef): number => {
  let seen = 0;
  for (let k = 0; k < stops.length; k++) if (stops[k] === r.s && seen++ === r.n) return k;
  return -1;
};

function RailLineInspector({ id }: { id: string }) {
  const w = world.value;
  const [copying, setCopying] = useState(false);
  const l = w ? linesById(w).get(id) : undefined;
  const title = useLineTitle(id, l);
  // T-309: the demand level now in the line's own local time
  const now = demandAt(lineSeconds(w?.lineStats[id]));
  // T-3542: a line of four or five rows reads its row now (`lev` indexes its rows' figures) and asks by period
  const own = w?.lineStats[id], rv: Vehicle = own ? vehicleOf(own) : "train";
  const period = periodAt(lineSeconds(own)), byRow = !!own?.rows;
  // (its row by its own hours; the delays asked by the period now, whose slot its trains run in)
  const lev = rowAt(own?.hours ?? CUTS_DEFAULT, byRow ? rowCount(own) : 3, lineSeconds(own));
  const at = byRow ? { period } : {};
  // where it loses time to busy track, asked again after every edit and when the level turns
  const spots = useClockQuery(l ? { what: "lineDelays", line: l.num, level: DEMAND_INDEX[now], ...at } : null, [l?.num, w?.version, lev, rv, byRow], (d) => spotsFrom(d, rv)) ?? NO_SPOTS;
  const waitSpots = useClockQuery(l ? { what: "lineWaits", line: l.num, level: DEMAND_INDEX[now], ...at } : null, [l?.num, w?.version, lev, rv, byRow], (d) => waitSpotsFrom(d, rv)) ?? [];
  const heldAnswer = useClockQuery(l ? { what: "lineHeld", line: l.num, rows: true } : null, [l?.num, w?.version, rv], (d) => ({ held: heldFrom(d, rv), limits: limitsFrom(d, rv) }));
  const held = heldAnswer?.held ?? [], limits = heldAnswer?.limits ?? NO_LIMITS;
  if (l && heldAnswer) noteHeadwayLimits(l.id, limits.map((x) => x?.s ?? 0));
  const marks = useClockQuery(l ? { what: "lineMarks", line: l.num } : null, [l?.num, w?.version], marksFrom) ?? [];
  const showMarks = display.value.stopMarks;
  const { kind, periods } = useLinePeriods(id, l);
  // T-646: while stops are edited, the stations the line passes between stops, and the gaps whose
  // passed stations are shown as stops to add, waiting for Add or Cancel
  // (the passed stations come with the world, so new stops never show with the old gaps, T-648;
  // the gaps picked hold for the world version they were picked in)
  const editingStops = tool.value === "line" && !!l && lineDraft.value.line === l.num;
  const [pendingAt, setPendingAt] = useState<{ v: number; gaps: number[] } | null>(null);
  // T-2895, T-2920: a stop row being dragged to a new place: the stop, the gap it would drop into
  // (before stop `gap`), and per-gap status from `order_gaps` (0 refused, 1 ok, 2 adds a reversal)
  const [drag, setDrag] = useState<{ from: number; gap: number; gaps: number[] | null } | null>(null);
  const draggedRow = useRef(false);
  useEffect(() => setPendingAt(null), [l?.num, editingStops]);
  // T-3962: the stop whose track chip's list is open
  const [chipAt, setChipAt] = useState<number | null>(null);
  useEffect(() => setChipAt(null), [l?.num]);
  // T-4259: the stations' names typed in boxes over the stops list, until Rename or Cancel; never while stops are edited
  const [renaming, setRenaming] = useState(false);
  useEffect(() => setRenaming(false), [l?.num, editingStops]);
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
  const st = st0.rows ? { ...st0, roundTripByLevel: st0.rows.roundTrip as LineStats["roundTripByLevel"], delayS: st0.rows.delay as LineStats["delayS"] } : st0;
  const name = stationNames(w);
  const looks = traffic && st.status === "running" ? stretchLooks(l, l.stops.map((s) => name.get(s) ?? ""), crowded) : null;
  const times = st.fromStartByLevel[lev] ?? st.fromStartS;
  const canAuto = l.stops.length >= 2 && st.status !== "broken";

  const build = async () => {
    const a = await edit({ op: "constructLine", line: l.num });
    if (a.ok) say(tr("lineInspector.constructed", { name: l.name, price: money(a.charge * 1e6), vehicle: vehicleOf(st) }));
  };
  // T-3474: the rows are the stops its trains serve; while that is only part of its plan, its stops are edited on
  // the map (by the plan), and the rows offer no edits by their own positions
  const partly = !!l.planStops;
  const passed = editingStops && !partly ? st.passed : [];
  const pending = pendingAt && pendingAt.v === w.version ? pendingAt.gaps : null;
  const setPending = (gaps: number[] | null) => setPendingAt(gaps && { v: w.version, gaps });
  const keepDraft = () => {
    const now = world.peek()?.save.lines.find((x) => x.num === l.num);
    if (now && lineDraft.peek().line === l.num) lineDraft.value = { line: l.num, stops: planStopsOf(now).map(Number) };
  };
  // T-3732: a panel stop edit joins the queue the map's stop clicks use (T-3731): each is sent once the one before is
  // answered, and built then from the stops that one left (`build` gets them), so a quick second edit counts from
  // the new list. `build` answers null when the stop it meant is gone.
  const sendStops = (build: (cur: string[]) => EditOp | null, quiet = false, refused?: (issues: string[]) => void) => {
    const game = gameStamp.peek();
    return queueStopEdit(async () => {
      const w2 = world.peek();
      const now = w2 && game === gameStamp.peek() ? linesById(w2).get(id) : undefined;
      const op = now && build(now.stops.map(String));
      if (!op) return;
      const a = await edit(op, quiet, false, false, game);
      if (a.ok) keepDraft();
      else if (game === gameStamp.peek()) refused?.(a.issues);
    }).catch(() => {});
  };
  const setStops = (build: (cur: string[]) => number[] | null) =>
    sendStops((cur) => { const stops = build(cur); return stops && { op: "setStops", line: l.num, stops }; });
  const addGaps = (gs: number[]) => {
    const add = passed.filter((p) => gs.includes(p.gap));
    setPending(null);
    // T-3039: on a turned line each station goes in as the map click puts it in (`insertStop`: both passes of the
    // stem, and the turn moves to it where it lies between the turn station and the loop)
    if (turned) {
      const nodes = [...new Set([...add].sort((a, b) => a.gap - b.gap).map((p) => p.node))];
      return queueStopEdit(async () => {
        for (let k = 0; k < nodes.length; k++) if (!(await edit({ op: "insertStop", line: l.num, station: nodes[k] }, false, k > 0)).ok) break;
        keepDraft();
      }).catch(() => {});
    }
    const after = add.map((p) => ({ at: refAt(l.stops, p.gap), node: p.node }));
    return setStops((cur) => {
      const where = after.map((x) => ({ i: indexOfRef(cur, x.at), node: x.node }));
      return cur.flatMap((s, i) => [Number(s), ...where.filter((x) => x.i === i).map((x) => x.node)]);
    });
  };
  const addPassed = () => addGaps(pending ?? []);
  const stationsText = (n: number) => tr("inspector.stations", { count: n });
  // a loop's closing row opens it: a turned line goes back to its way out (T-3021)
  // T-3122: a loop stops at every pass of a station, so the station goes with all its visits, as from the map
  const removeStop = (i: number) => {
    if (partly) return;
    if (st.loop && i > 0 && i === l.stops.length - 1) return stopEdit({ op: "openLoop", line: l.num });
    const at = refAt(l.stops, i), here = l.stops[i];
    if (!st.loop) return setStops((cur) => { const k = indexOfRef(cur, at); return k < 0 ? null : cur.filter((_, j) => j !== k).map(Number); });
    return setStops((cur) => {
      const left = cur.filter((s) => s !== here);
      if (left.length && left[0] !== left[left.length - 1]) left.push(left[0]);
      return left.map(Number);
    });
  };
  const stopEdit = (op: EditOp) => sendStops(() => op);
  // T-2919: no question, since an undo brings the line back (track and stations stay)
  const remove = () => {
    // T-4114: gone from the map at the click, back if refused (map/lineToolAhead.ts)
    void edit({ op: "removeLine", line: l.num }).then(a => {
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
  const flip = !turned && drawnReversed(byId.get(l.stops[0]), byId.get(l.stops[nStops - 1]), !!st.loop);
  // T-2895, T-2920: while stops are edited a row drags to a new place in the list (mouse drag > 4 px,
  // or touch press-and-hold 350 ms; in related lines the line's own rows); a loop keeps its first and
  // closing stop where they are. The line then keeps the order.
  const loopEnds = st.loop ? 1 : 0;
  const canDrag = editingStops && !partly && !turned && nStops >= 3 + 2 * loopEnds;
  const orderWhy = (issues: string[]) => {
    const f = issues.find((k) => k.startsWith("StopOrder:"))?.split(":").map(Number); // i18n-ignore
    if (!f) return describeIssues(issues);
    const names = { a: name.get(String(f[2])) ?? "", b: name.get(String(f[3])) ?? "" };
    return tr(f[1] === 0 ? "lineInspector.orderNoTrack" : "lineInspector.orderJunction", { ...names, vehicle: vehicleOf(st) });
  };
  // the stop goes in before the one that is now at `gap` (the end when `gap` is past the last)
  const moveStop = (from: number, gap: number) => {
    const moved = refAt(l.stops, from), before = gap < nStops ? refAt(l.stops, gap) : null;
    return sendStops((cur) => {
      const f = indexOfRef(cur, moved), b = before ? indexOfRef(cur, before) : cur.length;
      if (f < 0 || b < 0) return null;
      const stops = cur.map(Number).filter((_, k) => k !== f);
      stops.splice(b > f ? b - 1 : b, 0, Number(cur[f]));
      return { op: "orderStops", line: l.num, stops };
    }, true, (issues) => say(orderWhy(issues), true));
  };
  const rowDown = (e: PointerEvent, from: number) => {
    if (!canDrag || e.button !== 0 || (e.target as Element | null)?.closest?.(".stop-hit, button")) return;
    if (loopEnds && (from === 0 || from === nStops - 1)) return;
    const x0 = e.clientX, y0 = e.clientY, touch = e.pointerType === "touch", pid = e.pointerId;
    let on = false, done = false, gap = from, gaps: number[] | null = null;
    const start = () => {
      if (on || done) return;
      on = true;
      setDrag({ from, gap, gaps });
      void queryClock({ what: "orderGaps", line: l.num, from }).then((d) => {
        if (done || !d) return;
        gaps = Array.from(d);
        setDrag({ from, gap, gaps });
      }).catch(() => {});
    };
    const hold = touch ? window.setTimeout(start, 350) : 0;
    const cancelHold = () => { if (hold) clearTimeout(hold); };
    const noScroll = (t: TouchEvent) => { if (on) t.preventDefault(); };
    const noMenu = (c: Event) => { if (on) c.preventDefault(); };
    const move = (m: PointerEvent) => {
      if (m.pointerId !== pid) return;
      if (!on) {
        if (touch) {
          // finger moved before hold fired: let the panel scroll natively
          if (Math.hypot(m.clientX - x0, m.clientY - y0) > 10) end(m);
          return;
        }
        if (Math.hypot(m.clientX - x0, m.clientY - y0) < 4) return;
        start();
      }
      const row = document.elementFromPoint(m.clientX, m.clientY)?.closest("[data-stop]") as HTMLElement | null;
      if (row) {
        const b = row.getBoundingClientRect(), k = Number(row.dataset.stop);
        // a row's top half is the gap before it in the list as drawn, and a flipped list draws the last stop first
        const top = m.clientY - b.top < b.height / 2;
        gap = Math.min(nStops - loopEnds, Math.max(loopEnds, top !== flip ? k : k + 1));
      }
      setDrag({ from, gap, gaps });
    };
    const end = (u: PointerEvent | KeyboardEvent) => {
      if ("pointerId" in u && u.pointerId !== pid) return;
      done = true;
      cancelHold();
      removeEventListener("pointermove", move);
      removeEventListener("pointerup", end);
      removeEventListener("pointercancel", end);
      removeEventListener("keydown", key);
      if (touch) {
        removeEventListener("touchmove", noScroll);
        removeEventListener("contextmenu", noMenu);
      }
      setDrag(null);
      if (!on) return;
      draggedRow.current = true;
      setTimeout(() => { draggedRow.current = false; }, 0);
      if (u.type === "pointerup" && gap !== from && gap !== from + 1) void moveStop(from, gap);
    };
    const key = (k: KeyboardEvent) => { if (k.key === "Escape") end(k); };
    addEventListener("pointermove", move);
    addEventListener("pointerup", end);
    addEventListener("pointercancel", end);
    addEventListener("keydown", key);
    if (touch) {
      addEventListener("touchmove", noScroll, { passive: false });
      addEventListener("contextmenu", noMenu);
    }
  };
  const moving = drag && drag.gap !== drag.from && drag.gap !== drag.from + 1 ? drag : null;
  const gapState = moving ? (moving.gaps ? (moving.gaps[moving.gap] ?? 0) : 1) : 0;
  // the drop line on row `i`: over it for the gap above it as drawn, under the last row drawn for the gap past it;
  // refused gaps (gapState === 0) show no drop line (T-2920)
  const dropEdge = (i: number): "before" | "after" | "" => {
    if (!moving || gapState === 0) return "";
    if (moving.gap === (flip ? i + 1 : i)) return "before";
    return (flip ? i === 0 && moving.gap === 0 : i === nStops - 1 && moving.gap === nStops) ? "after" : "";
  };
  const orderClass = canDrag ? (drag ? " order dragging" : " order") : ""; // i18n-ignore: class names
  const sortStops = () => void stopEdit({ op: "sortStops", line: l.num });
  // T-1894: while stops are edited a click on a stop's dot takes it out keeping the path, Shift-click
  // ends the line there, as in the group view; a stop the line needs has no click
  const takeOut = (row: TurnRow) => {
    if (partly) return;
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
    if (partly) return null;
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
        const at = refAt(l.stops, i), shift = e.shiftKey && !end && !loop;
        void sendStops((cur) => {
          const k = indexOfRef(cur, at);
          return k < 0 ? null : { op: shift ? "endLineAt" : "dropStop", line: l.num, index: k };
        });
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
    const revTph = partwayReversals(st).includes(i) ? world.value?.turnLimits.get(l.id)?.get(Number(s)) : undefined;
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
      if (turned?.start !== undefined) {
        const at = (k: number) => (k <= nStops - 1 ? times[k] : total + (times[k - nStops + 1] ?? 0)) ?? 0;
        const pos = (k: number) => (k >= turned.start! ? k : k + nStops - 1);
        t = row.first ? undefined : at(pos(i)) - at(turned.start);
      }
    }
    const dot = dotClick(i, row);
    const only = st.stopOnly?.[s] ?? 0;
    const canSplit = !editingStops && !partly;
    const split = only !== 0;
    const dirLabels: [string, string] = st.loop
      ? [tr("schedulePanel.via", { station: name.get(l.stops[1] ?? "") ?? "" }), tr("schedulePanel.via", { station: name.get(l.stops[nStops - 2] ?? "") ?? "" })]
      : [tr("schedulePanel.to", { station: name.get(l.stops[nStops - 1] ?? "") ?? "" }), tr("schedulePanel.to", { station: name.get(l.stops[0] ?? "") ?? "" })];
    const picks = !partly ? st.stopPicks?.[i] : undefined;
    const chipName = (m: string) => name.get(m) ?? "";
    const edge = dropEdge(i);
    return (
      <li class={(xfer ? "xfer" : "") + (tall ? " tall" : "") + (canSplit ? " has-split" : "") + (split ? " is-split" : "") + (drag?.from === i ? " dragged" : "") + (!row && loopEnds && (i === 0 || i === nStops - 1) ? " pinned" : "") + (st.oneWayAt?.[s] !== undefined ? " oneway" : "") + (edge ? " drop-" + edge : "")} data-r={drawn ? true : undefined}
        data-stop={i} data-station={s} onPointerDown={(e) => rowDown(e, i)} onMouseEnter={() => setListHot({ stations: complexOf(s) })} onMouseLeave={() => setListHot(null)}>
        {edge && gapState === 2 && <span class={"drop-rev " + edge} aria-hidden="true"><Icon.uturn /></span>}
        {row?.arc && <i class={"arc " + row.arc} aria-hidden="true" />}
        {row?.arc === "end" && <i class="dir" aria-hidden="true" />}
        {looks && !drawn && above >= 0 && looks[above] && <StretchHalf s={looks[above]} down={false} />}
        {looks && !drawn && below >= 0 && looks[below] && <StretchHalf s={looks[below]} down />}
        {(canSplit || split) && (
          <SplitStopDot packed={only} flip={flip} oneWay={st.oneWay} editable={canSplit} dirLabels={dirLabels}
            onSet={(kind) => void stopEdit({ op: "stopOnly", line: l.num, station: Number(s), kind })} />
        )}
        {dot && <span class="stop-hit" data-tip={dot.tip} onClick={dot.click} />}
        <span class="grow">
          <span class="stop-name" onClick={() => { if (!draggedRow.current) selection.value = { kind: "station", station: s }; }}>
            {name.get(s)}
          </span>
          {picks && <StopChip p={picks} stop={s} colour={shown} name={chipName} byId={(m) => byId.get(m)} open={chipAt === i} onOpen={(o) => setChipAt(o ? i : null)} />}
          {t !== undefined && <span class="t muted num" data-tip={stretchTip(st.stretches[above], st.tram)}>{duration(t)}</span>}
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
        {showMarks && <RouteMarks marks={flip ? marks.filter((m) => m.gap === i - 1).reverse() : marks.filter((m) => m.gap === i)} />}
        {editingStops && !partly && row?.turn && (
          <button class="btn icon mini" data-tip={tr("lineInspector.openLoop")} aria-label={tr("lineInspector.openLoop")} onClick={() => void stopEdit({ op: "openLoop", line: l.num })}>
            <Icon.uturn />
          </button>
        )}
        {editingStops && !partly && (
          <button class="btn icon mini danger" data-tip={tr(!row && st.loop && i > 0 && i === l.stops.length - 1 ? "lineInspector.openLoop" : "lineInspector.takeOut")} aria-label={tr("lineInspector.removeStop", { name: name.get(s) ?? "" })} onClick={() => (row ? void takeOut(row) : removeStop(i))}>
            <Icon.cross />
          </button>
        )}
      </li>
    );
  };
  // T-4896: an exact line is a plain numbered list in running order, with no related lines or flat junction marks
  const exact = st.exact?.visits.length ? st.exact.visits : null;
  const related = relatedLines.value && l.stops.length >= 2 && !exact;
  // T-1391: a loop shows each station once, its bar going on past both ends; while its stops are
  // edited the last row stays, holding the button that opens the loop
  const loopOnce = !!st.loop && !editingStops && l.stops.length > 2;
  // T-646, T-4984: after stop `i`, the line's waypoints in this hop (always) and, while stops are edited, the stations
  // the line passes before the next
  const afterStop = (i: number, inArc = false) => {
    const viasHere = (st.vias ?? []).filter((v) => v.gap === i);
    if (flip && viasHere.length > 1) viasHere.reverse();
    const viaRows = viasHere.map((v) => (
      <li class="via" key={`via-${v.index}`}>
        {inArc && <i class="arc mid" aria-hidden="true" />}
        <span class="grow">
          <span class="stop-name" onClick={() => { selection.value = { kind: "track", edge: v.edge }; }}>{tr("lineInspector.waypoint")}</span>
        </span>
        {editingStops && !partly && (
          <button class="btn icon mini danger" data-tip={tr("lineInspector.removeWaypoint")} aria-label={tr("lineInspector.removeWaypoint")} onClick={() => void stopEdit({ op: "dropVia", line: l.num, index: v.index })}>
            <Icon.cross />
          </button>
        )}
      </li>
    ));
    // T-3007: a station a side line stops at counts too, though it also has its own row in related lines
    const here = editingStops ? passed.filter((p) => p.gap === i) : [];
    const passedRows = (!here.length || i + 1 >= l.stops.length) ? null : (() => {
      if (flip) here.reverse();
      // Add and Cancel take the clicked row's place, Add stretched over where the pointer is, so a double
      // click lands on Add; the stations are listed below (T-1489)
      return pending?.includes(i)
        ? <>
          <li class="passed confirm">
            {inArc && <i class="arc mid" aria-hidden="true" />}
            <button class="btn text mini grow" onClick={() => void addPassed()}>{tr("lineInspector.add", { stations: stationsText(here.length) })}</button>
            <button class="btn text mini" onClick={() => setPending(null)}>{tr("lineInspector.cancel")}</button>
          </li>
          {here.map((p) => (
            <li class="adding">{inArc && <i class="arc mid" aria-hidden="true" />}<span class="grow"><span class="stop-name">+ {name.get(String(p.node)) ?? ""}</span></span></li>
          ))}
        </>
        : !pending && (
          <li class="passed">
            {inArc && <i class="arc mid" aria-hidden="true" />}
            <button class="btn text mini" data-tip={tr("lineInspector.addTip", { names: tList(here.map((p) => name.get(String(p.node)) ?? "")) })} onClick={() => setPending([i])} onDblClick={() => void addGaps([i])}>
              <Icon.plus />{tr("lineInspector.passed", { stations: stationsText(here.length) })}
            </button>
          </li>
        );
    })();
    if (!viaRows.length && !passedRows) return null;
    return <>{viaRows}{passedRows}</>;
  };
  const onListDblClick = (e: MouseEvent) => { if (pending && (e.target as Element).closest("li.adding")) void addPassed(); };
  // T-670: the stops editor sits at the top while stops are being edited, else after the day's figures
  const stopsBlock = (
    <>
      <div class="h divided">
        {tr("lineInspector.stops")}
        {l.stops.length >= 2 && !renaming && !exact && (
          <button class={"btn icon mini related-toggle" + (related ? " on" : "")} data-tip={tr(related ? "lineInspector.hideRelated" : "lineInspector.showRelated")}
            aria-label={tr(related ? "lineInspector.hideRelated" : "lineInspector.showRelated")} aria-pressed={related} onClick={() => (relatedLines.value = !relatedLines.value)}>
            <Icon.related />
          </button>
        )}
        {marks.length > 0 && !renaming && !exact && (
          <button class={"btn icon mini related-toggle" + (showMarks ? " on" : "")} data-tip={tr(showMarks ? "lineInspector.hideMarks" : "lineInspector.showMarks")}
            aria-label={tr(showMarks ? "lineInspector.hideMarks" : "lineInspector.showMarks")} aria-pressed={showMarks} onClick={() => setDisplay("stopMarks", !showMarks)}>
            <Icon.routeMarks />
          </button>
        )}
        {!editingStops && !renaming && l.stops.length > 0 && (
          <button class="btn icon mini rename-toggle" data-tip={tr("lineInspector.renameStations") + "\n" + tr("lineInspector.renamePaste")} aria-label={tr("lineInspector.renameStations")} onClick={() => setRenaming(true)}>
            <Icon.rename />
          </button>
        )}
        {(editingStops || st.exact) && (l.stops.length >= 2 || !!st.exact) && !renaming && <ExactToggle line={l.num} on={!!st.exact} send={stopEdit} />}
        {editingStops && st.hand && !st.exact && (
          <button class="btn text mini sort-stops" data-tip={tr("lineInspector.sortStopsTip")} onClick={sortStops}>{tr("lineInspector.sortStops")}</button>
        )}
        {!renaming && !(editingStops && exact) && <span class="right muted small">{tr("cityDetails.boardingsToday")}</span>}
      </div>
      {renaming ? (
        <RenameStops colour={shown} onClose={() => setRenaming(false)}
          order={(turned ? turned.rows.map((row) => row.i) : flip ? l.stops.map((_, k) => nStops - 1 - k) : l.stops.map((_, i) => i)).map((i) => l.stops[i])} />
      ) : exact ? (
        <ExactStops line={l.id} lineNum={l.num} visits={exact} colour={shown} name={name} editing={editingStops} partly={partly} vias={st.vias} onDropVia={(index) => void stopEdit({ op: "dropVia", line: l.num, index })} />
      ) : related ? (
        <div class={orderClass + (turned ? " turned-rel" : "")} onDblClick={onListDblClick}>
          <RelatedStops l={l} stopS={st.stopS[0]} colour={shown} loop={loopOnce && !turned} flip={flip} rows={turned?.rows}
            lRow={turned ? (k, drawn, marks) => stopRow(turned.rows[k].i, drawn, marks, turned.rows[k]) : stopRow}
            after={(editingStops || !!st.vias?.length) ? (turned ? (k) => afterStop(turned.rows[k].i, turned.rows[k].arc === "start" || turned.rows[k].arc === "mid") : afterStop) : undefined}
            adder={editingStops ? adder : undefined} onAdd={(node) => void stopEdit({ op: "stopPassed", line: l.num, station: node })}
            transfers={(i, drawn) => (turned ? transferLines(l, turned.rows[i].i, drawn, true) : transferLines(l, i, drawn))} />
        </div>
      ) : <PlainStops looks={!!looks} colour={shown} loop={loopOnce && !turned} ends={turned ? [turned.tipTop, turned.tipBottom] : undefined} order={orderClass} onDblClick={onListDblClick}>
        {turned
          ? turned.rows.map((row) => <>{stopRow(row.i, undefined, undefined, row)}{afterStop(row.i, row.arc === "start" || row.arc === "mid")}</>)
          : flip
          ? l.stops.map((_, k) => { const i = nStops - 1 - k; return <>{stopRow(i)}{i > 0 && afterStop(i - 1)}</>; })
          : l.stops.map((_, i) => (loopOnce && i === nStops - 1 ? null : <>
            {stopRow(i)}
            {afterStop(i)}
          </>))}
      </PlainStops>}
    </>
  );

  return (
    <>
      <LineTitle l={l} t={title} />
      <div class="sub muted flush">
        {tr("lineInspector.sub", { kind: st.tram ? "tram" : st.fast ? "fast" : "train", count: exact ? exactRows(exact).length : turned ? turned.rows.length : l.stops.length - (st.loop ? 1 : 0), distance: distance(st.km * 1000) })}
      </div>
      {st.status === "planned" && l.stops.length >= 2 && (
        <div class="callout">
          <p>{tr("busInspector.planned")}</p>
          <ConstructButton num={l.num} build={build} kind={st.tram ? "tram" : "line"} />
        </div>
      )}
      {/* T-3474: a line running the built part of its plan still builds the rest from here */}
      {st.status === "running" && partly && (
        <div class="callout">
          <ConstructButton num={l.num} build={build} kind={st.tram ? "tram" : "line"} />
        </div>
      )}
      {st.status === "broken" && (
        <ul class="alerts"><Alert>{tr(runsAgainstOneWay(w, st.path) ? "lineInspector.brokenOtherWay" : "lineInspector.broken")}</Alert></ul>
      )}

      {st.status !== "broken" && repeatedEdge(st) !== null && (
        <ul class="alerts"><Alert tip={tr("lineInspector.repeatTrackTip", { vehicle: vehicleOf(st) })}>{tr("lineInspector.repeatTrack")}</Alert></ul>
      )}

      <div class="line-stop-actions">
        <button class={"btn text" + (editingStops ? " on" : "")} data-guide={editingStops ? undefined : "stops"} data-tip={tr(editingStops ? "lineInspector.finishTip" : "lineInspector.editTip")} onClick={() => toggleEditStops(l)}><Icon.pencil /><SwapLabel on={editingStops} off={tr("lineInspector.editStops")} onText={tr("lineInspector.stopEditing")} /></button>
        <button class="btn text" onClick={() => void copy()} disabled={copying}>{tr("busInspector.copy")}</button>
        <button class="btn text danger" onClick={remove}>{tr("busInspector.deleteYes")}</button>
      </div>
      {editingStops && stopsBlock}

      <Schedule l={l} st={st} period={period} limits={limits} crowd={periods} canAuto={canAuto} copy={<ScheduleButtons l={l} st={st} />} />
      {st.status !== "broken" && <TrainType l={l} st={st} lev={lev} />}
      {st.status !== "broken" && <TrainLength l={l} st={st} />}
      {st.status !== "broken" && <LinePairs l={l} st={st} />}
      {st.status === "running" && held.length > 0 && (
        <ul class="alerts">
          {[...new Set(held.map((h) => h.place))].map((place) => {
            const hs = held.filter((h) => h.place === place), h0 = hs[0];
            return (
              <Alert tip={h0.tip}>
                {h0.head}{h0.at ? <span class="place-link" onClick={() => { locateStation(h0.at!.lng, h0.at!.lat); selection.value = { kind: "station", station: h0.at!.id }; }}>{h0.name}</span> : h0.name}{h0.tail}
                {hs.filter((h) => heldTrains(h.wait) > 0).map((h) => <div class="detail" data-tip={h.tip + "\n" + heldTip(vehicleOf(st))}>{tr("lineInspector.heldLevel", { level: rowLabel(h.rows, h.row), text: heldText(h.wait, vehicleOf(st)) })}</div>)}
              </Alert>
            );
          })}
        </ul>
      )}

      {st.status === "running" && <div class="line-day"><PastDay l={l} st={st} periods={periods} kind={kind} extra={<PurposeSplit scope={[{ line: l.id }]} unit={tr("lineInspector.ridersUnit")} />} /></div>}

      {!editingStops && stopsBlock}
      {st.status !== "broken" && l.stops.length >= 2 && <RoundTrip num={l.num} st={st} lev={lev} stops={l.stops.length} spots={spots} waitSpots={waitSpots} />}
      {st.status !== "broken" && l.stops.length >= 2 && <LineTopSpeed l={l} st={st} />}
      {st.status !== "broken" && l.stops.length >= 2 && <LineImprovements l={l} version={w.version} vehicle={vehicleOf(st)} />}
      {st.status !== "broken" && l.stops.length >= 2 && <LineProfile l={l} version={w.version} />}
      {st.status !== "broken" && <LineFare l={l} />}
      {st.status === "running" && <LineMoney num={l.num} vehicle={vehicleOf(st)} />}
    </>
  );
}

/** A bus line (T-1464) has its own, shorter panel; a rail line's is above. */
export function LineInspector({ id }: { id: string }) {
  return world.value?.lineStats[id]?.bus ? <BusInspector id={id} /> : <RailLineInspector id={id} />;
}
