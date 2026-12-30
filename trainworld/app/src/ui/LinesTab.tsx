// The Lines tab: the list of lines with their riders, money and trains now.

import { untracked } from "@preact/signals";
import { memo } from "preact/compat";
import { sameNumbers } from "../same";
import { clock, demandAt, lineSeconds } from "../game/clock";
import { PERIODS, periodAt } from "../game/periods";
import { t } from "../i18n";
import { LazyTip, tipKeys } from "./tip";
import { tPlace } from "../i18n/places";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import type { JSX } from "preact";
import { COUNT_MS, countingRiders, openings } from "../game/openingDay";
import { createLine } from "../game/lineActions";
import { boatsText, busesText, count, money } from "../game/format";
import type { Demand, LineInput, LineStats, LineStatus, StationInput } from "../game/types";
import { lineSort, selection, uiScale } from "../game/ui";
import { busStopsById, edit, renameLine, stationsById } from "../game/world";
import { closedGroups, directGroup, groupName, groupTree, lineGroups, setAllGroups, toggleGroup } from "../game/lineGroups";
import "../game/groupsClosed";
import { byHand, handOrder, setHandOrder } from "../game/handOrder";
import { GroupPill } from "./GroupPill";
import { trainsNowAt } from "../game/lineRunning";
import type { WorldView } from "../game/types";
import { outlinesIn, cityById } from "../game/cities";
import { listStats, listWorld, scopedLists, stationZone, type ScopedLists } from "../game/listScope";
import { zonesLoaded } from "../game/zones";
import { panelFields } from "../game/pending";
import { accountVersion } from "../game/boarding";
import { crowdClass, crowdLevel, dayNote, endNames, PERIOD_STRIDE, pendingOf, pendingRiders, periodLoad, profitKnown, runningToday, today, todayService, upkeepToday, useToday, type LineToday } from "../game/today";
import { lineReversed } from "../game/northUp";
import { data as holidays, kindIn, lineCountry } from "../game/holidays";
import { DAY_KINDS } from "../game/days";
import { demandView, lineFiguresIn } from "../game/demand";
import { queryClock } from "../workers/clockClient";
import { checkPatches } from "../game/worldDiff";
import { useFirstAsk } from "./useClockQuery";
import { Chip, Icon, SortHead } from "./widgets";
import { lineMoneyTip, Money } from "./MoneyText";
import { locateLine } from "./locate";
import { byNear, linesFind, linesFindOpen, ListFind, ListFindButton, MoreRows, nameHas, natural, Near, ScopeToggle, useRowLimit } from "./listParts";
import { normalise } from "../game/nameMatch";
import { linesCalculating, linesPending, pendingLabel, type PendingKind } from "../game/lineFigures";
import { hiddenLines, setLinesHidden, showAllLines, visToggles } from "../game/lineVisibility";
import { vehicleOf, type Vehicle } from "../game/vehicle";
import { lineTypeRank, typeOfLines } from "../game/placeLineOrder";
import { LINE_TYPES } from "../game/modes";
import type { LineType } from "../game/transitModes";
import { stationCity } from "../game/money";
import { LINE_COLS, linesView, type LineCol } from "../game/linesView";
import { LinesGear, TYPE_ICONS, typeName } from "./LinesGear";
import { composing } from "../game/keys";

/** the word for a line that is not running; nothing for a running one */
const statusText = (s: LineStatus) => (s === "planned" ? t("linesTab.planned") : s === "inactive" ? t("linesTab.inactive") : s === "broken" ? t("linesTab.broken") : "");
/** the group's status when none of its lines is running, else null */
const groupStatus = (ls: readonly LineInput[], lineStats: WorldView["lineStats"]): LineStatus | null =>
  ls.some((l) => lineStats[l.id]?.status === "running")
    ? null
    : (["planned", "inactive", "broken"] as const).find((s) => ls.some((l) => lineStats[l.id]?.status === s)) ?? "owed";
/** T-3808: a row's type, its icon with its name in the hover */
function TypeCell({ rank }: { rank: number }) {
  const I = TYPE_ICONS[rank];
  return <span class="val w-kind muted" data-tip={typeName(rank)}><I /></span>;
}
/** touch: press-and-hold this long, without moving more than the slop, to start a drag; a swipe scrolls instead (T-4377) */
const TOUCH_HOLD_MS = 350;
const TOUCH_SLOP_PX = 10;
/** how far a row is dragged before it counts as a drag, not a click (px) */
const DRAG_PX = 6;
/** Same media query as Dock.tsx and style-screens.css (phone held upright). */
const PHONE = window.matchMedia("(max-width: 600px) and (min-height: 560px)");
const COL_CLASS: Record<LineCol, string> = { city: "w-city", riders: "w-riders", money: "w-linemoney", trains: "w-trains", kind: "w-kind" };
const DROP_ORDER: readonly LineCol[] = [...LINE_COLS].reverse();
/** Phone minimum width for ~12 characters of the name plus bullet and gap (CSS px). */
const PHONE_NAME_MIN = 120;

/** T-2392: a line's riders while they are worked out again: the old figure, the label small above it
 * (alone where there is no figure yet). */
function PendingRiders({ k, text }: { k: PendingKind; text: string }) {
  return (
    <span class="val w-riders pending">
      <span class="pending-label muted">{pendingLabel(k)}</span>
      {text}
    </span>
  );
}

/** T-446: one line's riders in the past 24 hours, its own component so only it re-renders as the count moves. */
function RidersToday({ line, d, k, pending }: { line: string } & Pick<Figures, "d" | "k" | "pending">) {
  const o = openings.value.get(line);
  const [, frame] = useState(0);
  // T-1434: on its opening day the figure counts up from 0 once, a frame at a time
  useEffect(() => {
    if (!o?.landed) return;
    let raf = 0;
    const step = () => {
      frame((n) => n + 1);
      if (performance.now() - o.landed < COUNT_MS) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [o?.landed]);
  if (k) return <PendingRiders k={k} text={pending !== null ? count(pending) : ""} />;
  const shown = countingRiders(o, d?.riders ?? 0);
  const text = shown !== null ? count(shown) : d ? count(d.riders) : "";
  return <LazyTip class="val w-riders" make={() => d ? t("linesTab.ridersTip", { count: count(d.riders) }) : undefined}>{text}</LazyTip>;
}

/** T-735, T-867, T-2475: a line's expected profit today: a whole day's fares of its kind of day now
 * minus a day's running cost and its share of upkeep. */
function MoneyToday({ l, d, net, run, up, st }: Pick<Figures, "d" | "net" | "run" | "up"> & { l: LineInput; st: LineStats }) {
  if (!d || net === undefined) return <span class="val w-linemoney" />;
  return (
    <LazyTip class="val w-linemoney" make={() => lineMoneyTip(d.dayFares, run, up, vehicleOf(st), dayNote(l, st))}>
      <Money dollars={net} />
    </LazyTip>
  );
}

/** T-472, T-1677, T-1684, T-2236: a line's trains now, coloured by its load past the rated load in
 * the period now, graded over its stretches (T-2279) from `v`, its own kind of day's numbers, and
 * hovered with that day's figures for the level now as the line panel's dot is (`crowdLevel`). */
function TrainsNow({ d, n, period, at, vehicle, v, lev, stops, flip, ends }: { d?: LineToday; n: number; period: string; at: number; vehicle: Vehicle; v?: Float64Array; lev: Demand; stops: number; flip: boolean; ends?: [string, string] }) {
  const load = d && (v ? periodLoad(v, at, stops) ?? d.crowdLoad : d.crowdLoad);
  const cls = d && n > 0 ? crowdClass(load!) : "";
  // T-2919: a bus or boat line's cell is a train line's; until its crowding is in, its vehicles
  const make = () => (v && n > 0 ? crowdLevel(v, lev, stops, vehicle, flip, ends)?.tip : undefined)
    ?? (vehicle === "bus" || vehicle === "boat" ? t("linesTab.vehiclesTip", { period, vehicles: vehicle === "boat" ? boatsText(n) : busesText(n) }) : undefined);
  return <LazyTip class={"val w-trains " + (cls || "muted")} make={make}>{n}</LazyTip>;
}

/** T-1791: a group's riders, money and trains, each line's added up; hovers list them by line. */
function GroupFigures({ ls, w, status, figure, period, col }: { ls: LineInput[]; w: WorldView; status: LineStatus | null; figure: (l: LineInput) => Figures; period: string; col: (c: LineCol) => boolean }) {
  if (status) return <span class="val muted w-status">{statusText(status)}</span>;
  const run = ls.filter((l) => w.lineStats[l.id]?.status === "running");
  const by = (f: (l: LineInput) => string) => run.map((l) => `${l.name}: ${f(l)}`).join("\n");
  // a line just started names the group's state over one only loading
  const pending = run.map((l) => figure(l).k).filter((k): k is PendingKind => !!k).sort()[0];
  // (T-2678: while pending, each line's figure as its row shows it)
  const ridersOf = (l: LineInput) => (pending && figure(l).k ? figure(l).pending : figure(l).d?.riders) ?? null;
  const riders = run.reduce((n, l) => n + (ridersOf(l) ?? 0), 0);
  const any = run.some((l) => ridersOf(l) !== null);
  const anyProfit = run.some((l) => figure(l).net !== undefined);
  const net = run.reduce((n, l) => n + (figure(l).net ?? 0), 0);
  const n = run.reduce((k, l) => k + figure(l).trains, 0);
  return (
    <>
      {!col("riders") ? null : pending ? <PendingRiders k={pending} text={any ? count(riders) : ""} />
        : <LazyTip class="val w-riders" make={() => any ? t("linesTab.groupRidersTip", { count: count(riders), lines: by((l) => count(figure(l).d?.riders ?? 0)) }) : undefined}>{any ? count(riders) : ""}</LazyTip>}
      {!col("money") ? null : anyProfit ? <LazyTip class="val w-linemoney" make={() => t("linesTab.groupProfitTip", { money: money(net), lines: run.filter((l) => figure(l).known).map((l) => `${l.name}: ${money(figure(l).net ?? 0)}`).join("\n") })}><Money dollars={net} /></LazyTip> : <span class="val w-linemoney" />}
      {col("trains") && <LazyTip class="val w-trains" make={() => t("linesTab.groupTrainsTip", { period, count: n, lines: by((l) => String(figure(l).trains)) })}>{n}</LazyTip>}
    </>
  );
}

/** T-3420: a row's box, ticked while its lines are drawn on the map; a group's is ticked while all are, and a click
 * on it shows them all once any is hidden */
function VisToggle({ ids, group }: { ids: string[]; group?: boolean }) {
  const hid = hiddenLines.value, n = ids.filter((id) => hid.has(id)).length;
  const label = group ? t("linesTab.showGroup") : t("linesTab.showLine");
  return (
    <input type="checkbox" class={"vis-check" + (n > 0 && n < ids.length ? " some" : "")} checked={n === 0} aria-label={label}
      onClick={(e) => { e.stopPropagation(); setLinesHidden(ids, n === 0); }} onDblClick={(e) => e.stopPropagation()} />
  );
}

/** A drag of a row (T-1791, T-1813): the line (or "g:" and the group), where it started, the row
 * it is over and which part of it. */
interface Drag { id: string; x0: number; y0: number; x: number; y: number; on: boolean; over: string | null; part: "before" | "on" | "after" }

function TotalToday() {
  const tod = today.value;
  if (!tod.size) return null;
  let n = 0;
  for (const d of tod.values()) n += d.riders;
  return <span class="muted">{t("linesTab.ridersToday", { count: count(n) })}</span>;
}

interface CrowdInput { l: LineInput; st: LineStats; day: number; account: number; pending: boolean }
type CrowdAnswer = CrowdInput & { values: Float64Array };

function useCrowding(w: WorldView | null) {
  const [answers, publish] = useState(() => new Map<string, CrowdAnswer>());
  const first = useFirstAsk();
  const pending = linesPending.value;
  const account = accountVersion.value, hour = clock.hour.value, calendar = holidays.value, outlines = outlinesIn.value;
  useEffect(() => {
    let on = true;
    const live = () => on && accountVersion.peek() === account && listWorld.peek() === w;
    const byDay = DAY_KINDS.map((): CrowdInput[] => []);
    const next = new Map<string, CrowdAnswer>();
    for (const l of w?.save.lines ?? []) {
      const st = w!.lineStats[l.id];
      if (st?.status !== "running") continue;
      const day = kindIn(lineCountry(l.stops), Math.floor(lineSeconds(st) / 86400));
      const old = answers.get(l.id);
      // An account refresh must not blank compatible rows while another day's batch is in flight.
      if (old && old.l === l && old.st === st && old.day === day) next.set(l.id, old);
      byDay[day].push({ l, st, day, account, pending: pending.has(l.id) });
    }
    if (next.size !== answers.size) publish(new Map(next));
    const fresh = byDay.some((ls) => ls.length) && first();
    byDay.forEach(async (lines, day) => {
      // A read during a solve may still have the previous stop pattern. Ask again when it settles.
      const missing = lines.filter(({ l, pending }) => {
        const old = next.get(l.id);
        return !old || old.account !== account || old.pending !== pending;
      });
      // The worker can advance several lines of an account between messages before publishing
      // its next version. Read the full comparison in the same task as the changed lines.
      const asked = checkPatches() ? missing.concat(lines) : missing;
      if (!asked.length) return;
      const data = await queryClock({ what: "linesPeriods", lines: asked.map(({ l }) => l.num), day }, false, live, fresh);
      if (!live() || !data) return;
      let i = 0;
      for (const [index, input] of asked.entries()) {
        const id = input.l.id, n = data[i++];
        const values = data.subarray(i, i + n);
        i += n;
        const old = next.get(id)?.values;
        const same = old && old.length === n && sameNumbers(old, values);
        if (index >= missing.length) {
          if (!same) console.error("T-6673 check: crowding", id);
        } else {
          // Keeping a subarray would retain the whole batch as long as any one line survived.
          next.set(id, { ...input, values: same ? old : values.slice() });
        }
      }
      if (missing.length) publish(new Map(next));
    });
    return () => { on = false; };
  }, [w, account, hour, calendar, outlines, pending]);
  return answers;
}

function figuresOf(l: LineInput, st: LineStats, d: LineToday | undefined) {
  const running = st?.status === "running";
  const k = pendingOf(l);
  const known = profitKnown(l);
  const run = d && known ? runningToday(l, st) : 0;
  const up = d && known ? upkeepToday(l, st, d.dayUse) : 0;
  return {
    d, k, known, pending: k ? pendingRiders(l) : null,
    trains: running ? trainsNowAt(l.id) : 0,
    net: d && known ? d.dayFares - run - up : undefined,
    run, up,
  };
}
type Figures = ReturnType<typeof figuresOf>;

type Item = { ls: LineInput[]; g: number; name: string; kids: Item[] };

function buildFilterMeta(lines: readonly LineInput[], lineStats: WorldView["lineStats"], stAt: ReadonlyMap<string, StationInput>, busAt: ReadonlyMap<string, StationInput>) {
  const cityIds = new Map<string, Set<string>>();
  const allCities = new Set<string>();
  const types = new Set<number>();
  const firstZone = new Map<string, string>();
  const allFirstZones = new Set<string>();
  for (const l of lines) {
    const cs = new Set<string>();
    for (const id of l.stops) {
      const s = stAt.get(id) ?? busAt.get(id);
      const c = s && stationCity(s);
      if (c) { cs.add(c); allCities.add(c); }
    }
    cityIds.set(l.id, cs);
    if (l.stops.length) types.add(lineTypeRank(lineStats[l.id]));
    const s0 = stAt.get(l.stops[0]);
    const z0 = s0 ? stationZone(s0) : null;
    if (z0) { firstZone.set(l.id, z0); allFirstZones.add(z0); }
  }
  return {
    cityIds,
    typeChoices: [...types].sort((a, b) => a - b).map((r) => LINE_TYPES[r].id),
    cityChoiceIds: [...allCities],
    firstZone,
    firstZoneIds: [...allFirstZones],
  };
}

function buildGroupData(listed: readonly LineInput[]) {
  const groups = lineGroups(listed);
  const tree = groupTree(listed);
  const parentOf = (g: number) => { const p = tree.get(g)?.parent ?? 0; return tree.has(p) ? p : 0; };
  const lineItem = (l: LineInput): Item => ({ ls: [l], g: 0, name: l.name, kids: [] });
  const groupItem = (g: number): Item => {
    const n = tree.get(g)!, ls = groups.get(g) ?? n.lines;
    return { ls, g, name: groupName(ls, g), kids: [...n.lines.map(lineItem), ...n.groups.filter((k) => tree.has(k)).map(groupItem)] };
  };
  const allItems = [...listed.filter((l) => !directGroup(l)).map(lineItem), ...[...tree.keys()].filter((g) => !parentOf(g)).map(groupItem)];
  return { groups, tree, allItems };
}

// Pure builders keep closures out of LinesTab's scope so memoized filters never retain old WorldView/demand/crowd locals.
function buildFiltered(
  listed: readonly LineInput[],
  lineStats: WorldView["lineStats"],
  meta: ReturnType<typeof buildFilterMeta>,
  groupData: ReturnType<typeof buildGroupData>,
  sc: ScopedLists,
  types: readonly LineType[],
  cities: readonly string[],
  colCity: boolean,
  q: string,
  keepLine: string | null,
  zoneLabel: ReadonlyMap<string, string>,
) {
  const { cityIds, typeChoices, cityChoiceIds, firstZone } = meta;
  const { groups, tree, allItems } = groupData;
  const typeAt = (l: LineInput) => LINE_TYPES[lineTypeRank(lineStats[l.id])].id;
  const offTypes = new Set(typeChoices.length >= 2 ? types.filter((m) => typeChoices.includes(m)) : []);
  const offCities = new Set(cityChoiceIds.length >= 2 ? cities.filter((c) => cityChoiceIds.includes(c)) : []);
  /** a line the filters let through: one with no stops yet always, and one in no city whatever cities are chosen */
  const passes = (l: LineInput) => {
    if (!l.stops.length) return true;
    if (offTypes.has(typeAt(l))) return false;
    const cs = cityIds.get(l.id)!;
    return !offCities.size || !cs.size || [...cs].some((c) => !offCities.has(c));
  };
  const leftOut = offTypes.size || offCities.size ? listed.filter((l) => !passes(l)).length : 0;
  // the name filter: a line of that name, and every line in a group of that name (the group's row then shows them all)
  const named = new Set<string>();
  if (q) {
    for (const l of listed) if (nameHas(l.name, q)) named.add(l.id);
    for (const [g, n] of tree) {
      const ls = groups.get(g) ?? n.lines;
      if (nameHas(groupName(ls, g), q)) for (const l of ls) named.add(l.id);
    }
  }
  /** the selected line stays listed, as the scope keeps it */
  const shows = (l: LineInput) => (passes(l) && (!q || named.has(l.id))) || keepLine === l.id;
  // T-670: on the whole world, a city column once lines start in two or more cities (a line's city is where its first stop is)
  const cityOf = new Map<string, string>();
  if (sc.zone === null && colCity) {
    for (const l of sc.lines) {
      const z = firstZone.get(l.id);
      cityOf.set(l.id, z ? zoneLabel.get(z) ?? "" : "");
    }
  }
  const showCity = new Set(sc.lines.filter(shows).map((l) => cityOf.get(l.id)).filter(Boolean)).size >= 2;
  const shownIds = new Set(sc.lines.map((l) => l.id));
  const listedItems = allItems.filter((it) => it.ls.some((l) => shownIds.has(l.id) && shows(l)));
  return { leftOut, passes, shows, cityOf, showCity, listedItems };
}

function nearOfLines(ls: readonly LineInput[], lineDist: ReadonlyMap<string, number>): number | undefined {
  return ls.reduce<number | undefined>((m, l) => { const d = lineDist.get(l.id); return d === undefined ? m : m === undefined ? d : Math.min(m, d); }, undefined);
}

/** items in the order shown, a group's members too: the hand order, else the tab's sort */
function sortLineItems(
  its: readonly Item[],
  opts: {
    hand: readonly string[];
    key: string | null;
    dir: number;
    lineStats: WorldView["lineStats"];
    cityOf: ReadonlyMap<string, string>;
    lineDist: ReadonlyMap<string, number>;
    figure?: (l: LineInput) => Figures;
  },
): Item[] {
  const { hand, key, dir, lineStats, cityOf, lineDist, figure } = opts;
  const sum = (ls: readonly LineInput[], f: (l: LineInput) => number) => ls.reduce((n, l) => n + f(l), 0);
  const order = (a: Item, b: Item) =>
    (key === "kind" ? (typeOfLines(a.ls, lineStats) - typeOfLines(b.ls, lineStats)) * dir
      : key === "city" ? natural(cityOf.get(a.ls[0].id) ?? "", cityOf.get(b.ls[0].id) ?? "") * dir
      : key === "riders" ? (sum(a.ls, (l) => figure!(l).d?.riders ?? 0) - sum(b.ls, (l) => figure!(l).d?.riders ?? 0)) * dir
      : key === "money" ? (sum(a.ls, (l) => figure!(l).net ?? 0) - sum(b.ls, (l) => figure!(l).net ?? 0)) * dir
      : key === "trains" ? (sum(a.ls, (l) => figure!(l).trains) - sum(b.ls, (l) => figure!(l).trains)) * dir
      : key === "near" ? byNear(nearOfLines(a.ls, lineDist), nearOfLines(b.ls, lineDist), dir) : 0)
    || natural(a.name, b.name) * (key === "name" ? dir : 1) || a.ls[0].num - b.ls[0].num;
  const sortRec = (list: readonly Item[]): Item[] => {
    const out = hand.length ? byHand([...list].sort(order), (it) => it.ls.map((l) => l.id), hand) : [...list].sort(order);
    return out.map((it) => (it.g ? { ...it, kids: sortRec(it.kids) } : it));
  };
  return sortRec(its);
}

interface RowHandlers {
  pointerDown: (e: PointerEvent, id: string) => void;
  pick: (id: string) => void;
  rename: (id: string | null) => void;
}
interface LineProps extends Figures {
  l: LineInput;
  st: LineStats;
  handlers: { current: RowHandlers };
  cls: string;
  depth: number;
  markDepth?: number;
  eyes: boolean;
  renaming: boolean;
  city?: string;
  riders: boolean;
  money: boolean;
  showTrains: boolean;
  kind: boolean;
  near: boolean;
  distance?: number;
  at: number;
  lev: Demand;
  v?: Float64Array;
  flip: boolean;
  start?: string;
  end?: string;
}

function nameBesideBullet({ name, letter }: LineInput): string {
  const prefix = letter + " ";
  return letter && name.startsWith(prefix) ? name.slice(prefix.length).trimStart() || name : name;
}

function listName(name: string) {
  if (!/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(name)) return name;
  const last = /[\s\p{Ps}\p{Pd}]([^\s\p{Ps}\p{Pd}]+)$/u.exec(name);
  if (!last || !last.index) return name;
  const tail = last[1];
  return <><span class="ln-head">{name.slice(0, -tail.length)}</span><span class="ln-tail">{tail}</span></>;
}

const LineRow = memo(function LineRow({ l, st, handlers, cls, depth, markDepth, eyes, renaming, city, riders, money, showTrains,
  kind, near, distance, at, lev, v, flip, start, end, d, k, pending, trains, net, run, up }: LineProps) {
  if (import.meta.env.DEV) listStats.lineRows++;
  const status = st.status !== "running" ? statusText(st.status) : "";
  return (
    <li class={cls} style={depth || markDepth !== undefined ? { "--depth": depth || undefined, "--mark-depth": markDepth } : undefined}
      data-drop={"l:" + l.id} onPointerDown={(e) => handlers.current.pointerDown(e, l.id)} onClick={() => handlers.current.pick(l.id)} onDblClick={() => locateLine(l.stops)}>
      {eyes && <VisToggle ids={[l.id]} />}
      <Chip line={l} />
      {renaming ? (
        <input class="name-edit grow" value={l.name} aria-label={t("linesTab.lineName")} ref={(el) => { if (el && document.activeElement !== el) { el.focus(); el.select(); } }}
          onClick={(e) => e.stopPropagation()} onDblClick={(e) => e.stopPropagation()} onPointerDown={(e) => e.stopPropagation()}
          onBlur={(e) => { handlers.current.rename(null); renameLine(l.id, e.currentTarget.value); }} onKeyDown={(e) => { if (composing(e)) return; if (e.key === "Enter") e.currentTarget.blur(); if (e.key === "Escape") handlers.current.rename(null); }} />
      ) : (
        // T-2786: a triple click renames (a double click snaps the camera)
        <span class="grow line-name" data-tip={l.name} data-status={status || undefined} onClick={(e) => { if (e.detail === 3) { e.stopPropagation(); handlers.current.rename(l.id); } }}>{listName(nameBesideBullet(l))}</span>
      )}
      {city !== undefined && <span class="val muted w-city" data-tip={city ? t("linesTab.cityTip", { city }) : undefined}>{city}</span>}
      {st.status !== "running" ? (
        <span class="val muted w-status">{status}</span>
      ) : (
        <>
          {riders && <RidersToday line={l.id} d={d} k={k} pending={pending} />}
          {money && <MoneyToday l={l} d={d} net={net} run={run} up={up} st={st} />}
          {showTrains && <TrainsNow d={d} n={trains} period={PERIODS[at]?.name ?? ""} at={at} vehicle={vehicleOf(st)} v={v} lev={lev} stops={l.stops.length} flip={flip} ends={start !== undefined && end !== undefined ? [start, end] : undefined} />}
        </>
      )}
      {kind && <TypeCell rank={lineTypeRank(st)} />}
      {near && <Near m={distance} />}
    </li>
  );
});

export function LinesTab() {
  const [creating, setCreating] = useState(false);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [renaming, setRenaming] = useState<number | null>(null);
  const [renamingLine, setRenamingLine] = useState<string | null>(null);
  /** a drag just ended: the click that follows it selects nothing */
  const dragged = useRef(false);
  useToday(); // T-446: riders in the past 24 hours, kept fresh while the tab is open
  if (import.meta.env.DEV) listStats.lines++;
  const handlers = useRef<RowHandlers>(null!);
  const w = listWorld.value;
  const crowd = useCrowding(w);
  // T-3799: a sort on a column the gear turned off goes to Name (the rows sort by name meanwhile, below)
  const sortOff = (linesView.value.cols as readonly string[]).includes(lineSort.value.key);
  useEffect(() => { if (sortOff) lineSort.value = { key: "name", dir: 1 }; }, [sortOff]);
  // T-3994: On desktop, Money goes when the columns actually shown leave no room for it (92 is the
  // name's share plus bullet and padding). T-8465: On a phone, drop columns from the bottom of
  // LINE_COLS until the name keeps room for about 12 characters.
  const boxRef = useRef<HTMLDivElement>(null);
  const headKey = useRef("");
  const fitCols = () => {
    const box = boxRef.current;
    if (!box) return;
    delete box.dataset.hideCols;
    const head = box.querySelector(".sort-head");
    if (!head || !box.clientWidth) return;
    const widthOf = (cls: string) => {
      const el = head.querySelector<HTMLElement>(`:scope > .${cls}`);
      return el?.offsetWidth ? el.offsetWidth + 8 : 0;
    };
    if (!PHONE.matches) {
      const moneyW = widthOf("w-linemoney");
      if (!moneyW) return;
      let need = 92 + moneyW;
      for (const c of head.querySelectorAll<HTMLElement>(":scope > :is(.w-city, .w-riders, .w-trains, .w-kind, .w-near)")) need += c.offsetWidth ? c.offsetWidth + 8 : 0;
      if (box.clientWidth < need) box.dataset.hideCols = "money";
      return;
    }
    const widths = DROP_ORDER.map((c) => [c, widthOf(COL_CLASS[c])] as const);
    let need = PHONE_NAME_MIN + widthOf("w-near");
    for (const [, cw] of widths) need += cw;
    const hidden: LineCol[] = [];
    for (const [c, cw] of widths) {
      if (box.clientWidth >= need) break;
      if (cw) { hidden.push(c); need -= cw; }
    }
    if (hidden.length) box.dataset.hideCols = hidden.join(" ");
  };
  useEffect(() => {
    const box = boxRef.current;
    if (!box || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(fitCols);
    ro.observe(box);
    PHONE.addEventListener("change", fitCols);
    return () => { ro.disconnect(); PHONE.removeEventListener("change", fitCols); };
  }, [!!w]);
  useEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    const head = box.querySelector(".sort-head");
    const k = box.className + "|" + (head ? [...head.children].map((c) => c.className.replace(/\bon\b/g, "")).join(",") : "");
    if (k === headKey.current) return;
    headKey.current = k;
    fitCols();
  });
  const sel = selection.value;
  // T-1813: while the player's hand order holds, no sort
  const hand = handOrder.value.lines;
  // T-3799: the columns the gear turned off
  const view = linesView.value;
  const offCols = new Set<string>(view.cols);
  const col = (c: LineCol) => !offCols.has(c);
  const key = hand.length ? null : sortOff ? "name" : lineSort.value.key, dir = sortOff ? 1 : lineSort.value.dir;
  const keepLine = sel?.kind === "line" || sel?.kind === "train" ? sel.line : null;
  const isSel = (id: string) => keepLine === id;
  // T-332: only the viewed place unless the world is chosen
  const sc = w ? scopedLists(w.save.stations, w.save.lines, "line", keepLine, key === "near") : null;
  const [limit, more] = useRowLimit(sc?.zone ?? null);
  // T-3816: the gear's filters, on top of the scope. The choices are the whole game's, so they hold still as the
  // view moves; a turned-off choice the game does not offer now (another game's city) counts for nothing.
  const listed = w?.save.lines ?? null;
  const lineStats = w?.lineStats ?? null;
  const stAt = w ? stationsById(w) : null, busAt = w ? busStopsById(w) : null;
  const zones = zonesLoaded.value;
  const meta = useMemo(
    () => (listed && lineStats && stAt && busAt ? buildFilterMeta(listed, lineStats, stAt, busAt) : null),
    [listed, lineStats, stAt, busAt, zones],
  );
  const colCity = col("city");
  // Resolve unique first-stop zone names once per render so cityOf/order caches track language and zone-name loads.
  const zoneLabel = new Map<string, string>();
  let zoneLabelsKey = "";
  if (sc && meta && sc.zone === null && colCity) {
    for (const z of meta.firstZoneIds) {
      const name = tPlace(z, cityById(z).name);
      zoneLabel.set(z, name);
      zoneLabelsKey += z + "=" + name + "\0";
    }
  }
  const pending = panelFields.value;
  const groupData = useMemo(() => (listed ? buildGroupData(listed) : null), [listed, pending]);
  const q = normalise(linesFind.value);
  const filtered = useMemo(
    () => (listed && lineStats && meta && groupData && sc
      ? buildFiltered(listed, lineStats, meta, groupData, sc, view.types, view.cities, colCity, q, keepLine, zoneLabel)
      : null),
    [listed, lineStats, meta, groupData, sc, view.types,view.cities, colCity, q, keepLine, zoneLabelsKey],
  );
  const figureSort = key === "riders" || key === "money" || key === "trains";
  const staticItems = useMemo(
    () => (!filtered || !lineStats || !sc || figureSort
      ? null
      : sortLineItems(filtered.listedItems, { hand, key, dir, lineStats, cityOf: filtered.cityOf, lineDist: sc.lineDist })),
    [filtered, lineStats, sc, hand, key, dir, figureSort],
  );
  if (!w || !listed || !sc || !meta || !groupData || !filtered) return null;
  const tod = today.value;
  void todayService.value;
  void linesCalculating.value;
  void demandView.value; // (read in `lineRow`, not held here: rows kept from an earlier draw keep this scope, T-7423)
  const figures = new Map<string, Figures>();
  // Lazy per-line figures; stay untracked so reading world/moneyState does not subscribe LinesTab to edits.
  const figure = (l: LineInput) => {
    let f = figures.get(l.id);
    if (!f) {
      f = untracked(() => figuresOf(l, w.lineStats[l.id], tod.get(l.id)));
      figures.set(l.id, f);
    }
    return f;
  };
  const newLine = async () => {
    if (creating) return;
    setCreating(true);
    try { await createLine(); } finally { setCreating(false); }
  };
  const { typeChoices, cityChoiceIds } = meta;
  const cityChoices = cityChoiceIds.map((id): [string, string] => [id, tPlace(id, cityById(id).name)]).sort((a, b) => natural(a[1], b[1]));
  const { tree, allItems } = groupData;
  const { leftOut, passes, shows, cityOf, showCity, listedItems } = filtered;
  // T-1791: a group is one row, sorted by its lines' figures added up; it shows, with all its
  // lines, when any of them is in the viewed place. T-3423: a group's members are lines and groups,
  // to any depth; `ls` is every line in it. T-3816: a group shows if any line in it passes the gear's filters, and
  // inside it only those that pass; its figures are still every line's. The name filter goes the same way.
  const parentOf = (g: number) => { const p = tree.get(g)?.parent ?? 0; return tree.has(p) ? p : 0; };
  /** `g` and the groups around it, nearest first */
  const upFrom = (g: number) => { const out: number[] = []; for (let c = g; c && !out.includes(c); c = parentOf(c)) out.push(c); return out; };
  const near = (ls: LineInput[]) => nearOfLines(ls, sc.lineDist);
  const typeOf = (ls: LineInput[]) => typeOfLines(ls, w.lineStats);
  const sortOpts = { hand, key, dir, lineStats: w.lineStats, cityOf, lineDist: sc.lineDist, figure };
  const items = staticItems ?? sortLineItems(listedItems, sortOpts);
  /** a group's members as listed: the lines and groups with a line the filters let through */
  const kidsShown = (it: Item) => it.kids.filter((k) => k.ls.some(shows));
  /** an item's lines in the order shown */
  const linesIn = (it: Item): string[] => (it.g ? it.kids.flatMap(linesIn) : [it.ls[0].id]);
  /** every line in the order shown, the hidden ones included (computed on demand for a drag drop) */
  const fullOrder = () => sortLineItems(allItems, sortOpts).flatMap(linesIn);
  const findGroup = (g: number, its: readonly Item[] = items): Item | undefined => {
    for (const it of its) {
      if (it.g === g) return it;
      const k = it.g ? findGroup(g, it.kids) : undefined;
      if (k) return k;
    }
    return undefined;
  };
  const closed = closedGroups.value;
  const periodOf = (l: LineInput) => PERIODS[periodAt(lineSeconds(w.lineStats[l.id]))]?.name ?? "";

  // T-1791, T-1813, T-3423: drag a row onto the middle of a group's row to put it in that group, or
  // onto a line's row to join the line's group (or, beside it where it is, to make a new group of the
  // two); into a gap between rows to put it there, out of its group unless the gap is inside it (or
  // another open group, which it then joins). A line and a group's row move alike; never into itself.
  type Row = { key: string; it: Item; line?: LineInput; home: number; depth: number };
  const rowsOf = (it: Item, home: number, depth: number): Row[] => it.g === 0
    ? [{ key: "l:" + it.ls[0].id, it, line: it.ls[0], home, depth }]
    : [{ key: "g:" + it.g, it, home, depth }, ...(!closed.has(it.g) ? kidsShown(it).flatMap((k) => rowsOf(k, it.g, depth + 1)) : [])];
  let rowListCache: Row[] | null = null;
  const getRowList = () => (rowListCache ??= items.flatMap((it) => rowsOf(it, 0, 0)));
  /** What a drop does: `with` the line or group dropped onto, or `at` the gap (a row index) */
  type Drop = { with: Row } | { at: number };
  const dropAt = (d: Drag): Drop | null => {
    const rows = getRowList();
    const i = rows.findIndex((r) => r.key === d.over);
    if (i < 0) return null;
    if (d.part === "on") return { with: rows[i] };
    return { at: d.part === "before" ? i : i + 1 };
  };
  /** the gap's group (0 for none) for a row from group `from`, and the line it goes before or after:
   * the group of the row under the gap, unless `from` closes between the rows (the gap under its last
   * row counts as inside it for its own members) */
  const gapOf = (at: number, from: number): { g: number; before?: string; after?: string } => {
    const rows = getRowList();
    const a = rows[at - 1], b = rows[at];
    const under = b ? b.home : 0;
    if (a && from && from !== under && upFrom(a.home).includes(from) && !upFrom(under).includes(from)) { const ls = linesIn(a.it); return { g: from, after: ls[ls.length - 1] }; }
    if (!b) return { g: 0 };
    return { g: under, before: linesIn(b.it)[0] };
  };
  /** what the drag would change, or null for nothing */
  type Plan = { join?: number | "new"; with?: string; parent?: number; order?: string[]; gapG?: number };
  const plan = (d: Drag): Plan | null => {
    const to = dropAt(d);
    if (!to) return null;
    const grp = d.id.startsWith("g:") ? Number(d.id.slice(2)) : 0;
    const dragged = grp ? undefined : listed.find((l) => l.id === d.id);
    const from = grp ? parentOf(grp) : dragged ? directGroup(dragged) : 0;
    /** `g` is the dragged group or inside it */
    const within = (g: number) => !!grp && upFrom(g).includes(grp);
    if ("with" in to) {
      const r = to.with;
      if (r.line?.id === d.id || r.it.g === grp && grp) return null;
      if (r.it.g) return within(r.it.g) || r.it.g === from ? null : { join: r.it.g };
      const c = r.home;
      if (within(c)) return null;
      if (c && c !== from) return { join: c };
      // two rows that are all their group holds are already the group they would make
      const g = tree.get(c);
      return g && g.lines.length + g.groups.length === 2 ? null : { join: "new", with: r.line!.id, parent: c };
    }
    const gap = gapOf(to.at, from);
    if (within(gap.g)) return null;
    const moved = grp ? linesIn(findGroup(grp)!) : [d.id];
    const out: Plan = { gapG: gap.g, join: gap.g !== from ? gap.g : undefined };
    const anchor = gap.before ?? gap.after;
    // The gap above a group can be anchored to the very line leaving it.
    if (!anchor || !moved.includes(anchor)) {
      const before = fullOrder();
      const order = before.filter((id) => !moved.includes(id));
      const i = anchor ? order.indexOf(anchor) + (gap.after ? 1 : 0) : order.length;
      const after = [...order.slice(0, i), ...moved, ...order.slice(i)];
      if (after.join() !== before.join()) out.order = after;
    }
    return out.order || out.join !== undefined ? out : null;
  };
  const dropLine = (d: Drag) => {
    const p = plan(d);
    if (!p) return;
    if (p.order) setHandOrder("lines", p.order);
    // T-1855: a group's row is never sent as a line
    const grp = d.id.startsWith("g:") ? Number(d.id.slice(2)) : 0;
    const lines = grp ? [] : [Number(d.id)], groups = grp ? [grp] : [];
    if (p.join === "new") void edit({ op: "groupMembers", lines: [Number(p.with), ...lines], groups, group: "new", parent: p.parent ?? 0 });
    else if (p.join !== undefined) void edit({ op: "groupMembers", lines, groups, group: p.join, parent: 0 });
  };
  const pointerDown = (e: PointerEvent, id: string) => {
    if (e.button !== 0) return;
    const touch = e.pointerType === "touch";
    if ((e.target as Element | null)?.closest?.("button, input")) return;
    const d: Drag = { id, x0: e.clientX, y0: e.clientY, x: e.clientX, y: e.clientY, on: false, over: null, part: "on" };
    // touch: a swipe scrolls the list, so a drag starts only after a press-and-hold that has not moved
    let armed = !touch, hold = 0;
    const last = { x: e.clientX, y: e.clientY };
    const follow = (x: number, y: number) => {
      d.x = x; d.y = y;
      const row = document.elementFromPoint(x, y)?.closest("[data-drop]") as HTMLElement | null;
      d.over = row?.dataset.drop ?? null;
      if (row) {
        const b = row.getBoundingClientRect(), f = (y - b.top) / Math.max(1, b.height);
        d.part = f < 1 / 3 ? "before" : f > 2 / 3 ? "after" : "on";
      }
    };
    const stop = () => {
      clearTimeout(hold);
      removeEventListener("pointermove", move);
      removeEventListener("pointerup", end);
      removeEventListener("pointercancel", abort);
      removeEventListener("keydown", key);
      removeEventListener("touchmove", noScroll);
      removeEventListener("contextmenu", noMenu);
    };
    const abort = () => { stop(); setDrag(null); };
    const noScroll = (t: TouchEvent) => { if (d.on && t.cancelable) t.preventDefault(); };
    const noMenu = (c: Event) => c.preventDefault();
    const move = (m: PointerEvent) => {
      last.x = m.clientX; last.y = m.clientY;
      if (!armed) {
        if (Math.hypot(m.clientX - d.x0, m.clientY - d.y0) > TOUCH_SLOP_PX) abort();
        return;
      }
      if (!d.on && Math.hypot(m.clientX - d.x0, m.clientY - d.y0) < DRAG_PX) return;
      d.on = true;
      // the middle third of a row groups, the rest is the gap above or below
      follow(m.clientX, m.clientY);
      setDrag({ ...d });
    };
    const end = (u: PointerEvent | KeyboardEvent) => {
      stop();
      if (d.on) {
        dragged.current = true;
        setTimeout(() => { dragged.current = false; }, 0);
        if (u.type === "pointerup") dropLine(d);
      } else if (u.type === "pointerup" && (u.target as Element | null)?.closest?.("ul.rows") && !(u.target as Element).closest("button, input")) {
        // the list may have sorted again under the press, which moves the row and loses the click: open what the press began on
        pick(id);
        dragged.current = true;
        setTimeout(() => { dragged.current = false; }, 0);
      }
      setDrag(null);
    };
    const key = (k: KeyboardEvent) => { if (k.key === "Escape") end(k); };
    addEventListener("pointermove", move);
    addEventListener("pointerup", end);
    addEventListener("keydown", key);
    if (touch) {
      addEventListener("pointercancel", abort);
      addEventListener("touchmove", noScroll, { passive: false });
      addEventListener("contextmenu", noMenu);
      hold = window.setTimeout(() => {
        armed = true; d.on = true;
        follow(last.x, last.y);
        setDrag({ ...d });
        navigator.vibrate?.(15);
      }, TOUCH_HOLD_MS);
    }
  };
  /** the rows marked while dragging: the one dropped onto, or the gap's line above or below a row */
  const marks = new Map<string, string>();
  let markDepth = 0; // the indent of the group the gap marker puts the row in
  if (drag?.on) {
    const p = plan(drag), to = p && dropAt(drag);
    if (to && "with" in to) {
      marks.set(to.with.key, " drop-on");
      if (typeof p.join === "number" && to.with.line) marks.set("g:" + p.join, " drop-on");
    } else if (to) {
      marks.set(drag.over!, drag.part === "before" ? " drop-before" : " drop-after");
      const gr = p?.gapG ? getRowList().find((r) => r.key === "g:" + p.gapG) : undefined;
      markDepth = gr ? gr.depth + 1 : 0;
    }
  }
  function pick(id: string) {
    if (dragged.current) return;
    selection.value = id.startsWith("g:") ? { kind: "group", group: Number(id.slice(2)) } : { kind: "line", line: id };
  }
  // T-3420: the lines hidden on the map, and whether the rows show their eyes
  const hid = hiddenLines.value, eyes = visToggles.value;
  /** T-3423: a row in a group, indented a step for each group it is in */
  const depthOf = (depth: number, drop?: string) => {
    const style: Record<string, number> = {};
    if (depth) style["--depth"] = depth;
    if (drop && marks.has(drop)) style["--mark-depth"] = markDepth;
    return { cls: depth ? " in-group" : "", style: depth || drop && marks.has(drop) ? style : undefined };
  };
  handlers.current = { pointerDown, pick, rename: setRenamingLine };
  const lineRow = (l: LineInput, depth: number) => {
    const st = w.lineStats[l.id], drop = "l:" + l.id;
    const sec = lineSeconds(st), ends = endNames(l);
    const v = crowd.get(l.id)?.values;
    return <LineRow key={drop} l={l} st={st} handlers={handlers} {...figure(l)}
      cls={(isSel(l.id) ? "on" : "") + (depth ? " in-group" : "") + (hid.has(l.id) ? " hidden-line" : "") + (marks.get(drop) ?? "") + (drag?.on && drag.id === l.id ? " dragged" : "")}
      depth={depth} markDepth={marks.has(drop) ? markDepth : undefined} eyes={eyes} renaming={renamingLine === l.id}
      city={showCity ? cityOf.get(l.id) ?? "" : undefined} riders={col("riders")} money={col("money")} showTrains={col("trains")}
      kind={col("kind")} near={key === "near"} distance={sc.lineDist.get(l.id)} at={periodAt(sec)} lev={demandAt(sec)}
      v={v && v.length >= PERIODS.length * PERIOD_STRIDE && lineFiguresIn(demandView.peek(), l.id, l.stops.length, st.backRun?.length) ? v : undefined}
      flip={lineReversed(l, w, !!st.loop)} start={ends?.[0]} end={ends?.[1]} />;
  };
  const groupRow = (it: Item, depth: number): JSX.Element => {
    const isOpen = !closed.has(it.g), drop = "g:" + it.g, dp = depthOf(depth, drop);
    const on = !isOpen && sel?.kind === "group" && sel.group === it.g;
    const gst = groupStatus(it.ls, w.lineStats);
    const status = gst ? statusText(gst) : "";
    return (
      <li key={drop} class={"group-row" + (on ? " on" : "") + dp.cls + (it.ls.every((l) => hid.has(l.id)) ? " hidden-line" : "") + (marks.get(drop) ?? "") + (drag?.on && drag.id === drop ? " dragged" : "")} style={dp.style} data-drop={drop} onPointerDown={(e) => pointerDown(e, drop)}
        onClick={() => { if (!dragged.current) selection.value = { kind: "group", group: it.g }; }} onDblClick={() => locateLine(it.ls.flatMap((l) => l.stops))}>
        {eyes && <VisToggle ids={it.ls.map((l) => l.id)} group />}
        <button class={"btn icon mini chevron" + (isOpen ? " open" : "")} data-tip={isOpen ? t("linesTab.closeGroupTip") : t("linesTab.openGroupTip")} aria-label={isOpen ? t("linesTab.closeGroup") : t("linesTab.openGroup")}
          aria-expanded={isOpen} onClick={(e) => { e.stopPropagation(); if (e.detail < 2) toggleGroup(it.g); }}
          onDblClick={(e) => { e.stopPropagation(); setAllGroups(closedGroups.peek().has(it.g) ? tree.keys() : null); }}><Icon.chevron /></button>
        <GroupPill ls={it.ls} g={it.g} tip={it.ls.map((l) => l.name).join("\n")} />
        {renaming === it.g ? (
          <input class="name-edit grow" value={it.name} aria-label={t("linesTab.groupName")} ref={(el) => { if (el && document.activeElement !== el) { el.focus(); el.select(); } }}
            onClick={(e) => e.stopPropagation()} onDblClick={(e) => e.stopPropagation()} onPointerDown={(e) => e.stopPropagation()}
            onBlur={(e) => renameGroup(it, e.currentTarget.value)} onKeyDown={(e) => { if (composing(e)) return; if (e.key === "Enter") e.currentTarget.blur(); if (e.key === "Escape") setRenaming(null); }} />
        ) : (
          <span class="grow line-name" data-tip={it.name} data-status={status || undefined} onDblClick={(e) => { e.stopPropagation(); setRenaming(it.g); }}>{listName(it.name)}</span>
        )}
        {showCity && <span class="val muted w-city">{cityOf.get(it.ls[0].id)}</span>}
        <GroupFigures ls={it.ls} w={w} status={gst} figure={figure} period={periodOf(it.ls[0])} col={col} />
        {col("kind") && <TypeCell rank={typeOf(it.ls)} />}
        {key === "near" && <Near m={near(it.ls)} />}
      </li>
    );
  };
  const renameGroup = (it: Item, typed: string) => {
    setRenaming(null);
    const n = typed.trim();
    if (n && n !== it.name) void edit({ op: "groupName", group: it.g, name: n });
  };
  const ghost = drag?.on ? w.save.lines.find((l) => l.id === drag.id) : undefined;
  const ghostGroup = drag?.on && drag.id.startsWith("g:") ? (findGroup(Number(drag.id.slice(2))) ?? findGroup(Number(drag.id.slice(2)), allItems)) : undefined;
  const hasLines = w.save.lines.length > 0;
  const findOpen = hasLines && (linesFindOpen.value || linesFind.value.length > 0);
  const rows = getRowList();
  return (
    <>
      <div class="line-list-actions">
        <span style={{ display: "flex", gap: "6px" }}>
          <button class="btn text" data-guide="line" data-tip={tipKeys(t("linesTab.newLineTip", { key: "N" }))} onClick={newLine} disabled={creating}><Icon.plus />{t("linesTab.newLine")}<span class="key muted">N</span></button>
        </span>
        <span class="list-vis">
          {/* T-3420: hide mode; leaving it shows every line again */}
          <button class={"btn icon" + (eyes ? " on" : "")} data-tip={eyes ? t("linesTab.showAllLines") : t("linesTab.hideLines")} aria-label={eyes ? t("linesTab.showAllLines") : t("linesTab.hideLines")} aria-pressed={eyes}
            onClick={() => { if (visToggles.peek()) showAllLines(); visToggles.value = !visToggles.peek(); }}><Icon.eye /></button>
          <LinesGear types={typeChoices} cities={cityChoices} leftOut={leftOut} />
          {hasLines && <ListFindButton open={linesFindOpen} text={linesFind} on={findOpen} />}
          <ScopeToggle />
        </span>
      </div>
      {findOpen && <ListFind text={linesFind} open={linesFindOpen} />}
      {items.length === 0 && <p class="muted">{w.save.lines.length === 0 ? t("linesTab.none") : q && sc.lines.some(passes) ? t("linesTab.noMatch") : t("linesTab.noneHere")}</p>}
      <div ref={boxRef} class={"lines-box" + (showCity ? " with-city" : "") + (key === "near" ? " near-on" : "") + (eyes ? " vis-on" : "")}>
      {w.save.lines.length > 0 && <SortHead sort={lineSort} hand={hand.length ? () => setHandOrder("lines", []) : undefined} cols={[
        { key: "name", label: t("linesTab.colName"), tip: t("linesTab.sortName"), first: 1 },
        ...(showCity ? [{ key: "city" as const, label: t("linesTab.colCity"), tip: t("linesTab.sortCity"), first: 1 as const, cls: "w-city", left: true }] : []),
        ...([
          { key: "riders", label: t("linesTab.colRiders"), tip: t("linesTab.sortRiders"), first: -1, cls: "w-riders" },
          { key: "money", label: t("linesTab.colMoney"), tip: t("linesTab.sortMoney"), first: -1, cls: "w-linemoney" },
          { key: "trains", label: t("linesTab.colTrains"), tip: t("linesTab.sortTrains"), first: -1, cls: "w-trains" },
          { key: "kind", label: t("linesTab.colType"), tip: t("linesTab.sortType"), first: 1, cls: "w-kind", left: true },
        ] as const).filter((c) => col(c.key)),
        { key: "near", label: t("linesTab.colNear"), tip: t("linesTab.sortNear"), first: 1, ...(key === "near" ? { cls: "w-near" } : { cls: "near-off", beside: true }) },
      ]} />}
      <ul class={"rows pick" + (drag?.on ? " dragging" : "")}>
        {rows.slice(0, limit).map((r) => (r.line ? lineRow(r.line, r.depth) : groupRow(r.it, r.depth)))}
        {rows.length > limit && <MoreRows key={limit} more={more} />}
      </ul>
      </div>
      {ghost && drag && (
        // the dock is zoomed by the UI scale, the pointer is not
        <div class="row-ghost" style={{ left: (drag.x + 12) / uiScale.value + "px", top: (drag.y + 8) / uiScale.value + "px" }}>
          <Chip line={ghost} plain /><span>{nameBesideBullet(ghost)}</span>
        </div>
      )}
      {ghostGroup && drag && (
        <div class="row-ghost" style={{ left: (drag.x + 12) / uiScale.value + "px", top: (drag.y + 8) / uiScale.value + "px" }}>
          <GroupPill ls={ghostGroup.ls} g={ghostGroup.g} /><span>{ghostGroup.name}</span>
        </div>
      )}
      <div class="pane-foot">
        <TotalToday />
      </div>
    </>
  );
}
