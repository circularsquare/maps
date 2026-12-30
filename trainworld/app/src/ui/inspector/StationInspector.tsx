// The station inspector (SPEC 8): a station on its own, or its complex.

import { useEffect, useState } from "preact/hooks";
import { clock } from "../../game/clock";
import { t as tr, tNumber } from "../../i18n";
import { mobileDevice } from "../../workers/deviceMemory";
import { stationDemand } from "../../game/demand";
import { area, count, distance, duration, levelLabel, money, roughDistance, smallMoney, upkeepHereLines } from "../../game/format";
import { groundDist, groundScale } from "../../game/coords";
import { outlineArea } from "../../game/buildings";
import { buildingMembersById, buildingOf, hallWaiting } from "../../game/buildingView";
import { hallRoom } from "../../game/buildingLayout";
import { platformOffsets } from "../../game/complexes";
import { passagePrice } from "../../game/upgrades";
import type { BuildingInput, LineInput, StationInput } from "../../game/types";
import { complexOf, inComplexView, openAlone } from "../../game/complexView";
import { complexNow, waitToward, type ComplexNow } from "../../game/complexLive";
import { LINK_MAX_M } from "../../game/complexes";
import { cancelLink, joining, linking, linksAmong, startJoin, stationNodes, unlink } from "../../game/links";
import { shiftAt } from "../../game/localTime";
import { copyStationLayout } from "../../game/stationLayout";
import { display, selection } from "../../game/ui";
import { specOf, TRACK_SPECS } from "../../game/trackKinds";
import { stationVehicle, vehicleOf } from "../../game/vehicle";
import { edit, linesAt, linesAtMap, say, stationNames, stationsById, stopLabel, world } from "../../game/world";
import { platformRefusal } from "../../game/issues";
import { live } from "../../map/live";
import { removeThing } from "../../game/remove";
import { constructPieces, sayConstructed } from "../../game/lineActions";
import { heldPlatformVersion, refreshBlueprintQuote, useConstructQuote } from "../../game/quotes";
import { ConstructTotal } from "../Blueprint";
import { shownStation } from "../../map/stationAhead";
import { CAR_M, nextLeavingAt, platformsAt, stepPlatform } from "../../game/boarding";
import { carsText } from "./schedule";
import { lineBoardingsAt, today, useToday, type LineToday } from "../../game/today";
import { stationLineOrder } from "../stationLines";
import { sortByLine, sortLines } from "../../game/placeLineOrder";
import { moneyState, stationUse, type MoneyState } from "../../game/money";
import { nodeUpkeepHere } from "../../game/regionMoney";
import { upkeepScaleAt } from "../../game/regionRules";
import { zoneCountry } from "../../game/cities";
import { stationZone } from "../../game/zonePlace";
import { BoardingsHeader, Actions, Built, Chip, Icon, Row, Stepper } from "../widgets";
import { nextSuggestion } from "../../map/stationNames";
import { NameEdit } from "./NameEdit";
import { StationConnections } from "./BusConnections";
import { pickTool, RENAME_KEY } from "../toolKeys";
import { complexTitle } from "../../game/complexLead";
import { locateStation } from "../locate";
import { ComplexMap } from "./ComplexMap";
import { ClosestStations } from "./ClosestStations";
import { PurposeSplit } from "./PurposeSplit";
import { StationUpgrades, TerminalButton } from "./StationUpgrades";
import { PlatformPicture, pictureHeld, usePicture, type Picture } from "./PlatformPicture";
import { pointAtPicture, shownPicture } from "../../game/stationPicture";
import { scheduleShown } from "./SchedulePanel";
import { DeparturesToday, hasRunningAt, linesAt as timetableLinesAt, timetableNodes } from "./StationTimetable";
import { FareZoneRow } from "../FareZoneParts";
import { fareAreas } from "../../game/fareZonePaint";
import { movePlanRootForNodes } from "../../map/movePlan";
import { MovePlanActions } from "./MovePlanActions";

/** Open station `m` on its own, in station view, from its complex (T-246, T-249). */
function openStation(m: string) {
  openAlone(m);
  live.overlay?.invalidate();
}

/** One row of the complex view's list (T-250, T-3154): a station of the complex with the lines that
 * stop at it (a name once, its branches and patterns summed). */
interface ComplexRow {
  station: StationInput;
  /** one line of each name stopping here, the busiest first */
  lines: LineInput[];
  built: boolean;
  waiting: number | null;
  full: boolean;
  /** the forecast's boardings a day: only the rows' order */
  boardings: number;
  /** boardings in the past 24 hours (T-446), null before the first count */
  today: number | null;
  waitTip: string;
}

/** Bullets a station's row shows before the "+" (as the line view's stop rows do). */
const ROW_CHIPS = 3;

function complexRows(members: string[], atMap: Map<string, LineInput[]> | null, byId: Map<string, StationInput>, now: ComplexNow | null, today: Map<string, LineToday>, sortLines: (ls: readonly LineInput[]) => LineInput[]): ComplexRow[] {
  const rows: ComplexRow[] = [];
  for (const m of members) {
    const station = byId.get(m);
    if (!station) continue;
    const byName = new Map<string, LineInput>(), seen = new Set<string>();
    const boardings = stationDemand(m)?.boardings ?? 0;
    let todayB: number | null = null;
    for (const l of atMap?.get(m) ?? []) {
      const p = l;
      if (!byName.has(p.name)) byName.set(p.name, p);
      if (seen.has(p.id)) continue;
      seen.add(p.id);
      const t = today.get(p.id);
      if (t) todayB = (todayB ?? 0) + lineBoardingsAt(t, m);
    }
    const own = sortLines([...byName.values()]);
    const first = own[0] && world.peek()?.lineStats[own[0].id];
    const vehicle = first ? vehicleOf(first) : stationVehicle(station);
    const qs = (now?.queues ?? []).filter((q) => q.station === m);
    const waiting = now && now.platforms.size && own.length ? qs.reduce((a, q) => a + q.waiting, 0) : null;
    const p = now?.platforms.get(m);
    const full = qs.some((q) => q.leftBehind) || (!!p && Math.max(p.side[0], p.side[1]) >= p.room);
    rows.push({
      station, lines: own, built: station.built, waiting, full, boardings, today: todayB,
      waitTip: waiting === null ? tr("stationInspector.noTrain", { vehicle })
        : [...waitToward(qs).map((w) => (w.to ? tr("complexMap.waitToward", { count: count(w.count), name: w.to }) : tr("complexMap.waitOpen", { count: count(w.count) }))), ...(full ? [tr("stationInspector.leftBehind", { vehicle })] : [])].join("\n"),
    });
  }
  rows.sort((a, b) => b.boardings - a.boardings || a.station.name.localeCompare(b.station.name));
  // T-5703: the Lines column reads as the complex's lines, so a picked order moves the stations by their first
  if (display.value.placeLineOrder === "default") return rows;
  return [...sortByLine(rows.filter((r) => r.lines.length), (r) => r.lines[0], (r) => r.boardings), ...rows.filter((r) => !r.lines.length)];
}

/** The complex now (game/complexLive.ts): worked out again every 10 game seconds or so (at most
 * every 150 ms of real time), and re-rendered only when something shown changed. */
function useComplexNow(members: string[]): ComplexNow | null {
  const [now, setNow] = useState<ComplexNow | null>(() => complexNow(members));
  const scope = members.join(",");
  useEffect(() => {
    let key = "", t = NaN, board: unknown = null;
    const tick = () => {
      const r = live.overlay?.renderer, at = clock.now();
      if (Math.abs(at - t) < 10 && r?.board === board) return;
      t = at;
      board = r?.board ?? null;
      const c = complexNow(members);
      const k = c?.key ?? "";
      if (k !== key || !c) {
        key = k;
        setNow(c);
      }
    };
    tick();
    const h = setInterval(tick, 150);
    return () => clearInterval(h);
  }, [scope, world.value]);
  return now;
}

/** A station complex as one (T-146): its stations, the lines serving any of them and the
 * boardings at all of them. */
function ComplexSummary({ id, members, title, shift, pic }: { id: string; members: string[]; title: string; shift: number; pic: Picture | null }) {
  const w = world.value;
  if (!w) return null;
  const inside = new Set(members);
  const lines = [...timetableLinesAt(w, inside)];
  const byId = stationsById(w);
  const shown = lines;
  const now = useComplexNow(members);
  return (
    <>
      <ComplexStations id={id} members={members} byId={byId} now={now} pic={pic} />
      <ComplexMap id={id} members={members} stations={byId} lines={lines} now={now} onOpen={openStation} />
      {shown.length > 0 && <BoardingsToday lines={shown} stations={members} />}
      {shown.length > 0 && <DeparturesToday nodes={timetableNodes(w, id, true)} stationName={title} shift={shift} />}
    </>
  );
}

function BindStationName({ s }: { s: StationInput }) {
  if (s.port) return null;
  const tip = tr("stationInspector.bound");
  return (
    <button class={"btn icon" + (s.unbound ? "" : " on")} aria-pressed={!s.unbound} data-tip={tip} aria-label={tip}
      onClick={(e) => {
        e.stopPropagation();
        void edit({ op: "bindStation", node: s.num, bound: !!s.unbound });
      }}>
      <Icon.link />
    </button>
  );
}

/** Station `s`'s picture under its row, `own` for the station the panel is for, whose picture it has already. Stations
 * that share a picture show it once, under the first of `before` and `s`; a click in it is not one on the row. */
function RowPicture({ s, own, before }: { s: StationInput; own: Picture | null | undefined; before: number[] }) {
  const shared = before.some((n) => shownPicture(n)?.stations.includes(s.num));
  const asked = usePicture(own !== undefined || shared || s.port || s.brt ? null : s.num);
  const p = own ?? asked;
  return p && (
    <div class="complex-picture" onClick={(e) => e.stopPropagation()} onPointerEnter={() => pointAtPicture(s.num)}>
      <PlatformPicture s={shownStation(s)} p={p} />
    </div>
  );
}

/** The complex's stations (T-246, T-250, T-3154; Anita: one row per station, replacing the row per line):
 * name, the chips of its lines, riders waiting now and boardings in the past 24 hours (T-293, T-446), and
 * the station's terminal button, with its platform picture under them. A click on the row opens the station alone; a chip selects its line. Its
 * own component, re-rendered as today's counts move. */
function ComplexStations({ id, members, byId, now, pic }: { id: string; members: string[]; byId: Map<string, StationInput>; now: ComplexNow | null; pic: Picture | null }) {
  const w = world.value, tod = today.value;
  const order = w ? stationLineOrder(w) : null;
  const rows = complexRows(members, w ? linesAtMap(w) : null, byId, now, tod, (ls) => order ? order.sortLines(ls, (l) => tod.get(l.id)?.riders ?? 0) : [...ls]);
  // (the panel's own station first: its picture is asked for anyway. Not in the rows' order, which moves with the riders.)
  const sharing = [id, ...members.filter((m) => m !== id)];
  return (
    <ul class="rows pick complex-stations">
      <li class="cols muted small">
        <span class="grow">{tr("stationInspector.stations")}</span>
        <span class="lines-col">{tr("stationInspector.lines")}</span>
        <span class="val">{tr("stationInspector.waiting")}</span>
        <BoardingsHeader compact />
        <span class="terminal-slot" />
      </li>
      {rows.map((r) => (
        <li key={r.station.id} class={r.station.id === id ? "on" : ""} onClick={() => openStation(r.station.id)}>
          <span class="complex-name">
            <span class={"grow" + (r.built ? "" : " muted")}>{r.station.name}</span>
            <BindStationName s={r.station} />
          </span>
          <span class="lines-col">
            <span class="bullets">{r.lines.slice(0, ROW_CHIPS).map((l) => <Chip line={l} size="sm" />)}</span>
            {r.lines.length > ROW_CHIPS && <span class="stop-more" data-tip={r.lines.slice(ROW_CHIPS).map((l) => l.name).join("\n")}>+</span>}
          </span>
          <span class={"val" + (r.full ? " bad" : "")} data-tip={r.waitTip || undefined}>{r.waiting !== null ? count(r.waiting) : ""}</span>
          <span class="val">{r.today !== null ? count(r.today) : ""}</span>
          <span class="terminal-slot" onClick={(e) => e.stopPropagation()}><TerminalButton s={r.station} /></span>
          <RowPicture s={r.station} own={r.station.id === id ? pic : undefined} before={sharing.slice(0, sharing.indexOf(r.station.id)).map(Number)} />
        </li>
      ))}
    </ul>
  );
}

/** A station's, complex's or bus place's boardings in the past 24 hours (T-446), with the purpose
 * shares. Its own component, re-rendered as counts move. */
export function BoardingsToday({ lines, stations }: { lines: LineInput[]; stations: string[] }) {
  const t = today.value;
  const known = lines.some((l) => t.has(l.id));
  const total = lines.reduce((a, l) => a + stations.reduce((b, s) => b + lineBoardingsAt(t.get(l.id), s), 0), 0);
  return (
      <ul class="rows pick">
        <Row label={tr("stationInspector.boardingsToday")} bold>
          {known ? count(total) : ""}
        </Row>
        <PurposeSplit scope={[{ stations }]} unit={tr("stationInspector.boardingsUnit")} />
      </ul>
  );
}

function StationConstruct({ s, construct }: { s: StationInput; construct: () => void }) {
  const q = useConstructQuote({ kind: "pick", edges: [], stations: [s.num] });
  return (
    <Actions>
      <button class="btn text" onClick={construct}>{tr(s.port ? "stationInspector.constructPort" : "stationInspector.constructStation")}</button>
      {q && <ConstructTotal total={q.total} estimate={q.estimate} />}
    </Actions>
  );
}

export function StationInspector({ id }: { id: string }) {
  const w = world.value;
  const [cycling, setCycling] = useState(false);
  useToday(); // T-446: boardings in the past 24 hours, kept fresh while the panel is open
  const s0 = w && stationsById(w).get(id);
  const asked = usePicture(s0 && !s0.port && !s0.brt ? s0.num : null);
  // T-4146: its figures as edited, before the world holds them
  const s = s0 ? shownStation(s0) : null;
  // (the answer kept from the station shown before is not this one's)
  const pic = asked && s && !s.port && !s.brt && asked.stations.includes(s.num) ? asked : null;
  // T-3964: a joined station's lines stop at any of its stop nodes
  const nodes = s0 ? stationNodes(id) : [];
  const hasFacePlan = !!(pic && pictureHeld(pic, nodes));
  useEffect(() => {
    if (!w || !s || !pic) return;
    if (s.built && hasFacePlan) {
      heldPlatformVersion.value = w.version;
    } else if (heldPlatformVersion.peek() === w.version) {
      heldPlatformVersion.value = -1;
    }
  }, [pic, s?.built, hasFacePlan, w?.version]);
  if (!w || !s0 || !s) return null;
  // a station complex (T-146): the switch shows only when there is more than this station
  const members = complexOf(id);
  const asComplex = members.length > 1 && inComplexView(id);
  const lines = nodes.length > 1 ? [...new Set(nodes.flatMap((m) => linesAt(m)))] : linesAt(id);
  // T-4146: the platform drawn and shown at its new length at the click (map/stationAhead.ts); what it costs comes off with the worker's word
  const props = (platform: number, name = s.name) => edit({ op: "stationProps", node: s.num, platform, name }).then((a) => a.ok);
  // T-3759: the complex view names the complex (its unbound stations keep theirs); a station on its own
  // takes the name alone when unbound, else renames its complex (T-3750)
  const title = asComplex ? complexTitle(s) : s.name;
  const rename = (name: string) => edit({ op: asComplex ? "renameComplex" : "renameStation", node: s.num, name }).then((a) => a.ok);
  // T-534: the next of the station's suggested names, worked out now from where it stands
  const cycle = async () => {
    if (cycling || !live.map) return;
    setCycling(true);
    try {
      const others = () => new Set(world.peek()?.save.stations.filter((o) => o.id !== id).map((o) => o.name) ?? []);
      const next = await nextSuggestion(live.map, s.lng, s.lat, title, others, live.overlay?.renderer.net ?? null);
      const w = world.peek();
      if (!w || !stationsById(w).get(id)) return;
      if (next) void rename(next);
      else say(tr("stationInspector.noName"));
    } finally {
      setCycling(false);
    }
  };
  const construct = async () => {
    const a = await constructPieces([], [s.num]);
    if (a.ok) {
      sayConstructed(a, tr("stationInspector.constructed", { name: (world.peek() && stationNames(world.peek()!).get(s.id)) || s.name, price: money(a.charge * 1e6) }));
    }
  };
  const byId = stationsById(w);
  const legacyTargets = asComplex ? members.map((m) => byId.get(m)).filter((x): x is StationInput => !!x?.legacy) : (s.legacy ? [s] : []);
  const upgradeLegacy = async () => {
    let anyOk = false;
    let lastIssues: string[] = [];
    for (const target of legacyTargets) {
      const cur = world.peek();
      if (cur && !stationsById(cur).get(target.id)?.legacy) {
        anyOk = true;
        continue;
      }
      const a = await edit({ op: "upgradeLegacyStation", node: target.num }, true);
      if (a.ok) anyOk = true;
      else if (a.issues.length) lastIssues = a.issues;
    }
    if (anyOk) {
      refreshBlueprintQuote();
      say(tr("stationInspector.legacyUpdated"));
    } else if (lastIssues.length) {
      say(platformRefusal(lastIssues), true);
    }
  };
  // T-3780: timetable button shown whenever at least one running line stops here (or in the complex)
  const scopeIds = new Set((asComplex ? members : [id]).flatMap((m) => stationNodes(m)));
  const hasRunning = hasRunningAt(w, scopeIds);
  const shift = shiftAt(s.lng, s.lat);
  // T-4864: pending geometry move touching this station (or any of its stop nodes)
  const nodeNums = nodes.map((m) => byId.get(m)?.num).filter((n): n is number => n !== undefined);
  const movePlan = !asComplex && s.built ? movePlanRootForNodes(w.movePlan, nodeNums) : null;
  // constructed: asks first above the bottom bar (T-096)
  const remove = (e: MouseEvent) => void removeThing({ kind: "station", node: s.num }, e.shiftKey);
  return (
    <>
      <div class="title">
        <span class="st-glyph" />
        <NameEdit key={id} name={title} onRename={(n) => rename(n)} hotkey={RENAME_KEY}>
          {!asComplex && members.length > 1 && <BindStationName s={s} />}
          <button class="btn icon" data-tip={tr("stationInspector.nextName")} aria-label={tr("stationInspector.nextName")} onClick={() => void cycle()}>
            <Icon.cycle />
          </button>
        </NameEdit>
        {hasRunning && (
          <button class="btn icon" data-tip={tr("stationTimetable.open")} aria-label={tr("stationTimetable.open")}
            onClick={() => (scheduleShown.value = { kind: "station", station: id, complex: asComplex })}>
            <Icon.timetable />
          </button>
        )}
        <button class="btn icon" data-tip={tr("lineTitle.show")} aria-label={tr("lineTitle.show")} onClick={() => locateStation(s.lng, s.lat)}>
          <Icon.locate />
        </button>
      </div>
      {/* a click on a station always shows its complex; a station opened on its own from the
          complex's list goes back to it from here */}
      {!asComplex && (
        <div class="sub muted">
          {s.port ? tr("stationInspector.port") : s.brt ? tr("stationInspector.brtStation") : tr("stationInspector.sub", { level: levelLabel(s.level) })}
          {members.length > 1 && (
            <>
              {" · "}
              <button class="btn text inline" onClick={() => { selection.value = { kind: "station", station: id }; live.overlay?.invalidate(); }} data-tip={tr("stationInspector.wholeComplex")}>
                {tr("stationInspector.partOfComplex", { count: members.length })}
              </button>
            </>
          )}
        </div>
      )}
      {asComplex && <div class="sub muted">{tr("stationInspector.complexOfN", { count: members.length })}</div>}
      {linking.value === id && <p class="muted">{tr(mobileDevice() ? "stationInspector.linkingTouch" : "stationInspector.linking", { distance: roughDistance(LINK_MAX_M) })}</p>}
      {movePlan ? <MovePlanActions root={movePlan.root} />
        : !asComplex && (!s.built || hasFacePlan) && <StationConstruct s={s} construct={construct} />}
      {legacyTargets.length > 0 && <Actions><button class="btn text" onClick={() => void upgradeLegacy()}>{tr("stationInspector.updateLegacy")}</button></Actions>}
      <div class="h">{tr("stationUpgrades.group")}</div>
      <StationUpgrades s={s} members={asComplex ? members : undefined} />
      {/* T-3740: only while the fares have a fare area */}
      {asComplex && fareAreas().length > 0 && <ul class="rows"><FareZoneRow members={members.flatMap((m) => stationsById(w).get(m) ?? [])} /></ul>}
      {asComplex ? (
        <ComplexSummary id={id} members={members} title={title} shift={shift} pic={pic} />
      ) : (
        <StationDetails s={s} lines={lines} props={props} pic={pic} />
      )}
      <ClosestStations lng={s.lng} lat={s.lat} exclude={new Set(members)} own={s.name} />
      <StationLinks id={id} members={asComplex ? members : [id]} />
      {world.value && <StationConnections w={world.value} members={asComplex ? members : [id]} />}
      {!s.port && !s.brt && <StationBuilding id={id} members={members} />}
      {!asComplex && <Actions><button class="btn text danger" data-tip-muted={tr("common.shiftSkip")} onClick={remove}>{tr(s.port ? "stationInspector.removePort" : "stationInspector.removeStation")}</button></Actions>}
    </>
  );
}

/** The passages (the player's links, T-197, T-1281; game/links.ts) touching the station (or, in
 * complex view, any member): length and price, each with Remove. Stations the distance rule
 * groups are not listed: they cannot be split. */
function StationLinks({ id, members }: { id: string; members: string[] }) {
  const w = world.value;
  if (!w) return null;
  const pairs = linksAmong(members);
  const byId = stationsById(w);
  const end = (x: string) => (
    <>
      <span>{stopLabel(w, x)}</span>
      <span class="bullets">{sortLines(linesAt(x)).map((l) => <Chip line={l} size="sm" />)}</span>
    </>
  );
  const length = (a: string, b: string) => {
    const sa = byId.get(a), sb = byId.get(b);
    return sa && sb ? groundDist(sa.x, sa.y, sb.x, sb.y) : 0;
  };
  return (
    <>
      {pairs.length > 0 && <div class="h">{tr("stationInspector.passages")}</div>}
      {pairs.length > 0 && (
        <ul class="rows">
          {pairs.map(([a, b]) => {
            const m = length(a, b), built = byId.get(a)?.built && byId.get(b)?.built;
            return (
              <li>
                <span class="grow chip-line">{members.length > 1 ? <>{end(a)}<span>{tr("stationInspector.and")}</span>{end(b)}</> : end(a === id ? b : a)}</span>
                <span class="val muted" data-tip={tr("stationInspector.linkTip", { distance: distance(m), price: money(passagePrice(m) * 1e6), built: !!built })}>{distance(m)}</span>
                <button class="btn text" data-tip={built ? tr("stationInspector.noRefund") : undefined} onClick={() => void unlink(a, b)}>{tr("stationInspector.removeLink")}</button>
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

/** T-2218: the station building the complex belongs to. */
function StationBuilding({ id, members }: { id: string; members: string[] }) {
  const b = buildingOf(members);
  return b ? <BuildingSection b={b} from={id} /> : null;
}

/** T-4341: a station building with no station inside, picked on its floor: the same section, so it can still be
 * removed once its last station is gone. */
export function BuildingInspector({ id }: { id: number }) {
  const b = world.value?.save.buildings?.find((x) => x.id === id);
  return b ? <BuildingSection b={b} from={null} /> : null;
}

/** A station building's name, floor, Edit outline and Remove building; `from` the station whose panel it is in. */
function BuildingSection({ b, from }: { b: BuildingInput; from: string | null }) {
  const n = b.corners.length / 2;
  let my = 0;
  for (let i = 0; i < n; i++) my += b.corners[2 * i + 1] / n;
  const k = groundScale(my), m2 = outlineArea(b.corners) / (k * k);
  // T-2219: the hall's room and, while platform crowds are drawn, the riders waiting in it
  const w = world.value, byId = w ? stationsById(w) : new Map<string, StationInput>(), inside = buildingMembersById.value.get(b.id) ?? [];
  const room = roomOf(b.corners, k, inside.map((m) => byId.get(m)).filter((s): s is StationInput => !!s));
  const waiting = hallWaiting.value.get(b.id) ?? 0;
  const whole = (n: number) => tNumber(Math.round(n));
  return (
    <>
      <div class="h">{tr("stationUpgrades.building")}</div>
      <ul class="rows">
        <li class="building-name"><NameEdit key={b.id} name={b.name} onRename={(name) => void edit({ op: "renameBuilding", id: b.id, name })} /></li>
        <li><span class="grow">{tr("stationInspector.area")}</span><span class="val">{area(m2)}</span></li>
        {inside.length > 0 && <li><span class="grow">{tr("stationInspector.room")}</span><span class="val" data-tip={tr("stationInspector.roomTip")}>{tr("stationInspector.roomFigure", { figure: waiting >= 1 ? `${whole(waiting)}/${whole(room)}` : whole(room) })}</span></li>}
      </ul>
      <Actions>
        <button class="btn text" onClick={() => live.tools?.building.begin(b.corners, b.id, from)}>{tr("stationInspector.editOutline")}</button>
        <button class="btn text danger" data-tip-muted={tr("common.shiftSkip")} onClick={(e) => void removeThing({ kind: "building", id: b.id }, e.shiftKey)}>{tr("stationInspector.removeBuilding")}</button>
      </Actions>
    </>
  );
}

/** A building's hall room (game/buildingLayout.ts) from its members' platforms, kept for one outline and
 * set of platforms. */
let roomKept = { key: "", room: 0 };
function roomOf(corners: number[], k: number, members: StationInput[]): number {
  const lines = members.map((s) => {
    const o = platformOffsets(s, groundScale(s.y)), out: number[] = [];
    for (let i = 0; i + 1 < o.length; i += 2) out.push(s.x + o[i], s.y + o[i + 1]);
    return out;
  });
  const key = corners.join(",") + "|" + lines.map((l) => l.join(",")).join("|");
  if (key !== roomKept.key) roomKept = { key, room: Math.round(hallRoom(corners, k, lines) / 100) * 100 };
  return roomKept.room;
}

/** The upkeep hover's first line: the prices for this kind of station and what each rider costs. */
function upkeepRule(m: MoneyState, s: StationInput): string {
  const day = (v: number) => money(v * m.economy), rider = (v: number) => smallMoney(v * m.economy);
  return s.brt ? tr("stationInspector.brtUpkeepRiders", { price: day(m.upkeepBusStation), rider: rider(m.upkeepRiderBus) })
    : s.port ? tr("stationInspector.portUpkeepRiders", { price: day(m.upkeepPort), rider: rider(m.upkeepRider) })
    : s.tram ? tr("stationInspector.tramUpkeepRiders", { price: day(m.upkeepStop), rider: rider(m.upkeepRiderStop) })
    : s.kind === TRACK_SPECS.cable.id ? tr("stationInspector.cableUpkeepRiders", { price: day(m.upkeepPort), rider: rider(m.upkeepRider) })
    : tr("stationInspector.stationUpkeepRiders", { under: day(m.upkeepStationUnder), other: day(m.upkeepStation), rider: rider(m.upkeepRider) });
}

/** The station view's own rows and actions. */
function StationDetails({ s, lines, props, pic }: {
  s: StationInput; lines: LineInput[];
  props: (platform: number) => Promise<boolean>;
  pic: Picture | null;
}) {
  // T-446: each line's boardings here in the past 24 hours (re-rendered as they move: a small part of the panel)
  const t = today.value;
  // a line may stop here more than once (e.g. both sides of a reversal, or only on its way back): all visits count
  const nodes = stationNodes(s.id);
  const here = sortByLine(lines.map((l) => [l, nodes.reduce((n, m) => n + lineBoardingsAt(t.get(l.id), m), 0)] as const), (x) => x[0], (x) => x[1]);
  const m = moneyState.value;
  return (
    <>
      <Built built={s.built} />
      <ul class="rows">
        {!s.port && !s.brt && specOf(s).platform[0] < specOf(s).platform[1] && <li>
          <span class="grow">{tr("stationInspector.platforms")}</span>
          <Stepper quiet value={carsText(Math.round(s.length / CAR_M))} wide label={tr("stationInspector.platformLength")} onStep={(d) => {
            const to = stepPlatform(specOf(s), s.length, d);
            if (to === s.length) return false;
            return props(to);
          }} />
        </li>}
      </ul>
      {pic && <PlatformPicture s={s} p={pic} />}
      {/* T-3964: the next station clicked within the change walk takes this one's station */}
      {pic && <Actions>
        <button class={"btn text" + (joining(linking.value) && linking.value.join === s.id ? " on" : "")} onClick={() => (joining(linking.peek()) ? cancelLink() : startJoin(s.id))}>{tr("stationInspector.joinStation")}</button>
        {/* T-3982: the station tool takes this station's platforms and length */}
        <button class="btn text" data-tip={tr("stationInspector.copyLayoutTip")} onClick={() => void copyStationLayout(s).then((ok) => ok && pickTool("station"))}>{tr("stationInspector.copyLayout")}</button>
      </Actions>}
      <ul class="rows">
        <FareZoneRow members={[s]} />
        {s.built && m && (
          <Row label={tr("trackInspector.upkeep")}>
            {/* T-3922: what is bought on it included, named in the hover */}
            <span class="money-neg" data-tip={[upkeepRule(m, s),
              ...upkeepHereLines([zoneCountry(stationZone(s))]),
              ...(s.upgradeUpkeep ? [tr("stationInspector.upgradesUpkeep", { amount: money(s.upgradeUpkeep * upkeepScaleAt(stationZone(s))) })] : [])].join("\n")}>
              {tr("inspector.perDay", { value: money(nodeUpkeepHere(m, s) + stationUse(s.id, lines)) })}
            </span>
          </Row>
        )}
      </ul>
      {lines.length > 0 && <div class="h">{tr("stationInspector.lines")}<BoardingsHeader /></div>}
      <ul class="rows pick">
        {here.map(([l, b]) => (
          <li onClick={() => (selection.value = { kind: "line", line: l.id })}>
            <Chip line={l} />
            <span class="grow">{l.name}</span>
            <span class="val">{t.has(l.id) ? count(b) : ""}</span>
          </li>
        ))}
      </ul>
      {lines.length > 0 && <BoardingsToday lines={lines} stations={nodes} />}
      {lines.length > 0 && world.value && <DeparturesToday nodes={timetableNodes(world.value, s.id, false)} stationName={s.name} shift={shiftAt(s.lng, s.lat)} />}
      <Waiting node={s.num} lines={lines} />
    </>
  );
}

/** Riders on the platforms now (T-164): per line and direction, from the boarding account, with
 * how many a full train left behind this hour and the longest wait for a train. */
export function Waiting({ node, lines }: { node: number; lines: LineInput[] }) {
  void clock.minute.value; // re-render each game minute: the crowds change
  // and the moment a train leaves one of its platforms with whoever fitted (T-238)
  const [, bump] = useState(0);
  const speed = clock.rateNow.value, running = clock.running.value, held = clock.held.value;
  const w = world.value;
  const r = live.overlay?.renderer;
  const epoch = r?.tripsEpoch ?? NaN;
  const next = r?.board ? nextLeavingAt(r.board, node, clock.now() - epoch) : Infinity;
  useEffect(() => {
    if (!Number.isFinite(next) || !clock.ticking) return;
    const ms = ((next - (clock.now() - epoch)) / speed) * 1000 + 5;
    const id = setTimeout(() => bump((x) => x + 1), Math.max(0, ms));
    return () => clearTimeout(id);
  }, [next, epoch, speed, running, held]);
  if (!w || !r?.board) return null;
  const byId = new Map(lines.map((l) => [l.id, l]));
  const rows = sortByLine(platformsAt(r.board, node, clock.now() - r.tripsEpoch).filter((p) => byId.has(p.line)), (p) => byId.get(p.line)!);
  if (!rows.length) return null;
  const name = stationNames(w);
  return (
    <>
      <div class="h">
        {tr("stationInspector.waitingNow")}
      </div>
      <ul class="rows waiting">
        {rows.map((p) => {
          const l = byId.get(p.line)!;
          const to = name.get(p.run === 0 ? l.stops[l.stops.length - 1] : l.stops[0]);
          return (
            <li>
              <Chip line={l} />
              <span class="grow what">
                <span>{tr("stationInspector.to", { name: to ?? "" })}</span>
                {p.leftBehind >= 1 ? (
                  <span class="bad small">{tr("stationInspector.behind", { count: count(p.leftBehind), time: duration(p.longestWait) })}</span>
                ) : (
                  <span class="muted small">{p.arriving >= 1 ? tr("stationInspector.arriving", { count: count(p.arriving), time: duration(p.longestWait) }) : tr("stationInspector.nobody")}</span>
                )}
              </span>
              <span class="val num">{count(p.waiting)}</span>
            </li>
          );
        })}
      </ul>
    </>
  );
}
