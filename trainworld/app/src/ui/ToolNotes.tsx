// The one stack at the map's bottom left, above any bar docked there: toasts, the startup notes, then the tool
// hints/messages; confirmations in a centered modal.

import { batch, signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useRef } from "preact/hooks";
import { ask, type AskRow, dismissAsk, display, stopRowAdd, isBuildTool, legacyPromptPending, lineDraft, loadBought, loadChanges, loadFrom04, loopTap, selection, tool, trackGhostRefusal, typesPromptPending, viaTap, VIDEO } from "../game/ui";
import { edit, linesByNum, refusalText, say, stationNames, stationsById, stationsByNum, stopLabel, world } from "../game/world";
import { choosing, loadingCardShown, startup } from "../game/loading";
import { INVARIANTS_ON } from "../game/runtimeInvariants";
import { InvariantPill } from "./InvariantPill";
import { savesOpen } from "./SavesPanel";
import { accountOpen, boardsOpen } from "../game/account";
import { communityOpen, shareAsk, shareJob } from "../game/community";
import { cancelLink, fromBusStop, joining, linking } from "../game/links";
import { live } from "../map/live";
import { answer, reachOn, pinned, calculating, hoverM } from "../map/trackReach";
import { REACH_END_M, REACH_GRADIENT, reachPercent } from "../map/reachColour";
import { bigDistance, metresFromShown, money, shortDistance } from "../game/format";
import { TRAIN_TYPES } from "../game/trackSpecs";
import { clickColour, clickMode, type ClickMode } from "./ToolBar";
import { busDraft } from "../map/busDraw";
import { ferryDraft } from "../map/ferryDraw";
import { buildingDraft } from "../game/buildingView";
import { ringsArmed } from "../game/fareZonePaint";
import { touchCtl, touchInput } from "../map/touch";
import { TouchBar } from "./TouchBar";
import { useModalDialog, useOutsideClose } from "./Modal";
import { Chip, Icon } from "./widgets";
import { useNoticeText } from "./WindowNotice";
import { AchievementToasts } from "./Achievements";
import { BasemapNote } from "./BasemapNote";
import { InstallBanner, installBannerApplies } from "./InstallBanner";
import { RetryNote } from "./RetryNote";
import { FAILED_QUERY, gameStamp, markLegacyAsked, markTypesAsked, purchaseText, queryClock, saveSlotsState, SKIPPED_QUERY } from "../workers/clockClient";
import { displayedStopCount } from "../game/exactRows";
import { t, tDurationMin } from "../i18n";
import { MapScale } from "./MapScale";
import { travelGradient, travelMarks, travelPercent } from "../map/travelColours";
import { travelMinutes, travelNote, travelOpen, travelPinned } from "../map/travelState";

// The build tools carry no hint (Anita, T-1159); the line and trip tools do (toolNotes.lineHint, tripHint).

/** T-2284: the modes with a descriptor and no bar of their own here (toolNotes.simple); bus, ferry,
 * stop editing and the station building tool say theirs in their own rows. */
const KEY_ESC = "Esc", KEY_ENTER = "Enter";   // i18n-ignore (key names)
const SIMPLE = new Set<ClickMode>(["track", "station", "delete", "blueprint", "trip"]);

/** T-1649: a removal that breaks dozens of lines lists the first few and counts the rest. */
const MAX_REMOVAL_LINES = 5;

function ConfirmationLines({ lines, stations, limit = lines.length }: { lines: (number | { line: number; text: string })[]; stations?: number[]; limit?: number }) {
  const w = world.value;
  const byNum = w && lines.length ? linesByNum(w) : null;
  const stops = w && stations && stationsByNum(w);
  const shown = lines.length > limit ? lines.slice(0, limit) : lines;
  return (
    <ul class="confirmation-lines">
      {stations?.map((id) => {
        const s = stops?.get(id);
        return w && s && <li key={id}><span>{stopLabel(w, s.id)}</span></li>;
      })}
      {shown.map((r) => {
        const id = typeof r === "number" ? r : r.line;
        const l = byNum?.get(id);
        return <li key={id}>{l && <Chip line={l} size="sm" plain />}<span>{typeof r === "number" ? l?.name : r.text}</span></li>;
      })}
      {lines.length > limit && <li key="more"><span>{t("toolNotes.moreLines", { count: lines.length - limit })}</span></li>}
    </ul>
  );
}

/** Native modal keeps map input blocked and traps/restores focus. */
function Ask() {
  const q = ask.value;
  const dialog = useRef<HTMLDialogElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  useModalDialog(dialog, !!q, q);
  useLayoutEffect(() => { if (q) cancel.current?.focus(); }, [q]);
  const outsideClose = useOutsideClose(() => dismissAsk());
  if (!q) return null;
  return (
    <dialog class={q.alt ? "confirmation three" : "confirmation"} ref={dialog} aria-labelledby={!q.plain ? "confirmation-title" : q.text ? "confirmation-text" : "confirmation-rows"} aria-describedby={q.update?.redraw ? "confirmation-redraw" : q.plain ? undefined : "confirmation-text"} onCancel={e => { if (q.locked) e.preventDefault(); else dismissAsk(); }} {...(q.locked ? {} : outsideClose)} onKeyDown={e => {
      e.stopPropagation();
      // Chrome can make a repeated Escape's cancel event non-cancelable.
      if (e.key === "Escape" && q.locked) e.preventDefault();
      if (e.key !== "Tab") return;
      const buttons = [...e.currentTarget.querySelectorAll<HTMLElement>("button:not(:disabled), [tabindex='0']")];
      const first = buttons[0], last = buttons[buttons.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last?.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first?.focus(); }
    }}>
      {/* T-3814: a question that offers its own choices goes without the heading (`plain`) */}
      {!q.plain && <h2 id="confirmation-title">{t("toolNotes.confirm")}</h2>}
      {q.text && <p id="confirmation-text">{q.text}</p>}
      {q.lines?.length ? <ConfirmationLines lines={q.lines} limit={MAX_REMOVAL_LINES} /> : null}
      {!!q.update?.rows.length && <div id="confirmation-rows" class="confirmation-rows" tabIndex={0}>
        {q.update.rows.map(({ icon, text, lines, stations, limit }, index) => {
          const Glyph = Icon[icon];
          return <div key={index} class={"confirmation-row" + (icon === "alert" ? " stopped" : "")}>
            <Glyph />
            <div>
              <strong>{text}</strong>
              {lines.length || stations?.length ? <ConfirmationLines lines={lines} stations={stations} limit={limit} /> : null}
            </div>
          </div>;
        })}
      </div>}
      {q.update?.redraw && <div id="confirmation-redraw" class="confirmation-row"><Icon.station /><strong>{q.update.redraw}</strong></div>}
      <div class="confirmation-actions">
        <button class="btn text" ref={cancel} onClick={() => dismissAsk(true)}>
          {q.no}
        </button>
        {q.alt && (
          <button class="btn text" onClick={() => { ask.value = null; q.alt!.run(); }}>
            {q.alt.label}
          </button>
        )}
        {q.yes && (
          <button class={"btn text" + (q.safe ? "" : " danger")} onClick={() => { ask.value = null; q.run(); }}>
            {q.yes}
          </button>
        )}
      </div>
    </dialog>
  );
}

function DistanceBar() {
  const round = (display.value.usUnits ? [1, 30] : [2, 50]).map(metresFromShown);
  const at = hoverM.value;
  return <MapScale gradient={REACH_GRADIENT} marker={at === null ? undefined : reachPercent(at)}
    marks={[0, ...round, REACH_END_M].map(m => ({ at: reachPercent(m), label: m ? bigDistance(m) : shortDistance(m) }))} />;
}

function TimeBar() {
  const at = travelMinutes.value;
  return <MapScale gradient={travelGradient} marker={Number.isFinite(at) ? travelPercent(at) : undefined}
    marks={travelMarks.map(m => ({ at: travelPercent(m), label: m === 0 ? "0" : tDurationMin(m) }))} />;
}

function Notice() {
  const tl = tool.value;
  const draft = lineDraft.value;
  const sel = selection.value;
  // T-1260: a finger taps, and has no Enter key
  const touch = touchInput.value;
  const draftLine = tl === "line" && draft.line !== null && world.value ? linesByNum(world.value).get(draft.line) : undefined;
  const stats = draftLine && world.value?.lineStats[draftLine.id];
  // T-3118, T-4984: with the Loop or Waypoint button on, what the next tap does
  const looping = loopTap.value;
  const viaing = viaTap.value;
  const rowAdd = tl === "line" && stopRowAdd.value?.mode === "rail" && stopRowAdd.value.line === draft.line ? stopRowAdd.value : null;
  const travel = travelOpen.value ? travelNote.value : null;
  const hint = travel ? (travelPinned.value ? "" : t("travel.pinHint", { touch }))
    : reachOn.value ? (pinned.value ? "" : t("toolNotes.reachHint", { touch }))
    : looping ? t("toolNotes.loopTap", { what: tl === "bus" ? "point" : tl === "ferry" ? "port" : "stop" }) // i18n-ignore (select values)
    : viaing ? t("toolNotes.viaTap")
    : tl === "ferry" && stopRowAdd.value?.mode === "ferry" ? t("ferryDraw.addPortHint")
    : rowAdd ? (rowAdd.kind === "waypoint" ? t("toolNotes.exactWaypointHint", { touch }) : t("exactStops.addStopHint"))
    : stats?.bus ? t("toolNotes.busHandHint", { touch })
    : tl === "line" && draft.stops.length === 1 ? t("toolNotes.lineNext", { touch })
    : tl === "trip" && sel?.kind === "trip" && !sel.to ? t("toolNotes.tripEnd", { touch })
    : tl === "line" ? t("toolNotes.lineHint", { touch })
    : tl === "trip" ? t("toolNotes.tripHint", { touch })
    : tl === "fares" ? t(ringsArmed.value ? "toolNotes.fareRingHint" : "toolNotes.fareHint", { touch })
    : "";
  const message = useNoticeText(undefined, tl === "track" ? trackGhostRefusal.value : null);
  // T-1464: the bus line tool: which line, how many points, and the way to finish (also on touch)
  const bus = tl === "bus" ? busDraft.value : null;
  const busLine = bus && bus.line !== null && world.value ? linesByNum(world.value).get(bus.line) : undefined;
  // T-2194: the ferry tool's the same, counting ports
  const ferry = tl === "ferry" ? ferryDraft.value : null;
  const ferryLine = ferry && ferry.line !== null && world.value ? linesByNum(world.value).get(ferry.line) : undefined;
  // T-2218: the station building tool: the outline's corners, and Construct or Save outline
  const building = tl === "building" ? buildingDraft.value : null;
  // T-2284: what a click does now, first, by the mode's colour; the simple modes' words and a cross to leave
  const mode = clickMode.value;
  const linkFrom = linking.value;
  const simple = travel ? travel.text : reachOn.value ? (calculating.value ? t("toolNotes.calculatingReach") : t("toolNotes.reach"))
    : mode === "point" ? t("toolNotes.addPoint", { touch })
    : mode === "passage" ? (fromBusStop(linkFrom) ? t("toolNotes.connection", { name: (world.value && stationNames(world.value).get(linkFrom.stop)) || t("world.busStop") })
    : joining(linkFrom) ? t("toolNotes.joining", { station: (world.value && stationsById(world.value).get(linkFrom.join)?.name) || t("toolNotes.aStation") })
    : t("toolNotes.passage", { name: (linkFrom !== null && world.value && stationsById(world.value).get(linkFrom)?.name) || t("toolNotes.aStation") })) : SIMPLE.has(mode) ? t("toolNotes.simple", { mode }) : mode === "fares" ? t("toolNotes.fareZones") : mode === "cities" ? t("citiesBar.title") : undefined;
  if (!message && !hint && !bus && !ferry && !building && !simple) return null;
  const sq = mode !== "select" && <span class="mode-sq" style={{ background: clickColour(mode) }} />;
  // T-3118: on touch a Loop button stands in for the right click (a held finger works too)
  const loopButton = (on: boolean) => touch && on && (
    <button class={"btn text" + (looping ? " on" : "")} aria-pressed={looping} onClick={() => { loopTap.value = !looping; if (!looping) { viaTap.value = false; stopRowAdd.value = null; } }}>{t("toolNotes.loop")}</button>
  );
  // T-4984: on touch a Waypoint button stands in for Shift click on track (a held finger on track works too)
  const viaButton = (on: boolean) => touch && on && (
    <button class={"btn text" + (viaing ? " on" : "")} aria-pressed={viaing} onClick={() => { viaTap.value = !viaing; if (!viaing) { loopTap.value = false; stopRowAdd.value = null; } }}>{t("toolNotes.waypoint")}</button>
  );
  function heading(title: string, actions?: preact.JSX.Element) {
    return (
      <p class={actions ? "stop-edit-head" : "stop-edit-head mode-desc"}>
        <span data-tip={travel?.tip}>{sq}{title}</span>
        {actions ? <span class="bus-acts">{actions}</span>
          : <button class="btn icon mini mode-stop" data-tip={t("toolNotes.stopTip")} aria-label={t("toolNotes.stop")} onClick={() => {
            if (travel) travelOpen.value = false;
            else if (mode === "passage") cancelLink();
            else live.tools?.exit();
          }}><Icon.cross /></button>}
      </p>
    );
  }
  // a finger's tick and cross say these already, where they are up
  const bar = touch ? touchCtl.value : null;
  function finish(label: string, disabled: boolean, run: () => void) {
    return <>
      {!bar && <button class="btn text" data-tip={KEY_ESC} onClick={() => live.tools?.exit()}>{t("toolNotes.cancel")}</button>}
      {(!bar || bar.adds) && <button class="btn text" data-tip={KEY_ENTER} disabled={disabled} onClick={run}>{label}</button>}
    </>;
  }
  function route(title: string, points: number, existing: boolean, run: () => void) {
    const ready = points >= 2;
    return heading(title, <>
      {loopButton(ready)}
      {finish(existing ? t("toolNotes.saveRoute") : t("toolNotes.makeLine"), !ready, run)}
    </>);
  }
  const railActions = !!draftLine && draftLine.stops.length >= 2 && !stats?.bus;
  return (
    <div id="tool-notes">
      {simple && heading(simple)}
      {bus && route(t("toolNotes.busHead", { route: !!busLine, name: busLine?.name, points: bus.points }),
        bus.points, !!busLine, () => void live.tools?.bus.finish())}
      {ferry && route(t("toolNotes.ferryHead", { route: !!ferryLine, name: ferryLine?.name, ports: ferry.points }),
        ferry.points, !!ferryLine, () => void live.tools?.ferry.finish())}
      {building && heading(t("toolNotes.buildingHead", { isNew: building.id === null, corners: building.corners }),
        finish(building.id === null ? t("toolNotes.construct") : t("toolNotes.saveOutline"), !building.closed, () => void live.tools?.building.finish()))}
      {draftLine && heading(t("toolNotes.editing", { name: draftLine.name, stops: displayedStopCount(draftLine, stats) }), <>
        {loopButton(railActions)}
        {viaButton(railActions)}
        <button class="btn text" onClick={() => live.tools?.exit()}>{t("toolNotes.done")}</button>
      </>)}
      {hint && <p class="muted">{hint}</p>}
      {travel ? <TimeBar /> : (pinned.value || answer.value) && <DistanceBar />}
      {message}
    </div>
  );
}

/** The note row under the map. For a finger a build tool's tick, undo and cross have their one place at its far
 * end, kept at full height before any point is there so no tap lands where they will appear (T-8675). The
 * blueprint tool places no point. */
function ToolFoot() {
  const tl = tool.value;
  const held = touchInput.value && isBuildTool(tl) && tl !== "blueprint";
  return (
    <div class={held ? "tool-foot held" : "tool-foot"}>
      <Notice />
      {held && <div class="touch-bar-host"><TouchBar /></div>}
    </div>
  );
}

/** A clock question's figures; false where it was called off or failed. */
const answered = (d: Float64Array | null): d is Float64Array => !!d && d !== SKIPPED_QUERY && d !== FAILED_QUERY;

const legacyCount = () => world.peek()?.save.stations.filter((s) => s.legacy).length ?? 0;
const legacyRedrawing = signal(false);

/** T-6239: the load question's Redraw all and Settings' Redraw v0.4 stations: every legacy station with room, free,
 * one undo step. Marks the save asked, so a game redrawn from Settings is not asked again on its next load. */
export function redrawLegacyStations() {
  const before = legacyCount();
  markLegacyAsked();
  legacyRedrawing.value = true;
  void edit({ op: "upgradeAllLegacyStations" }, true).then((a) => {
    const after = legacyCount();
    const upgraded = Math.max(0, before - after);
    const failed = a.skipped ?? after;
    if (upgraded > 0 && failed === 0) say(t("stationInspector.legacyLoadDone", { count: upgraded }));
    else if (upgraded > 0 && failed > 0) say(t("stationInspector.legacyLoadPartial", { upgraded, failed }));
    else say(t("stationInspector.legacyLoadNone"), true);
  }).finally(() => { legacyRedrawing.value = false; });
}

function changeRows(changes: number[]): AskRow[] {
  const groups = new Map<number, number[]>();
  for (let i = 0; i < changes.length; i += 3) {
    const kind = changes[i];
    if (!groups.has(kind)) groups.set(kind, []);
    groups.get(kind)!.push(changes[i + 1]);
  }
  const rows: AskRow[] = [];
  for (const [kind, ids] of groups) {
    const count = ids.length;
    switch (kind) {
      case 0: rows.push({ icon: "alert", text: t("toolNotes.changesStopped", { count }), lines: ids }); break;
      case 1: rows.push({ icon: "train", text: t("toolNotes.changesTrains", { count }), lines: ids }); break;
      case 2: rows.push({ icon: "route", text: t("toolNotes.changesRoute", { count }), lines: ids }); break;
      case 3: rows.push({ icon: "chevron", text: t("toolNotes.changesOneWay", { count }), lines: ids }); break;
      case 4: rows.push({ icon: "crossover", text: t("toolNotes.changesCrossovers", { count }), lines: [] }); break;
      case 5: rows.push({ icon: "station", text: t("toolNotes.changesPassing", { count }), stations: ids, lines: [] }); break;
    }
  }
  return rows;
}

export function ToolNotes() {
  const pending = legacyPromptPending.value;
  const changes = loadChanges.value;
  const typesPending = typesPromptPending.value;
  const writable = saveSlotsState.value.writable;
  const redrawing = legacyRedrawing.value;
  const cardShown = loadingCardShown();
  const ready = startup.value === "ready" && !choosing.value && !savesOpen.value && !ask.value;
  const w = world.value;
  const typesQueryGame = useRef<number | null>(null);
  // the game whose update card has said `typesLead`, which the types question after it then leaves out
  const leadSaid = useRef<number | null>(null);
  useEffect(() => {
    if (VIDEO || !ready || !w || (!pending && !changes.length)) return;
    const count = pending ? w.save.stations.filter((s) => s.legacy).length : 0;
    legacyPromptPending.value = false;
    loadChanges.value = [];
    if (!count && !changes.length) return;
    const rows = changeRows(changes);
    const v04 = loadFrom04.peek();
    if (rows.length && !v04) leadSaid.current = gameStamp.peek();
    const stationText = count ? t("stationInspector.legacyLoadAsk", { count }) : "";
    ask.value = {
      text: rows.length ? t(v04 ? "toolNotes.changesLead" : "toolNotes.typesLead") : stationText,
      update: { rows, redraw: rows.length ? stationText : undefined },
      plain: true,
      locked: true,
      ...(count
        ? { no: t("stationInspector.legacyLoadNo"), yes: t("stationInspector.legacyLoadYes"), safe: true, stay: markLegacyAsked, run: redrawLegacyStations }
        : { no: t("modal.close") }),
    };
  }, [pending, changes, ready, w]);
  useEffect(() => {
    if (!typesPending) { typesQueryGame.current = null; return; }
    if (VIDEO || !ready || cardShown || !w || pending || changes.length || redrawing || !writable) return;
    const stamp = gameStamp.peek();
    if (typesQueryGame.current === stamp) return;
    typesQueryGame.current = stamp;
    const askedWorld = w;
    const stillReady = () =>
      !VIDEO
      && startup.peek() === "ready"
      && !choosing.peek()
      && !savesOpen.peek()
      && !ask.peek()
      && !loadingCardShown()
      && !legacyPromptPending.peek()
      && !loadChanges.peek().length
      && !legacyRedrawing.peek()
      && saveSlotsState.peek().writable
      && typesPromptPending.peek()
      && world.peek() === askedWorld;
    void (async () => {
      const [hsrRes, metroRes] = await Promise.all([
        queryClock({ what: "fasterLines", from: "highSpeed", to: "intercity" }),
        queryClock({ what: "fasterLines", from: "train", to: "metro" }),
      ]);
      if (gameStamp.peek() !== stamp) return;
      if (!stillReady()) { typesQueryGame.current = null; return; }
      if (!answered(hsrRes) || !answered(metroRes)) {
        typesPromptPending.value = false;
        return;
      }
      const hsr = [...hsrRes];
      const metro = [...metroRes];
      const carsRes = metro.length ? await queryClock({ what: "lineTypesCars", lines: metro, type: "metro" }) : null;
      if (gameStamp.peek() !== stamp) return;
      if (!stillReady()) { typesQueryGame.current = null; return; }
      // without the cars' answer the question would leave out what the switch costs
      if (metro.length && !answered(carsRes)) {
        typesPromptPending.value = false;
        return;
      }
      if (!hsr.length && !metro.length) {
        typesPromptPending.value = false;
        markTypesAsked(true);
        return;
      }
      const rows: AskRow[] = [];
      if (hsr.length) {
        rows.push({ icon: "highSpeed", text: t("toolNotes.typesHsr", { count: hsr.length }), lines: hsr, limit: MAX_REMOVAL_LINES });
      }
      if (metro.length) {
        const cars = carsRes?.[TRAIN_TYPES.metro.fleet] ?? 0;
        const buys = cars > 0 ? " " + t("schedule.buys", { unit: t("inspector.cars", { count: cars }), price: money(cars * TRAIN_TYPES.metro.carPrice * 1e6) }) : "";
        rows.push({ icon: "metro", text: t("toolNotes.typesMetro", { count: metro.length }) + buys, lines: metro, limit: MAX_REMOVAL_LINES });
      }
      batch(() => {
        typesPromptPending.value = false;
        ask.value = {
          text: leadSaid.current === stamp ? "" : t("toolNotes.typesLead"),
          update: { rows },
          plain: true,
          ...(metro.length
            ? {
                no: t("stationInspector.legacyLoadNo"),
                yes: t("toolNotes.typesYes"),
                safe: true,
                stay: markTypesAsked,
                run: () => {
                  // the trains bought on opening are still to be told, and the switch's notice would take their place
                  const bought = loadBought.peek();
                  loadBought.value = null;
                  const op = { op: "lineTypes", lines: metro, type: "metro" } as const;
                  void edit(op, true).then((a) => {
                    if (a.ok) markTypesAsked();
                    const switched = a.ok ? t("toolNotes.typesDone", { count: metro.length })
                      : a.issues.length ? refusalText(op, a.issues) : "";
                    const said = [switched, bought ? purchaseText(bought) : ""].filter(Boolean).join("\n");
                    if (said) say(said, !a.ok && !!a.issues.length, a.issueNodes);
                  });
                },
              }
            : { no: t("modal.close"), stay: markTypesAsked }),
        };
      });
    })();
  }, [typesPending, ready, cardShown, w, pending, changes, redrawing, writable]);
  // T-8016: the notice of cars bought at opening waits until it can be seen: no loading card or menu over it, and no
  // question of the load's own open or coming (which takes the notice's place)
  const bought = loadBought.value;
  const seen = !cardShown && !choosing.value && !savesOpen.value && !ask.value && !pending && !changes.length && !redrawing && !(typesPending && writable);
  useEffect(() => {
    if (VIDEO || !bought || !seen) return;
    loadBought.value = null;
    say(purchaseText(bought));
  }, [bought, seen]);
  // a share that ended with its dialog closed is told once no other panel hides the notice
  const job = shareJob.value;
  const uncovered = seen && !shareAsk.value && !communityOpen.value && !accountOpen.value && !boardsOpen.value;
  useEffect(() => {
    if (!job?.end || job.end.told || !uncovered) return;
    shareJob.value = { ...job, end: { ...job.end, told: true } };
    say(job.end.text, job.end.bad);
  }, [job, uncovered]);
  return (
    <div id="tools">
      <AchievementToasts />
      <BasemapNote />
      {installBannerApplies() && <InstallBanner />}
      <RetryNote />
      {INVARIANTS_ON && <InvariantPill />}
      {ask.value ? <Ask /> : <ToolFoot />}
    </div>
  );
}
