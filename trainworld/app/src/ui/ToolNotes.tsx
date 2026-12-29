// The one stack at the map's bottom left, above any bar docked there: toasts, the startup notes, then the tool
// hints/messages; confirmations in a centered modal.

import { batch, signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { ask, type AskRow, dismissAsk, display, stopRowAdd, legacyPromptPending, lineDraft, loadBought, loadChanges, loopTap, platformButtons, selection, tool, trackGhostRefusal, typesPromptPending, viaTap, VIDEO } from "../game/ui";
import { edit, linesByNum, notice, say, stationNames, stationsById, stationsByNum, stopLabel, world } from "../game/world";
import { choosing, loadingCardShown, startup } from "../game/loading";
import { INVARIANTS_ON } from "../game/runtimeInvariants";
import { InvariantPill } from "./InvariantPill";
import { savesOpen } from "./SavesPanel";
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
import { touchInput } from "../map/touch";
import { useModalDialog, useOutsideClose } from "./Modal";
import { Chip, Icon } from "./widgets";
import { locateNodes } from "./locate";
import { AchievementToasts } from "./Achievements";
import { BasemapNote } from "./BasemapNote";
import { InstallBanner, installBannerApplies } from "./InstallBanner";
import { RetryNote } from "./RetryNote";
import { gameStamp, markLegacyAsked, markTypesAsked, purchaseText, queryClock, saveSlotsState } from "../workers/clockClient";
import { displayedStopCount } from "../game/exactRows";
import { t } from "../i18n";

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
    <dialog class={q.alt ? "confirmation three" : "confirmation"} ref={dialog} aria-labelledby={q.plain ? "confirmation-text" : "confirmation-title"} aria-describedby={q.update?.redraw ? "confirmation-redraw" : q.plain ? undefined : "confirmation-text"} onCancel={e => { if (q.locked) e.preventDefault(); else dismissAsk(); }} {...(q.locked ? {} : outsideClose)} onKeyDown={e => {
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
      <p id="confirmation-text">{q.text}</p>
      {q.lines?.length ? <ConfirmationLines lines={q.lines} limit={MAX_REMOVAL_LINES} /> : null}
      {!!q.update?.rows.length && <div class="confirmation-rows" tabIndex={0}>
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

/** Track coloring's color bar: round distances in the shown unit, each under its place on the scale, and a marker
 * at the pointer's distance. */
function ReachScale() {
  const round = (display.value.usUnits ? [1, 30] : [2, 50]).map(metresFromShown);
  const at = hoverM.value;
  return (
    <div class="reach-scale muted" dir="ltr">
      <i style={{ background: REACH_GRADIENT }} />
      {at !== null && <svg><rect x={reachPercent(at)} width="2" height="10" /></svg>}
      {[0, ...round, REACH_END_M].map((m) => <span key={m} style={{ left: reachPercent(m) }}>{m ? bigDistance(m) : shortDistance(m)}</span>)}
    </div>
  );
}

const NOTICE_MS = 7000;

function Notice() {
  const n = notice.value;
  const nodes = n?.issueNodes;
  const [, tick] = useState(0);
  useEffect(() => {
    if (!n) return;
    const timer = setTimeout(() => tick((v) => v + 1), NOTICE_MS);
    return () => clearTimeout(timer);
  }, [n]);
  const tl = tool.value;
  const draft = lineDraft.value;
  const sel = selection.value;
  // T-1260: a finger taps, and has no Enter key
  const touch = touchInput.value;
  const draftLine = tl === "line" && draft.line !== null && world.value ? linesByNum(world.value).get(draft.line) : undefined;
  // T-3118, T-4984: with the Loop or Waypoint button on, what the next tap does
  const looping = loopTap.value;
  const viaing = viaTap.value;
  const rowAdd = tl === "line" && stopRowAdd.value?.mode === "rail" && stopRowAdd.value.line === draft.line ? stopRowAdd.value : null;
  const hint = reachOn.value ? (pinned.value ? "" : t("toolNotes.reachHint", { touch }))
    : looping ? t("toolNotes.loopTap", { what: tl === "bus" ? "point" : tl === "ferry" ? "port" : "stop" }) // i18n-ignore (select values)
    : viaing ? t("toolNotes.viaTap")
    : tl === "ferry" && stopRowAdd.value?.mode === "ferry" ? t("ferryDraw.addPortHint")
    : rowAdd ? (rowAdd.kind === "waypoint" ? t("toolNotes.exactWaypointHint", { touch }) : t("exactStops.addStopHint"))
    : draftLine && world.value?.lineStats[draftLine.id]?.bus ? t("toolNotes.busHandHint", { touch })
    : tl === "line" && draft.stops.length === 1 ? t("toolNotes.lineNext", { touch })
    : tl === "trip" && sel?.kind === "trip" && !sel.to ? t("toolNotes.tripEnd", { touch })
    : tl === "line" ? t("toolNotes.lineHint", { touch })
    : tl === "trip" ? t("toolNotes.tripHint", { touch })
    : tl === "fares" ? t(ringsArmed.value ? "toolNotes.fareRingHint" : "toolNotes.fareHint", { touch })
    : "";
  const show = n && performance.now() - n.at < NOTICE_MS;
  const ghostBad = tl === "track" ? trackGhostRefusal.value : null;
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
  const simple = reachOn.value ? (calculating.value ? t("toolNotes.calculatingReach") : t("toolNotes.reach"))
    : mode === "point" ? t("toolNotes.addPoint", { touch })
    : mode === "passage" ? (fromBusStop(linkFrom) ? t("toolNotes.connection", { name: (world.value && stationNames(world.value).get(linkFrom.stop)) || t("world.busStop") })
    : joining(linkFrom) ? t("toolNotes.joining", { station: (world.value && stationsById(world.value).get(linkFrom.join)?.name) || t("toolNotes.aStation") })
    : t("toolNotes.passage", { name: (linkFrom !== null && world.value && stationsById(world.value).get(linkFrom)?.name) || t("toolNotes.aStation") })) : SIMPLE.has(mode) ? t("toolNotes.simple", { mode }) : mode === "fares" ? t("toolNotes.fareZones") : mode === "cities" ? t("citiesBar.title") : undefined;
  if (!show && !ghostBad && !hint && !bus && !ferry && !building && !simple) return null;
  // stop editing (T-233): which line, how many stops, and the way out
  const editing = tl === "line" && draft.line !== null && world.value ? linesByNum(world.value).get(draft.line) : undefined;
  const sq = mode !== "select" && <span class="mode-sq" style={{ background: clickColour(mode) }} />;
  // T-3118: on touch a Loop button stands in for the right click (a held finger works too)
  const loopButton = (on: boolean) => touch && on && (
    <button class={"btn text" + (looping ? " on" : "")} aria-pressed={looping} onClick={() => { loopTap.value = !looping; if (!looping) { viaTap.value = false; stopRowAdd.value = null; } }}>{t("toolNotes.loop")}</button>
  );
  // T-4984: on touch a Waypoint button stands in for Shift click on track (a held finger on track works too)
  const viaButton = (on: boolean) => touch && on && (
    <button class={"btn text" + (viaing ? " on" : "")} aria-pressed={viaing} onClick={() => { viaTap.value = !viaing; if (!viaing) { loopTap.value = false; stopRowAdd.value = null; } }}>{t("toolNotes.waypoint")}</button>
  );
  return (
    <div id="tool-notes">
      {simple && (
        <p class="stop-edit-head mode-desc">
          <span>{sq}{simple}</span>
          <button class="btn icon mini mode-stop" data-tip={t("toolNotes.stopTip")} aria-label={t("toolNotes.stop")} onClick={() => (mode === "passage" ? cancelLink() : live.tools?.exit())}><Icon.cross /></button>
        </p>
      )}
      {bus && (
        <p class="stop-edit-head">
          <span>{sq}{t("toolNotes.busHead", { route: !!busLine, name: busLine?.name, points: bus.points })}</span>
          <span class="bus-acts">
            {loopButton(bus.points >= 2)}
            <button class="btn text" data-tip={KEY_ESC} onClick={() => live.tools?.exit()}>{t("toolNotes.cancel")}</button>
            <button class="btn text" data-tip={KEY_ENTER} disabled={bus.points < 2} onClick={() => void live.tools?.bus.finish()}>{busLine ? t("toolNotes.saveRoute") : t("toolNotes.makeLine")}</button>
          </span>
        </p>
      )}
      {ferry && (
        <p class="stop-edit-head">
          <span>{sq}{t("toolNotes.ferryHead", { route: !!ferryLine, name: ferryLine?.name, ports: ferry.points })}</span>
          <span class="bus-acts">
            {loopButton(ferry.points >= 2)}
            <button class="btn text" data-tip={KEY_ESC} onClick={() => live.tools?.exit()}>{t("toolNotes.cancel")}</button>
            <button class="btn text" data-tip={KEY_ENTER} disabled={ferry.points < 2} onClick={() => void live.tools?.ferry.finish()}>{ferryLine ? t("toolNotes.saveRoute") : t("toolNotes.makeLine")}</button>
          </span>
        </p>
      )}
      {building && (
        <p class="stop-edit-head">
          <span>{sq}{t("toolNotes.buildingHead", { isNew: building.id === null, corners: building.corners })}</span>
          <span class="bus-acts">
            <button class="btn text" data-tip={KEY_ESC} onClick={() => live.tools?.exit()}>{t("toolNotes.cancel")}</button>
            <button class="btn text" data-tip={KEY_ENTER} disabled={!building.closed} onClick={() => void live.tools?.building.finish()}>{building.id === null ? t("toolNotes.construct") : t("toolNotes.saveOutline")}</button>
          </span>
        </p>
      )}
      {editing && (
        <p class="stop-edit-head">
          <span>{sq}{t("toolNotes.editing", { name: editing.name, stops: displayedStopCount(editing, world.value?.lineStats[editing.id]) })}</span>
          <span class="bus-acts">
            {loopButton(editing.stops.length >= 2 && !world.value?.lineStats[editing.id]?.bus)}
            {viaButton(editing.stops.length >= 2 && !world.value?.lineStats[editing.id]?.bus)}
            {!world.value?.lineStats[editing.id]?.bus && !world.value?.lineStats[editing.id]?.exact && (
              <button class={"btn text" + (platformButtons.value ? " on" : "")} aria-pressed={platformButtons.value} onClick={() => (platformButtons.value = !platformButtons.value)}>{t("toolNotes.platforms")}</button>
            )}
            <button class="btn text" onClick={() => live.tools?.exit()}>{t("toolNotes.done")}</button>
          </span>
        </p>
      )}
      {hint && <p class="muted">{hint}</p>}
      {(pinned.value || answer.value) && <ReachScale />}
      {show && n.bad ? <p class="bad">
        {!!nodes?.length && <button class="btn icon mini fault-locate" data-tip={t("lineTitle.show")} aria-label={t("lineTitle.show")} onClick={() => locateNodes(nodes)}><Icon.locate /></button>}
        {n.text}
      </p>
        : ghostBad ? <p class="bad">{ghostBad}</p>
        : show ? <p>{n.text}</p>
        : null}
    </div>
  );
}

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
  useEffect(() => {
    if (VIDEO || !ready || !w || (!pending && !changes.length)) return;
    const count = pending ? w.save.stations.filter((s) => s.legacy).length : 0;
    legacyPromptPending.value = false;
    loadChanges.value = [];
    if (!count && !changes.length) return;
    const rows = changeRows(changes);
    const stationText = count ? t("stationInspector.legacyLoadAsk", { count }) : "";
    ask.value = {
      text: rows.length ? t("toolNotes.changesLead") : stationText,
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
      const hsr = hsrRes ? [...hsrRes] : [];
      const metro = metroRes ? [...metroRes] : [];
      const carsRes = metro.length ? await queryClock({ what: "lineTypesCars", lines: metro, type: "metro" }) : null;
      if (gameStamp.peek() !== stamp) return;
      if (!stillReady()) { typesQueryGame.current = null; return; }
      if (!hsr.length && !metro.length) {
        typesPromptPending.value = false;
        return;
      }
      const rows: AskRow[] = [];
      if (hsr.length) {
        rows.push({ icon: "highSpeed", text: t("toolNotes.typesHsr", { count: hsr.length }), lines: hsr, limit: MAX_REMOVAL_LINES });
      }
      if (metro.length) {
        const cars = carsRes ? (carsRes[TRAIN_TYPES.metro.fleet] ?? 0) : 0;
        const buys = cars > 0 ? " " + t("schedule.buys", { unit: t("inspector.cars", { count: cars }), price: money(cars * TRAIN_TYPES.metro.carPrice * 1e6) }) : "";
        rows.push({ icon: "metro", text: t("toolNotes.typesMetro", { count: metro.length }) + buys, lines: metro, limit: MAX_REMOVAL_LINES });
      }
      batch(() => {
        typesPromptPending.value = false;
        ask.value = {
          text: t("toolNotes.typesLead"),
          update: { rows },
          plain: true,
          ...(metro.length
            ? {
                no: t("stationInspector.legacyLoadNo"),
                yes: t("toolNotes.typesYes"),
                safe: true,
                stay: markTypesAsked,
                run: () => {
                  void edit({ op: "lineTypes", lines: metro, type: "metro" }).then((a) => {
                    if (!a.ok) return;
                    markTypesAsked();
                    say(t("toolNotes.typesDone", { count: metro.length }));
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
  return (
    <div id="tools">
      <AchievementToasts />
      <BasemapNote />
      {installBannerApplies() && <InstallBanner />}
      <RetryNote />
      {INVARIANTS_ON && <InvariantPill />}
      {ask.value ? <Ask /> : <Notice />}
    </div>
  );
}
