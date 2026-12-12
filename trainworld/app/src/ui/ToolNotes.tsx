// Tool hints/messages at the map's bottom left; confirmations in a centered modal.

import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { ask, exactRowAdd, legacyPromptPending, lineDraft, linkNoticePending, loopTap, platformButtons, selection, tool, trackGhostRefusal, turnbackNoticePending, viaTap, VIDEO } from "../game/ui";
import { edit, linesByNum, notice, say, stationNames, stationsById, world } from "../game/world";
import { choosing, startup } from "../game/loading";
import { savesOpen } from "./SavesPanel";
import { cancelLink, fromBusStop, joining, linking } from "../game/links";
import { live } from "../map/live";
import { clickColour, clickMode, type ClickMode } from "./ToolBar";
import { busDraft } from "../map/busDraw";
import { ferryDraft } from "../map/ferryDraw";
import { buildingDraft } from "../game/buildingView";
import { ringsArmed } from "../game/fareZonePaint";
import { touchInput } from "../map/touch";
import { useModalDialog, useOutsideClose } from "./Modal";
import { Chip, Icon } from "./widgets";
import { AchievementToasts } from "./Achievements";
import { markLegacyAsked } from "../workers/clockClient";
import { displayedStopCount } from "../game/exactRows";
import { t } from "../i18n";

// The build tools carry no hint (Anita, T-1159); the line and trip tools do (toolNotes.lineHint, tripHint).

/** T-2284: the modes with a descriptor and no bar of their own here (toolNotes.simple); bus, ferry,
 * stop editing and the station building tool say theirs in their own rows. */
const KEY_ESC = "Esc", KEY_ENTER = "Enter";   // i18n-ignore (key names)
const SIMPLE = new Set<ClickMode>(["track", "station", "delete", "blueprint", "trip"]);

/** T-1649: a removal that breaks dozens of lines lists the first few and counts the rest. */
const MAX_LINE_ROWS = 5;

/** Native modal keeps map input blocked and traps/restores focus; Escape answers no. */
function Ask() {
  const q = ask.value;
  const dialog = useRef<HTMLDialogElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  useModalDialog(dialog, !!q, q);
  useLayoutEffect(() => { if (q) cancel.current?.focus(); }, [q]);
  const dismiss = () => { if (!q) return; ask.value = null; q.stay?.(); };
  const outsideClose = useOutsideClose(dismiss);
  if (!q) return null;
  return (
    <dialog class={q.alt ? "confirmation three" : "confirmation"} ref={dialog} aria-labelledby={q.plain ? "confirmation-text" : "confirmation-title"} aria-describedby={q.plain ? undefined : "confirmation-text"} onCancel={dismiss} {...outsideClose} onKeyDown={e => {
      e.stopPropagation();
      if (e.key !== "Tab") return;
      const buttons = [...e.currentTarget.querySelectorAll<HTMLButtonElement>("button:not(:disabled)")];
      const first = buttons[0], last = buttons[buttons.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last?.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first?.focus(); }
    }}>
      {/* T-3814: a question that offers its own choices goes without the heading (`plain`) */}
      {!q.plain && <h2 id="confirmation-title">{t("toolNotes.confirm")}</h2>}
      <p id="confirmation-text">{q.text}</p>
      {q.lines?.length ? (
        <ul class="confirmation-lines">
          {q.lines.slice(0, MAX_LINE_ROWS).map((r) => {
            const l = world.value && linesByNum(world.value).get(r.line);
            return <li key={r.line}>{l && <Chip line={l} size="sm" plain />}<span>{r.text}</span></li>;
          })}
          {q.lines.length > MAX_LINE_ROWS && <li key="more"><span>{t("toolNotes.moreLines", { count: q.lines.length - MAX_LINE_ROWS })}</span></li>}
        </ul>
      ) : null}
      <div class="confirmation-actions">
        <button class="btn text" ref={cancel} onClick={() => { ask.value = null; q.stay?.(); }}>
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

const NOTICE_MS = 7000;

function Notice() {
  const n = notice.value;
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
  const exactAdd = tl === "line" && exactRowAdd.value && exactRowAdd.value.line === draft.line ? exactRowAdd.value : null;
  const hint = looping ? t("toolNotes.loopTap", { what: tl === "bus" ? "point" : tl === "ferry" ? "port" : "stop" }) // i18n-ignore (select values)
    : viaing ? t("toolNotes.viaTap")
    : exactAdd ? (exactAdd.kind === "waypoint" ? t("toolNotes.exactWaypointHint", { touch }) : t("exactStops.addStopHint"))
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
  const simple = mode === "passage" ? (fromBusStop(linkFrom) ? t("toolNotes.connection", { name: (world.value && stationNames(world.value).get(linkFrom.stop)) || t("world.busStop") })
    : joining(linkFrom) ? t("toolNotes.joining", { station: (world.value && stationsById(world.value).get(linkFrom.join)?.name) || t("toolNotes.aStation") })
    : t("toolNotes.passage", { name: (linkFrom !== null && world.value && stationsById(world.value).get(linkFrom)?.name) || t("toolNotes.aStation") })) : SIMPLE.has(mode) ? t("toolNotes.simple", { mode }) : mode === "fares" ? t("toolNotes.fareZones") : undefined;
  if (!show && !ghostBad && !hint && !bus && !ferry && !building && !simple) return null;
  // stop editing (T-233): which line, how many stops, and the way out
  const editing = tl === "line" && draft.line !== null && world.value ? linesByNum(world.value).get(draft.line) : undefined;
  const sq = mode !== "select" && <span class="mode-sq" style={{ background: clickColour(mode) }} />;
  // T-3118: on touch a Loop button stands in for the right click (a held finger works too)
  const loopButton = (on: boolean) => touch && on && (
    <button class={"btn text" + (looping ? " on" : "")} aria-pressed={looping} onClick={() => { loopTap.value = !looping; if (!looping) viaTap.value = false; }}>{t("toolNotes.loop")}</button>
  );
  // T-4984: on touch a Waypoint button stands in for Shift click on track (a held finger on track works too)
  const viaButton = (on: boolean) => touch && on && (
    <button class={"btn text" + (viaing ? " on" : "")} aria-pressed={viaing} onClick={() => { viaTap.value = !viaing; if (!viaing) { loopTap.value = false; exactRowAdd.value = null; } }}>{t("toolNotes.waypoint")}</button>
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
      {show && n.bad ? <p class="bad">{n.text}</p>
        : ghostBad ? <p class="bad">{ghostBad}</p>
        : show ? <p>{n.text}</p>
        : null}
    </div>
  );
}

const legacyCount = () => world.peek()?.save.stations.filter((s) => s.legacy).length ?? 0;

/** T-6239: the load question's Redraw all and Settings' Redraw legacy stations: every legacy station with room, free,
 * one undo step. Marks the save asked, so a game redrawn from Settings is not asked again on its next load. */
export function redrawLegacyStations() {
  const before = legacyCount();
  markLegacyAsked();
  void edit({ op: "upgradeAllLegacyStations" }, true).then((a) => {
    const after = legacyCount();
    const upgraded = Math.max(0, before - after);
    const failed = a.skipped ?? after;
    if (upgraded > 0 && failed === 0) say(t("stationInspector.legacyLoadDone", { count: upgraded }));
    else if (upgraded > 0 && failed > 0) say(t("stationInspector.legacyLoadPartial", { upgraded, failed }));
    else say(t("stationInspector.legacyLoadNone"), true);
  });
}

export function ToolNotes() {
  const pending = legacyPromptPending.value;
  const stopped = turnbackNoticePending.value;
  const stoppedLinks = linkNoticePending.value;
  const ready = startup.value === "ready" && !choosing.value && !savesOpen.value && !ask.value;
  const w = world.value;
  useEffect(() => {
    if (VIDEO || !ready || !w) return;
    if (stopped.length) {
      const byNum = linesByNum(w);
      const laps: number[] = [], turns: number[] = [];
      for (const id of stopped) {
        const l = byNum.get(id);
        if (l) (w.lineStats[l.id]?.issue === "NoLapBack" ? laps : turns).push(id);
      }
      const lapNotice = laps.length > 0;
      turnbackNoticePending.value = lapNotice ? turns : [];
      const lines = (lapNotice ? laps : turns).map((id) => ({ line: id, text: byNum.get(id)!.name }));
      if (lines.length) ask.value = { text: lapNotice ? t("issues.noLapBack") : t("toolNotes.turnbackLoadNotice"), no: t("modal.close"), plain: true, lines };
      return;
    }
    if (stoppedLinks.length) {
      linkNoticePending.value = [];
      const byNum = linesByNum(w);
      const lines = stoppedLinks.map((id) => byNum.get(id)).filter((l): l is NonNullable<typeof l> => !!l).map((l) => ({ line: l.num, text: l.name }));
      if (lines.length) ask.value = { text: t("toolNotes.linkLoadNotice"), no: t("modal.close"), plain: true, lines };
      return;
    }
    if (!pending) return;
    legacyPromptPending.value = false;
    const count = w.save.stations.filter((s) => s.legacy).length;
    if (count === 0) return;
    markLegacyAsked();
    ask.value = {
      text: t("stationInspector.legacyLoadAsk", { count }),
      yes: t("stationInspector.legacyLoadYes"),
      no: t("stationInspector.legacyLoadNo"),
      plain: true,
      safe: true,
      run: redrawLegacyStations,
    };
  }, [pending, stopped, ready, w]);
  return (
    <div id="tools">
      <AchievementToasts />
      {ask.value ? <Ask /> : <Notice />}
    </div>
  );
}
