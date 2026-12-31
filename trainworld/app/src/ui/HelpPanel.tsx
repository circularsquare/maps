// T-908, T-3527: the help panel, opened by the "?" at the top of Settings or F1. Buttons that open the explainers, the
// questions players ask most, each opening to its answer, then the controls a player would not find by looking
// (only gestures, modifiers and keys that no button shows). Esc or a press outside closes it.

import type { JSX } from "preact";
import { signal } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import { t, type MessageKey } from "../i18n";
import { TripSplitGraph } from "./TripSplitGraph";
import { mobileDevice } from "../workers/deviceMemory";
import { autoClickKey } from "../game/blueprintPick";
import { marketOff } from "../game/ui";
import { MODES, modeShown } from "../game/modes";
import { tripView } from "../game/trip";
import { shownPeriod } from "../map/tripView";
import { ACTION_KEYS, DEMAND_KEY, HELP_KEY, HIDE_UI_KEY, LEVEL_BUMP_KEYS, RENAME_KEY, SWITCH_PICK_KEY, TAB_KEYS, TOOL_KEYS, TOOLS, POINT_KEY, TRIP_KEY } from "./toolKeys";
import { openDemand } from "./DemandSheet";
import { openModes } from "./ModesSheet";
import { Icon } from "./widgets";

export const helpOpen = signal(false);

/** F1 opens or closes the panel from anywhere, and never the browser's own help. Nothing while the
 * interface is hidden or a dialog or the start menu covers the dock, so it never opens unseen. */
export function helpKey() {
  window.addEventListener("keydown", (e) => {
    if (e.key !== HELP_KEY || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
    e.preventDefault();
    if (e.repeat || document.documentElement.classList.contains("ui-hidden")) return;
    if (document.querySelector("dialog:modal, .start-menu")) return;
    helpOpen.value = !helpOpen.peek();
  }, true);
}

/** T-3598: a control's name inside an answer is wrapped in these two private-use characters, and
 * rendered in the theme colour by `marked`. */
const MARK_ON = "", MARK_OFF = "";
const mark = (s: string) => MARK_ON + s + MARK_OFF;
function marked(a: string) {
  return a.split(MARK_ON).map((part, i) => {
    if (i === 0) return part;
    const [name, rest] = part.split(MARK_OFF);
    return [<span class="help-ctl">{name}</span>, rest];
  });
}

/** T-3527: the questions, worded with the names of the buttons and settings they point to, so an answer
 * follows its control's name in every language. Phones get their own gestures; the intercity question shows
 * while intercity trips are off (T-3630). */
function questions(): [string, string][] {
  const m = mark;
  const touch = mobileDevice();
  const [, selectName, , selectKey] = TOOLS.find(([id]) => id === "blueprint")!;
  const [, deleteName, , deleteKey] = TOOLS.find(([id]) => id === "delete")!;
  const copy = m(t("busInspector.copy"));
  const list: [string, string][] = [
    [t("help.qBranch"), t("help.aBranch", { copy })],
    [t("help.qExpress"), t("help.aExpress", { copy })],
    [t("help.qLimitedExpress"), t("help.aLimitedExpress", { copy, fare: m(t("lineMoney.fare")) })],
    [t("help.qLoop"), t("help.aLoop", { touch })],
    [t("help.qGroup"), t("help.aGroup")],
  ];
  if (marketOff()) list.push([t("help.qIntercity"), t("help.aIntercity", { setting: m(t("settingsTab.mobileIntercity")) })]);
  list.push(
    [t("help.qRebuild"), t("help.aRebuild", { touch, tool: m(selectName), key: m(selectKey), rebuild: m(t("blueprint.rebuild")) })],
    [t("help.qEditTrack"), t("help.aEditTrack", { touch, del: m(deleteName), delKey: m(deleteKey), tool: m(selectName), key: m(selectKey), rebuild: m(t("blueprint.rebuild")), remove: m(t("blueprint.remove")) })],
    // T-3527: "Recalculate trips while paused" is on by default, so pausing alone still works trips out after each edit
    [t("help.qRecalc"), t("help.aRecalc", { setting: m(t("settingsTab.recalcWhilePaused")) })],
    [t("help.qTripMode"), t("help.aTripMode", { touch, homes: m(t("demandSelector.homes")), destinations: m(t("demandSelector.destinations")), total: m(t("demandSelector.total")) })],
    [t("help.qLoseMoney"), t("help.aLoseMoney")],
    [t("help.qLoseMoneyIntercity"), t("help.aLoseMoneyIntercity")],
    [t("help.qLeftBehind"), t("help.aLeftBehind")],
    [t("help.qWeekend"), t("help.aWeekend", { schedule: m(t("schedule.title")) })],
    [t("help.qInstallApp"), t("help.aInstallApp")],
  );
  return list;
}

const keyOf = (act: string) => Object.keys(ACTION_KEYS).find((k) => ACTION_KEYS[k] === act)!.toUpperCase();
const toolKeys = Object.keys(TOOL_KEYS).join(", ");
const tabKeys = Object.keys(TAB_KEYS).map((k) => k.toUpperCase()).join(", ");

/** T-2863, T-4482: on a phone or tablet, only the rows a finger can do (no keys, no modifiers, no right button);
 * route-point rows follow the Modes window, and a heading left with no rows is omitted. */
function phoneSections(): [string, [string, string][]][] {
  const bus = modeShown("bus");
  const anyRoute = MODES.some((m) => m.key !== undefined && modeShown(m.id));
  const building: [string, string][] = [];
  if (anyRoute) building.push([t("help.holdBus"), t("help.doDelete")]);
  if (bus) building.push([t("help.dragBusPoint"), t("help.doMove")]);
  if (anyRoute) building.push([t("help.clickBusEnd"), t("help.drawFromEnd")]);
  const all: [string, [string, string][]][] = [
    [t("help.bubblesHead"), [
      [t("help.holdDrag"), t("help.boxFromBubble")],
    ]],
    [t("help.buildingHead"), building],
    [t("help.panelsHead"), [
      [t("help.dblFare"), t("help.doRemove")],
      [t("help.dblName"), t("help.doRename")],
      [t("help.dblRow"), t("help.findOnMap")],
    ]],
  ];
  return all.filter(([, rows]) => rows.length > 0);
}

function sections(): [string, [string, string][]][] {
  if (mobileDevice()) return phoneSections();
  const bus = modeShown("bus");
  const ferry = modeShown("ferry");
  const anyRoute = MODES.some((m) => m.key !== undefined && modeShown(m.id));
  const building: [string, string][] = [
    [t("help.shiftClick"), t("help.placeTrack")],
  ];
  if (ferry) building.push([t("help.shiftClick"), t("help.addFerryWay")]);
  building.push(
    [t("help.doubleClickEnter"), t(bus ? "help.stopDrawing" : "help.stopDrawingTrack")],
    [t("help.backspaceRight"), t(bus ? "help.undoPiece" : "help.undoTrackPiece")],
  );
  if (anyRoute) building.push([t("help.rightClickBus"), t("help.doDelete")]);
  if (bus) building.push([t("help.dragBusPoint"), t("help.doMove")]);
  if (anyRoute) building.push([t("help.clickBusEnd"), t("help.drawFromEnd")]);
  building.push(
    [t("help.capsLock"), t("help.keepPlacing")],
    [t("help.rightDrag"), t("help.moveMapBlueprint")],
    [SWITCH_PICK_KEY.toUpperCase(), t("help.togglePicked")],
    [t("help.keyDelete"), t("help.removePicked")],
  );
  const routeKeys: [string, string][] = MODES
    .filter((m) => m.key && m.keyHelp && modeShown(m.id))
    .map((m) => [m.key!.toUpperCase(), t(m.keyHelp!)]);
  const all: [string, [string, string][]][] = [
    [t("help.mapHead"), [
      [t("help.rightDragCtrl"), t("help.rotate")],
      [t("help.shiftClick"), t("help.shiftTrack")],
      [t("help.autoClick", { key: autoClickKey() }), t("help.autoTrack")],
    ]],
    [t("help.bubblesHead"), [
      [t("help.shiftDrag"), t("help.boxSelect")],
      [t("help.holdDrag"), t("help.boxFromBubble")],
      [t("help.shiftClick"), t("help.addBubble")],
      [t("help.shiftDragFar"), t("help.exploreTrips")],
    ]],
    [t("help.buildingHead"), building],
    [t("help.keysHead"), [
      [t("help.shift17"), t("help.levels")],
      [LEVEL_BUMP_KEYS, t("help.levelBump")],
      [tabKeys, t("help.tabs")],
      [toolKeys, t("help.tools")],
      [TRIP_KEY.toUpperCase(), t("help.exploreTrip")],
      [POINT_KEY.toUpperCase(), t("help.addPoint")],
      [DEMAND_KEY.toUpperCase(), t("help.cycleDemand")],
      [keyOf("newLine"), t("help.newLine")],
      ...routeKeys,
      [keyOf("editStops"), t("help.editStops")],
      [keyOf("addPassed"), t("help.addPassed")],
      [keyOf("construct"), t("help.construct")],
      [t("help.space"), t("help.pause")],
      [", .", t("help.speedKeys")], // i18n-ignore
      ["Ctrl Z, Ctrl Y", t("help.undoRedo")], // i18n-ignore
      ["Ctrl S", t("help.saveNow")], // i18n-ignore
      ["/, Ctrl K, Ctrl F", t("help.find")], // i18n-ignore
      [RENAME_KEY.toUpperCase(), t("help.renameStation")],
      [HIDE_UI_KEY, t("help.hideUi")],
      [HELP_KEY, t("help.openHelp")],
      [t("help.esc"), t("help.back")],
    ]],
    [t("help.panelsHead"), [
      [t("help.dblFare"), t("help.doRemove")],
      [t("help.dblName"), t("help.doRename")],
      [t("help.dblRow"), t("help.findOnMap")],
      [t("help.stepTrains"), t("help.stepBy")],
    ]],
  ];
  return all.filter(([, rows]) => rows.length > 0);
}

/** T-2264: the explainer opened by the trip panel's "?" beside the effective time. It sits where the help panel
 * does; opening the help panel closes it. */
export type HelpTopic = "time";
export const helpTopic = signal<HelpTopic | null>(null);

const TRAIN: MessageKey[] = ["helpTopic.timeWalk", "helpTopic.timeWait", "helpTopic.timeRide", "helpTopic.timeBoard", "helpTopic.timeChange", "helpTopic.timeFare"];
const CAR: MessageKey[] = ["helpTopic.timeDrive", "helpTopic.timePark", "helpTopic.timeParkPrice", "helpTopic.timeOwn"];

/** The "?" that opens a topic, or closes it again */
export function HelpTopicButton({ topic }: { topic: HelpTopic }) {
  const on = helpTopic.value === topic;
  const name = t("helpTopic.timeTitle");
  return (
    <button class={"btn icon help-topic-open" + (on ? " on" : "")} data-tip={name} aria-label={name} aria-pressed={on}
      onClick={() => { helpTopic.value = on ? null : topic; helpOpen.value = false; }}>
      <Icon.question />
    </button>
  );
}

/** The selected trip's train effective time over its car's, as the trip panel shows them; null without both options */
function selectedRatio(): number | null {
  const x = tripView.value?.trip?.periods[shownPeriod.value];
  if (!x || !x.railOffered || x.apart || !(x.railPerceived > 0) || !(x.roadPerceived > 0)) return null;
  return x.railPerceived / x.roadPerceived;
}

export function HelpTopicPanel() {
  const topic = helpTopic.value;
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!topic) return;
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      helpTopic.value = null;
      e.preventDefault();
      e.stopImmediatePropagation();
    };
    const press = (e: PointerEvent) => {
      const el = e.target as Element;
      if (!ref.current?.contains(el) && !el.closest?.(".help-topic-open")) helpTopic.value = null;
    };
    window.addEventListener("keydown", key, true);
    window.addEventListener("pointerdown", press, true);
    return () => {
      window.removeEventListener("keydown", key, true);
      window.removeEventListener("pointerdown", press, true);
    };
  }, [topic]);
  // opening the help panel (F1 included) takes the place of an open topic
  const helpIsOpen = helpOpen.value;
  useEffect(() => { if (helpIsOpen) helpTopic.value = null; }, [helpIsOpen]);
  if (!topic) return null;
  const ratio = selectedRatio();
  const list = (keys: MessageKey[]) => <ul>{keys.map((k) => <li key={k}>{t(k)}</li>)}</ul>;
  return (
    <div class="help-panel help-topic" ref={ref} role="dialog" aria-label={t("helpTopic.timeTitle")}>
      <p>{t("helpTopic.timeIntro")}</p>
      <h3>{t("helpTopic.timeTrain")}</h3>
      {list(TRAIN)}
      <h3>{t("helpTopic.timeCar")}</h3>
      {list(CAR)}
      <p>{t("helpTopic.timeWalking")}</p>
      <p>{t("helpTopic.timeChoose")}</p>
      <TripSplitGraph q={ratio} />
      {ratio !== null && <p class="muted small">{t("helpTopic.graphDot")}</p>}
    </div>
  );
}

/** The explainers the panel's top buttons open in its place. */
const EXPLAINERS: [MessageKey, () => JSX.Element, () => void][] = [
  ["buildTab.modesHead", Icon.train, openModes],
  ["demandSheet.title", Icon.people, openDemand],
  ["helpTopic.timeTitle", Icon.travel, () => { helpTopic.value = "time"; }],
];

export function HelpPanel() {
  const open = helpOpen.value;
  const ref = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => {
    if (!open) return;
    // before main.ts's Escape, which would clear the selection too
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      helpOpen.value = false;
      e.preventDefault();
      e.stopImmediatePropagation();
    };
    const press = (e: PointerEvent) => {
      const el = e.target as Element;
      if (!ref.current?.contains(el) && !el.closest?.(".help-open")) helpOpen.value = false;
    };
    window.addEventListener("keydown", key, true);
    window.addEventListener("pointerdown", press, true);
    return () => {
      window.removeEventListener("keydown", key, true);
      window.removeEventListener("pointerdown", press, true);
    };
  }, [open]);
  if (!open) return null;
  return (
    <div class="help-panel" ref={ref} role="dialog" aria-label={t("help.name")}>
      <div class="help-tops">
        {EXPLAINERS.map(([name, Glyph, show]) => (
          <button key={name} class="btn text" onClick={() => { helpOpen.value = false; show(); }}><Glyph />{t(name)}</button>
        ))}
      </div>
      <ul class="help-qs">
        {questions().map(([q, a], i) => (
          <li key={q}>
            <button class={"help-q" + (i === shown ? " open" : "")} aria-expanded={i === shown} onClick={() => setShown(i === shown ? null : i)}>
              <Icon.chevron /><span>{q}</span>
            </button>
            {i === shown && <p class="help-a">{marked(a)}</p>}
          </li>
        ))}
      </ul>
      {sections().map(([head, rows]) => (
        <section key={head}>
          <h3>{head}</h3>
          <dl>
            {rows.map(([k, v]) => [<dt>{k}</dt>, <dd>{v}</dd>])}
          </dl>
        </section>
      ))}
    </div>
  );
}
