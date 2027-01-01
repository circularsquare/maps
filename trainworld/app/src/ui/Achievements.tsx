// T-2124, T-2179: the medal at the top of the Cities tab that opens the achievements view (the
// leaderboards' trophy beside it), the medal itself, and notices for achievements and region goals.

import { effect, signal } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import { earned, FIRSTS, setStepShower, STEPS, TIERED, tierText, type TieredId } from "../game/achievements";
import { accountOpen, boardsOpen } from "../game/account";
import { cityById } from "../game/cities";
import { setGoalShower } from "../game/demandFeed";
import { playBuild } from "../map/buildSound";
import { choosing, noTrips } from "../game/loading";
import { setHintShower } from "../game/deleteHint";
import { moneyState } from "../game/money";
import { touchInput } from "../map/touch";
import { travelOpen } from "../map/travelState";
import { diagramShown } from "../diagram/view";
import { pickTool, TOOLS } from "./toolKeys";
import { startPickingCities } from "../game/pickCities";
import { ask, selection, showCountries, tab, tool } from "../game/ui";
import { builtCities } from "../game/worldTotals";
import { live } from "../map/live";
import type { ComponentChildren } from "preact";
import { t, tNumber, tRich } from "../i18n";
import { tPlace } from "../i18n/places";
import { canReloadIntoGame, gameStamp, saveSlotsState } from "../workers/clockClient";
import type { Achieved } from "../workers/saveFile";
import { LeaderboardButton } from "./Leaderboard";
import { DiagramButton } from "./DiagramButton";
import { savesOpen } from "./SavesPanel";
import { Icon } from "./widgets";
import "./achievements.css";

export function openAchievements() {
  tab.value = "cities";
  selection.value = { kind: "achievements" };
}

/** T-4631: the network diagram's button, the isochrone map's, the toggle between the cities and countries lists, and
 * T-7505's inactive cities. */
function LeftButtons() {
  const on = showCountries.value, tip = t("cities.showCountries");
  return (
    <span class="ach-btns">
      <DiagramButton />
      {!noTrips.value && <TravelButton />}
      <button type="button" class={"btn icon" + (on ? " on" : "")} data-tip={tip} aria-label={tip} aria-pressed={on} onClick={() => (showCountries.value = !on)}><Icon.flag /></button>
      <DeactivateButton />
    </span>
  );
}

function TravelButton() {
  const on = travelOpen.value, title = t("travel.title");
  return (
    <button type="button" class={"btn icon travel-clock" + (on ? " on" : "")} data-tip={title} aria-label={title} aria-pressed={on}
      onClick={() => {
        if (!on) {
          // the times are drawn on the map, which the diagram stands in for
          diagramShown.value = false;
          pickTool("select");
        }
        travelOpen.value = !on;
      }}><Icon.travel /></button>
  );
}

function DeactivateButton() {
  const on = tool.value === "cities", tip = t("cities.deactivate");
  // a viewed network is saved as the player's own when the pick is
  const canSave = !!saveSlotsState.value.viewing || canReloadIntoGame();
  return (
    <button type="button" class={"btn icon" + (on ? " on" : "")} data-tip={tip} aria-label={tip} aria-pressed={on} disabled={!on && (!canSave || !builtCities().size)}
      onClick={() => (on ? live.tools?.exit() : startPickingCities())}><Icon.citiesOff /></button>
  );
}

export function AchievementsButton() {
  const m = moneyState.value;
  const on = selection.value?.kind === "achievements";
  return (
    <div class="ach-head">
      <LeftButtons />
      <LeaderboardButton />
      {m && <button class={"btn text ach-open" + (on ? " on" : "")} data-tip={t("achievements.title")} aria-label={t("achievements.title")} aria-pressed={on}
        onClick={() => (on ? (selection.value = null) : openAchievements())}>
        <Icon.medal /><span class="num">{earned.value}/{STEPS.value}</span>
      </button>}
    </div>
  );
}

/** A tier's metal by its place in the ladder; a first is gold. */
export const METALS = ["bronze", "silver", "gold", "platinum", "emerald"] as const;
export type Metal = (typeof METALS)[number];
/** whose colour the ribbon takes: a tiered achievement's, or the firsts' */
export type RibbonOf = TieredId | "first";

/** T-2179: a medal, its disc the tier's metal and its ribbon the achievement's colour (achievements.css). */
export function Medal({ metal, of }: { metal: Metal; of: RibbonOf }) {
  return (
    <svg class={"ach-medal m-" + metal + " r-" + of} viewBox="0 0 16 22" aria-hidden="true">
      <path class="rib back" d="M14 0h-4L5.6 9.6l3 1.4z" />
      <path class="rib" d="M2 0h4l4.4 9.6-3 1.4z" />
      <circle class="face" cx="8" cy="15" r="6.2" />
      <circle class="inner" cx="8" cy="15" r="3.9" />
    </svg>
  );
}

interface Toast {
  id: number;
  kind: "step" | "goal" | "hint";
  title: string;
  line?: ComponentChildren;
  medal?: { metal: Metal; of: RibbonOf };
  open?: () => void;
  rings?: boolean;
}
const HOLD_MS = 10000, FADE_MS = 1200, GAP_MS = 1000, MAX_SHOWN = 3;
const PHONE = matchMedia("(max-width: 600px) and (min-height: 560px)");

const waiting = signal<Toast[]>([]);
let nextId = 1, lastIn = -Infinity;

function queueAwards(batch: Toast[]) {
  if (!batch.length) return;
  batch[0].rings = true;
  waiting.value = [...waiting.peek(), ...batch];
}

function openCities(city?: string) {
  tab.value = "cities";
  if (!city) showCountries.value = false;
  selection.value = city ? { kind: "city", city } : null;
}

setGoalShower(goals => queueAwards(goals.map(([city, share]) => ({
  id: nextId++, kind: "goal", open: () => openCities(city),
  title: tPlace(city, cityById(city).name),
  line: t("achievements.goalToast", { share: tNumber(share) }),
}))));

function takeToast(q: Toast[]): Toast {
  const awards = q.filter(s => s.kind !== "hint");
  if (awards.length > MAX_SHOWN) {
    waiting.value = q.filter(s => s.kind === "hint");
    const steps = awards.some(s => s.kind === "step"), goals = awards.some(s => s.kind === "goal");
    const key = !steps ? "achievements.moreGoals" : goals ? "achievements.moreBoth" : "achievements.more";
    return { id: nextId++, kind: steps ? "step" : "goal", title: t(key, { count: awards.length }),
      open: steps ? openAchievements : openCities, rings: awards.some(s => s.rings) };
  }
  waiting.value = q.slice(1);
  return q[0];
}

/** The toasts for steps just earned: the highest tier of each tiered achievement, and each first. */
function toastsFor(keys: string[], got: Record<string, Achieved>): Toast[] {
  const out: Toast[] = [];
  for (const a of TIERED) {
    const top = a.tiers.filter((x) => keys.includes(`${a.id}:${x}`)).at(-1);
    if (top !== undefined) out.push({ id: nextId++, kind: "step", open: openAchievements, title: a.name, line: tierText(a.id as TieredId, top, got[`${a.id}:${top}`], true),
      medal: { metal: METALS[a.tiers.indexOf(top)], of: a.id } });
  }
  for (const f of FIRSTS) if (keys.includes(f.id)) out.push({ id: nextId++, kind: "step", open: openAchievements, title: f.name, line: f.text(got[f.id]), medal: { metal: "gold", of: "first" } });
  return out;
}

// T-3026: a hint rides the same toasts (a help mark, and a click only dismisses it); sandbox games get it too
setHintShower((h) => {
  const select = TOOLS.find(([id]) => id === "blueprint")![3];
  const name = h === "height" ? "deleteHint.heightSelect" : "deleteHint.select";
  // the height hint names the box drag, so it has no tool key
  const line = touchInput.peek() ? t(`${name}Touch`) : h === "height" ? t(name) : tRich(name, { key: <span class="key">{select}</span> });
  waiting.value = [...waiting.peek(), { id: nextId++, title: t("deleteHint.title"), line, kind: "hint" }];
});

effect(() => { void gameStamp.value; waiting.value = []; });
setStepShower((keys, got) => queueAwards(toastsFor(keys, got)));

interface Shown extends Toast { held: number; out: boolean }

export function AchievementToasts() {
  const [shown, setShown] = useState<Shown[]>([]);
  const [over, setOver] = useState<number | null>(null);
  const blocked = choosing.value || savesOpen.value || !!ask.value || boardsOpen.value || accountOpen.value;
  const queue = waiting.value;
  const newest = shown.at(-1), seen = useRef(0);
  useEffect(() => {
    // Dismissing the newest notice can expose one we've already heard.
    if (!newest || newest.id <= seen.current || blocked || document.hidden) return;
    seen.current = newest.id;
    if (newest.rings && shown.every(s => s === newest || s.kind === "hint")) {
      playBuild(newest.kind === "goal" ? "goal" : "achievement");
    }
  }, [newest?.id, blocked]);
  useEffect(() => {
    if (!shown.length && !queue.length) return;
    let last = performance.now();
    const step = () => {
      const now = performance.now(), dt = now - last;
      last = now;
      if (blocked || document.hidden) return;
      setShown((list) => {
        let out = list.map((s) => (s.id === over || s.out ? s : { ...s, held: s.held + dt }));
        out = out.map((s) => (!s.out && s.held >= HOLD_MS ? { ...s, out: true, held: 0 } : s.out ? { ...s, held: s.held + dt } : s));
        out = out.filter((s) => !(s.out && s.held >= FADE_MS));
        const room = (PHONE.matches ? 1 : MAX_SHOWN) - out.filter((s) => !s.out).length;
        const q = waiting.peek();
        if (room > 0 && q.length && now - lastIn >= GAP_MS) {
          const toast = takeToast(q);
          lastIn = now;
          out = [...out, { ...toast, held: 0, out: false }];
        }
        return out;
      });
    };
    const timer = setInterval(step, 100);
    step();
    return () => clearInterval(timer);
  }, [shown.length > 0, queue.length > 0, blocked, over]);
  if (blocked || !shown.length) return null;
  return (
    <div class="ach-toasts">
      {shown.map((s) => (
        <button key={s.id} class={"ach-toast" + (s.out ? " out" : "")} onPointerEnter={() => setOver(s.id)} onPointerLeave={() => setOver(null)}
          onClick={() => { s.open?.(); setShown((l) => l.filter((x) => x.id !== s.id)); setOver(null); }}>
          {s.medal ? <Medal metal={s.medal.metal} of={s.medal.of} /> : <span class="ach-mark">{s.kind === "hint" ? <Icon.help /> : s.kind === "goal" ? <Icon.star /> : <Icon.medal />}</span>}
          <span class="ach-words">
            <b>{s.title}</b>
            {s.line && <span class="muted">{s.line}</span>}
          </span>
        </button>
      ))}
    </div>
  );
}
