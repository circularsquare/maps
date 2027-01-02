// Top bar: city (or the world, zoomed far out), the mode split (the goal number: the bar and the
// train share), cash, the time and date on one line (T-1853), speed and pause. The clock is its own
// component so a game minute re-renders only it. The sky and demand band are `MapSky`, on the map.

import type { ComponentChildren } from "preact";
import { clock, DEMAND_CAP, REAL4_SPEED, REAL_SPEED, SLIDER_STOPS, SPEEDS } from "../game/clock";
import { activeCity, cityById, viewedZone } from "../game/cities";
import { cityDemandViews, demandAskTurn, demandView, modeRides, modeSplit, viewRecomputing, viewUpdating } from "../game/demand";
import { RIDES_PER_PERSON, smallPct, WORLD_PEOPLE, WORLD_RIDES, worldTotals, worldView } from "../game/worldTotals";
import { citiesTransit, zoneTransit, type TransitShares } from "../game/transitModes";
import { clockTime, dayOf, exact, money, moneyCash, usingUsd, withFullSymbol } from "../game/format";
import { AVERAGE_DAY, awayNear, dateName, dateOf, dateRange, MONTH_LONG, rushRun, weekdayOf, whenAway, yearOf } from "../game/days";
import { PERIODS, periodAt } from "../game/periods";
import { SkyBanner } from "./SkyBanner";
import { StatusTag } from "./StatusTag";
import { BusyTag } from "./BusyTag";
import { diagramShown } from "../diagram/view";
import { ViewedLike } from "./Community";
import { calculateViewTrips } from "../game/community";
import { lighter } from "../game/lighter";
import { tripsOff } from "../game/loading";
import { useMySettings } from "../game/oomRetry";
import { countryName, groupHolidays, holidaysNear, loadHolidays, rushNear, runToday, superDays, supersNear, type HolidaySpan, type RushSpan } from "../game/holidays";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { display, ownCopyNote, setDisplay, shownDay, shownDayOn } from "../game/ui";
import { workerText } from "../game/loadText";
import { splitTable, splitTip } from "../game/splitTip";
import { lengthsOf, wantLengths } from "../game/zoneLengths";
import { t, tList, tNumber, tSpaced } from "../i18n";
import { tipKeys } from "./tip";
import { tPlace } from "../i18n/places";
import { say, world } from "../game/world";
import { liveMoney, moneyState } from "../game/money";
import { cashShown } from "../game/pending";
import { pointsShort, pointsShown } from "../game/points";
import { Icon, TransitSegs } from "./widgets";
import { gameStamp, manageSaveSlot, saveSlotsState } from "../workers/clockClient";
import { START_CASH } from "../workers/saveFile";
import { CACHE_VERSION } from "../workers/demandCache";
import { savesOpen } from "./SavesPanel";
import { BETA_BUILD } from "../game/trackBuild";

const hourTime = (h: number) => clockTime(Math.round(h * 60) % 1440);
const WEEKDAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];   // i18n-ignore

/** The demand band's hover (T-902, Anita; T-1242): "Low demand until 06:00", the end being where
 * the level next changes. */
function periodTip(minute: number): string {
  let p = PERIODS[periodAt(minute * 60)];
  const level = p.demand;
  for (let k = 0; k < PERIODS.length; k++) {
    const next = PERIODS.find((q) => q.from === p.to % 24)!;
    if (next.demand !== level) break;
    p = next;
  }
  return t("topBar.demandUntil", { level, time: hourTime(p.to) });
}

/** "Today: x", "Tomorrow: x", or with the hour it starts where its country keeps another local time. */
function dayLine(t0: number, now: number, today: number, what: string): string {
  if (t0 <= now) return t("topBar.today", { what });
  const tomorrow = Math.floor(t0 / 86400) !== today;
  return t0 % 86400 === 0 ? t(tomorrow ? "topBar.tomorrow" : "topBar.today", { what }) : t(tomorrow ? "topBar.tomorrowFrom" : "topBar.todayFrom", { time: clockTime(t0 / 60), what });
}

/** T-862: one line per holiday on the sky, "Today: Thanksgiving Day, United States", "Tomorrow: …",
 * or with the hour it starts where its country keeps another local time. T-1098: one line for a
 * holiday several countries keep that date, "Labor Day, Belgium, China and 4 others", or every
 * country named (`full`, the sky's hover). */
function holidayLines(minute: number, list: HolidaySpan[], full: boolean): { text: string; today: boolean }[] {
  const now = minute * 60, today = Math.floor(now / 86400);
  return groupHolidays(list.filter((h) => h.t1 > now && h.t0 < now + 12 * 3600)).map((h) => {
    const names = h.countries.map(countryName);
    const where = full || names.length <= 3 ? names : [...names.slice(0, 2), t("topBar.others", { count: names.length - 2 })];
    const at = t("topBar.holidayAt", { name: h.name, places: tList(where) });
    // the lines that say plain "Today:" (the clock's hover lists these)
    const isToday = h.t0 <= now || (Math.floor(h.t0 / 86400) === today && h.t0 % 86400 === 0);
    return { text: dayLine(h.t0, now, today, at), today: isToday };
  });
}

/** T-264, T-1697: one line per superholiday day on the sky that no holiday line names, with the dates
 * of its part: "Tomorrow: Golden Week, Apr 29-30, China", "Today: Golden Week, May 1-5, China".
 * Several countries on one date share a line, as `holidayLines`. */
function rushLines(minute: number, list: RushSpan[], hols: HolidaySpan[], full: boolean): string[] {
  const now = minute * 60, today = Math.floor(now / 86400);
  const by = new Map<string, { r: RushSpan; countries: string[] }>();
  for (const r of list) {
    if (r.t1 <= now || r.t0 >= now + 12 * 3600) continue;
    if (r.part === 2 && hols.some((h) => h.country === r.country && h.day === r.day)) continue;
    const key = `${r.day} ${r.part} ${r.name}`, e = by.get(key);
    if (e) { if (!e.countries.includes(r.country)) e.countries.push(r.country); } else by.set(key, { r, countries: [r.country] });
  }
  return [...by.values()].map(({ r, countries }) => {
    const names = countries.map(countryName).sort();
    const where = full || names.length <= 3 ? names : [...names.slice(0, 2), t("topBar.others", { count: names.length - 2 })];
    return dayLine(r.t0, now, today, t("topBar.rushAt", { name: r.name, dates: r.dates, places: tList(where) }));
  });
}

/** the Day choices that name a day of the week (topBar.dayOn words them) */
const DAY_KINDS = new Set(["average", "weekday", "saturday", "sunday"]);
const dayOn = (key: string) => t("topBar.dayOn", { day: DAY_KINDS.has(key) ? key : "average" });
/** the Day choice before the calendar icon set it to a day away, to go back to */
let dayBefore = "average";

/** How many days ahead of a superholiday's going-out day the pink dot is a button (T-1476). */
const CAL_AHEAD = 2;

/** T-264, T-1476, T-1373, T-1865: the pink dot by the date. It shows while a holiday is today (`today`),
 * and is a button while a superholiday where the player has built is under way or goes out within
 * `CAL_AHEAD` days (the calendar icon it replaced). Its hover has each run's days within 21 days, and a
 * click shows demand on its next going-out day (the Day choice's own option; once those are past, a
 * coming-back day, then a day away) or back to the day shown before. The dot is yellow until a run
 * is under way (T-1888), then pink. */
function HolidayDot({ today }: { today: boolean }) {
  const runs = supersNear.value;
  void superDays.value; // a day turning, for `runToday` below
  const away = awayNear.value, rush = rushRun.value;
  const d = display.value;
  if (!runs.some((r) => r.out - runToday(r) <= CAL_AHEAD)) return today ? <i class="holiday-dot" /> : null;
  // the day a click shows: the first run's next rush day still to come
  const first = runs.find((r) => runToday(r) < r.end);
  const nowDay = first ? runToday(first) : 0;
  const target: { key: "out" | "back" | "away"; what: string } | null = !first ? null
    : rush && first.out < first.away && nowDay < first.away ? { key: "out", what: t("topBar.goingOut", { dates: dateRange(first.out, first.away) }) }
    : rush && first.back < first.end ? { key: "back", what: t("topBar.comingBack", { dates: dateRange(first.back, first.end) }) }
    : away ? { key: "away", what: t("topBar.dayOf", { what: whenAway.value ?? away }) } : null;
  const showing = (d.dayShown === "out" || d.dayShown === "back") ? rush !== null : d.dayShown === "away" && away !== null;
  const lines: string[] = [];
  for (const r of runs) {
    const n = r.out - runToday(r);
    if (lines.length) lines.push("");
    const dates = r.back > r.away ? dateRange(r.away, r.back) : dateRange(r.out, r.end);
    lines.push(t("topBar.runLine", { name: r.name, dates, country: countryName(r.country), timing: n > 1 ? t("topBar.inDays", { count: n }) : n === 1 ? t("topBar.timingTomorrow") : t("topBar.timingNow") }));
  }
  if (target || showing) lines.push("", showing ? t("topBar.showAgain", { day: dayOn(dayBefore) }) : t("topBar.showOn", { what: target!.what }));
  const click = () => {
    if (showing) setDisplay("dayShown", (DAY_KINDS.has(dayBefore) ? dayBefore : "average") as typeof d.dayShown);
    else if (target) { dayBefore = d.dayShown; setDisplay("dayShown", target.key); }
  };
  // yellow until a run is under way (every hover line says "in N days" or "tomorrow"), pink after
  const coming = !today && runs.every((r) => r.out > runToday(r));
  return <button class={"holiday-dot btn-dot" + (coming ? " coming" : "") + (showing ? " on" : "")} data-tip={lines.join("\n")} aria-label={t("topBar.longHolidays")} onClick={click} />;
}

/** T-3635: an element whose text the game sets itself on each render, with no Preact text node inside.
 * A page translator or extension that wraps or replaces text nodes then can't freeze the text, and
 * can't leave Preact a text node it must insert beside: that insert threw mid-diff, and each throw
 * left a stale copy of the clock in the bar. */
function useOwnText<E extends HTMLElement>(text: string) {
  const ref = useRef<E>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && el.textContent !== text) el.textContent = text;
  });
  return ref;
}

/** T-861, T-1853: the time and date on one line. */
function Clock() {
  // T-309: the local time and day where the player is looking
  const minute = clock.local.value;
  // T-172: a loaded game's clock waits for its first demand estimate; building does not
  const held = clock.held.value;
  const day = dayOf(minute), { month, date } = dateOf(day);
  useEffect(loadHolidays, []);
  const near = holidaysNear.value;
  const todayHols = holidayLines(minute, near, false).filter((l) => l.today).map((l) => l.text);
  const dateTip = t("topBar.dateTip", { weekday: t("topBar.weekday", { day: WEEKDAY_KEYS[weekdayOf(day)] }), month: MONTH_LONG[month], date, year: yearOf(day), day });
  const time = useOwnText<HTMLElement>(clockTime(minute)), dateText = useOwnText<HTMLSpanElement>(dateName(day));
  // T-3635: any throw in this diff makes Preact mount a fresh clock and leave the old one in the bar;
  // whatever the cause, a stale copy lasts one render at most
  const box = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const me = box.current, bar = me?.parentElement;
    if (!bar) return;
    for (const c of bar.querySelectorAll(":scope > .clock")) if (c !== me) c.remove();
  });
  // T-3635: the dot (none, an <i> or a <button>) has a slot of its own, so it is only ever inserted
  // into an empty element, never before a node something else may have moved
  return (
    <div class="clock" ref={box}>
      <div class="clock-text" data-tip={held ? t("topBar.clockHeld") : [dateTip, ...todayHols].join("\n")}>
        <b class={"time lg" + (held ? " held" : "")} ref={time} />
        <span class="date"><span class="dot-slot"><HolidayDot today={todayHols.length > 0} /></span><span ref={dateText} /></span>
      </div>
    </div>
  );
}

/** T-1868: the day and night picture with its demand band, at the map's top right under the bar (it was
 * in the bar). Its hover lists the holidays in view; the band's gives the demand level. Mounted in the
 * map's container by main.ts. T-2202: under it, on a narrow map, the status tags (shown beside the demand
 * buttons otherwise, style.css). */
export function MapSky() {
  const minute = clock.local.value;
  const near = holidaysNear.value, rush = rushNear.value;
  const hols = [...holidayLines(minute, near, true).map((l) => l.text), ...rushLines(minute, rush, near, true)];
  return <div class="map-sky">
    <SkyBanner skyTip={hols.length ? hols.join("\n") : undefined} bandTip={periodTip(minute)} />
    <ViewedLike />
    {!diagramShown.value && <div class="sky-status"><StatusTag /><BusyTag /></div>}
  </div>;
}

/** T-284: its own component, re-rendered as fares land (several times a wall second while the clock
 * runs) without the rest of the top bar. */
function Cash() {
  const live = liveMoney.value, m = moneyState.value;
  const today = live.today;
  const tip = today ? t("topBar.cashTip", { fares: withFullSymbol(money(today.fares * 1e6)), running: withFullSymbol(money(-today.running * 1e6)), upkeep: withFullSymbol(money(-(today.upkeep ?? 0) * 1e6)) }) : undefined;
  // T-728: a sandbox shows no cash; the hover has the money since the start
  if (m?.mode === "sandbox") return <div class="cash sandbox" data-tip={[t("topBar.infiniteMoney"), t("topBar.sinceDay1", { amount: money((live.cash - START_CASH) * 1e6) }), ...(tip ? [tip] : []), t("moneyTab.scaleTip")].join("\n")}>{t("topBar.sandbox")}</div>;
  // T-1865: after the split, in a box of fixed width (style.css .cash), so nothing beside it moves
  // T-4145: less what edits not yet in the money cost
  const shown = m ? moneyCash(cashShown(live.cash) * 1e6) : "";
  return <div class={"cash num" + (usingUsd() ? "" : " cash-wide") + (shown.startsWith("−") ? " money-neg" : "")} data-tip={m ? [...(tip ? [tip] : []), t("moneyTab.scaleTip")].join("\n") : undefined}>{shown}</div>;
}

/** The city's name, the whole of it and its points (T-684, T-3465: its forecast weekday's) on hover. */
function CityName({ id, name, tip }: { id: string | null; name: string; tip?: string }) {
  const score = id ? pointsShown.value?.get(id) : undefined;
  const lines = [name];
  if (id && score) lines.push(t("topBar.pointsPast", { count: exact(score) }));
  return <div class="city" data-tip={tip ?? (id ? lines.join("\n") : undefined)}>{name}</div>;
}

/** A speed in times normal speed: "real" and "4real" for the two slowest (T-3327), else "16x". */
const times = (x: number) =>
  Math.abs(x - REAL_SPEED) < 1e-9 ? t("topBar.speedReal") : Math.abs(x - REAL4_SPEED) < 1e-9 ? t("topBar.speedReal4") : `${x}x`;

/** T-1664: click the speed figure for a slider of speeds, real to 100x (the third button always
 * shows its speed as text); T-1665: while demand updates the clock is held at DEMAND_CAP, the chosen speed dimmed. */
function Speed() {
  const running = clock.running.value;
  const capped = clock.capped.value;
  const loadHeld = clock.held.value;
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: Event) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("pointerdown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const chosen = clock.chosenRate.value / SPEEDS[0];
  const held = capped && chosen > DEMAND_CAP;
    const stop = Math.max(0, SLIDER_STOPS.findIndex((s) => s >= chosen - 1e-9));
  const slider = open && (
    <div class="slider speed-pop">
      <input type="range" min={0} max={SLIDER_STOPS.length - 1} step={1} value={stop} aria-label={t("topBar.clockSpeed")}
        onInput={(e) => clock.setMultiple(SLIDER_STOPS[Number((e.target as HTMLInputElement).value)])} />
      <span class="num">{times(chosen)}</span>
    </div>
  );
  if (display.value.legacyTime) {
    // T-3765: the buttons from before T-3653; the third shows its speed and opens the slider on a double click
    const speed = clock.speed.value;
    const custom = clock.custom.value;
    const heldTip = (title: string) => (held ? t("topBar.speedCapped", { speed: times(chosen), cap: times(DEMAND_CAP) }) : title);
    const btn = (i: number, icon: ComponentChildren, title: string, extra: Record<string, unknown> = {}) => {
      const on = running && (custom !== null ? 2 : speed) === i;
      return (
        <button class={"btn icon" + (on ? " on" : "") + (loadHeld || (on && held) ? " held" : "") + (i === 2 ? " rate legacy" : "")} data-tip={loadHeld ? t("topBar.clockHeld") : on ? heldTip(title) : title} aria-label={title} onClick={() => (i === 2 && custom !== null ? clock.setMultiple(custom) : clock.setSpeed(i))} {...extra}>
          {i === 2 ? times(custom ?? SPEEDS[2] / SPEEDS[0]) : icon}
        </button>
      );
    };
    return (
      <div class="group speed" ref={box}>
        <button class={"btn icon" + (!running ? " on" : "") + (loadHeld ? " held" : "")} data-tip={loadHeld ? t("topBar.clockHeld") : tipKeys(t("topBar.pauseTip"))} aria-label={t("topBar.pause")} onClick={() => clock.setRunning(!running)}>
          <Icon.pause />
        </button>
        {btn(0, <Icon.play1 />, t("topBar.normalSpeed"), { "data-guide": "play" })}
        {btn(1, <Icon.play2 />, t("topBar.speed", { speed: times(SPEEDS[1] / SPEEDS[0]) }))}
        {btn(2, null, t("topBar.speedPickLegacy", { speed: times(custom ?? SPEEDS[2] / SPEEDS[0]) }), { onDblClick: () => setOpen((o) => !o) })}
        {slider}
      </div>
    );
  }
  return (
    <div class="group speed" ref={box}>
      <button class={"btn icon" + (!running ? " on" : "") + (loadHeld ? " held" : "")} data-guide="play" data-tip={loadHeld ? t("topBar.clockHeld") : tipKeys(t("topBar.pauseTip"))} aria-label={t("topBar.pause")} onClick={() => clock.setRunning(!running)}>
        <Icon.pause />
      </button>
      <button class={"btn icon" + (loadHeld ? " held" : "")} data-tip={loadHeld ? t("topBar.clockHeld") : tipKeys(t("topBar.slower"))} aria-label={t("topBar.slower")} disabled={stop <= 0} onClick={() => clock.stepSpeed(-1)}>
        <Icon.slower />
      </button>
      <button class={"btn icon rate" + (loadHeld || held ? " held" : "")} data-tip={loadHeld ? t("topBar.clockHeld") : held ? t("topBar.speedCapped", { speed: times(chosen), cap: times(DEMAND_CAP) }) : t("topBar.speedPick", { speed: times(chosen) })} aria-label={t("topBar.speedPick", { speed: times(chosen) })} onClick={(e) => { if (e.detail < 2) setOpen((o) => !o); }}>
        {times(chosen)}
      </button>
      <button class={"btn icon" + (loadHeld ? " held" : "")} data-tip={loadHeld ? t("topBar.clockHeld") : tipKeys(t("topBar.faster"))} aria-label={t("topBar.faster")} disabled={stop >= SLIDER_STOPS.length - 1} onClick={() => clock.stepSpeed(1)}>
        <Icon.play2 />
      </button>
      {slider}
    </div>
  );
}

/** The world's bar hover: the train trips/day in the cities (T-1440), the share of the world's
 * fixed trips a day and how that is reached (T-1301), then the cities' own split. */
function worldShareTip(tot: ReturnType<typeof worldTotals>, day: string, note: string, shares: TransitShares | null): string {
  const big = (n: number) => tNumber(n, { notation: "compact", compactDisplay: "long" });
  const world = t("topBar.worldTrips", { rides: big(WORLD_RIDES), people: big(WORLD_PEOPLE), each: tNumber(RIDES_PER_PERSON) });
  if (!tot.split || !tot.rides) return t("topBar.trainShare", { world, note });
  const cities = t("topBar.cities", { count: tot.cities });
  return [
    t("topBar.tripsInCities", { count: exact(tot.rides.train), cities, note }),
    t("topBar.trainsCarry", { share: smallPct(tot.split.train), world }),
    splitTip(joinWhere(t("topBar.inCitiesWithStations", { cities }), day), tot.citySplit, tot.rides, "", shares),
  ].join("\n");
}

/** The phrase after "Trips per day" in the split's hovers, or empty. */
const joinWhere = (place: string, day: string) => tSpaced(place && day ? t("topBar.placeDay", { place, day }) : place || day);

function OwnCopyNotice() {
  const why = ownCopyNote.value;
  if (!why.length) return null;
  return <div class="save-notice" role="status">
    {why.map((text) => <span key={text}>{workerText(text)}</span>)}
    <button class="btn icon" aria-label={t("modal.close")} onClick={() => { ownCopyNote.value = []; }}><Icon.cross /></button>
  </div>;
}

function SaveNotice() {
  const state = saveSlotsState.value, light = tripsOff.value, { step, cores } = lighter();
  let text: string, action: ComponentChildren;
  if (state.viewing) {
    text = t(light ? "topBar.viewingNoTrips" : "topBar.viewing", { name: state.viewing.name });
    action = <button class="btn" onClick={() => manageSaveSlot("save")}>{t("topBar.viewSave")}</button>;
  } else if (state.writable) {
    if (!light && !step) return null;
    text = t(light ? (step === 3 ? "topBar.stepTrips" : "topBar.noTrips") : step === 2 ? "topBar.stepIntercity" : cores ? "topBar.stepCores" : "topBar.stepMap");
    action = step > 0 && <button class="btn" onClick={useMySettings}>{t("topBar.mySettings")}</button>;
  } else {
    text = state.reason ?? t("topBar.autosaveOff");
    action = <button class="btn" onClick={() => { savesOpen.value = true; }}>{t("topBar.saves")}</button>;
  }
  return <SaveBanner key={gameStamp.value + ":" + text} text={text} calculate={light && !!(state.viewing || state.writable)}>{action}</SaveBanner>;
}

function SaveBanner({ text, calculate, children }: { text: string; calculate: boolean; children: ComponentChildren }) {
  const [going, setGoing] = useState(false);
  const [closed, setClosed] = useState(false);
  if (closed) return null;
  return <div class="save-notice" role="status">
    <span>{text}</span>
    {calculate && <button class="btn save-notice-trips" disabled={going} onClick={() => {
      setGoing(true);
      void calculateViewTrips().then((why) => { if (why) { say(why, true); setGoing(false); } });
    }}>{t("topBar.calculateTrips")}</button>}
    {children}
    <button class="btn icon" aria-label={t("modal.close")} onClick={() => setClosed(true)}><Icon.cross /></button>
  </div>;
}

export function TopBar() {
  // T-2365: the zone's km by mode for the split's hover, asked for while the pointer is on it
  const [over, setOver] = useState(false);
  const dv = demandView.value, zone = !worldView.value && viewedZone.value ? activeCity.value : null;
  useEffect(() => { if (over && zone) wantLengths(zone); }, [over, zone, dv?.version, dv?.round, shownDay.value, demandAskTurn.value]);
  const w = world.value;
  if (!w) return <header id="topbar" />;
  // T-1110: zoomed far out the bar names the world and sums every city, as the Cities tab's first row does
  const far = worldView.value;
  const total = far ? worldTotals() : null;
  const known = total ? total.split : modeSplit.value; // T-026: from the demand workers
  const s = known ?? { train: 0, walk: 0, drive: 0 };
  // T-318: no name over dead space (the focus stays on the last zone, which is not where the view is)
  const city = !far && viewedZone.value ? cityById(activeCity.value) : null;
  const cityName = city ? tPlace(city.id, city.name) : "";
  // T-172: no figures until the city has opened (the game is playable while it loads)
  // T-1440: zoomed out, the train trips/day in place of the world's share
  const pct = (v: number) => (!known ? "–" : far ? t("topBar.tripsPerDay", { count: pointsShort(total?.rides?.train ?? 0) }) : tNumber(v, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "%");
  // T-342: the shares are of rides (trip legs) a day; the train's count beside its share, all in the hover
  const rides = total ? total.rides : modeRides.value;
  const dayPhrase = shownDay.value === AVERAGE_DAY ? "" : shownDayOn.value;
  const where = joinWhere(far ? t("topBar.inWorld") : city ? t("topBar.inCity", { name: cityName }) : "", dayPhrase);
  // T-1223: the zone in view shown rough while it is worked out in detail
  // T-1851: one note for every case where the trips are being recomputed
  const note = demandView.value && (viewRecomputing.value || demandView.value.version === CACHE_VERSION) ? tSpaced(t("topBar.recomputing")) : "";
  const worldTip = total ? t("topBar.worldTip", { cities: total.cities, stations: total.stations }) : undefined;
  // T-3695: the transit share by kind of line, with the setting on
  const views = cityDemandViews.value;
  const shares = !known ? null : total ? citiesTransit(total.ids, views) : city ? zoneTransit(views.get(city.id), city.id) : null;
  return (
    // T-3635: a page translator leaves the bar alone (numbers, a clock and a place name, all shown in the
    // game's language already); text it replaces would stop updating
    <><header id="topbar" translate={false}>
      {/* T-1108: the name takes what it needs up to a cap, on two lines at most, the whole name on hover */}
      {far ? <CityName id={null} name={t("topBar.world")} tip={worldTip} /> : <CityName id={city?.id ?? null} name={cityName} />}
      {BETA_BUILD && <span class="beta-badge beta-top" data-tip={t("beta.topTip")}>{t("beta.badge")}</span>}
      <div class="split">
        <div data-tip={total ? worldShareTip(total, dayPhrase, note, shares) : splitTable(where, known, rides, city ? lengthsOf(city.id) : null, note, shares)} class={"split-row" + (viewUpdating.value ? " updating" : "")}
          onPointerEnter={() => setOver(true)} onPointerLeave={() => setOver(false)}>
          <span class="bar-box">
            <span class="bar">
              <TransitSegs train={s.train} shares={shares} />
              <i class="seg seg-walk" style={{ width: s.walk + "%" }} />
              <i class="seg seg-drive" style={{ width: s.drive + "%" }} />
              <i class="seg seg-none" style={{ width: (s.none ?? 0) + "%" }} />
            </span>
          </span>
          <b class={"lg pct" + (far ? " trips" : "")}>{pct(s.train)}</b>
        </div>
      </div>
      <Cash />
      <i class="bar-rule" />
      <Clock />
      <Speed />
    </header><OwnCopyNotice /><SaveNotice /></>
  );
}
