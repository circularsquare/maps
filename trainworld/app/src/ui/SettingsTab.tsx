// Settings (SPEC 8): the display settings and the theme, remembered per browser. The saves are in
// their own panel (ui/SavesPanel.tsx).

import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { signal } from "@preact/signals";
import { LINE_SCALE_MAX, LINE_SCALE_MIN } from "../map/strokeWidth";
import { budgetGB, budgetKind, gbText, liveGB } from "../game/memoryEstimate";
import { CURRENCIES, CURRENCY, isCurrency } from "../game/currency";
import { exact } from "../game/format";
import { awayNear, rushRun, whenAway, whenBack, whenOut } from "../game/days";
import { lighter } from "../game/lighter";
import { ownSettings } from "../game/oomRetry";
import { ask, display, displayInput, marketChanged, previewDisplay, setDisplay, shade, SHADE_NAMES, theme, THEMES, UI_SCALES, uiScale, type RealNetworkShown, type Shade, type PlaceLineOrder, STATION_NAME_SOURCES, type StationNameSource, type StationNameLang, type Theme, type TrackLevels } from "../game/ui";
import { moneyState } from "../game/money";
import type { BubbleScheme } from "../game/palette";
import { DETAIL_RANGE } from "../map/demandOverlay";
import { TILE_CACHE_MAX, TILE_CACHE_MIN, TILE_CACHE_STEP, tileCacheSize } from "../map/tileCache";
import { canReloadIntoGame, makeSandbox, reloadIntoGame, saveGuide, saveSlotsState } from "../workers/clockClient";
import { saveAndReturn } from "./saveRun";
import { BETA_BUILD } from "../game/trackBuild";
import { coresAuto, coresCapped, coresChanged, coresEstimate, coresMax, coresPicked } from "../workers/demandClient";
import { mobileDevice } from "../workers/deviceMemory";
import { Check, Icon, LevelToggles, ModeToggles, Segmented, ShapePicker, Stepper, tickIf } from "./widgets";
import { hiddenLevels, hiddenModes, hideBlueprints, hideBlueprintsView, showAllShown, toggleLevel, toggleMode } from "../game/lineVisibility";
import { modeShown,SHAPE_MODES } from "../game/modes";
import { Credits } from "./Credits";
import { helpOpen } from "./HelpPanel";
import { HELP_KEY } from "./toolKeys";
import { accountState } from "../game/account";
import { AccountButton, AccountSection, loginText } from "./AccountPanel";
import { CommunityButton } from "./Community";
import { PurposeSelect } from "./DemandSelector";
import { FeedbackButton } from "./FeedbackPanel";
import { t, tDuration, tNumber, type MessageKey } from "../i18n";
import { tipKeys } from "./tip";
import { LanguageSelect } from "./LanguageSelect";
import { SideRow } from "./SideSwitch";
import { SettingsSearch } from "./SettingsSearch";
import { SettingsSection } from "./SettingsSection";
import { bindNewStations, setBindNew } from "../game/stationBinding";
import { edit, world } from "../game/world";
import { redrawLegacyStations } from "./ToolNotes";

const THEME_NAME: Record<Theme, MessageKey> = { pink: "settingsTab.pink", blue: "settingsTab.blue", green: "settingsTab.green" };
const SHADE_NAME: Record<Shade, MessageKey> = { light: "settingsTab.light", dark: "settingsTab.dark" };
type DayShown = "average" | "weekday" | "saturday" | "sunday" | "away" | "out" | "back";
const SCHEME_OPTIONS: [BubbleScheme, MessageKey][] = [["mode", "settingsTab.scheme3"], ["ramp", "settingsTab.scheme2"], ["purpose", "settingsTab.schemePurpose"], ["colorblind", "settingsTab.schemeColorblind"]];
const DAY_OPTIONS: [DayShown, MessageKey][] = [["average", "settingsTab.average"], ["weekday", "settingsTab.weekday"], ["saturday", "settingsTab.sat"], ["sunday", "settingsTab.sun"]];
type Projection = "flat" | "globe";
type Ground = "map" | "satellite";
type Units = "metric" | "us";
const GROUND_OPTIONS: [Ground, MessageKey][] = [["map", "settingsTab.mapDrawn"], ["satellite", "settingsTab.satellite"]];
const REAL_OPTIONS: [RealNetworkShown, MessageKey][] = [["none", "settingsTab.realNone"], ["passenger", "settingsTab.realPassenger"], ["all", "settingsTab.realAll"]];
const PROJECTION_OPTIONS: [Projection, MessageKey][] = [["flat", "settingsTab.flat"], ["globe", "settingsTab.globe"]];
const UNIT_OPTIONS: [Units, MessageKey][] = [["metric", "settingsTab.metric"], ["us", "settingsTab.usUnits"]];
const LEVEL_OPTIONS: [TrackLevels, MessageKey][] = [["three", "settingsTab.levelsThree"], ["five", "settingsTab.levelsFive"], ["any", "settingsTab.levelsAny"]];
const STATION_NAME_LANG_OPTIONS: [StationNameLang, MessageKey][] = [["auto", "settingsTab.stationNameAuto"], ["english", "settingsTab.stationNameEnglish"], ["local", "settingsTab.stationNameLocal"]];
const LINE_ORDER_OPTIONS: [PlaceLineOrder, MessageKey][] = [["default", "settingsTab.lineOrderDefault"], ["name", "settingsTab.lineOrderName"], ["bullet", "settingsTab.lineOrderBullet"], ["mode", "settingsTab.lineOrderMode"], ["riders", "settingsTab.lineOrderRiders"]];
/** Options worded in the current language, at render. */
const worded = <T,>(opts: [T, MessageKey][]): [T, string][] => opts.map(([v, k]) => [v, t(k)]);
const percent = (v: number) => tNumber(v, { style: "percent", maximumFractionDigits: 0 });

export function SettingsTab() {
  const d = display.value;
  const list = useRef<HTMLDivElement>(null);
  // T-264, T-1373: a superholiday's days while one is within 21 days, each an icon named on hover
  const away = awayNear.value, rush = rushRun.value;
  // on a row of their own under the four, which leave no room beside them in the dock
  const days: [DayShown, ComponentChildren][] = [];
  const wOut = whenOut.value, wAway = whenAway.value, wBack = whenBack.value;
  if (rush && wOut) days.push(["out", <span class="day-away" data-tip={t("settingsTab.dayOf", { holiday: wOut })} aria-label={wOut}><Icon.goOut /></span>]);
  if (away && wAway) days.push(["away", <span class="day-away" data-tip={t("settingsTab.dayOf", { holiday: wAway })} aria-label={wAway}><Icon.calendar /></span>]);
  if (rush && wBack) days.push(["back", <span class="day-away" data-tip={t("settingsTab.dayOf", { holiday: wBack })} aria-label={wBack}><Icon.goBack /></span>]);
  const anyHidden = !!(hiddenLevels.value.size || hiddenModes.value.size);
  return (
    <>
      <SettingsSearch list={list} />
      <div class="settings-list" ref={list}>
      <div class="settings-top">
        <button class={"btn icon help-open" + (helpOpen.value ? " on" : "")} data-tip={mobileDevice() ? t("help.name") : tipKeys(t("dock.tabTip", { name: t("help.name"), key: HELP_KEY }))} aria-label={t("help.name")} aria-pressed={helpOpen.value} onClick={() => (helpOpen.value = !helpOpen.peek())}>
          <Icon.question />
        </button>
        <CommunityButton settings />
        <AccountButton kind="settings" />
        {accountState.value === "on" && <span class="login-text muted">{loginText()}</span>}
      </div>
      <SettingsSection title="settingsTab.bubbles">
        {/* the day every demand figure is for, not only the bubbles' (T-2345) */}
        <div class="slider" data-tip={t("settingsTab.dayTip")}>
          <span>{t("settingsTab.day")}</span>
          <Segmented<DayShown> quiet options={worded(DAY_OPTIONS)} value={days.some(([k]) => k === d.dayShown) ? d.dayShown : DAY_OPTIONS.some(([k]) => k === d.dayShown) ? d.dayShown : "average"} onChange={(v) => setDisplay("dayShown", v)} />
        </div>
        {days.length > 0 && (
          <div class="slider day-super" data-search-follow>
            <span />
            <Segmented<DayShown> quiet options={days} value={d.dayShown} onChange={(v) => setDisplay("dayShown", v)} />
          </div>
        )}
        <div class="slider">
          <span>{t("settingsTab.purpose")}</span>
          <PurposeSelect />
        </div>
        <Slider wide label={t("settingsTab.bubbleSize")} min={0.25} max={2} step={0.05} value={d.bubbleSize} percent set={(v) => previewDisplay("bubbleSize", v)} />
        <Slider wide label={t("settingsTab.opacity")} min={0.2} max={1} step={0.05} value={d.bubbleOpacity} percent set={(v) => previewDisplay("bubbleOpacity", v)} />
        {/* finer bubbles are more and smaller ones, at the same area per trip */}
        <Slider wide label={t("settingsTab.detail")} min={DETAIL_RANGE.min} max={DETAIL_RANGE.max} step={1} value={d.bubbleDetail}
          tip={t("settingsTab.detailTip")} set={(v) => previewDisplay("bubbleDetail", v)} />
        {/* the bubbles' colours; bars and swatches by mode keep the mode colours */}
        <div class="slider">
          <span>{t("settingsTab.colors")}</span>
          <Segmented<BubbleScheme> quiet options={worded(SCHEME_OPTIONS)} value={d.bubbleColours} onChange={(v) => setDisplay("bubbleColours", v)} />
        </div>
        {d.bubbleColours === "ramp" && (
          <div class="pickers" data-search-follow>
            <label>
              <input type="color" value={d.rampFrom} {...displayInput((input) => previewDisplay("rampFrom", input.value))} />
              {t("settingsTab.ramp0")}
            </label>
            <label>
              <input type="color" value={d.rampTo} {...displayInput((input) => previewDisplay("rampTo", input.value))} />
              {t("settingsTab.ramp100")}
            </label>
          </div>
        )}
        {/* T-3695: the mode split bars' transit part by kind of line; the bubbles keep their three colours */}
        <div class="checks">
          <Check quiet checked={d.transitModes} onChange={(v) => setDisplay("transitModes", v)}>
            {t("settingsTab.transitModes")}
          </Check>
        </div>
        <Slider wide label={t("settingsTab.stationSize")} min={0.5} max={2} step={0.05} value={d.stationDotSize} percent set={(v) => previewDisplay("stationDotSize", v)} />
        <Slider wide label={t("settingsTab.stationCircleSize")} min={0.5} max={2} step={0.05} value={d.stationCircleSize} percent set={(v) => previewDisplay("stationCircleSize", v)} />
      </SettingsSection>
      <SettingsSection title="settingsTab.show">
        <div class="checks">
          <Check quiet checked={d.drawings} onChange={(v) => setDisplay("drawings", v)}>
            {t("draw.show")}
          </Check>
          <Check quiet checked={d.trains} onChange={(v) => setDisplay("trains", v)}>
            {t("settingsTab.trains")}
          </Check>
          <Check quiet checked={d.stations} onChange={(v) => setDisplay("stations", v)}>
            {t("settingsTab.stations")}
          </Check>
          <Check quiet checked={d.stationNames}onChange={(v) => setDisplay("stationNames", v)}>
            {t("settingsTab.stationNames")}
          </Check>
          <Check quiet checked={d.capacity} onChange={(v) => setDisplay("capacity", v)}>
            <span data-tip={t("settingsTab.capacityTip")}>{t("settingsTab.capacity")}</span>
          </Check>
          <Check quiet checked={d.fullMarks} onChange={(v) => setDisplay("fullMarks", v)}>
            <span data-tip={t("settingsTab.crowdedTip")}>{t("settingsTab.crowded")}</span>
          </Check>
          <Check quiet checked={d.flatMarks} onChange={(v) => setDisplay("flatMarks", v)} tip={t("settingsTab.trackIssuesTip")}>
            {t("settingsTab.flatMarks")}
          </Check>
          <Check quiet checked={d.rampMarks} onChange={(v) => setDisplay("rampMarks", v)}>
            {t("settingsTab.rampMarks")}
          </Check>
          <Check quiet checked={d.lineBands} onChange={(v) => setDisplay("lineBands", v)}>
            {t("settingsTab.lineBands")}
          </Check>
          <Check quiet checked={d.basemapLabels} onChange={(v) => setDisplay("basemapLabels", v)}>
            {t("settingsTab.mapLabels")}
          </Check>
          <Check quiet checked={d.hillshade} onChange={(v) => setDisplay("hillshade", v)}>
            <span data-tip={t("settingsTab.terrainTip")}>{t("settingsTab.terrain")}</span>
          </Check>
          <Check quiet checked={d.attractionsAndAirports} onChange={(v) => setDisplay("attractionsAndAirports", v)}>
            {t("settingsTab.attractionsAndAirports")}
          </Check>
          <Check quiet checked={d.faces} onChange={(v) => setDisplay("faces", v)}>
            {t("settingsTab.faces")}
          </Check>
        </div>
        {/* T-3420, T-4400, T-4406: every level and kind of line lit; a click hides its track, lines, stations and trains while the page is open */}
        <div class="level-show" data-search-alias="settingsSearch.aliasLevels">
          <LevelToggles hidden={hiddenLevels.value} onToggle={toggleLevel} />
          <div class="level-modes">
            <ModeToggles hidden={hiddenModes.value} onToggle={toggleMode} />
            {anyHidden && <button class="btn text mini" onClick={() => { showAllShown(); tickIf(true); }}>{t("settingsTab.showAll")}</button>}
          </div>
        </div>
        <div class="checks">
          <Check checked={!(saveSlotsState.value.viewing ? hideBlueprintsView : hideBlueprints).value} onChange={(v) => ((saveSlotsState.peek().viewing ? hideBlueprintsView : hideBlueprints).value = !v)}>
            {t("settingsTab.blueprints")}
          </Check>
        </div>
      </SettingsSection>
      <GameMode />
      <SettingsSection title="settingsTab.realNetwork">
        <Segmented<RealNetworkShown> quiet options={worded(REAL_OPTIONS)} value={d.realNetwork} onChange={(v) => setDisplay("realNetwork", v)}
          tips={(v) => (v === "all" ? t("settingsTab.realAllTip") : undefined)} />
        {/* T-3570: small rings on real stations, the name on hover; off by default */}
        <div class="checks">
          <Check quiet checked={d.realStations} onChange={(v) => setDisplay("realStations", v)}>
            {t("settingsTab.realStations")}
          </Check>
        </div>
      </SettingsSection>
      <Slider label={t("settingsTab.volume")} min={0} max={1} step={0.05} value={d.soundVolume} percent set={(v) => previewDisplay("soundVolume", v)} />
      <SettingsSection title="settingsTab.map">
        <div class="stack">
          <Segmented<Projection> quiet options={worded(PROJECTION_OPTIONS)} value={d.projection === "globe" ? "globe" : "flat"} onChange={(v) => setDisplay("projection", v)} />
          <Segmented<Ground> quiet options={worded(GROUND_OPTIONS)} value={d.satellite ? "satellite" : "map"} onChange={(v) => setDisplay("satellite", v === "satellite")}
            tips={(v) => (v === "satellite" ? t("settingsTab.satelliteTip") : undefined)} />
        </div>
        <Slider label={t("settingsTab.lineWidth")} min={LINE_SCALE_MIN} max={LINE_SCALE_MAX} step={0.05} value={d.lineWidth} percent set={(v) => previewDisplay("lineWidth", v)} />
        <Slider label={t("settingsTab.basemap")} min={0} max={1} step={0.05} value={d.basemapContrast} percent
          tip={t("settingsTab.basemapTip")} set={(v) => previewDisplay("basemapContrast", v)} />
        <div class="checks">
          <Check quiet checked={d.rotateMap} onChange={(v) => setDisplay("rotateMap", v)}>
            {t("settingsTab.rotate")}
          </Check>
          <Check quiet checked={d.zoomButtons} onChange={(v) => setDisplay("zoomButtons", v)}>
            {t("settingsTab.zoomButtons")}
          </Check>
        </div>
      </SettingsSection>
      <SettingsSection title="settingsTab.theme">
        <div class="stack">
          <Segmented options={SHADE_NAMES.map((s) => [s, t(SHADE_NAME[s])] as [Shade, string])} value={shade.value} onChange={(v) => (shade.value = v)} />
          <Segmented options={THEMES.map((th) => [th, t(THEME_NAME[th])] as [Theme, string])} value={theme.value} onChange={(v) => (theme.value = v)} />
          <div class="checks">
            <Check quiet checked={d.dayNightShading} onChange={(v) => setDisplay("dayNightShading", v)}>
              {t("settingsTab.dayNightShading")}
            </Check>
          </div>
        </div>
      </SettingsSection>
      <UiScale />
      <SettingsSection title="settingsTab.localization">
        <LanguageRow />
        <Segmented<Units> quiet options={worded(UNIT_OPTIONS)} value={d.usUnits ? "us" : "metric"} onChange={(v) => setDisplay("usUnits", v === "us")} />
        <CurrencyRow />
      </SettingsSection>
      <SettingsSection title="settingsTab.performance">
        <div class="checks">
          <Check quiet checked={d.runInBackground} onChange={(v) => setDisplay("runInBackground", v)}>
            {t("settingsTab.runInBackground")}
          </Check>
          <Check quiet checked={d.recalcWhilePaused} onChange={(v) => setDisplay("recalcWhilePaused", v)}>
            {t("settingsTab.recalcWhilePaused")}
          </Check>
          <IntercityCheck />
          <CoarseDemandCheck />
        </div>
        <TileCacheRow />
        <CoresRow />
        <MemoryRow />
      </SettingsSection>
      <SettingsSection title="settingsTab.lineShapes">
        <div>
          <strong>{t("settingsTab.stationNameLang")}</strong>
          <NameSourceRow label={t("settingsTab.nameRail")} setting="railNameSource" />
          <NameSourceRow label={t("settingsTab.nameTram")} setting="tramNameSource" />
          <NameSourceRow label={t("settingsTab.nameBus")} setting="busNameSource" />
          <div class="slider" data-tip={t("settingsTab.stationNameLangTip")}>
            <span>{t("settingsTab.language")}</span>
            <Segmented<StationNameLang> quiet options={worded(STATION_NAME_LANG_OPTIONS)} value={d.stationNameLang} onChange={(v) => setDisplay("stationNameLang", v)} />
          </div>
          <div class="checks">
            <Check quiet checked={bindShown()} onChange={bindNew}>
              {t("settingsTab.bindNew")}
            </Check>
          </div>
        </div>
        <div>
          <strong>{t("settingsTab.bulletShapes")}</strong>
          <div class="shape-grid">
            {SHAPE_MODES.filter(({ mode }) => modeShown(mode)).map(({ mode, vehicle: m, name }) => (
              <div class="slider" key={mode}>
                <span>{t(name)}</span>
                <ShapePicker quiet value={d.modeShapes[m]} onChange={(s) => setDisplay("modeShapes", { ...display.peek().modeShapes, [m]: s })} />
              </div>
            ))}
          </div>
        </div>
        <LineOrderRow />
      </SettingsSection>
      <AccountSection />
      {/* outside any section, so each foot row is found by its own text (T-3681, T-7145) */}
      <div data-search-group>
        {BETA_BUILD && <div class="pane-foot">
          <button class="btn text" data-tip={t("beta.separateSavesTip")} onClick={saveAndReturn}>{t("beta.saveAndReturnTo04")}</button>
        </div>}
        {/* T-3630: the form itself is mounted on its own (startFeedbackUi), so the start menu and the failure screen open it too */}
        <FeedbackButton />
        <div class="donate">
          <a class="btn icon" href="https://ko-fi.com/anitamaps" target="_blank" rel="noopener" data-tip={t("settingsTab.donateTip")} aria-label={t("settingsTab.kofi")}><Icon.kofi /></a>
          <span class="muted" data-tip={t("settingsTab.donateTip")}>{t("settingsTab.donate")}</span>
        </div>
        <Credits />
      </div>
      </div>
    </>
  );
}

/** T-5382: tiles each map layer keeps once off screen (map/tileCache.ts), Auto (lit) for the device's own count. */
function TileCacheRow() {
  const picked = display.value.tileCache, auto = picked === null;
  const n = tileCacheSize(picked);
  return (
    <div class="slider">
      <span data-tip={t("settingsTab.tileCacheTip")}>{t("settingsTab.tileCache")}</span>
      <input type="range" min={TILE_CACHE_MIN} max={TILE_CACHE_MAX} step={TILE_CACHE_STEP} value={n} aria-label={t("settingsTab.tileCache")} {...rangeInput((v) => previewDisplay("tileCache", v))} />
      <span class="slider-pct">{tNumber(n)}</span>
      <button class={"btn text mini" + (auto ? " on" : "")} aria-pressed={auto} onClick={() => setDisplay("tileCache", auto ? n : null)}>{t("settingsTab.tileCacheAuto")}</button>
    </div>
  );
}

/** T-3329: the memory the game takes now against what it aims to stay under here; red from 85% of that. */
function MemoryRow() {
  const [used, setUsed] = useState(liveGB);
  useEffect(() => { const id = setInterval(() => setUsed(liveGB()), 2000); return () => clearInterval(id); }, []);
  if (used === null) return null;
  const budget = budgetGB(), kind = budgetKind();
  // T-3494: with no device figure from the browser the total is a guess, so only the game's own use shows
  const vars = { used: gbText(used), budget: gbText(budget) };
  return <div class="slider" data-tip={t(kind === "cap" ? "settingsTab.memoryTipCap" : kind === "known" ? "settingsTab.memoryTip" : "settingsTab.memoryTipUnknown")}>
    <span>{t("settingsTab.memory")}</span>
    <span class={"num" + (kind !== "unknown" && used > 0.85 * budget ? " memory-bad" : "")}>{t(kind === "cap" ? "settingsTab.memoryValueCap" : kind === "unknown" ? "settingsTab.memoryValueUnknown" : "settingsTab.memoryValue", vars)}</span>
  </div>;
}

function NameSourceRow({ label, setting }: { label: string; setting: "railNameSource" | "tramNameSource" | "busNameSource" }) {
  const names = {
    real: t("settingsTab.realStation"),
    street: t("settingsTab.crossStreet"),
    hood: t("search.placeKind", { kind: "neighborhood" }),
  };
  return <SelectRow<StationNameSource> label={label} value={display.value[setting]}
    options={STATION_NAME_SOURCES.map((k) => [k, names[k]])} set={(v) => setDisplay(setting, v)} />;
}

/** A labelled dropdown, a select as the purpose's. */
function SelectRow<T extends string>({ label, tip, value, options, set }: { label: string; tip?: string; value: T; options: readonly [T, string][]; set: (v: T) => void }) {
  const [mouse, setMouse] = useState(false);
  return (
    <div class="slider" data-tip={tip}>
      <span>{label}</span>
      <label class={"purpose-filter" + (mouse ? " mouse" : "")}>
        <select aria-label={label} value={value}
          onPointerDown={() => setMouse(true)} onKeyDown={() => setMouse(false)} onBlur={() => setMouse(false)}
          onChange={(e) => set((e.currentTarget as HTMLSelectElement).value as T)}>
          {options.map(([v, name]) => <option key={v} value={v}>{name}</option>)}
        </select>
      </label>
    </div>
  );
}

/** T-2798: the currency money is shown in; the game counts US$ whatever it says. */
function CurrencyRow() {
  const cur = isCurrency(display.value.currency) ? display.value.currency : "USD";
  const spec = CURRENCY[cur];
  return (
    <SelectRow label={t("settingsTab.currency")} value={cur} options={CURRENCIES.map((c) => [c, CURRENCY[c].label])} set={(v) => setDisplay("currency", v)}
      tip={cur === "USD" ? undefined : t("settingsTab.currencyTip", { rate: spec.rate >= 100 ? exact(spec.rate) : String(spec.rate), code: spec.label.split(" ")[0] })} />
  );
}

const LineOrderRow = () => (
  <SelectRow<PlaceLineOrder> label={t("settingsTab.lineOrder")} tip={t("settingsTab.lineOrderTip")} value={display.value.placeLineOrder}
    options={worded(LINE_ORDER_OPTIONS)} set={(v) => setDisplay("placeLineOrder", v)} />
);

/** T-2636: the language picker, first from the browser. */
const LanguageRow = () => <LanguageSelect class="slider" />;

function rangeInput(set: (v: number) => void) {
  return displayInput((input) => set(input.valueAsNumber));
}

/** A labelled range input. `wide` aligns its label column with longer labels in the same section. */
function Slider({ label, min, max, step, value, tip, percent: pct, wide, set }: { label: string; min: number; max: number; step: number; value: number; tip?: string; percent?: boolean; wide?: boolean; set: (v: number) => void }) {
  return (
    <label class={"slider" + (wide ? " wide" : "")}>
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} data-tip={tip} {...rangeInput(set)} />
      {/* T-1851: the value in a fixed-width tabular figure, so the bar never changes length while dragging */}
      <span class="slider-pct">{pct ? percent(value) : ""}</span>
    </label>
  );
}

/** T-3814: the box as the player just clicked it, shown while its question is the one up (anything that clears
 * the question puts the box back) */
const bindAsked = signal<{ q: unknown; on: boolean } | null>(null);
const bindShown = () => { const b = bindAsked.value; return b && ask.value === b.q ? b.on : bindNewStations.value; };

/** T-3759, T-3794, T-3814: new stations named after their complex or not. With any station placed it asks first,
 * both ways (Anita, 2026-11-19): Cancel (Escape, a click outside) keeps the setting; new stations only changes the
 * setting; Rename all stations changes it and binds or unbinds every station (one undo; none when every station is
 * already so). With none placed it just changes. */
function bindNew(on: boolean) {
  const stations = world.peek()?.save.stations.filter((s) => !s.port) ?? [];
  if (!stations.length) { setBindNew(on); return; }
  const change = stations.filter((s) => (on ? s.unbound : !s.unbound));
  const close = () => { bindAsked.value = null; };
  const q = {
    plain: true,
    text: t(on ? "settingsTab.bindAllQuestion" : "settingsTab.unbindAllQuestion"),
    no: t("toolNotes.cancel"),
    stay: close,
    alt: { label: t("settingsTab.bindNewOnly"), run: () => { close(); setBindNew(on); } },
    yes: t("settingsTab.bindAll"),
    run: () => {
      close();
      setBindNew(on);
      if (change.length) void edit(on ? { op: "bindAll" } : { op: "unbindAll", nodes: change.map((s) => s.num), names: change.map((s) => s.name) });
    },
  };
  bindAsked.value = { q, on };
  ask.value = q;
}

/** T-728: the game's mode; a normal game can be made a sandbox once, after a confirmation, never back. */
function GameMode() {
  const m = moneyState.value;
  const sandbox = m?.mode === "sandbox";
  // the player's own, in every game and before one is loaded
  const playerChecks = (
    <div class="checks">
      <Check quiet checked={display.value.autoCrossovers} onChange={(v) => setDisplay("autoCrossovers", v)}>
        <span data-tip={t("settingsTab.autoCrossoversTip")}>{t("settingsTab.autoCrossovers")}</span>
      </Check>
      <Check quiet checked={display.value.quadByDirection} onChange={(v) => setDisplay("quadByDirection", v)}>
        {t("settingsTab.quadByDirection")}
      </Check>
      {modeShown("bus") && (
        <Check quiet checked={display.value.busOneWay} onChange={(v) => setDisplay("busOneWay", v)}>
          {t("settingsTab.busOneWay")}
        </Check>
      )}
      <Check quiet checked={display.value.legacyTime} onChange={(v) => setDisplay("legacyTime", v)}>
        {t("settingsTab.legacyTime")}
      </Check>
      <Check quiet checked={display.value.splitOnDoubleClick} onChange={(v) => setDisplay("splitOnDoubleClick", v)}>
        {t("settingsTab.splitOnDoubleClick")}
      </Check>
    </div>
  );
  // T-3691, T-4711: the level buttons' range; track already further up or down draws and works whichever is picked
  const levels = (
    <div class="slider">
      <span>{t("settingsTab.trackLevels")}</span>
      <Segmented<TrackLevels> quiet options={worded(LEVEL_OPTIONS)} value={display.value.trackLevels} onChange={(v) => setDisplay("trackLevels", v)} />
    </div>
  );
  return (
    <SettingsSection title="settingsTab.game">
      {m && (
        <>
          <SideRow />
          <div class="game-mode">
            <span data-tip={sandbox ? t("settingsTab.sandboxTip") : undefined}>{sandbox ? t("settingsTab.sandbox") : t("settingsTab.normal")}</span>
            {!sandbox && <button class="btn text" data-mode-switch onClick={() => (ask.value = {
              text: t("settingsTab.sandboxQuestion"),
              yes: t("settingsTab.sandboxSwitch"), no: t("settingsTab.sandboxStay"), run: makeSandbox,
            })}>{t("settingsTab.sandboxSwitch")}</button>}
          </div>
          <div class="game-mode">
            <span>{t("settingsTab.tutorial")}</span>
            <button class="btn text" data-guide-restart onClick={() => saveGuide({ done: 0 })}>{t("settingsTab.startAgain")}</button>
          </div>
          {/* T-6239: the load question's redraw on demand; it is asked once per saved game and never in a Community view */}
          {world.value?.save.stations.some((s) => s.legacy) && (
            <div class="game-mode">
              <button class="btn text" data-legacy-redraw onClick={redrawLegacyStations}>{t("settingsTab.redrawLegacy")}</button>
            </div>
          )}
        </>
      )}
      {playerChecks}
      {levels}
    </SettingsSection>
  );
}

/** T-247: the size of the panels and their text (and of the map's name tags), remembered per browser. */
function UiScale() {
  return (
    <SettingsSection title="settingsTab.uiScale">
      <UiScaleStepper />
      <div class="checks">
        <Check quiet checked={display.value.sideBySide} onChange={(v) => setDisplay("sideBySide", v)}>
          {t("settingsTab.sideBySide")}
        </Check>
      </div>
    </SettingsSection>
  );
}

/** The panel size's stepper alone; also in the start menu's settings (T-3630). */
export function UiScaleStepper() {
  const s = uiScale.value;
  const i = UI_SCALES.findIndex((v) => Math.abs(v - s) < 0.001);
  const step = (d: number) => {
    const to = UI_SCALES[Math.max(0, Math.min(UI_SCALES.length - 1, (i < 0 ? UI_SCALES.indexOf(1) : i) + d))];
    if (to === s) return false;
    setDisplay("uiScale", to);
    return undefined;
  };
  return <Stepper quiet wide label={t("settingsTab.uiScaleLabel")} value={<span>{percent(s)}</span>} onStep={step} />;
}

/** a wait as the Cores lines say it: to 5 s under a minute, to 10 s under ten minutes, else to the minute */
const waitText = (ms: number) => {
  const s = ms / 1000;
  return tDuration(s < 60 ? Math.max(5, Math.round(s / 5) * 5) : s < 600 ? Math.round(s / 10) * 10 : Math.round(s / 60) * 60);
};

/** T-3932 (replacing T-381's "Use more cores"): the solving workers a game loads with, Auto (lit) for the game's own
 * pick. Under it, in a game, its memory and waits on the count shown (red as the Memory row, past 85% of the limit),
 * then once the pick differs from the one the game loaded with a note with Reload (none while viewing a shared
 * network, which a reload would leave), else the count running where memory keeps it under the pick. Here and in the
 * start menu's settings (T-3630), where no game runs yet; none where there is only one to have. */
export function CoresRow() {
  const [, tick] = useState(0);
  useEffect(() => { const id = setInterval(() => tick((k) => k + 1), 2000); return () => clearInterval(id); }, []);
  const max = coresMax();
  if (max < 2) return null;
  const picked = coresPicked(display.value.cores), auto = picked === null;
  const n = picked ?? coresAuto();
  const est = coresEstimate(n), capped = coresCapped(), changed = coresChanged();
  const gb = est ? est.bytes / 2 ** 30 : null, budget = budgetGB();
  const bad = gb !== null && budgetKind() !== "unknown" && gb > 0.85 * budget;
  return (
    <div class="cores">
      <div class="slider">
        <span data-tip={t("settingsTab.coresTip")}>{t("settingsTab.cores")}</span>
        <input type="range" min={1} max={max} step={1} value={n} aria-label={t("settingsTab.cores")} {...rangeInput((v) => previewDisplay("cores", v))} />
        <span class="slider-pct">{tNumber(n)}</span>
        <button class={"btn text mini" + (auto ? " on" : "")} aria-pressed={auto} onClick={() => setDisplay("cores", auto ? n : null)}>{t("settingsTab.coresAuto")}</button>
      </div>
      {gb !== null && <div class={bad ? "memory-bad" : "muted"} data-tip={bad && auto ? t("settingsTab.coresMemoryTip", { gb: gbText(budget) }) : undefined}>{t(changed ? "settingsTab.coresMemoryWill" : "settingsTab.coresMemory", { gb: gbText(gb) })}</div>}
      {est?.loadMs != null && <div class="muted">{t(changed ? "settingsTab.coresLoadWill" : "settingsTab.coresLoad", { time: waitText(est.loadMs) })}</div>}
      {est?.editMs != null && <div class="muted">{t(changed ? "settingsTab.coresEditWill" : "settingsTab.coresEdit", { time: waitText(est.editMs) })}</div>}
      {changed
        ? <ReloadRow more={n > (lighter().cores ?? n)} />
        : capped !== null && <div class="muted">{t("settingsTab.coresRunning", { count: capped })}</div>}
    </div>
  );
}

/** Under a setting that differs from what the game loaded with. `more`: it asks for more than the save's step gives
 * (game/lighter.ts), so the step goes. */
function ReloadRow({ more }: { more: boolean }) {
  return <div class="cores-reload">
    <span class="muted">{t("settingsTab.coresReload")}</span>
    {canReloadIntoGame() && <button class="btn text mini" onClick={() => reloadIntoGame(more ? ownSettings : undefined)}>{t("settingsTab.coresReloadButton")}</button>}
  </div>;
}

/** T-4117: every zone coarse, on every device; here and in the start menu's settings. */
export function CoarseDemandCheck() {
  return (
    <Check quiet checked={display.value.coarseDemand} onChange={(v) => setDisplay("coarseDemand", v)}>
      <span data-tip={t("settingsTab.coarseDemandTip")}>{t("settingsTab.coarseDemand")}</span>
    </Check>
  );
}

/** T-2838, T-3630: trips between cities, on every device; here and in the start menu's settings. */
export function IntercityCheck() {
  return <>
    <Check quiet checked={display.value.intercityTrips} onChange={(v) => setDisplay("intercityTrips", v)}>
      <span data-tip={t("settingsTab.mobileIntercityTip")}>{t("settingsTab.mobileIntercity")}</span>
    </Check>
    {marketChanged() && <ReloadRow more={display.value.intercityTrips} />}
  </>;
}
