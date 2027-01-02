// T-2282: the track and station tools' options on the map, in the selection bar's place (top centre,
// the map's bottom edge on a phone), shown only while that tool is on; T-2284: the click mode's
// colour as an aura round the map.

import { TRACK_SPECS, TRACK_TYPES } from "../game/trackKinds";
import { batch, computed, type Signal } from "@preact/signals";
import { useState } from "preact/hooks";
import type { JSX } from "preact";
import { distUnit, kmhFromShown, kmhToShown, levelLabel, levelName, millions, shortFromShown, shortLength, shortToShown, speed } from "../game/format";
import { linking } from "../game/links";
import { STATION_BUTTONS, STATION_KINDS, stationKindShown, trackTypeShown } from "../game/modes";
import { openModes } from "./ModesSheet";
import { moneyState } from "../game/money";
import { CLICK_MODE_COLOURS, iconInk, inkOn, levelColour, legibleOn, TRACK_TYPE_COLOURS } from "../game/palette";
import { buildMode } from "../game/buildMode";
import { linesByNum, rightHand, wideTrack, world } from "../game/world";
import { defaultWayFor } from "../game/trackShare";
import { TrackArrows, type TrackArrowRow } from "./TrackArrows";
import { CAR_M, stepPlatform } from "../game/boarding";
import { carsText } from "./inspector/schedule";
import { autoRamp, buildAdvanced, buildLevel, buildWays, clampDesign, clampSpacing, deleteMode, DESIGN_GUARD, DESIGN_SPEEDS, designSpeed, display, FLYOVER_MAX, flyoverSpeed, inClickOrder, isSpeedStep, keepPlacing, nextSpeed, lineDraft, MAX_TRACKS, moreTracks, platformRange, previewSlotWays, setQuadTrack, setTrackCount, setTrackType, shade, besideOn, snapBeside, snapReal, snapRealTram, snapRoads, snapStreets, selectMode, selectScope, stationChoice, stationKind, stationLength, stationPlatform, stationTemplate, stationTracks, TRACK_SPACINGS, trackSpacing, tool, trackType, type SelectMode, type StationChoice, type StationTemplate, type TrackScope } from "../game/ui";
import { bpPicked, clearBpPicked, onlyOneKind } from "../game/blueprintPick";
import { showBubbles } from "./DemandSelector";
import { costBackground } from "../map/trackTagRows";
import { reachOn, toggleReach } from "../map/trackReach";
import { levelTip, multText, trackMult, unitPrice, upkeepAt } from "./trackPrice";
import { Icon, LevelButtons, ModeIcons, Stepper, TrackCountButtons, trackTypeIcons } from "./widgets";
import { t, tNumber, tRich, type MessageKey } from "../i18n";
import { tipKeys } from "./tip";
import { mobileDevice } from "../workers/deviceMemory";
import { toggleKeepPlacing } from "../game/keys";
import { watchSelectionHeight } from "./Blueprint";
import { FareBar } from "./FareZoneParts";
import { ColourPicker } from "./ColourPicker";
import { canUndoDrawing, clearAll, drawings, erasing, undoDrawing } from "../game/drawings";
import { setDisplay } from "../game/ui";
import { CitiesBar } from "./CitiesBar";

export type ClickMode = keyof typeof CLICK_MODE_COLOURS | "select";
/** The longest platform of any track, so the station bar's box keeps its width whatever it is over. */
const MAX_CARS = Math.max(...Object.values(TRACK_SPECS).map((s) => s.platform[1])) / CAR_M;

/** What a click on the map does now: the tool, or picking a passage's other station (T-197). */
export const clickMode = computed<ClickMode>(() => (linking.value !== null ? "passage" : tool.value));

/** T-2687: the colour the click mode shows (the aura, the descriptor's square): the line's own while its
 * stops are edited, kept legible on the shade (`legibleOn`); the mode's fixed colour otherwise. */
export function clickColour(mode: ClickMode): string {
  if (mode === "select") return "transparent";
  if (mode === "track") return TRACK_TYPE_COLOURS[buildMode().mode]; // T-3693: the track type's colour
  const draft = lineDraft.value, w = world.value;
  if (mode === "line" && draft.line !== null && w) {
    const l = linesByNum(w).get(draft.line);
    if (l) return legibleOn(l.colour, shade.value === "dark");
  }
  return CLICK_MODE_COLOURS[mode];
}

function stepSpeed(sig: Signal<number>, s: number, max: number) {
  const to = nextSpeed(sig.value, s, max);
  if (to === undefined) return false;
  sig.value = to;
  return undefined;
}

/** A target speed: a step's to the nearest 5, as a round km/h figure reads in mph; a typed one as typed. */
const speedShown = (v: number) => speed(v, isSpeedStep(v) ? 5 : 1);

/** A target speed's stepper, its value typed in the shown unit (T-3121): the design speed, or the
 * flyover target max speed (T-3169). */
function SpeedStepper({ sig = designSpeed, max = DESIGN_GUARD, label = t("toolBar.targetSpeedLabel") }: { sig?: Signal<number>; max?: number; label?: string }) {
  const v = sig.value;
  // room for four digits in the shown unit, where the stepper goes that far
  const widest = speedShown(Math.min(max, kmhFromShown(1000)));
  return <Stepper value={speedShown(v)} sizes={[...DESIGN_SPEEDS.map(speedShown), widest]} wide label={label} onStep={(s) => stepSpeed(sig, s, max)}
    type={{ text: String(Math.round(kmhToShown(v))), set: (n) => { sig.value = clampDesign(kmhFromShown(n), max); } }} />;
}

/** Once the player changes the station count, it stops following wide track. */
let stationTracksManual = false;
function pickTrackCount(n: number) {
  setTrackCount(n);
  if (n >= 3 && !stationTracksManual) stationTracks.value = n;
}

function countControls(n: number, min: number, pick: (count: number) => void, disabled = false, tip?: string) {
  const set = (value: number) => {
    const to = Math.max(min, Math.min(MAX_TRACKS, Math.round(value)));
    if (to === n) return false;
    pick(to);
    return true;
  };
  return {
    count: true, disabled, tipValue: tip,
    onStep: (step: number) => set(n + step),
    type: disabled ? undefined : { text: String(n), tip, set: (value: number) => { set(value); } },
  };
}

function TrackCountStepper() {
  const n = buildMode().count;
  return <Stepper value={tNumber(n)} sizes={Array.from({ length: MAX_TRACKS }, (_, i) => tNumber(i + 1))}
    label={t("toolBar.trackCountLabel")} {...countControls(n, 1, pickTrackCount)} />;
}

/** T-4865: centre-to-centre spacing between parallel tracks, stepped through `TRACK_SPACINGS` or typed. */
function SpacingStepper() {
  const v = trackSpacing.value;
  return <Stepper value={shortLength(v)} sizes={TRACK_SPACINGS.map(shortLength)} wide label={t("toolBar.trackSpacingLabel")} onStep={(s) => {
    const to = s > 0 ? TRACK_SPACINGS.find((x) => x > v + 1e-6) : [...TRACK_SPACINGS].reverse().find((x) => x < v - 1e-6);
    if (to === undefined) return false;
    trackSpacing.value = to;
    return undefined;
  }} type={{ text: String(Math.round(shortToShown(v) * 10) / 10), set: (n) => { trackSpacing.value = clampSpacing(shortFromShown(n)); } }} />;
}

/** T-6080: per-track direction arrows in the Advanced row; top row is the left track looking the way you draw. */
function WayPicker() {
  const n = buildMode().count;
  const rh = rightHand.value;
  const picked = buildWays.value;
  const pv = previewSlotWays.value;
  const defWay = (i: number): 1 | 2 | 3 => (n === 1 ? 3 : defaultWayFor(i, n, rh, display.value.quadByDirection));
  const setSlot = (i: number, w: number) => {
    const next = Array.from({ length: n }, (_, k) => picked[k] ?? 0);
    next[i] = w;
    buildWays.value = next.some((v) => v > 0) ? next : [];
  };
  const rows: TrackArrowRow[] = Array.from({ length: n }, (_, i) => {
    const exp = picked[i] ?? 0;
    const isSet = exp > 0;
    const shown = (exp || (pv.length === n ? pv[i] : 0) || defWay(i)) as 1 | 2 | 3;
    const dir: -1 | 0 | 1 = shown === 1 ? 1 : shown === 2 ? -1 : 0;
    const label = t("toolBar.trackWayRow", { num: i + 1, way: shown === 1 ? "ahead" : shown === 2 ? "back" : "both" });
    return {
      key: String(i),
      dir,
      opacity: isSet ? 1 : 0.55,
      label,
      oneWay: shown !== 3,
      canAuto: isSet,
      pressed: isSet,
      act: (a) => {
        if (a === "auto") return setSlot(i, 0);
        if (a === "turn") {
          if (shown !== 3) setSlot(i, shown === 1 ? 2 : 1);
          return;
        }
        const one = defWay(i);
        setSlot(i, shown === 3 ? (one === 3 ? 1 : one) : 3);
      },
    };
  });
  return (
    <span class="way-picker" role="group" aria-label={t("toolBar.trackWays")}>
      <TrackArrows rows={rows} />
    </span>
  );
}

function TargetSpeed() {
  return (
    <span class="tb-speed">
      <span data-tip={t("toolBar.speedTip")}>{t("toolBar.targetSpeed")}</span>
      <SpeedStepper />
    </span>
  );
}

function AdvancedSettings({ plain, ramps }: { plain: boolean; ramps: boolean }) {
  return (
    <div class="tb-adv">
      <div class={"tb-row" + (plain ? " slot-off" : "")}>
        <TargetSpeed />
        <span class="tb-speed">
          <span data-tip={t("toolBar.flyoverSpeedTip")}>{t("toolBar.flyoverSpeed")}</span>
          <SpeedStepper sig={flyoverSpeed} max={FLYOVER_MAX} label={t("toolBar.flyoverSpeedLabel")} />
        </span>
      </div>
      <div class="tb-row">
        <span class="build-toggles">
          {ramps && <button class={"btn icon" + (autoRamp.value ? " on" : "")} aria-label={t("toolBar.ramp")} aria-pressed={autoRamp.value}
            data-tip={t("toolBar.rampTip")}
            onClick={() => { autoRamp.value = !autoRamp.peek(); }}><Icon.autoRamp /></button>}
          <button class={"btn icon" + (keepPlacing.value ? " on" : "")} aria-label={t("toolBar.keepPlacing")} aria-pressed={keepPlacing.value}
            data-tip={tipKeys(t(mobileDevice() ? "toolBar.keepPlacingTipTouch" : "toolBar.keepPlacingTip"))}
            onClick={toggleKeepPlacing}><Icon.keepPlacing /></button>
          <button class={"btn icon" + (reachOn.value ? " on" : "")} aria-label={t("toolBar.reach")} aria-pressed={reachOn.value}
            data-tip={t("toolBar.reachTip")} onClick={() => inClickOrder(toggleReach)}><Icon.eyedropper /></button>
        </span>
        <span class={"slot" + (plain ? " slot-off" : "")}>
          <span class="tb-speed">
            <span>{t("toolBar.trackCount")}</span>
            <TrackCountStepper />
            <WayPicker />
          </span>
          <span class="tb-speed">
            <span data-tip={t("toolBar.trackSpacingTip")}>{t("toolBar.trackSpacing")}</span>
            <SpacingStepper />
          </span>
        </span>
      </div>
    </div>
  );
}

function TrackBar() {
  const lv = buildLevel.value;
  const tt = trackType.value;
  const { plain, ramps, snaps, look, real, priceTip, kind: { lowestLevel } } = TRACK_TYPES[tt];
  const tram = snaps === "tram";
  const n = buildMode().count;
  const m = moneyState.value;
  const mult = trackMult(lv, tt, n);
  const upkeep = upkeepAt(lv, tt, m, n);
  const adv = buildAdvanced.value;
  const [open, setOpen] = useState<"level" | "type" | "speed" | null>(null);
  const toggle = (k: "level" | "type" | "speed") => setOpen(open === k ? null : k);
  const typeOptions = trackTypeIcons().filter((o) => trackTypeShown(o.value));
  const pickedType = typeOptions.find((o) => o.value === tt) ?? typeOptions[0];
  const modesGear = (
    <button class="btn icon" aria-label={t("buildTab.modesGear")} data-tip={t("buildTab.modesGear")} aria-haspopup="dialog"
      style={{ color: "var(--muted)" }} onClick={() => { setOpen(null); openModes(); }}><Icon.plus /></button>
  );
  return (
    <>
      <div ref={watchSelectionHeight} class="tool-bar track-bar" role="group" aria-label={t("toolBar.track")} style={{ "--mode": clickColour("track") }}>
        <div class="tb-row">
          <span class="muted tb-wide">{t("toolBar.level")}</span>
          <div class="tb-wide"><LevelButtons value={lv} lowest={lowestLevel} tip={(l) => levelTip(l, tt, m, n)} onPick={(l) => (buildLevel.value = l)} /></div>
          <button class="btn lv on tb-narrow tb-level" style={{ "--lc": levelColour(lv), "--lk": inkOn(levelColour(lv)) }}
            data-tip={levelTip(lv, tt, m, n)} aria-label={t("toolBar.level")} aria-expanded={open === "level"} onClick={() => toggle("level")}>{levelLabel(lv)}</button>
          <p class="muted small price tb-wide" data-tip={t(priceTip, { level: levelName(lv), hsr: look === "hsr", street: tram && snapStreets.value }) + (upkeep ? "\n" + upkeep : "")}>
            {tRich("toolBar.price", { price: millions(unitPrice(lv, tt, n)), unit: distUnit(), cost: <span class={costBackground(mult) ? "cost-mult tinted" : "cost-mult"} style={{ background: costBackground(mult) }}>{t("toolBar.cost", { mult: multText(lv, tt, n) })}</span> })}
          </p>
        </div>
        <div class="tb-row">
          <div class="tb-wide"><ModeIcons options={typeOptions} isOn={(v) => v === tt} onPick={setTrackType} label={t("toolBar.trackType")} cls="tb-types">{modesGear}</ModeIcons></div>
          <button class="btn icon tb-narrow tb-type" aria-label={pickedType.label} data-tip={pickedType.label} aria-expanded={open === "type"}
            style={{ color: iconInk(pickedType.colour) }} onClick={() => toggle("type")}><pickedType.icon /></button>
          <span class={"slot" + (plain ? " slot-off" : "")}><TrackCountButtons value={n} onPick={pickTrackCount} onMore={() => pickTrackCount(moreTracks.value)} moreCount={moreTracks.value} /></span>
          <span class="build-toggles">
            {/* three places: real network, roads or streets, beside */}
            {tram ? (
              <>
                {/* T-3069: tram track's own real network snap (tram and light rail), beside Snap to streets; the two exclude each other */}
                <button class={"btn icon" + (snapRealTram.value ? " on" : "")} aria-label={t("toolBar.snapReal")} aria-pressed={snapRealTram.value}
                  data-tip={t("toolBar.snapReal")}
                  onClick={() => { const on = !snapRealTram.peek(); batch(() => { snapRealTram.value = on; if (on) snapStreets.value = snapBeside.value = false; }); }}><Icon.snapReal /></button>
                <button class={"btn icon tb-streets" + (snapStreets.value ? " on" : "")} aria-label={t("toolBar.snapStreets")} aria-pressed={snapStreets.value}
                  data-tip={t("toolBar.snapStreets") + (mobileDevice() || snapRealTram.value ? "" : "\n" + t("toolBar.snapStreetsCtrl", { on: snapStreets.value }))}
                  onClick={() => { const on = !snapStreets.peek(); batch(() => { snapStreets.value = on; if (on) { snapRealTram.value = false; setQuadTrack(false); } }); }}><Icon.snapStreets /></button>
              </>
            ) : (
              <>
                <button class={"btn icon" + (snapReal.value ? " on" : "") + (real ? "" : " slot-off")} aria-label={t("toolBar.snapReal")} aria-pressed={snapReal.value}
                  data-tip={t("toolBar.snapReal")}
                  onClick={() => { const on = !snapReal.peek(); snapReal.value = on; if (on) snapBeside.value = snapRoads.value = false; }}><Icon.snapReal /></button>
                <button class={"btn icon" + (snapRoads.value ? " on" : "") + (snaps ? "" : " slot-off")} aria-label={t("toolBar.snapRoads")} aria-pressed={snapRoads.value}
                  data-tip={t("toolBar.snapRoads") + (mobileDevice() ? "" : "\n" + t("toolBar.snapRoadsCtrl"))}
                  onClick={() => { const on = !snapRoads.peek(); snapRoads.value = on; if (on) snapBeside.value = snapReal.value = false; }}><Icon.snapRoads /></button>
              </>
            )}
            {/* beside is shared by both track types, so it turns off both real snaps (and roads), whichever type is picked later */}
            <button class={"btn icon" + (besideOn.value ? " on" : "") + (!snaps || (tram && snapStreets.value) ? " slot-off" : "")} aria-label={t("toolBar.snapBeside")} aria-pressed={besideOn.value}
              data-tip={t("toolBar.snapBesideTip")}
              onClick={() => { const on = !besideOn.peek(); batch(() => { snapBeside.value = on; if (on) snapReal.value = snapRoads.value = snapRealTram.value = false; }); }}><Icon.snapBeside /></button>
          </span>
          <button class={"btn icon tb-advanced" + (adv ? " on" : "")} aria-label={t("toolBar.advanced")} data-tip={t("toolBar.advanced")} aria-expanded={adv}
            onClick={() => (buildAdvanced.value = !buildAdvanced.peek())}><Icon.gear /></button>
          <button class={"btn tb-narrow tb-speed-btn" + (plain ? " slot-off" : "")} aria-label={t("toolBar.targetSpeed")} aria-expanded={open === "speed"}
            onClick={() => toggle("speed")}>{speedShown(designSpeed.value).split(" ")[0]}</button>
        </div>
        {adv && <AdvancedSettings plain={plain} ramps={ramps} />}
      </div>
      {!keepPlacing.value && <div class="tool-chip" role="status">{t("toolBar.keepPlacingOffChip", { touch: mobileDevice() })}</div>}
      {open === "level" && (
        <div class="tool-bar-pop touch-levels">
          <LevelButtons value={lv} lowest={lowestLevel} tip={(l) => levelTip(l, tt, m, n)} onPick={(l) => (buildLevel.value = l)} close={() => setOpen(null)} />
        </div>
      )}
      {open === "type" && (
        <div class="tool-bar-pop">
          <ModeIcons options={typeOptions} isOn={(v) => v === tt} onPick={(ty) => { setTrackType(ty); setOpen(null); }} label={t("toolBar.trackType")} cls="tb-types">{modesGear}</ModeIcons>
        </div>
      )}
      {!plain && open === "speed" && (
        <div class="tool-bar-pop tb-pop-speed">
          <TargetSpeed />
        </div>
      )}
    </>
  );
}

/** T-4205: the kind's mode colour for its icon; "auto" keeps the button's own. */
function stationOption(k: StationChoice): { value: StationChoice; label: string; icon: () => JSX.Element; colour?: string } {
  if (k === "auto") return { value: k, label: t("toolBar.kindAuto"), icon: Icon.auto };
  const { name, icon, colour } = STATION_KINDS[k];
  return { value: k, label: t(name), icon: Icon[icon], colour };
}

function StationBar() {
  const len = stationPlatform.value;
  const kind = stationChoice.value;
  const applies = kind === "auto" || STATION_KINDS[stationKind.value!].track !== undefined;
  const [open, setOpen] = useState(false);
  const visible = STATION_BUTTONS.filter(stationKindShown);
  const hasKinds = visible.length > 1;
  const choices: StationChoice[] = hasKinds ? ["auto", ...visible] : visible;
  const kindOptions = choices.map(stationOption);
  const kinds = (pick: (k: StationChoice) => void, cls = "") => (
    <ModeIcons options={kindOptions} isOn={(k) => kind === k} onPick={pick} label={t("toolBar.stationKind")} cls={"tb-kind" + cls} />
  );
  const { label: kindLabel, icon: KindIcon, colour: kindColour } = kindOptions.find((o) => o.value === kind) ?? kindOptions[0];
  return (
    <>
    <div class="tool-bar station-bar" role="group" aria-label={t("toolBar.station")} style={{ "--mode": CLICK_MODE_COLOURS.station }}>
      <div class="tb-row">
        {hasKinds && kinds((k) => inClickOrder(() => (stationChoice.value = k)), " tb-wide")}
        {/* on a phone the kind is one button that opens the choices above the bar, as the track type; hidden when only Train is left (T-4481) */}
        {hasKinds && <button class="btn icon tb-narrow" aria-label={kindLabel} aria-expanded={open} style={{ color: kindColour && iconInk(kindColour) }} onClick={() => setOpen(!open)}><KindIcon /></button>}
        {/* T-5033, T-5251: under an explicit kind with no platforms (a BRT station, a port) the length and templates stay, greyed, so the bar does not move; Auto keeps them active */}
        <span class={"slot" + (stationKind.value === "cable" ? " slot-off" : "")}>
          <span class={"tb-wide" + (applies ? "" : " dim")}>{t("toolBar.platformLength")}</span>
          <Stepper value={carsText(Math.round(stationLength.value / CAR_M))} sizes={Array.from({ length: MAX_CARS }, (_, i) => carsText(i + 1))} wide disabled={!applies} label={t("toolBar.platformLengthLabel")} onStep={(s) => {
            const to = stepPlatform(platformRange.value, len.value, s);
            if (to === len.value) return false;
            len.value = to;
            return undefined;
          }} />
          <StationTemplates disabled={!applies} />
        </span>
      </div>
    </div>
    {hasKinds && open && <div class="tool-bar-pop">{kinds((k) => { inClickOrder(() => (stationChoice.value = k)); setOpen(false); })}</div>}
    </>
  );
}

/** T-3963: the station bar's templates (03-tools.md "The station tool"); T-3332's one-track station is Single platform;
 * T-4774: then the tracks Side platforms and an island cover, once the game has a piece of 3 or more tracks. */
function StationTemplates({ disabled }: { disabled: boolean }) {
  const on = stationTemplate.value;
  const all: [StationTemplate, string, () => JSX.Element][] = [
    ["side", t("toolBar.sidePlatforms"), Icon.sidePlatforms],
    ["island", t("toolBar.islandPlatform"), Icon.islandPlatform],
    ["single", t("toolBar.singlePlatform"), Icon.singlePlatform],
    ["outer", t("toolBar.outerPlatforms"), Icon.outerPlatforms],
  ];
  const outer = on === "outer";
  const min = outer ? 3 : 2;
  const n = Math.max(min, stationTracks.value);
  const pick = (count: number) => {
    stationTracksManual = true;
    stationTracks.value = count;
  };
  return (
    <>
      <div class="group tb-count" role="group" aria-label={t("toolBar.platformTracks")}>
        {all.map(([k, label, I]) => (
          <button class={"btn icon" + (on === k ? " on" : "")} aria-label={label} aria-pressed={on === k} data-tip={label} disabled={disabled} onClick={() => {
            stationTemplate.value = k;
            if (k === "outer" && stationTracks.peek() < 3) stationTracks.value = 4;
          }}><I /></button>
        ))}
      </div>
      {wideTrack.value && <Stepper value={t(outer ? "toolBar.moreTracks" : "toolBar.stationTracks", { count: n })} wide
        sizes={(["toolBar.moreTracks", "toolBar.stationTracks"] as const).flatMap((k) => Array.from({ length: MAX_TRACKS - 1 }, (_, i) => t(k, { count: i + 2 })))}
        label={t(outer ? "toolBar.trackCountLabel" : "toolBar.stationTracksLabel")}
        {...countControls(n, min, pick, disabled || on === "single", outer ? undefined : t("toolBar.stationTracksTip"))} />}
    </>
  );
}

/** T-4330: what the Select tool picks, Anita's icons: track in the blueprint blue, track in grey, the purple demand bubble. */
const selectModes = (): [SelectMode, string, () => JSX.Element][] => [["blueprint", t("toolBar.selectBlueprints"), Icon.track], ["track", t("toolBar.selectTrack"), Icon.track], ["demand", t("toolBar.selectBubbles"), Icon.bubble]];

/** T-4330: a pick the new mode would not make goes (blueprint under Built track only, any under Demand bubbles); the
 * bubbles show if they were off, so the box has something to pick. */
function pickSelectMode(to: SelectMode) {
  selectMode.value = to;
  if (to === "demand") {
    clearBpPicked();
    showBubbles();
    return;
  }
  const p = bpPicked.peek();
  if (p.edges.length || p.stations.length) bpPicked.value = onlyOneKind(p);
}

/** T-4330: the Select tool's bar, its modes as the station bar's kinds; the selection bar sits under it. */
function SelectBar() {
  const m = selectMode.value;
  return (
    <div class="tool-bar select-bar" role="group" aria-label={t("toolKeys.select")} style={{ "--mode": CLICK_MODE_COLOURS.blueprint }}>
      <div class="tb-row">
        <div class="group tb-kind">
          {selectModes().map(([k, label, I]) => (
            <button class={`btn icon sm-${k}` + (m === k ? " on" : "")} aria-label={label} aria-pressed={m === k} data-tip={label} onClick={() => pickSelectMode(k)}><I /></button>
          ))}
        </div>
        {m !== "demand" && <ScopeButtons scope={selectScope} allCtrl="toolBar.selectAllCtrl" oneCtrl="toolBar.selectOneCtrl" />}
      </div>
    </div>
  );
}

/** T-5123, T-5542: All tracks or One track, each button's hover naming Ctrl's flip to it while the other is on. */
function ScopeButtons({ scope, allCtrl, oneCtrl }: { scope: Signal<TrackScope>; allCtrl: MessageKey; oneCtrl: MessageKey }) {
  const button = (to: TrackScope, label: MessageKey, ctrl: MessageKey, I: () => JSX.Element) => {
    const on = scope.value === to;
    return (
      <button class={"btn icon" + (on ? " on" : "")} aria-label={t(label)} aria-pressed={on}
        data-tip={t(label) + (!mobileDevice() && !on ? "\n" + t(ctrl) : "")} onClick={() => (scope.value = to)}><I /></button>
    );
  };
  return (
    <div class="group tb-count">
      {button("all", "toolBar.deleteAllTracks", allCtrl, Icon.tracksAll)}
      {button("one", "toolBar.deleteOneTrack", oneCtrl, Icon.tracks1)}
    </div>
  );
}

/** T-5123, T-5250: the Delete tool's bar: remove all tracks in a segment between stations, or one track at a time. */
function DeleteBar() {
  return (
    <div class="tool-bar select-bar" role="group" aria-label={t("toolKeys.delete")} style={{ "--mode": CLICK_MODE_COLOURS.delete }}>
      <div class="tb-row">
        <ScopeButtons scope={deleteMode} allCtrl="toolBar.deleteAllCtrl" oneCtrl="toolBar.deleteOneCtrl" />
      </div>
    </div>
  );
}

/** The click mode's colour border round the map; mounted directly in `#map` so `inset: 0` spans the whole map. */
export function ModeAura() {
  const mode = clickMode.value;
  return mode !== "select" ? <div class="mode-aura" style={{ "--mode": clickColour(mode) }} /> : null;
}

function DrawBar() {
  const [open, setOpen] = useState(false);
  const colour = display.value.drawColour;
  return <div ref={watchSelectionHeight} class="tool-bar draw-bar" role="group" aria-label={t("draw.title")} style={{ "--mode": CLICK_MODE_COLOURS.draw }}>
    <div class="tb-row">
      <button class={"btn text" + (open ? " on" : "")} aria-expanded={open} onClick={() => {
        erasing.value = false;
        setOpen(!open);
      }}><span class="draw-swatch" style={{ background: colour }} />{t("draw.color")}</button>
      <button class={"btn text" + (erasing.value ? " on" : "")} aria-pressed={erasing.value}
        onClick={() => { setOpen(false); erasing.value = !erasing.peek(); }}>{t("draw.eraser")}</button>
      <button class="btn text" disabled={!canUndoDrawing()} data-tip={t("blueprint.undoTip")} onClick={undoDrawing}>{t("blueprint.undo")}</button>
      <button class="btn text" disabled={!drawings.value.length} onClick={clearAll}>{t("blueprint.clear")}</button>
    </div>
    {open && <ColourPicker value={colour} onCommit={hex => { setDisplay("drawColour", hex); erasing.value = false; }} />}
  </div>;
}

/** The map's tool bar for the track, station, Delete and Select tools (the selection bar is `BlueprintBar`). */
export function MapToolBar() {
  const tl = tool.value;
  if (tl === "draw") return <DrawBar />;
  return tl === "track" ? <TrackBar /> : tl === "station" ? <StationBar /> : tl === "fares" ? <FareBar /> : tl === "cities" ? <CitiesBar /> : tl === "blueprint" ? <SelectBar /> : tl === "delete" ? <DeleteBar /> : null;
}
