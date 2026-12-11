// T-2282: the track and station tools' options on the map, in the selection bar's place (top centre,
// the map's bottom edge on a phone), shown only while that tool is on; T-2284: the click mode's
// colour as an aura round the map.

import { batch, computed, type Signal } from "@preact/signals";
import { useState } from "preact/hooks";
import type { JSX } from "preact";
import { distUnit, kmhFromShown, kmhToShown, levelLabel, levelName, millions, shortFromShown, shortLength, shortToShown, speed } from "../game/format";
import { linking } from "../game/links";
import { stationKindShown, trackTypeShown } from "../game/modes";
import { moneyState } from "../game/money";
import { CLICK_MODE_COLOURS, inkOn, levelColour, legibleOn, MODE_ICON_COLOURS, TRACK_TYPE_COLOURS } from "../game/palette";
import { buildMode } from "../game/buildMode";
import { linesByNum, rightHand, wideTrack, world } from "../game/world";
import { defaultWayFor } from "../game/trackShare";
import { TrackArrows, type TrackArrowRow } from "./TrackArrows";
import { CAR_M, stepPlatform } from "../game/boarding";
import { carsText } from "./inspector/schedule";
import { autoRamp, buildAdvanced, buildLevel, buildPlatform, buildTramPlatform, buildWays, clampDesign, clampSpacing, deleteMode, DESIGN_SPEEDS, designSpeed, flyoverSpeed, inClickOrder, keepPlacing, lineDraft, MAX_TRACKS, moreTracks, previewSlotWays, setQuadTrack, setTrackCount, setTrackType, shade, besideOn, snapBeside, snapReal, snapRealTram, snapRoads, snapStreets, selectMode, selectScope, stationChoice,stationKind, stationOnTram, stationTemplate, stationTracks, TRACK_SPACINGS, trackSpacing, TRAM_PLATFORM, tool, trackType, type SelectMode, type StationChoice, type StationKind, type StationTemplate, type TrackScope, type TrackType } from "../game/ui";
import { bpPicked, clearBpPicked, onlyOneKind } from "../game/blueprintPick";
import { showBubbles } from "./DemandSelector";
import { costBackground } from "../map/trackTagRows";
import { levelTip, multText, trackMult, unitPrice, upkeepAt } from "./trackPrice";
import { Icon, LevelButtons, Segmented, Stepper, TrackCountButtons } from "./widgets";
import { t, tNumber, tRich, type MessageKey } from "../i18n";
import { tipKeys } from "./tip";
import { mobileDevice } from "../workers/deviceMemory";
import { toggleKeepPlacing } from "../game/keys";
import { FareBar } from "./FareZoneParts";

export type ClickMode = keyof typeof CLICK_MODE_COLOURS | "select";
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

const trackTypes = (): [TrackType, string][] => (
  [[2, t("toolBar.regular")], ["hsr", t("toolBar.highSpeed")], ["tram", t("toolBar.tram")], ["busway", t("toolBar.busway")]] as [TrackType, string][]
).filter(([ty]) => trackTypeShown(ty));
const typeLabel = (tt: TrackType) => (tt === "busway" ? t("toolBar.busway") : tt === "tram" ? t("toolBar.tram") : tt === "hsr" ? t("toolBar.highSpeed") : t("toolBar.regular"));
const speedTip = () => t("toolBar.speedTip");

/** T-3121: the next step up or down from the speed set, which may be a typed one between steps. */
function stepSpeed(sig: Signal<number>, s: number) {
  const now = sig.value;
  const to = s > 0 ? DESIGN_SPEEDS.find((v) => v > now + 1e-6) : [...DESIGN_SPEEDS].reverse().find((v) => v < now - 1e-6);
  if (to === undefined) return false;
  sig.value = to;
  return undefined;
}

/** A target speed: a step's to the nearest 5, as a round km/h figure reads in mph; a typed one as typed. */
const speedShown = (v: number) => speed(v, (DESIGN_SPEEDS as readonly number[]).includes(v) ? 5 : 1);

/** A target speed's stepper, its value typed in the shown unit (T-3121): the design speed, or the
 * flyover target max speed (T-3169). */
function SpeedStepper({ sig = designSpeed, label = t("toolBar.targetSpeedLabel") }: { sig?: Signal<number>; label?: string }) {
  const v = sig.value;
  return <Stepper value={speedShown(v)} wide label={label} onStep={(s) => stepSpeed(sig, s)}
    type={{ text: String(Math.round(kmhToShown(v))), set: (n) => { sig.value = clampDesign(kmhFromShown(n)); } }} />;
}

/** T-5160: once the player steps the station bar's track count by hand, picking wide track in the track bar stops updating it. */
let stationTracksManual = false;
function pickTrackCount(n: number) {
  setTrackCount(n);
  if (n >= 3 && !stationTracksManual) stationTracks.value = n;
}

/** T-3968: the track count, 1 to `MAX_TRACKS`: 1 and 2 are Single and Double track, 3 and up More laying that many. */
function TrackCountStepper() {
  const n = buildMode().count;
  return <Stepper value={tNumber(n)} count label={t("toolBar.trackCountLabel")} onStep={(s) => {
    const to = Math.max(1, Math.min(MAX_TRACKS, n + s));
    if (to === n) return false;
    pickTrackCount(to);
    return undefined;
  }} />;
}

/** T-4865: centre-to-centre spacing between parallel tracks, stepped through `TRACK_SPACINGS` or typed. */
function SpacingStepper() {
  const v = trackSpacing.value;
  return <Stepper value={shortLength(v)} wide label={t("toolBar.trackSpacingLabel")} onStep={(s) => {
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
  const defWay = (i: number): 1 | 2 | 3 => (n === 1 ? 3 : defaultWayFor(i, n, rh));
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
    const tip = [
      label,
      ...(shown === 3 ? [t("trackPicture.makeOneWay")] : [t("trackPicture.reverse"), t("trackPicture.makeTwoWay")]),
      ...(isSet ? [t("trackPicture.makeAuto")] : []),
    ].join("\n");
    return {
      key: String(i),
      dir,
      opacity: isSet ? 1 : 0.55,
      label,
      tip,
      pressed: isSet,
      onClick: (e) => {
        if (!e.shiftKey) return;
        const one = defWay(i);
        setSlot(i, shown === 3 ? (one === 3 ? 1 : one) : 3);
      },
      onContextMenu: (e) => {
        e.preventDefault();
        if (e.shiftKey) setSlot(i, 0);
        else if (shown === 1 || shown === 2) setSlot(i, shown === 1 ? 2 : 1);
      },
    };
  });
  return (
    <span class="way-picker" role="group" aria-label={t("toolBar.trackWays")}>
      <TrackArrows rows={rows} />
    </span>
  );
}

/** T-3169: the track bar's Advanced settings, one label and stepper each; T-3968: track count; T-4865: track spacing; T-6080: track directions. */
function AdvancedSettings() {
  return (
    <>
      <span class="tb-speed">
        <span data-tip={speedTip()}>{t("toolBar.targetSpeed")}</span>
        <SpeedStepper />
      </span>
      <span class="tb-speed">
        <span data-tip={t("toolBar.flyoverSpeedTip")}>{t("toolBar.flyoverSpeed")}</span>
        <SpeedStepper sig={flyoverSpeed} label={t("toolBar.flyoverSpeedLabel")} />
      </span>
      <span class="tb-speed">
        <span>{t("toolBar.trackCount")}</span>
        <TrackCountStepper />
        <WayPicker />
      </span>
      <span class="tb-speed">
        <span data-tip={t("toolBar.trackSpacingTip")}>{t("toolBar.trackSpacing")}</span>
        <SpacingStepper />
      </span>
    </>
  );
}

/** Two rows: the level, the ramp and keep placing switches and the price; the track type, the snaps and
 * the Advanced expander, which adds a third, the two target speeds (T-3169). On a phone one row, the
 * level, type and speeds as one button each that opens its choices above the bar. */
function TrackBar() {
  const lv = buildLevel.value;
  const tt = trackType.value;
  // T-3378: a busway is drawn as off-street tram track, with no street snaps and always double
  const busway = tt === "busway";
  const tram = tt === "tram" || busway;
  const n = buildMode().count;
  const bw = buildWays.value, pv = previewSlotWays.value;
  const ways = busway
    ? undefined
    : bw.some((v) => v > 0) || pv.length === n
      ? Array.from({ length: n }, (_, i) => bw[i] || (pv.length === n ? pv[i] : 0))
      : undefined;
  const m = moneyState.value;
  const mult = trackMult(lv, tt, n, ways);
  const upkeep = upkeepAt(lv, tt, m, n);
  const adv = buildAdvanced.value;
  const [open, setOpen] = useState<"level" | "type" | "speed" | null>(null);
  const toggle = (k: "level" | "type" | "speed") => setOpen(open === k ? null : k);
  return (
    <>
      <div class="tool-bar track-bar" role="group" aria-label={t("toolBar.track")} style={{ "--mode": clickColour("track") }}>
        <div class="tb-row">
          <span class="muted tb-wide">{t("toolBar.level")}</span>
          <div class="tb-wide"><LevelButtons value={lv} tip={(l) => levelTip(l, tt, m, n, ways)} onPick={(l) => (buildLevel.value = l)} /></div>
          <button class="btn lv on tb-narrow tb-level" style={{ "--lc": levelColour(lv), "--lk": inkOn(levelColour(lv)) }}
            data-tip={levelTip(lv, tt, m, n, ways)} aria-label={t("toolBar.level")} aria-expanded={open === "level"} onClick={() => toggle("level")}>{levelLabel(lv)}</button>
          {!busway && <button class={"btn icon tb-ramp" + (autoRamp.value ? " on" : "")} aria-label={t("toolBar.ramp")} aria-pressed={autoRamp.value}
            data-tip={t("toolBar.rampTip")}
            onClick={() => (autoRamp.value = !autoRamp.peek())}><Icon.autoRamp /></button>}
          <button class={"btn icon tb-keep" + (keepPlacing.value ? " on" : "")} aria-label={t("toolBar.keepPlacing")} aria-pressed={keepPlacing.value}
            data-tip={tipKeys(t(mobileDevice() ? "toolBar.keepPlacingTipTouch" : "toolBar.keepPlacingTip"))}
            onClick={toggleKeepPlacing}><Icon.keepPlacing /></button>
          <p class="muted small price tb-wide" data-tip={t(busway ? "toolBar.priceTipBusway" : tram ? "toolBar.priceTipTram" : "toolBar.priceTip", { level: levelName(lv), hsr: tt === "hsr", street: tram && snapStreets.value }) + (upkeep ? "\n" + upkeep : "")}>
            {tRich("toolBar.price", { price: millions(unitPrice(lv, tt, n, ways)), unit: distUnit(), cost: <span class={costBackground(mult) ? "cost-mult tinted" : "cost-mult"} style={{ background: costBackground(mult) }}>{t("toolBar.cost", { mult: multText(lv, tt, n, ways) })}</span> })}
          </p>
        </div>
        <div class="tb-row">
          <div class="tb-wide"><Segmented<TrackType> options={trackTypes()} value={tt} onChange={setTrackType} /></div>
          <button class="btn tb-narrow tb-type" aria-label={t("toolBar.trackType")} aria-expanded={open === "type"} onClick={() => toggle("type")}>{typeLabel(tt)}</button>
          {!busway && <TrackCountButtons value={n} onPick={pickTrackCount} onMore={() => pickTrackCount(moreTracks.value)} moreCount={moreTracks.value} />}
          <span class="build-toggles">
            {busway ? null : tram ? (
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
                <button class={"btn icon" + (snapReal.value ? " on" : "")} aria-label={t("toolBar.snapReal")} aria-pressed={snapReal.value}
                  data-tip={t("toolBar.snapReal")}
                  onClick={() => { const on = !snapReal.peek(); snapReal.value = on; if (on) snapBeside.value = snapRoads.value = false; }}><Icon.snapReal /></button>
                <button class={"btn icon" + (snapRoads.value ? " on" : "")} aria-label={t("toolBar.snapRoads")} aria-pressed={snapRoads.value}
                  data-tip={t("toolBar.snapRoads") + (mobileDevice() ? "" : "\n" + t("toolBar.snapRoadsCtrl"))}
                  onClick={() => { const on = !snapRoads.peek(); snapRoads.value = on; if (on) snapBeside.value = snapReal.value = false; }}><Icon.snapRoads /></button>
              </>
            )}
            {/* beside is shared by both track types, so it turns off both real snaps (and roads), whichever type is picked later */}
            {!(tram && snapStreets.value) && <button class={"btn icon" + (besideOn.value ? " on" : "")} aria-label={t("toolBar.snapBeside")} aria-pressed={besideOn.value}
              data-tip={t("toolBar.snapBesideTip")}
              onClick={() => { const on = !besideOn.peek(); batch(() => { snapBeside.value = on; if (on) snapReal.value = snapRoads.value = snapRealTram.value = false; }); }}><Icon.snapBeside /></button>}
          </span>
          {!busway && <button class={"btn text tb-wide tb-advanced" + (adv ? " open" : "")} aria-expanded={adv}
            onClick={() => (buildAdvanced.value = !buildAdvanced.peek())}><Icon.chevron />{t("toolBar.advanced")}</button>}
          {!busway && <button class="btn tb-narrow tb-speed-btn" data-tip={`${t("toolBar.targetSpeed")}\n${speedTip()}`} aria-label={t("toolBar.targetSpeed")} aria-expanded={open === "speed"}
            onClick={() => toggle("speed")}>{speedShown(designSpeed.value).split(" ")[0]}</button>}
        </div>
        {!busway && adv && <div class="tb-row tb-wide tb-adv-row">
          <AdvancedSettings />
        </div>}
      </div>
      {!keepPlacing.value && <div class="tool-chip" role="status">{t("toolBar.keepPlacingOffChip", { touch: mobileDevice() })}</div>}
      {open === "level" && (
        <div class="tool-bar-pop touch-levels">
          <LevelButtons value={lv} tip={(l) => levelTip(l, tt, m, n, ways)} onPick={(l) => (buildLevel.value = l)} close={() => setOpen(null)} />
        </div>
      )}
      {open === "type" && (
        <div class="tool-bar-pop">
          <Segmented<TrackType> options={trackTypes()} value={tt} onChange={(ty) => { setTrackType(ty); setOpen(null); }} />
        </div>
      )}
      {!busway && open === "speed" && (
        <div class="tool-bar-pop tb-pop-speeds">
          <AdvancedSettings />
        </div>
      )}
    </>
  );
}

/** T-3999, T-4010: what the station tool places, a train station, a tram stop, a BRT station or a port. */
const allStationKinds = (): [StationKind, string, () => JSX.Element][] => [["rail", t("toolBar.kindRail"), Icon.train], ["tram", t("toolBar.kindTram"), Icon.tram], ["bus", t("stationInspector.brtStation"), Icon.brt], ["port", t("stationInspector.port"), Icon.anchor]];
/** T-4205: the kind's mode colour for its icon; "auto" keeps the button's own. */
const KIND_COLOUR: Partial<Record<StationChoice, string>> = { rail: MODE_ICON_COLOURS.rail, tram: MODE_ICON_COLOURS.tram, bus: MODE_ICON_COLOURS.brt, port: MODE_ICON_COLOURS.ferry };

function StationBar() {
  const tram = stationOnTram.value;
  const len = tram ? buildTramPlatform : buildPlatform;
  const kind = stationChoice.value;
  const applies = kind === "auto" || stationKind.value === "rail" || stationKind.value === "tram";
  const [open, setOpen] = useState(false);
  const visible = allStationKinds().filter(([k]) => stationKindShown(k));
  const hasKinds = visible.length > 1;
  const choices: [StationChoice, string, () => JSX.Element][] = hasKinds ? [["auto", t("toolBar.kindAuto"), Icon.auto], ...visible] : visible;
  const kinds = (pick: (k: StationChoice) => void, cls = "") => (
    <div class={"group tb-kind" + cls} role="group" aria-label={t("toolBar.stationKind")}>
      {choices.map(([k, label, I]) => (
        <button class={"btn icon" + (kind === k ? " on" : "")} aria-label={label} aria-pressed={kind === k} data-tip={label} style={{ color: KIND_COLOUR[k] }} onClick={() => pick(k)}><I /></button>
      ))}
    </div>
  );
  const [, kindLabel, KindIcon] = choices.find(([k]) => k === kind) ?? choices[0];
  return (
    <>
    <div class="tool-bar station-bar" role="group" aria-label={t("toolBar.station")} style={{ "--mode": CLICK_MODE_COLOURS.station }}>
      <div class="tb-row">
        {hasKinds && kinds((k) => inClickOrder(() => (stationChoice.value = k)), " tb-wide")}
        {/* on a phone the kind is one button that opens the choices above the bar, as the track type; hidden when only Train is left (T-4481) */}
        {hasKinds && <button class="btn icon tb-narrow" aria-label={kindLabel} aria-expanded={open} style={{ color: KIND_COLOUR[kind] }} onClick={() => setOpen(!open)}><KindIcon /></button>}
        {/* T-5033, T-5251: under an explicit kind with no platforms (a BRT station, a port) the length and templates stay, greyed, so the bar does not move; Auto keeps them active */}
        <>
          <span class={"tb-wide" + (applies ? "" : " dim")}>{t("toolBar.platformLength")}</span>
          <Stepper value={carsText(Math.round(len.value / CAR_M))} wide disabled={!applies} label={t("toolBar.platformLengthLabel")} onStep={(s) => {
            const to = tram ? Math.max(TRAM_PLATFORM.min, Math.min(TRAM_PLATFORM.max, len.value + s * TRAM_PLATFORM.step)) : stepPlatform(len.value, s);
            if (to === len.value) return false;
            len.value = to;
            return undefined;
          }} />
          <StationTemplates disabled={!applies} />
        </>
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
  ];
  const n = stationTracks.value;
  return (
    <>
      <div class="group tb-count" role="group" aria-label={t("toolBar.platformTracks")}>
        {all.map(([k, label, I]) => (
          <button class={"btn icon" + (on === k ? " on" : "")} aria-label={label} aria-pressed={on === k} data-tip={label} disabled={disabled} onClick={() => (stationTemplate.value = k)}><I /></button>
        ))}
      </div>
      {wideTrack.value && <Stepper value={t("toolBar.stationTracks", { count: n })} wide count label={t("toolBar.stationTracksLabel")} disabled={disabled || on === "single"} tipValue={t("toolBar.stationTracksTip")} onStep={(s) => {
        const to = Math.max(2, Math.min(MAX_TRACKS, n + s));
        if (to === n) return false;
        stationTracksManual = true;
        stationTracks.value = to;
        return undefined;
      }} />}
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

/** The map's tool bar for the track, station, Delete and Select tools (the selection bar is `BlueprintBar`). */
export function MapToolBar() {
  const tl = tool.value;
  return tl === "track" ? <TrackBar /> : tl === "station" ? <StationBar /> : tl === "fares" ? <FareBar /> : tl === "blueprint" ? <SelectBar /> : tl === "delete" ? <DeleteBar /> : null;
}
