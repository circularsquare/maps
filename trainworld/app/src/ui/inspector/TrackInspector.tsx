// The track inspector (SPEC 8): what a piece of track is. T-3746: information only; a click on track makes it
// the pick too, and the selection bar at the top of the map holds every control (ui/Blueprint.tsx).

import { isTram, kindOf, kindsOn, specOf, trackAt, trackKmh, TRACK_SPECS, trackLook } from "../../game/trackKinds";
import { distance, levelLabel, money, speed, upkeepHereLines } from "../../game/format";
import { lineUpkeepLines, trackUpkeepLines } from "../trackPrice";
import { selection, tool } from "../../game/ui";
import { t, tSeries } from "../../i18n";
import { tipKeys } from "../tip";
import { world } from "../../game/world";
import { sortLines } from "../../game/placeLineOrder";
import { BUS_KEY } from "../toolKeys";
import { newLineOn } from "../../game/lineActions";
import { moneyState } from "../../game/money";
import { edgeUpkeepHere } from "../../game/regionMoney";
import { edgeZone } from "../../game/regionRules";
import { zoneCountry } from "../../game/cities";
import { trackBuilt } from "../../game/remove";
import { kindTop, PieceLimit } from "./PieceLimit";
import { bpPicked, limitPieces, pickedState, pickedTracks, pickPlace, pickWorld } from "../../game/blueprintPick";
import { edgeOf } from "../../game/worldDiff";
import { boundOf, placeTracks, trackDir } from "../../game/oneTrack";
import type { Level, LineInput, TrackEdge } from "../../game/types";
import { runsOnTrack } from "../../map/runRows";
import { pairedIn, type OneTrack } from "../../map/trackPick";
import { movePlanRootForEdge } from "../../map/movePlan";
import { MovePlanActions } from "./MovePlanActions";
import { Built, Chip, Icon, Row } from "../widgets";
// Shift+click has no visible control, so its instruction is a tag (T-3746)
import { touchInput } from "../../map/touch";

export function TrackInspector({ edge }: { edge: number }) {
  const w = world.value;
  const current = pickWorld.value;
  const e = current && edgeOf(current, edge);
  if (!w || !e) return null;
  // T-3950: 4 tracks picked whole (the pick holds the double beside it too) are one panel: its title, and the cost,
  // upkeep and lines of all of them
  const picked = bpPicked.value.edges;
  const whole = picked.includes(e.id) && pairedIn(w, picked).has(e.id) ? limitPieces(bpPicked.value) : [e];
  // T-4024: one piece of three or more tracks is titled by its count too
  const four = whole.length > 1 || (e.tracks > 2);
  const types = new Set(whole.flatMap((x) => kindsOn(x).map(kindOf)));
  const mixed = types.has(TRACK_SPECS.regular.id) && types.has(TRACK_SPECS.highSpeed.id);
  const count = whole.reduce((n, x) => n + x.tracks, 0);
  // T-3956: one track picked (the second click): its way as its title, the place it is part of under it
  const tracks = pickedTracks(bpPicked.value);
  const one = tracks?.find((o) => o.edge === e.id);
  if (tracks && one) return <OneTrackPanel e={e} slot={one.slot} tracks={tracks} />;
  const lines = linesOn(w.save.lines, whole);
  const lv = e.levelMin === e.levelMax ? t("trackInspector.level", { level: levelLabel(e.levelMin) }) : t("trackInspector.levels", { from: levelLabel(e.levelMin), to: levelLabel(e.levelMax) });
  const cost = whole.reduce((s, x) => s + x.cost, 0);
  const m = moneyState.value;
  const spec = specOf(e);
  // train track is named by its count, every other kind by its look
  const look = trackLook(e);
  const kind = isTram(e) ? (spec === TRACK_SPECS.streetTram ? "streetTram" : "tram") : look !== "rail" ? look : e.tracks >= 2 ? "double" : "single";
  const movePlan = whole.map((x) => movePlanRootForEdge(w.movePlan, x)).find((x) => x !== null) ?? null;
  const paying = m ? whole.filter((x) => edgeUpkeepHere(w, { ...x, built: true }, m) > 0) : [];
  const upkeepLines = m ? [...trackUpkeepLines(paying, m), ...upkeepHereLines(paying.map((x) => zoneCountry(edgeZone(w, x))))] : [];
  const upkeepTip = upkeepLines.length ? [...(e.built ? [] : [t("trackInspector.upkeepOnce")]), ...upkeepLines, ...(m && lines.length ? lineUpkeepLines(e, m) : [])].join("\n") : undefined;
  return (
    <>
      <div class="title">
        <span class="name" data-tip={touchInput.value ? undefined : t("trackInspector.shiftTip")}>{mixed ? t("trackInspector.mixedTrain") : four ? t("trackInspector.nameTracks", { count }) : spec === TRACK_SPECS.busway ? t("trackInspector.nameBusway") : isTram(e) ? t(spec === TRACK_SPECS.streetTram ? "trackInspector.nameStreetTram" : "trackInspector.nameTram") : t("trackInspector.name", { kind })}</span>
      </div>
      <div class="sub muted">
        {tSeries([distance(e.lengthM), mixed ? (count > 2 ? t("trackInspector.nameTracks", { count }) : "") : spec === TRACK_SPECS.busway ? t("trackInspector.kindBusway") : four && kind === "double" ? t("trackInspector.kindTrain") : t("trackInspector.kind", { kind }), lv].filter(Boolean))}
      </div>
      <Built built={e.built} />
      {movePlan && <MovePlanActions root={movePlan.root} />}
      {!e.built && e.off && <p class="muted" data-tip={t("trackInspector.disabledTip")}>{t("trackInspector.disabled")}</p>}
      <ul class="rows top-speed">
        <PieceLimit e={e} />
        <SlowestRow pieces={whole} top={false} />
        <Row label={t("trackInspector.cost")}>{money(cost)}</Row>
        {m && (
          <Row label={t("trackInspector.upkeep")}>
            <span class="money-neg" data-tip={upkeepTip}>
              {t("inspector.perDay", { value: money(whole.reduce((s, x) => s + edgeUpkeepHere(w, { ...x, built: true }, m), 0)) })}
            </span>
          </Row>
        )}
      </ul>
      <LinesHere e={e} lines={lines} />
    </>
  );
}

/** What holds trains back on these pieces: the slowest one's curve or ramp, where that is under its kind's top
 * speed. `top`: no Top speed row is above, so the top speed shows here where nothing holds them. */
function SlowestRow({ pieces, top }: { pieces: readonly TrackEdge[]; top: boolean }) {
  // a curve names a tie with a ramp, as within a piece
  const slowest = pieces.reduce((a, b) => (b.vminKmh < a.vminKmh || (b.vminKmh === a.vminKmh && !b.slowRamp) ? b : a));
  const figure = speed(slowest.vminKmh);
  const held = figure !== speed(kindTop(slowest));
  if (!held && !top) return null;
  return <Row label={t(!held ? "trackInspector.topSpeed" : slowest.slowRamp ? "trackInspector.rampLimit" : "trackInspector.curveLimit")}>{figure}</Row>;
}

/** The lines on any of the pieces `rows`, whole. */
function linesOn(lines: readonly LineInput[], rows: readonly TrackEdge[]): LineInput[] {
  return lines.filter((l) => rows.some((x) => x.lines.includes(l.id)));
}

/** T-5693: a pick of several pieces while plain selecting selects nothing (the selection bar holds its controls), so
 * this panel shows what a piece's would that the bar does not: the lines on any of them. */
export function PickedTracksInspector() {
  const w = world.value, p = bpPicked.value;
  if (!w || tool.value !== "select" || p.stations.length || !p.edges.length) return null;
  return <LinesHere lines={linesOn(w.save.lines, w.edges.filter((x) => p.edges.includes(x.id)))} />;
}

/** The lines on the track a panel shows, each opening its line; with none and one piece `e`, a new line from the
 * stations on it. */
function LinesHere({ e, lines }: { e?: TrackEdge; lines: readonly LineInput[] }) {
  return (
    <>
      <div class="h">
        {t("trackInspector.linesHere")}
        {e && lines.length === 0 && (
          <span class="right">
            <button class="btn icon" data-tip={tipKeys(e.kind === 4 ? t("buildTab.busTip", { key: BUS_KEY.toUpperCase() }) : t("trackInspector.newLineTip"))} aria-label={t("trackInspector.newLine")} onClick={() => void newLineOn(e)}><Icon.plus /></button>
          </span>
        )}
      </div>
      <ul class="rows pick">
        {sortLines(lines).map((l) => (
          <li onClick={() => (selection.value = { kind: "line", line: l.id })}>
            <Chip line={l} />
            <span class="grow">{l.name}</span>
          </li>
        ))}
      </ul>
    </>
  );
}

/** T-3956: the panel of one track of a piece of two or more: "Eastbound track", "Part of double track" (or of more), its
 * length and level; T-3957: a traced track's whole length, its levels and speed limit over all its pieces. Price
 * and upkeep stay the pieces', shown on the whole pick. */
function OneTrackPanel({ e, slot, tracks }: { e: TrackEdge; slot: number; tracks: readonly OneTrack[] }) {
  const w = world.value!;
  const place = placeTracks(w, pickPlace(bpPicked.value) ?? [e.id]);
  const count = place.length;
  const idx = place.findIndex((tr) => tr.edge === e.id && tr.slot === slot);
  const rows = limitPieces({ edges: tracks.map(o => o.edge) });
  const lo = Math.min(...rows.map((x) => x.levelMin)) as Level, hi = Math.max(...rows.map((x) => x.levelMax)) as Level;
  const lv = lo === hi ? t("trackInspector.level", { level: levelLabel(lo) }) : t("trackInspector.levels", { from: levelLabel(lo), to: levelLabel(hi) });
  const dir = trackDir(e, slot);
  const bound = dir === null ? "both" : boundOf(w, e, dir);
  const picked = pickedState.value.tracks;
  // each picked track as its own type, which caps its speed
  const own = tracks.flatMap((o) => rows.filter((x) => x.id === o.edge).map((x) => {
    return { ...trackAt(x, o.slot), vminKmh: trackKmh(x, o.slot, x.vminKmh) };
  }));
  const title = picked > 1 ? t("trackInspector.nameTracks", { count: picked }) : count >= 2 && idx >= 0 ? t("stopMarkers.platformTrack", { num: idx + 1, bound }) : t("trackInspector.oneTrack", { bound });
  const movePlan = rows.map((x) => movePlanRootForEdge(w.movePlan, x)).find((x) => x !== null) ?? null;
  const lines = e.kind === 4
    ? linesOn(w.save.lines, rows)
    : w.save.lines.filter((l) => {
      const rr = w.lineStats[l.id]?.runRows;
      return !!rr && tracks.some((o) => runsOnTrack(rr, o.edge, o.slot));
    });
  return (
    <>
      <div class="title">
        <span class="name">{title}</span>
      </div>
      <div class="sub muted">{tSeries([t(specOf(trackAt(e, slot)) === TRACK_SPECS.regular ? "trackInspector.partOfTrain" : "trackInspector.partOf", { count }), distance(rows.reduce((m, x) => m + x.lengthM, 0)), lv])}</div>
      {/* T-4847: a track added to constructed track is blueprint until Construct */}
      <Built built={tracks.every((o) => rows.every((x) => x.id !== o.edge || trackBuilt(x, o.slot)))} />
      {movePlan && <MovePlanActions root={movePlan.root} />}
      <ul class="rows top-speed">
        {e.kind === 4 && <PieceLimit e={e} />}
        <SlowestRow pieces={own} top={e.kind !== 4} />
      </ul>
      <LinesHere e={e} lines={lines} />
    </>
  );
}
