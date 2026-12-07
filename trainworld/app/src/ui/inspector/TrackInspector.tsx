// The track inspector (SPEC 8): what a piece of track is. T-3746: information only; a click on track makes it
// the pick too, and the selection bar at the top of the map holds every control (ui/Blueprint.tsx).

import { distance, levelLabel, money, speed, upkeepText } from "../../game/format";
import { selection, tool } from "../../game/ui";
import { t, tList, tSeries } from "../../i18n";
import { world } from "../../game/world";
import { sortLines } from "../../game/placeLineOrder";
import { createLine } from "../../game/lineActions";
import { moneyState } from "../../game/money";
import { edgeUpkeep } from "../../game/regionMoney";
import { trackBuilt } from "../../game/remove";
import { PieceLimit } from "./PieceLimit";
import { bpPicked, pickedTracks, pickPlace } from "../../game/blueprintPick";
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
  const e = w?.edges.find((e) => e.id === edge);
  if (!w || !e) return null;
  // T-3950: 4 tracks picked whole (the pick holds the double beside it too) are one panel: its title, and the cost,
  // upkeep and lines of all of them
  const picked = bpPicked.value.edges;
  const whole = picked.includes(e.id) && pairedIn(w, picked).has(e.id) ? w.edges.filter((x) => picked.includes(x.id)) : [e];
  // T-4024: one piece of three or more tracks is titled by its count too
  const four = whole.length > 1 || (e.tracks > 2);
  // T-3956: one track picked (the second click): its way as its title, the place it is part of under it
  const tracks = pickedTracks(bpPicked.value);
  const one = tracks?.find((o) => o.edge === e.id);
  if (tracks && one) return <OneTrackPanel e={e} slot={one.slot} tracks={tracks} />;
  const lines = linesOn(w.save.lines, whole);
  const lv = e.levelMin === e.levelMax ? t("trackInspector.level", { level: levelLabel(e.levelMin) }) : t("trackInspector.levels", { from: levelLabel(e.levelMin), to: levelLabel(e.levelMax) });
  const cost = whole.reduce((s, x) => s + x.cost, 0);
  const m = moneyState.value;
  const kind = e.kind ? (e.kind === 2 ? "streetTram" : "tram") : e.hsr ? "hsr" : e.tracks >= 2 ? "double" : "single";
  const movePlan = whole.map((x) => movePlanRootForEdge(w.movePlan, x)).find((x) => x !== null) ?? null;
  return (
    <>
      <div class="title">
        <span class="name" data-tip={touchInput.value ? undefined : t("trackInspector.shiftTip")}>{four ? t("trackInspector.nameTracks", { count: whole.reduce((n, x) => n + x.tracks, 0) }) : e.kind ? t(e.kind === 4 ? "trackInspector.nameBusway" : e.kind === 2 ? "trackInspector.nameStreetTram" : "trackInspector.nameTram") : t("trackInspector.name", { kind: e.hsr ? "hsr" : e.tracks === 2 ? "double" : "single" })}</span>
      </div>
      <div class="sub muted">
        {tSeries([distance(e.lengthM), ...(four && kind === "double" ? [] : [e.kind === 4 ? t("trackInspector.kindBusway") : t("trackInspector.kind", { kind })]), lv])}
      </div>
      <OnlyFor rows={whole} />
      <Built built={e.built} />
      {movePlan && <MovePlanActions root={movePlan.root} />}
      {!e.built && e.off && <p class="muted" data-tip={t("trackInspector.disabledTip")}>{t("trackInspector.disabled")}</p>}
      <ul class="rows top-speed">
        {e.kind !== 4 && <PieceLimit e={e} />}
        <Row label={t("trackInspector.slowest")}>{speed(Math.min(...whole.map((x) => x.vminKmh)))}</Row>
        <Row label={t("trackInspector.cost")}>{money(cost)}</Row>
        {m && (
          <Row label={t("trackInspector.upkeep")}>
            <span class="money-neg" data-tip={t("trackInspector.upkeepTip", { text: upkeepText(m, e.built ? t("trackInspector.upkeepLead") : t("trackInspector.upkeepLeadPlanned")) })}>
              {t("inspector.perDay", { value: money(whole.reduce((s, x) => s + edgeUpkeep({ ...x, built: true }, m), 0)) })}
            </span>
          </Row>
        )}
      </ul>
      <LinesHere e={e} lines={lines} />
    </>
  );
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
            <button class="btn icon" data-tip={t("trackInspector.newLineTip")} aria-label={t("trackInspector.newLine")} onClick={() => void createLine(e)}><Icon.plus /></button>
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

/** The lines (their sim numbers) track `slot` of `e` is open only to; null: open to any line. */
function purposeOf(e: TrackEdge, slot: number): number[] | null {
  const p = e.purpose;
  for (let k = 0; p && k + 1 < p.length; k += 2 + p[k + 1]) if (p[k] === slot) return p.slice(k + 2, k + 2 + p[k + 1]);
  return null;
}

/** T-3973: "Only for Line 4 and Line 5" where some of the tracks shown (`tracks`, else all of `rows`') are open only to some lines. */
function OnlyFor({ rows, tracks }: { rows: readonly TrackEdge[]; tracks?: readonly OneTrack[] }) {
  const w = world.value;
  if (!w) return null;
  const nums = new Set<number>();
  for (const x of rows) {
    for (let s = 0; s < x.tracks; s++) {
      if (!tracks || tracks.some((o) => o.edge === x.id && o.slot === s)) purposeOf(x, s)?.forEach((n) => nums.add(n));
    }
  }
  if (!nums.size) return null;
  return <div class="sub muted">{t("trackInspector.onlyFor", { lines: tList(w.save.lines.filter((l) => nums.has(l.num)).map((l) => l.name)) })}</div>;
}

/** T-3956: the panel of one track of a piece of two or more: "Eastbound track", "Part of double track" (or of more), its
 * length and level; T-3957: a traced track's whole length, its levels and slowest curve over all its pieces. Price
 * and upkeep stay the pieces', shown on the whole pick. */
function OneTrackPanel({ e, slot, tracks }: { e: TrackEdge; slot: number; tracks: readonly OneTrack[] }) {
  const w = world.value!;
  const place = placeTracks(w, pickPlace(bpPicked.value) ?? [e.id]);
  const count = place.length;
  const idx = place.findIndex((tr) => tr.edge === e.id && tr.slot === slot);
  const rows = w.edges.filter((x) => tracks.some((o) => o.edge === x.id));
  const lo = Math.min(...rows.map((x) => x.levelMin)) as Level, hi = Math.max(...rows.map((x) => x.levelMax)) as Level;
  const lv = lo === hi ? t("trackInspector.level", { level: levelLabel(lo) }) : t("trackInspector.levels", { from: levelLabel(lo), to: levelLabel(hi) });
  const dir = trackDir(e, slot);
  const bound = dir === null ? "both" : boundOf(w, e, dir);
  const title = count >= 2 && idx >= 0 ? t("stopMarkers.platformTrack", { num: idx + 1, bound }) : t("trackInspector.oneTrack", { bound });
  const movePlan = rows.map((x) => movePlanRootForEdge(w.movePlan, x)).find((x) => x !== null) ?? null;
  const lines = w.save.lines.filter((l) => {
    const rr = w.lineStats[l.id]?.runRows;
    return !!rr && tracks.some((o) => runsOnTrack(rr, o.edge, o.slot));
  });
  return (
    <>
      <div class="title">
        <span class="name">{title}</span>
      </div>
      <div class="sub muted">{tSeries([t("trackInspector.partOf", { count }), distance(rows.reduce((m, x) => m + x.lengthM, 0)), lv])}</div>
      <OnlyFor rows={rows} tracks={tracks} />
      {/* T-4847: a track added to constructed track is blueprint until Construct */}
      <Built built={rows.every((x) => trackBuilt(x, tracks.find((o) => o.edge === x.id)?.slot))} />
      {movePlan && <MovePlanActions root={movePlan.root} />}
      <ul class="rows top-speed">
        <Row label={t("trackInspector.slowest")}>{speed(Math.min(...rows.map((x) => x.vminKmh)))}</Row>
      </ul>
      <LinesHere e={e} lines={lines} />
    </>
  );
}
