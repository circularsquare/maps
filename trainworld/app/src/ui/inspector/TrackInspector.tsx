// The track inspector (SPEC 8): what a piece of track is. T-3746: information only; a click on track makes it
// the pick too, and the selection bar at the top of the map holds every control (ui/Blueprint.tsx).

import { distance, levelLabel, money, speed, upkeepText } from "../../game/format";
import { selection } from "../../game/ui";
import { t, tSeries } from "../../i18n";
import { world } from "../../game/world";
import { createLine } from "../../game/lineActions";
import { moneyState } from "../../game/money";
import { edgeUpkeep } from "../../game/regionMoney";
import { PieceLimit } from "./PieceLimit";
import { bpPicked, pickedTracks, pickPlace } from "../../game/blueprintPick";
import { boundOf, placeTracks, trackDir } from "../../game/oneTrack";
import type { Level, TrackEdge } from "../../game/types";
import { pairedIn, type OneTrack } from "../../map/trackPick";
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
  const four = whole.length > 1 || (e.tracks > 2 && !e.crossover);
  // T-3956: one track picked (the second click): its way as its title, the place it is part of under it
  const tracks = pickedTracks(bpPicked.value);
  const one = tracks?.find((o) => o.edge === e.id);
  if (tracks && one) return <OneTrackPanel e={e} slot={one.slot} tracks={tracks} />;
  const lines = w.save.lines.filter((l) => whole.some((x) => x.lines.includes(l.id)));
  const lv = e.levelMin === e.levelMax ? t("trackInspector.level", { level: levelLabel(e.levelMin) }) : t("trackInspector.levels", { from: levelLabel(e.levelMin), to: levelLabel(e.levelMax) });
  // a crossover is one thing: both diagonals are priced, built and removed together (T-391)
  const other = e.crossover ? w.edges.find((x) => x.id === e.partner) : undefined;
  const cost = whole.reduce((s, x) => s + x.cost, 0) + (other?.cost ?? 0);
  const m = moneyState.value;
  const kind = e.crossover ? "crossover" : e.kind ? (e.kind === 2 ? "streetTram" : "tram") : e.hsr ? "hsr" : e.tracks >= 2 ? "double" : "single";
  return (
    <>
      <div class="title">
        <span class="name" data-tip={touchInput.value ? undefined : t("trackInspector.shiftTip")}>{four ? t("trackInspector.nameTracks", { count: whole.reduce((n, x) => n + x.tracks, 0) }) : e.kind && !e.crossover ? t(e.kind === 4 ? "trackInspector.nameBusway" : e.kind === 2 ? "trackInspector.nameStreetTram" : "trackInspector.nameTram") : t("trackInspector.name", { kind: e.crossover ? "crossover" : e.hsr ? "hsr" : e.tracks === 2 ? "double" : "single" })}</span>
      </div>
      <div class="sub muted">
        {tSeries([distance(e.lengthM), ...(four && kind === "double" ? [] : [e.kind === 4 && !e.crossover ? t("trackInspector.kindBusway") : t("trackInspector.kind", { kind })]), lv])}
      </div>
      <Built built={e.built} />
      {!e.built && e.off && <p class="muted" data-tip={t("trackInspector.disabledTip")}>{t("trackInspector.disabled")}</p>}
      <ul class="rows top-speed">
        {!e.crossover && e.kind !== 4 && <PieceLimit e={e} />}
        <Row label={t("trackInspector.slowest")}>{speed(Math.min(...whole.map((x) => x.vminKmh)))}</Row>
        <Row label={t("trackInspector.cost")}>{money(cost)}</Row>
        {!e.crossover && m && (
          <Row label={t("trackInspector.upkeep")}>
            <span class="money-neg" data-tip={t("trackInspector.upkeepTip", { text: upkeepText(m, e.built ? t("trackInspector.upkeepLead") : t("trackInspector.upkeepLeadPlanned")) })}>
              {t("inspector.perDay", { value: money(whole.reduce((s, x) => s + edgeUpkeep({ ...x, built: true }, m), 0)) })}
            </span>
          </Row>
        )}
      </ul>
      {lines.length > 0 && <div class="h">{t("trackInspector.linesHere")}</div>}
      {lines.length === 0 && (
        <div class="h">
          {t("trackInspector.linesHere")}
          <span class="right">
            <button class="btn icon" data-tip={t("trackInspector.newLineTip")} aria-label={t("trackInspector.newLine")} onClick={() => void createLine(e)}><Icon.plus /></button>
          </span>
        </div>
      )}
      <ul class="rows pick">
        {lines.map((l) => (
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
 * length and level; T-3957: a traced track's whole length, its levels and slowest curve over all its pieces. Price,
 * upkeep and lines stay the pieces', shown on the whole pick. */
function OneTrackPanel({ e, slot, tracks }: { e: TrackEdge; slot: number; tracks: readonly OneTrack[] }) {
  const w = world.value!;
  const count = placeTracks(w, pickPlace(bpPicked.value) ?? [e.id]).length;
  const rows = w.edges.filter((x) => tracks.some((o) => o.edge === x.id));
  const lo = Math.min(...rows.map((x) => x.levelMin)) as Level, hi = Math.max(...rows.map((x) => x.levelMax)) as Level;
  const lv = lo === hi ? t("trackInspector.level", { level: levelLabel(lo) }) : t("trackInspector.levels", { from: levelLabel(lo), to: levelLabel(hi) });
  const dir = trackDir(e, slot);
  return (
    <>
      <div class="title">
        <span class="name">{t("trackInspector.oneTrack", { bound: dir === null ? "both" : boundOf(w, e, dir) })}</span>
      </div>
      <div class="sub muted">{tSeries([t("trackInspector.partOf", { count }), distance(rows.reduce((m, x) => m + x.lengthM, 0)), lv])}</div>
      {/* T-4847: a track added to constructed track is blueprint until Construct (`plannedSlots`) */}
      <Built built={rows.every((x) => x.built && !x.plannedSlots?.includes(tracks.find((o) => o.edge === x.id)?.slot ?? -1))} />
      <ul class="rows top-speed">
        <Row label={t("trackInspector.slowest")}>{speed(Math.min(...rows.map((x) => x.vminKmh)))}</Row>
      </ul>
    </>
  );
}
