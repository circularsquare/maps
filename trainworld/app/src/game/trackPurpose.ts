// Track purpose (T-3973): a track open only to some lines. Setting it sends the lines that ran on it and are not among
// them another way through the same stops, in the same edit. The player confirms the lines it moves first; a line with
// no other way refuses it.

import { t } from "../i18n";
import { queryClock } from "../workers/clockClient";
import { purposeLine } from "./issues";
import type { OneTrack } from "../map/trackPick";
import type { TrackEdge } from "./types";
import { ask } from "./ui";
import { edit, linesByNum, listedLines, say, stationsByNum, stopLabel, world } from "./world";
import { bpPicked, pickedTracks } from "./blueprintPick";

/** The lines (their sim numbers) track `slot` of `e` is open only to; null: open to any line. */
export function purposeOf(e: TrackEdge, slot: number): number[] | null {
  const p = e.purpose;
  for (let k = 0; p && k + 1 < p.length; k += 2 + p[k + 1]) if (p[k] === slot) return p.slice(k + 2, k + 2 + p[k + 1]);
  return null;
}

/** The tracks a pick's purpose is set on: the tracks picked one by one, else every track of the picked pieces. */
export function purposeTracks(): OneTrack[] {
  const p = bpPicked.value, one = pickedTracks(p);
  if (one) return one;
  const rows = new Map(world.value?.edges.map((e) => [e.id, e]));
  return p.edges.flatMap((id) => {
    const e = rows.get(id);
    return !e || e.kind === 4 ? [] : Array.from({ length: e.tracks }, (_, slot) => ({ edge: id, slot }));
  });
}

/** The rail lines the game has, by sim number, those that run on the picked pieces first. */
export function purposeLines(tracks: readonly OneTrack[]): { num: number; id: string; name: string; here: boolean }[] {
  const w = world.value;
  if (!w) return [];
  const here = new Set(w.edges.filter((e) => tracks.some((o) => o.edge === e.id)).flatMap((e) => e.lines));
  const rows = listedLines(w).filter((l) => !w.lineStats[l.id]?.bus).map((l) => ({ num: l.num, id: l.id, name: l.name, here: here.has(l.id) }));
  return [...rows.filter((l) => l.here), ...rows.filter((l) => !l.here)];
}

/** The lines every one of `tracks` is open only to; null where one is open to any line. */
export function sharedPurpose(tracks: readonly OneTrack[]): number[] | null {
  const rows = new Map(world.value?.edges.map((e) => [e.id, e]));
  let common: number[] | null = null;
  for (const o of tracks) {
    const e = rows.get(o.edge), set = e ? purposeOf(e, o.slot) : null;
    if (!set) return null;
    common = common ? common.filter((l) => set.includes(l)) : set;
  }
  return common;
}

/** Tracks open only to `lines` (sim numbers), or to any line (`any`): confirmed where it moves lines, refused naming a
 * line with no other way, one undo. */
export async function setTrackPurpose(tracks: readonly OneTrack[], lines: readonly number[], any: boolean) {
  if (!tracks.length) return;
  const edges = tracks.map((o) => o.edge), slots = tracks.map((o) => o.slot);
  const op = { op: "trackPurpose" as const, edges, slots, lines: [...lines], any };
  const d = await queryClock({ what: "trackPurpose", edges, slots, lines: [...lines], any });
  const w = world.peek();
  if (!w) return;
  const rows: { line: number; kind: number; stop: number }[] = [];
  for (let k = 0; d && k + 2 < d.length; k += 3) rows.push({ line: d[k], kind: d[k + 1], stop: d[k + 2] });
  const stuck = rows.find((r) => r.kind === 0);
  if (stuck) return say(purposeLine(stuck.line), true);
  const go = () => void edit(op);
  if (!rows.length) return go();
  const byNum = linesByNum(w), stations = stationsByNum(w);
  const stopName = (num: number) => { const st = stations.get(num); return st ? stopLabel(w, st.id) : t("world.station"); };
  ask.value = {
    text: t("trackPurpose.question", { any }),
    yes: t("trackPurpose.yes", { any }),
    no: t("oneWay.no"),
    run: go,
    lines: rows.map((r) => {
      const line = byNum.get(r.line)?.name ?? "";
      return { line: r.line, text: r.kind === 2 ? t("oneWay.platform", { line, station: stopName(r.stop) }) : t("oneWay.reroutes", { line }) };
    }),
  };
}
