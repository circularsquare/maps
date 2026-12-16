// One-way single track (T-3094): setting it sends the lines that ran the other way through the same
// stops another way, in the same edit. The player confirms the lines it changes first; a line with
// no other way is listed as stopping.

import { queryClock } from "../workers/clockClient";
import { t } from "../i18n";
import { distance } from "./format";
import { edgesById } from "./stops";
import type { WorldView } from "./types";
import type { EditOp } from "../workers/protocol";
import { ask } from "./ui";
import { edit, linesByNum, say, stationsByNum, stopLabel, world } from "./world";

export type BrokenReason = "trackGone" | "otherWay" | "noRoute" | "noTurn" | "noLap";

/** Why a broken line cannot run: sim `check_line` reported no turnback (`noTurn`) or no return lap on a both-ways
 * loop (`noLap`), an edge in its non-empty path was deleted (`trackGone`), an edge in its path runs one way against
 * it (`otherWay`), or its stops have no valid route while its track is intact (`noRoute`, e.g. empty path after an
 * exact-stop removal). */
export function brokenReason(w: WorldView, path: readonly number[], issue?: string): BrokenReason {
  if (issue === "NoWayBack") return "noTurn";
  if (issue === "NoLapBack") return "noLap";
  if (!path.length) return "noRoute";
  const edges = edgesById(w);
  let against = false;
  for (const p of path) {
    const e = edges.get(p >> 1);
    if (!e) return "trackGone";
    if (e.oneWay && e.oneWay !== (p & 1) + 1) against = true;
  }
  return against ? "otherWay" : "noRoute";
}

/** Run edges one way (`dir` 1 a to b, 2 b to a), both ways pinned (3), or the way their run takes (0): one
 * confirmation listing the lines it re-routes, one undo. */
export async function setOneWays(set: readonly { edge: number; dir: 0 | 1 | 2 | 3 }[], reverse = false, off = false) {
  if (!set.length) return;
  const edges = set.map((s) => s.edge), dirs = set.map((s) => s.dir);
  const how = reverse ? "reverse" : off ? "both" : dirs.every((x) => x === 0) ? "auto" : "one";
  return confirmWays(queryClock({ what: "oneWays", edges, dirs }), queryClock({ what: "oneWayReach", edges }), edges, how, { op: "oneWays", edges, dirs }, reverse, off);
}

/** T-4038: tracks of double track (`slot` from the left looking a to b) run one way (`way` 1 a to b, 2 b to a), both
 * ways (3) or by the running side (0), spread along each track to the junctions: confirmed and undone as
 * `setOneWays`. */
export async function setTrackWays(set: readonly { edge: number; slot: number; way: 0 | 1 | 2 | 3 }[], reverse = false, off = false) {
  if (!set.length) return;
  const edges = set.map((s) => s.edge), slots = set.map((s) => s.slot), ways = set.map((s) => s.way);
  const how = reverse ? "reverse" : off ? "both" : "one";
  return confirmWays(queryClock({ what: "trackWays", edges, slots, ways }), queryClock({ what: "trackWayReach", edges, slots }), edges, how, { op: "trackWays", edges, slots, ways }, reverse, off);
}

/** The lines a way change moves (`d`, three numbers a row: line, kind 0 it has no other way, 1 it takes another, 2 it
 * stops at another platform at the stop after), asked about first (a line with no other way is listed as stopping); the
 * notice says how far the way spread (`reach`, the pieces it set) where it went past the pieces `edges`. */
async function confirmWays(effects: Promise<Float64Array | null>, spreadTo: Promise<Float64Array | null>, edges: readonly number[], how: string, op: EditOp, reverse: boolean, off: boolean) {
  const [d, reach] = await Promise.all([effects, spreadTo]);
  const w = world.peek();
  if (!w) return;
  const rows: { line: number; kind: number; stop: number }[] = [];
  for (let k = 0; d && k + 2 < d.length; k += 3) rows.push({ line: d[k], kind: d[k + 1], stop: d[k + 2] });
  // T-3957: the way spreads along the track to the junctions; the notice says how far when it went past the pick
  const asked = new Set(edges), lengths = new Map(w.edges.map((e) => [e.id, e.lengthM]));
  const spread = reach ? [...reach].some((e) => !asked.has(e)) : false;
  const lengthM = reach ? [...reach].reduce((m, e) => m + (lengths.get(e) ?? 0), 0) : 0;
  const go = async () => {
    const a = await edit(op);
    if (!a.ok && !a.issues.length) say(t("oneWay.noChange"), true);
    else if (a.ok && spread) say(t("oneWay.spread", { how, length: distance(lengthM) }));
  };
  if (!rows.length) return go();
  const byNum = linesByNum(w), stations = stationsByNum(w);
  const stopName = (num: number) => { const st = stations.get(num); return st ? stopLabel(w, st.id) : t("world.station"); };
  ask.value = {
    text: off ? t("oneWay.questionOff") : t("oneWay.question", { reverse }),
    yes: off ? t("oneWay.yesOff") : t("oneWay.yes", { reverse }),
    no: t("oneWay.no"),
    run: go,
    lines: rows.map((r) => {
      const line = byNum.get(r.line)?.name ?? "";
      const text = r.kind === 0
        ? t("remove.lineEffect", { effect: "stop", line, count: 0, stations: "" })
        : r.kind === 2
          ? t("oneWay.platform", { line, station: stopName(r.stop) })
          : t("oneWay.reroutes", { line });
      return { line: r.line, text };
    }),
  };
}

export const setOneWay = (edge: number, dir: 0 | 1 | 2 | 3, reverse = false, off = false) => setOneWays([{ edge, dir }], reverse, off);
