// Removing track, stations, flyovers and bus lines (T-096, T-1513): the delete tool and the inspectors'
// remove buttons. Blueprint goes at once (undoable); something constructed asks first in the centered
// modal (`ask`, ui/ToolNotes.tsx), because removing it is final and refunds nothing
// (SPEC 6.4). Train lines are removed from the Lines tab, not here; a bus line has no track to remove,
// so the delete tool takes its route and the line with it. A removal that changes a line asks
// too, built or not, naming each line and what happens to it (T-859).

import { queryClock } from "../workers/clockClient";
import type { EditOp } from "../workers/protocol";
import { t, tList } from "../i18n";
import { bigDistance, distance } from "./format";
import { deleteRun, noteDelete } from "./deleteHint";
import { ask, selection } from "./ui";
import { edit, linesByNum, say, stationsByNum } from "./world";
import { clickWorld } from "../map/clickMap";
import type { WorldView } from "./types";
import { edgeOf } from "./worldDiff";
import { adjacency, leaveAtConfirm } from "./blueprintPick";

/** `bus`: a bus line by its number, route and line together; `building` a station building by its id (T-2218). */
export type Removable = { kind: "track"; edge: number } | { kind: "station"; node: number } | { kind: "flyover"; node: number } | { kind: "bus"; line: number } | { kind: "building"; id: number };

/** Same platform margin as the removal planner in track/addtrack.rs. */
export const STATION_TRIM_MARGIN_M = 4;

/** Follow the remaining platform and stub length across short pieces. At a fork the worker decides
 * which slots continue, so the hover must ask it on any branch within reach. */
function anchorEnds(w: WorldView, on: Map<number, number[]>): Map<number, number> {
  const left = new Map<number, number>(), pending: number[] = [];
  const reach = (node: number, m: number) => {
    if (m > (left.get(node) ?? 0)) {
      left.set(node, m);
      pending.push(node);
    }
  };
  for (const [id, stations] of on) {
    const e = edgeOf(w, id);
    if (!e) continue;
    for (const station of stations) {
      const n = w.nodes.get(station)!;
      const radius = n.platform / 2 + STATION_TRIM_MARGIN_M;
      reach(e.a, radius - (n.anchorM ?? 0));
      reach(e.b, radius - (n.anchorM === undefined ? 0 : e.lengthM - n.anchorM));
    }
  }
  if (!pending.length) return left;
  const at = adjacency(w.edges);
  while (pending.length) {
    const node = pending.pop()!, m = left.get(node)!;
    for (const e of at.get(node) ?? []) reach(e.a === node ? e.b : e.a, m - e.lengthM);
  }
  return left;
}

/** Only the owning piece splits into selectable parts, even when its platform crosses joints. */
let anchored: { nodes?: WorldView["nodes"]; edges?: WorldView["edges"]; on: Map<number, number[]>; ends?: Map<number, number> } = { on: new Map() };
export function anchorsOn(w: WorldView): Map<number, number[]> {
  if (anchored.nodes !== w.nodes || anchored.edges !== w.edges) {
    const on = new Map<number, number[]>();
    for (const n of w.nodes.values()) if (n.anchor !== undefined && n.platform > 0 && !n.bus && !n.port) on.set(n.anchor, [...(on.get(n.anchor) ?? []), n.id]);
    anchored = { nodes: w.nodes, edges: w.edges, on };
  }
  return anchored.on;
}

export function nearStation(w: WorldView, edges: number[]): boolean {
  const on = anchorsOn(w);
  const st = (id: number) => (w.nodes.get(id)?.platform ?? 0) > 0 || (anchored.ends ??= anchorEnds(w, on)).has(id);
  return edges.some((id) => {
    const e = edgeOf(w, id);
    return !!e && (on.has(id) || st(e.a) || st(e.b));
  });
}

/** T-5446: the track removing piece `edge` takes, m, as the track model plans it (`removal_spans`, the delete tool's
 * hover too): one rule for a station at a joint, at a dead end or inside the piece; undefined where it refuses. */
async function plannedGoneM(edge: number): Promise<number | undefined> {
  const d = await queryClock({ what: "removalSpans", edges: [edge], parts: [], stations: [], one: true });
  if (!d || !(d[0] >= 0)) return undefined;
  let m = 0;
  for (let k = 0; k + 2 < d.length; k += 3) m += d[k + 2] - d[k + 1];
  return m;
}

/** T-2797: the station whose short end piece this is, or null: a piece from a station to a bare end
 * that a removal would only lay back. The track model's `holds_station` (links.rs) is the same rule. */
export function stationStub(edge: number): number | null {
  const w = clickWorld();
  const e = w && edgeOf(w, edge);
  if (!w || !e || e.a === e.b) return null;
  const bare = (id: number) => {
    const n = w.nodes.get(id);
    return n?.ports === 1 && !(n.platform > 0);
  };
  const id = bare(e.b) ? e.a : bare(e.a) ? e.b : -1, st = w.nodes.get(id);
  if (!st || !(st.platform > 0) || st.bus || st.port) return null;
  return e.lengthM <= (st.ports <= 1 ? st.platform : st.platform / 2) + 11 ? id : null;
}

/** T-1649: a delete of more than this much track, or more than a tenth of the network's, whichever
 * is less, asks first, blueprint or built. The floor keeps a young network's small deletes quiet. */
const BIG_DELETE_M = 50_000, BIG_DELETE_SHARE = 0.1, BIG_DELETE_FLOOR_M = 5_000;

export function isBigDelete(lengthM: number): boolean {
  const w = clickWorld();
  if (!w || lengthM <= 0) return false;
  const total = w.edges.reduce((s, e) => s + e.lengthM, 0);
  return lengthM > Math.max(BIG_DELETE_FLOOR_M, Math.min(BIG_DELETE_M, total * BIG_DELETE_SHARE));
}

/** T-4085, T-5430: whether track `slot` of piece `e` (any slot: the piece) is constructed: a track added to constructed
 * track stays blueprint until Construct (`plannedSlots`). */
export function trackBuilt(e: { built: boolean; plannedSlots?: number[] }, slot?: number): boolean {
  return e.built && !(slot !== undefined && e.plannedSlots?.includes(slot));
}

/** Whether piece `e` has track for Construct to build: a blueprint piece, or constructed track with tracks added to it. */
export const hasBlueprint = (e: { built: boolean; plannedSlots?: number[] }) => !e.built || !!e.plannedSlots?.length;

/** The question for a delete: a big one says how much goes. */
export function removeQuestion(what: string, built: boolean, big: boolean): { text: string; yes: string; no: string } {
  if (!big) return { text: t("remove.question", { what, built }), yes: t("remove.yes"), no: t("remove.no") };
  return { text: t("remove.questionBig", { what, built }), yes: t("remove.yesBig"), no: t("remove.noBig") };
}

/** What would go, in words ("1.2 km of track", "W 42nd St station", "the flyover"), and whether
 * it is constructed; null if it is not there any more. `goneM`: the track's length that goes, as the track model plans
 * the removal (T-4870), else the whole piece; `slot`, the one track of it that goes. */
export function describeRemovable(r: Removable, goneM?: number, slot?: number): { what: string; built: boolean } | null {
  const w = clickWorld();
  if (!w) return null;
  if (r.kind === "track") {
    const e = edgeOf(w, r.edge);
    const built = !!e && trackBuilt(e, slot);
    return e ? { what: t("remove.track", { length: distance(goneM ?? e.lengthM), built }), built } : null;
  }
  if (r.kind === "bus") {
    const l = linesByNum(w).get(r.line), b = l ? w.lineStats[l.id]?.bus : undefined;
    // T-2194: removing a ferry line keeps its ports and is undoable, so it asks nothing
    return l && b ? { what: l.name, built: b.built && !b.ferry } : null;
  }
  if (r.kind === "building") {
    const b = w.save.buildings?.find((x) => x.id === r.id);
    return b ? { what: t("remove.building", { name: b.name }), built: true } : null;
  }
  if (r.kind === "station") {
    const s = stationsByNum(w).get(r.node);
    return s ? { what: t("remove.station", { name: s.name, built: s.built }), built: s.built } : null;
  }
  const n = w.nodes.get(r.node);
  const built = (n?.builtPorts ?? 0) >= 3;
  return n?.flying ? { what: t("remove.flyover", { built }), built } : null;
}

export type LineEffects = { ok: true; lines: { line: number; text: string }[] } | { ok: false; lines: [] };

/** Ask before removing when built, big, any line is affected, or the line check could not answer (fail closed). */
export async function confirmRemove(what: string, built: boolean, big: boolean, checked: LineEffects, go: () => Promise<void>) {
  if (!built && !big && checked.ok && !checked.lines.length) return go();
  const lines = checked.ok ? checked.lines : [{ line: -1, text: t("remove.checkFailed") }];
  ask.value = { ...removeQuestion(what, built, big), run: () => void go(), lines };
}

/** What removing these does to lines (T-859), from the track model's trial of it: a row per line
 * that loses a stop, stops running, loses a waypoint, or reroutes off the removed track;
 * with `slots`, `at` is the station the tracks go through (T-5430). */
export async function lineEffects(edges: number[], stations: number[], parts?: number[], slots?: number[], at?: number, take?: boolean): Promise<LineEffects> {
  let d: Float64Array | null;
  try {
    d = await queryClock(take ? { what: "removal", edges, stations, slots, take: true } : { what: "removal", edges, stations, parts, slots, at });
  } catch {
    return { ok: false, lines: [] };
  }
  return removalEffects(d, stations);
}

export function removalEffects(d: Float64Array | null, stations: number[]): LineEffects {
  const w = clickWorld();
  if (!d || !w) return { ok: false, lines: [] };
  if (d[0] === 1) return { ok: true, lines: [] };
  if (d[0] !== 0) return { ok: false, lines: [] };
  const byNum = stationsByNum(w), lineOf = linesByNum(w);
  const out: { line: number; text: string }[] = [];
  for (let k = 1; k + 5 <= d.length; k += 5 + (d[k + 4] | 0)) {
    const l = lineOf.get(d[k]);
    if (!l) continue;
    const n = d[k + 4] | 0;
    const lost = [...new Set(d.subarray(k + 5, k + 5 + n))].map((s) => byNum.get(s)?.name ?? t("remove.someStation"));
    const loses = !!d[k + 1], breaks = d[k + 2] === 1, reroutes = d[k + 2] === 2, lostVias = d[k + 3] | 0;
    if (!loses && !breaks && !reroutes && !lostVias) continue;
    if (loses || breaks) {
      // Fall back when Rust emitted no stop IDs so the row is never dropped.
      const names = lost.length ? lost : [stations.length === 1 ? byNum.get(stations[0])?.name ?? t("remove.someStation") : t("remove.someStation")];
      const effect = loses && breaks ? "both" : loses ? "lose" : "stop";
      out.push({ line: l.num, text: t("remove.lineEffect", { effect, line: l.name, count: names.length, stations: tList(names) }) });
    } else if (lostVias) {
      out.push({ line: l.num, text: t("remove.lineViaEffect", { line: l.name, count: lostVias }) });
    } else {
      out.push({ line: l.num, text: t("oneWay.reroutes", { line: l.name }) });
    }
  }
  return { ok: true, lines: out };
}

function opOf(r: Removable): EditOp {
  if (r.kind === "track") return { op: "removeEdge", edge: r.edge };
  if (r.kind === "station") return { op: "removeStation", node: r.node };
  if (r.kind === "bus") return { op: "removeLine", line: r.line };
  if (r.kind === "building") return { op: "removeBuilding", id: r.id };
  return { op: "flying", node: r.node, flying: false };
}

/** The selection is the thing removed, where that is no track or station (`leaveAtConfirm` tells those). */
function selected(r: Removable): boolean {
  const s = selection.peek();
  if (r.kind === "bus") return (s?.kind === "line" || s?.kind === "train") && linesByNum(clickWorld()!).get(r.line)?.id === s.line;
  if (r.kind === "building") return s?.kind === "building" && s.id === r.id;
  return false;
}

/** T-2763: what the page knows of drawn track, handed over by main.ts: whether any line is drawn over an edge. */
let hider: { onLine: (edge: number) => boolean } | null = null;
export function setTrackHider(h: typeof hider) {
  hider = h;
}

/** Remove it: at once if blueprint and no line changes, else after a modal confirmation (`now`, a
 * Shift+click, skips the question: T-4068). `goneM`: the track's length that goes as the delete tool's hover showed it
 * (T-4870), for the question and the notice. Track and stations go from the screen at the click (or the confirmation)
 * and from the model when the worker answers (T-2763, T-4146: 0.7-1.5 s on a big save); a refusal brings them back. */
export async function removeThing(r: Removable, now = false, goneM?: number) {
  const cw = clickWorld();
  const e = r.kind === "track" ? cw?.edges.find((x) => x.id === r.edge) : undefined;
  // (a station at an end of the piece or inside it keeps some of it, as the delete tool's hover shows)
  const touches = !!e && !!cw && nearStation(cw, [e.id]);
  if (e && touches && goneM === undefined) goneM = await plannedGoneM(e.id);
  const d = describeRemovable(r, goneM);
  if (!d) return;
  const go = async () => {
    ask.value = null;
    const row = deleteRun();
    const back = leaveAtConfirm(r.kind === "track" ? [r.edge] : [], r.kind === "station" ? [r.node] : [], selected(r));
    // T-4146: track and stations gone at the click, the lines over them as the page can tell (map/stationAhead.ts)
    const a = await edit(opOf(r), false, false, "click");
    if (!a.ok) {
      back();
      if (!a.issues.length) say(t("remove.failed"), true);
      return;
    }
    noteDelete(row);
    say(t("remove.done", { what: d.what }));
  };
  if (now) return go();
  const goes = goneM ?? e?.lengthM ?? 0;
  const big = !!e && isBigDelete(goes);
  // nothing a line or a station hangs on: no side effects to ask the worker about
  if (r.kind === "track" && e && cw && !d.built && !big && !touches && hider && !hider.onLine(r.edge)) return go();
  const checked: LineEffects = r.kind === "flyover" || r.kind === "bus" || r.kind === "building" ? { ok: true, lines: [] } : await lineEffects(r.kind === "track" ? [r.edge] : [], r.kind === "station" ? [r.node] : []);
  return confirmRemove(big ? t("remove.track", { length: bigDistance(goes), built: d.built }) : d.what, d.built, big, checked, go);
}
