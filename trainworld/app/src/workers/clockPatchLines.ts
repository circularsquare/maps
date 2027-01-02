// Pure line-patch helpers shared by the worker (`clockPatch.ts`) and page (`map/clickMap.ts`):
// decides which noted lines can be patched (moved paths, newly broken, gone, or new) and applies those patches.

import type { TrackApi } from "../wasm/track/sim";
import type { LineStatus } from "../game/types";
import { backPathOf, withWayBack } from "../map/runRows";
import type { ClockEdge, ClockLine, DrawnLineRow, PatchLine } from "./protocol";
import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";
import { LINE_BLUEPRINT } from "./railPolylines";

const ALL = 0xffffffff;

export function lineStatus(l: ClockLine): LineStatus {
  // The track already knows about a break while the service can still describe the previous edit.
  if (l.running) return "running";
  if (l.inactive) return "inactive";
  if (l.broken) return "broken";
  return l.ok || l.stops.length < 2 ? "planned" : "owed";
}

/** Whether the map draws the line: one with a service, or a rail line whose route is known while its trains are owed. */
export const drawnLine = (l: ClockLine) => l.ok || (!l.bus && l.path.length > 0 && lineStatus(l) === "owed");

/** Whether a line can run on its route as it stands, for one whose trains are owed: every piece of it, way back included,
 * is built (`pieces` by id), every station it stops at (`stops`, whether each is) and every track `rows` draw it on.
 * Before its rows are known, a piece with any planned track counts as unbuilt: the line may be on that one. */
export function routeBuilt(pieces: Iterable<number>, pieceOf: (id: number) => Pick<ClockEdge, "built" | "plannedSlots"> | undefined, stops: readonly (boolean | undefined)[], rows?: readonly Pick<DrawnLineRow, "flags">[]): boolean {
  if (!stops.every(Boolean)) return false;
  for (const id of pieces) {
    const e = pieceOf(id);
    if (!e?.built || (!rows && e.plannedSlots?.length)) return false;
  }
  return !rows?.some((q) => q.flags & LINE_BLUEPRINT);
}

/** Returned by `movedPaths` when owed services must settle before patching a mended, partly-built, or return-run line. */
export const NEED_SETTLE = "services owed";

export interface MovedLines {
  lines: PatchLine[];
  goneLines: number[];
  newLines: ClockLine[];
}

/** The paths of the lines noted since the last state read (`peek_noted_lines`, or `peek_edited_lines` while services are
 * owed) that differ from those the page holds (`postedLines`), plus deleted line ids (`goneLines`), lines newly broken by a delete (`broken: true`) and the whole rows
 * of lines the page does not hold (`newLines`, made by `newRow` from the line's `lines_info` entry as the next state read
 * makes them). Returns a miss reason string when the page cannot take the patch (or `NEED_SETTLE` when settling owed
 * services first can clear it), including when a noted line was already mutated by an earlier patch since the last full
 * state (`patchedLines`). */
export function movedPaths(api: TrackApi, postedLines: ReadonlyMap<number, ClockLine>, patchedLines?: ReadonlySet<number>, newRow?: (li: Float64Array, i: number) => ClockLine): MovedLines | string {
  // While answered edits owe their services, what those say of a line (ok and running,
  // its return run's stops) is from before the edits. Broken lines and non-bus lines with fewer than two stops
  // read as stopped at once. The path, stops and broken flag are current. A line only the train work moved waits for the state.
  const owed = api.owes(), noted = owed ? api.peek_edited_lines() : api.peek_noted_lines();
  if (noted[0] === ALL) return "every line noted";
  if (!noted.length) return { lines: [], goneLines: [], newLines: [] };
  const lines: PatchLine[] = [];
  const goneLines: number[] = [];
  const newLines: ClockLine[] = [];
  const index = new Map<number, number>();
  const li = api.lines_info_of(noted);
  for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) index.set(li[i], i);
  for (const id of noted) {
    if (patchedLines?.has(id)) return `line ${id} already patched`;
    const row = postedLines.get(id), i = index.get(id);
    if (!row) {
      // (one that came and went since the page's state: the page never held it)
      if (i === undefined) continue;
      // (a bus or ferry line's row brings its stops as nodes, which only a state read adds)
      if (!newRow || api.is_bus(id) || api.is_ferry(id)) return `line ${id} new`;
      if (owed) return NEED_SETTLE;
      newLines.push(newRow(li, i));
      continue;
    }
    if (i === undefined) { goneLines.push(id); continue; }
    const now = [li[i + LINE_COL.ok], li[i + LINE_COL.running]];
    const broken = api.line_broken(id);
    if (!row.broken && broken) { lines.push({ id, path: [...api.line_path(id)], broken: true }); continue; }
    if (owed && (row.bus || broken !== row.broken)) return NEED_SETTLE;
    // Only return stops need the line's stamp to avoid settling for an unchanged service.
    if (owed && (row.backStops?.length || row.backRun)) {
      if (api.line_moved(id)) return NEED_SETTLE;
      continue;
    }
    const path = api.line_path(id);
    const ok = now[0] === 1, running = now[1] === 1;
    // The state's row has a way back wherever the line has a service (`ok`), running or not. `line_run_rows` would name
    // pieces from before the edits while services are owed; the network's own path is already the next state's.
    const back = ok ? api.line_back_path(id) : [];
    if (ok === row.ok && running === row.running && same(path, row.path) && same(back, backPathOf(row.runRows))) continue;
    if (row.bus) return `line ${id} bus`;
    if (!same(api.line_stops(id), row.stops) || !same(api.line_back_stops(id), row.backStops ?? []) ||
        api.line_exact_asymmetric(id) !== !!row.backRun || (row.backRun && !same(api.line_back_run_stops(id), row.backRun))) return `line ${id}'s stops`;
    lines.push({
      id,
      path: [...path],
      ok,
      running,
      ...(back.length ? { back: [...back] } : {}),
    });
  }
  return { lines, goneLines, newLines };
}

/** Applies a `MapPatch`'s `lines`, `goneLines` and `newLines` (after the rest, in the model's order) onto `baseLines` for
 * the page's click world. */
export function applyLinePatch(baseLines: ClockLine[], patchLines: PatchLine[] = [], goneLines?: number[], newLines: ClockLine[] = []): ClockLine[] {
  const gone = new Set(goneLines);
  const paths = new Map(patchLines.map((l) => [l.id, l]));
  if (!(gone.size + paths.size + newLines.length)) return baseLines;
  const out: ClockLine[] = [];
  for (const l of baseLines) {
    if (gone.has(l.id)) continue;
    const q = paths.get(l.id);
    if (!q) { out.push(l); continue; }
    if (q.broken) { out.push({ ...l, broken: true, ok: false, running: false, inactive: undefined, path: q.path, runRows: undefined }); continue; }
    const runRows = withWayBack(l.runRows, q.back ?? []);
    out.push({ ...l, path: q.path, ...(runRows ? { runRows } : {}), ok: q.ok ?? l.ok, running: q.running ?? l.running });
  }
  out.push(...newLines);
  return out;
}

export interface LinePatchCheck {
  path?: number[];
  back?: number[];
  broken?: boolean;
  ok?: boolean;
  running?: boolean;
}

export interface LinePatchDiff {
  diffs: string[];
  deferBack?: number[];
}

/** Dev check (`clockClient.ts#checkPatched`): fields in which a patched line differs from a state's row, by name.
 * While services are owed and `patch.ok` is true, `runRows` can still carry the old service's way back, so `back` is
 * returned to compare once the settled state arrives; when `patch.ok` is false, `back` is `[]` and compared at once. */
export function linePatchDiffers(
  id: number,
  patch: LinePatchCheck,
  row: Pick<ClockLine, "path" | "runRows" | "broken" | "ok" | "running">,
  owed: boolean,
): LinePatchDiff {
  const diffs: string[] = [];
  let deferBack: number[] | undefined;
  if (patch.path !== undefined && !same(patch.path, row.path)) diffs.push(`line ${id}'s path: patch ${patch.path.length} pieces, state ${row.path.length}`);
  if (patch.back !== undefined) {
    if (owed && patch.ok) deferBack = patch.back;
    else {
      const stateBack = backPathOf(row.runRows);
      if (!same(patch.back, stateBack)) diffs.push(`line ${id}'s way back: patch ${patch.back.length} pieces, state ${stateBack.length}`);
    }
  }
  if (patch.broken !== undefined && patch.broken !== row.broken) diffs.push(`line ${id}'s broken: patch ${patch.broken}, state ${row.broken}`);
  if (patch.ok !== undefined && patch.ok !== row.ok) diffs.push(`line ${id}'s ok: patch ${patch.ok}, state ${row.ok}`);
  if (patch.running !== undefined && patch.running !== row.running) diffs.push(`line ${id}'s running: patch ${patch.running}, state ${row.running}`);
  return { diffs, ...(deferBack !== undefined ? { deferBack } : {}) };
}

const same = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};
