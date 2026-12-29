import { strokesFromDrawn } from "./trackStrokes";
import { worldToLocal } from "./geo";
import type { NetworkBuffers } from "./networkTypes";
import { stopsQueued, world } from "../game/world";
import { rgb } from "../game/palette";
import { editsSentCount, type Show } from "../game/pending";
import type { EditOp } from "../workers/protocol";
import { gameStamp, queryClock, SKIPPED_QUERY } from "../workers/clockClient";
import { pointerRead } from "../workers/oneRead";
import { drawnRows, lineRailsOf, pathTail } from "../workers/railPolylines";
import { edgesInStretches, edgesWithoutEnd, LINE_PATH_AHEAD } from "./lineAhead";
import { live } from "./live";

export type PathTarget =
  | Extract<Parameters<typeof queryClock>[0], { what: "editPath" }>
  | (Extract<Parameters<typeof queryClock>[0], { what: "platformReach" }> & { path: true });

/** The question whose answer is the line after the click that sends `op`; null where only the click works that out. A click
 * after a row of a stop list is one: with the place given, the line can have to double back, which takes far longer to work
 * out than a hover may. */
export function targetOf(op: EditOp): PathTarget | null {
  switch (op.op) {
    case "linePlace": return "station" in op || "edge" in op && (op.by ?? op.out) !== undefined ? null : { what: "editPath", op };
    case "toggleStop": return { what: "editPath", op };
    case "platformStop": return { what: "platformReach", line: op.line, station: op.station, side: op.side, place: op.place, path: true };
    default: return null;
  }
}

type PathRead = { game: number; after: number; target: PathTarget; data: Float64Array | null };
let read: PathRead | null = null;
let current: PathTarget | null = null;
let drawn: { data: Float64Array; net: NetworkBuffers } | null = null;

const identity = (p: Float64Array) => p;
const prefixOf = (target: PathTarget) => (target.what === "platformReach" ? 6 : 3);

/** What the pointer is over, as `pointerRead` and the held read name it. A track has one name however far along it the
 * pointer is, so moving along it costs one read. */
export const pointerAt = (t: PathTarget) =>
  Object.entries({ ...(t.what === "editPath" ? t.op : t), at: undefined, autoFast: undefined }).filter(([, v]) => v !== undefined).sort().join();

// The worker reads in message order.
function readFor(target: PathTarget) {
  if (!read || read.game !== gameStamp.peek() || read.after !== editsSentCount()) return null;
  return pointerAt(read.target) === pointerAt(target) ? read : null;
}

export function askPath(target: PathTarget, landed?: (data: Float64Array | null) => void) {
  pointerRead.ask(() => {
    if (readFor(target)) return;
    const request: PathRead = { game: gameStamp.peek(), after: editsSentCount(), target, data: null };
    read = request;
    return queryClock(target).then((data) => {
      if (data === SKIPPED_QUERY) {
        read = null;
        return data;
      }
      if (readFor(target) !== request) return;
      request.data = data;
      hoverPath();
      landed?.(data);
      return data;
    });
  }, "map", pointerAt(target));
}

export function isAsked(target: PathTarget): boolean {
  return readFor(target) !== null;
}

/** The dry click held for `target`: `code` and `at` its tier and reversal node or its refusal, `unjoined` as `DryClick`
 * has it (an `editPath`'s three), and whether the line has a route after it. `routed` is null for a click that doesn't go
 * through: a refused one, the crossover offer and missing money send no rows, a line without a route sends their header. */
export function hoverAnswer(target: PathTarget): { code: number; at: number; unjoined: boolean; routed: boolean | null } | null {
  const data = readFor(target)?.data;
  if (!data || data.length < 3) return null;
  const rows = pathTail(data, prefixOf(target))?.rows;
  return { code: data[0], at: data[1], unjoined: data[2] === 1, routed: rows ? rows.length > 1 : null };
}

export function hoverPath(target: PathTarget | null = current) {
  current = target;
  const overlay = live.overlay, net = overlay?.renderer.net;
  const data = target && readFor(target)?.data;
  const rows = target && data ? pathTail(data, prefixOf(target))?.rows : null;
  if (overlay && net && data && rows && rows.length > 1) {
    if (drawn?.data === data && drawn.net === net) return;
    const parts = drawnRows(lineRailsOf(rows, identity))
      .filter((r) => r.pts.length >= 6)
      .map((r) => ({ pts: worldToLocal(r.pts), lane: r.lane }));
    if (parts.length) {
      drawn = { data, net };
      overlay.renderer.setPreview(strokesFromDrawn(parts, false, true));
      overlay.invalidate();
      return;
    }
  }
  if (!drawn) return;
  drawn = null;
  overlay?.renderer.setPreview(null);
  overlay?.invalidate();
}

/** T-4114: a plain stop click's path at the click: the path the pointer read over the station since the last edit sent
 * (added or taken out; T-4097: so a click in a burst has its own), else an end stop taken out cuts the strokes back, only
 * with no other click out and the network drawn from the world's stops */
function stopPath(lineNum: number, station: number): Iterable<number> | null {
  const data = readFor({ what: "editPath", op: { op: "toggleStop", line: lineNum, station } })?.data;
  const edges = data ? pathTail(data, 3)?.edges : null;
  if (edges && edges.length) return edges;
  return withoutEnd(lineNum, station);
}

/** The strokes left once the line's end stop `station` goes (T-4114, T-4147); null for a stop between two, which keeps every stroke. */
function withoutEnd(lineNum: number, station: number): Iterable<number> | null {
  const r = live.overlay?.renderer, n = r?.net, w = world.peek();
  const line = w?.save.lines.find((l) => Number(l.id) === lineNum);
  // (a network older than the world has an earlier click's stops: its stretches are not these stops')
  if (!r || !n || !w || !line || r.netVersion !== w.version || stopsQueued.peek() > 1) return null;
  const stops = line.stops.map(Number), k = stops.indexOf(station);
  if (k < 0 || stops[0] === stops[stops.length - 1] || stops.indexOf(station, k + 1) >= 0) return null;
  return edgesWithoutEnd(n, lineNum, k, stops.length);
}

/** T-4147: the line ended at stop `index` cuts the strokes back to the stretches left, from the network drawn: only one that
 * holds the world's stops, as for a stop click. */
function cutBack(lineNum: number, index: number): Set<number> | null {
  const r = live.overlay?.renderer, n = r?.net, w = world.peek();
  const line = w?.save.lines.find((l) => Number(l.id) === lineNum);
  if (!r || !n || !w || !line || r.netVersion !== w.version || stopsQueued.peek() > 1) return null;
  const len = line.stops.length;
  if (len < 3 || line.stops[0] === line.stops[len - 1] || index < 0 || index >= len) return null;
  // the stops past the new end, toward the nearer end of the line, go (at least two stops stay)
  return index * 2 >= len - 1 ? (index >= 1 ? edgesInStretches(n, lineNum, 0, index) : null) : (index <= len - 2 ? edgesInStretches(n, lineNum, index, len - 1) : null);
}

const fields = (line: number, f: Record<string, unknown>): Show => ({ fields: new Map([[`line:${line}`, f]]) });

/** What a line edit shows at its click (game/editGuess.ts), or null. */
export function lineGuess(op: EditOp): Show | null {
  const bus = (line: number) => !!world.peek()?.lineStats[String(line)]?.bus;
  switch (op.op) {
    case "toggleStop": {
      if (!LINE_PATH_AHEAD || bus(op.line)) return null;
      const edges = stopPath(op.line, op.station);
      return edges ? { lines: new Map([[op.line, edges]]) } : null;
    }
    case "dropStop":
    case "endLineAt": {
      if (!LINE_PATH_AHEAD || bus(op.line)) return null;
      const edges = op.op === "dropStop" ? withoutEnd(op.line, op.station) : cutBack(op.line, op.index);
      return edges ? { lines: new Map([[op.line, edges]]) } : null;
    }
    // (a bus or ferry line has no strokes)
    case "removeLine": return bus(op.line) ? null : { lines: new Map([[op.line, null]]) };
    case "lineLook":
      return op.colour === undefined ? null : { colours: new Map([[op.line, rgb(op.colour)]]) };
    case "lineType": return fields(op.line, { type: op.type });
    case "lineTypes": return { fields: new Map(op.lines.map((id) => [`line:${id}`, { type: op.type }])) };
    case "lineOneWay": return fields(op.line, { oneWay: op.oneWay });
    case "lineExact": return fields(op.line, { exact: op.on });
    case "lineFareDist": return fields(op.line, { fareDist: op.dist });
    default: return null;
  }
}
