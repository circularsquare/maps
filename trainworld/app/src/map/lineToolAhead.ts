import { pieceStrokes } from "./trackStrokes";
import type { NetworkBuffers } from "./networkTypes";
import { stopsQueued, world } from "../game/world";
import { rgb } from "../game/palette";
import { editsSentCount, type Show } from "../game/pending";
import type { EditOp } from "../workers/protocol";
import { gameStamp, queryClock } from "../workers/clockClient";
import { pointerRead } from "../workers/oneRead";
import { edgesInStretches, edgesWithoutEnd, LINE_PATH_AHEAD } from "./lineAhead";
import { live } from "./live";

export type PathTarget = Extract<Parameters<typeof queryClock>[0], { what: "clickPath" | "viaPath" }>;
type PathRead = { game: number; after: number; target: PathTarget; data: Float64Array | null };
let read: PathRead | null = null;
let current: PathTarget | null = null;
let drawn: { data: Float64Array; net: NetworkBuffers } | null = null;

// The worker reads in message order. Within a track slot, keep the first spot so movement along it costs one read.
function readFor(target: PathTarget) {
  if (!read || read.game !== gameStamp.peek() || read.after !== editsSentCount()) return null;
  const t = read.target;
  if (t.line !== target.line) return null;
  const same = t.what === "clickPath"
    ? target.what === t.what && t.station === target.station
    : target.what === t.what && t.edge === target.edge && t.slot === target.slot;
  return same ? read : null;
}

function askPath(target: PathTarget, landed?: () => void) {
  if (readFor(target)) return target;
  pointerRead.ask(() => {
    if (readFor(target)) return;
    const request: PathRead = { game: gameStamp.peek(), after: editsSentCount(), target, data: null };
    read = request;
    return queryClock(target).then((data) => {
      if (readFor(target) !== request) return;
      request.data = data;
      hoverPath();
      landed?.();
    });
  }, "map");
  return target;
}

export function hoverStop(line: number, station: number, landed?: () => void) {
  return askPath({ what: "clickPath", line, station }, landed);
}

export function hoverVia(line: number, spot: { edge: number; slot: number; at: number }) {
  return askPath({ what: "viaPath", line, ...spot });
}

export function hoverPath(target: PathTarget | null = current) {
  current = target;
  const overlay = live.overlay, net = overlay?.renderer.net;
  const data = target && readFor(target)?.data;
  if (overlay && net && data && data.length > 3) {
    if (drawn?.data === data && drawn.net === net) return;
    drawn = { data, net };
    overlay.renderer.setPreview(pieceStrokes(net, data.subarray(3), false, true));
  } else {
    if (!drawn) return;
    drawn = null;
    overlay?.renderer.setPreview(null);
  }
  overlay?.invalidate();
}

/** Dry-run `[tier, a, b]` for the hovered station (`a`: reversal node for tier 4, or `from`/`to` stations for tier 12), or null when unavailable or unused (-1). */
export function hoverTier(line: number, station: number): [number, number, number] | null {
  const data = readFor({ what: "clickPath", line, station })?.data;
  return data && data.length >= 3 && data[0] >= 0 ? [data[0], data[1], data[2]] : null;
}

/** T-4114: a plain stop click's path at the click: the path the pointer read over the station since the last edit sent
 * (added or taken out; T-4097: so a click in a burst has its own), else an end stop taken out cuts the strokes back, only
 * with no other click out and the network drawn from the world's stops */
function stopPath(lineNum: number, station: number): Iterable<number> | null {
  const data = readFor({ what: "clickPath", line: lineNum, station })?.data;
  if (data && data.length > 3) return data.subarray(3);
  const r = live.overlay?.renderer, n = r?.net, w = world.peek();
  const line = w?.save.lines.find((l) => Number(l.id) === lineNum);
  // (a network older than the world has an earlier click's stops: its stretches are not these stops')
  if (!r || !n || !w || !line || r.netVersion !== w.version || stopsQueued.peek() > 1) return null;
  const stops = line.stops.map(Number), k = stops.indexOf(station);
  if (k < 0 || stops[0] === stops[stops.length - 1] || stops.indexOf(station, k + 1) >= 0) return null;
  return edgesWithoutEnd(n, lineNum, k, stops.length);
}

/** T-4147: the group panel's stop edits, which keep the line's path: an end stop dropped (or the line ended at a stop) cuts the
 * strokes back to the stretches left, from the network drawn; a stop dropped between two keeps every stroke (null). Only a
 * network that holds the world's stops, as for a stop click. */
function cutBack(lineNum: number, index: number, drop: boolean): Set<number> | null {
  const r = live.overlay?.renderer, n = r?.net, w = world.peek();
  const line = w?.save.lines.find((l) => Number(l.id) === lineNum);
  if (!r || !n || !w || !line || r.netVersion !== w.version || stopsQueued.peek() > 1) return null;
  const len = line.stops.length;
  if (len < 3 || line.stops[0] === line.stops[len - 1] || index < 0 || index >= len) return null;
  if (drop) return index === 0 || index === len - 1 ? edgesWithoutEnd(n, lineNum, index, len) : null;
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
      const edges = cutBack(op.line, op.index, op.op === "dropStop");
      return edges ? { lines: new Map([[op.line, edges]]) } : null;
    }
    // (a bus or ferry line has no strokes)
    case "removeLine": return bus(op.line) ? null : { lines: new Map([[op.line, null]]) };
    case "lineLook":
      return op.colour === undefined ? null : { colours: new Map([[op.line, rgb(op.colour)]]) };
    case "lineFast": return fields(op.line, { fast: op.fast });
    case "lineOneWay": return fields(op.line, { oneWay: op.oneWay });
    case "lineExact": return fields(op.line, { exact: op.on });
    case "lineFareDist": return fields(op.line, { fareDist: op.dist });
    default: return null;
  }
}
