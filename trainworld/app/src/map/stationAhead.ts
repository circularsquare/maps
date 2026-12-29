// T-4146: what a station or delete edit shows at the click (stream B of T-4144), until the network holding it is set
// (game/pending.ts draws it). Each guess is made from what the page holds: the drawn network, the world, the station
// tool's ghost. The worker's word (workers/clockWordStations.ts) replaces a guess's lines where they differ.

import { linesByNum, world } from "../game/world";
import { shown, type Show } from "../game/pending";
import type { StationInput } from "../game/types";
import type { EditOp, StationBox } from "../workers/protocol";
import { live } from "./live";
import { edgesWithoutEnd } from "./lineAhead";
import { stationIndexOf } from "./networkEval";
import type { NetworkBuffers } from "./networkTypes";
import { oneBox, stationSpans } from "./trackStrokes";
import { reversed, waysThrough, ST_ONE, ST_LOOK, ST_ONE_NEG, ST_SPAN, ST_TRAM } from "./stationGeometry";

/** the network's station flag for a blueprint station */
const ST_BLUEPRINT = 2;

/** The record the panels read a station's pending figures by. */
export const stationRecord = (node: number) => `station:${node}`;

/** Station `node` removed: it is hidden, and a line it ended loses the stretch to it (the drawn network's
 * `edgesWithoutEnd`); a line stopping there part way keeps its strokes (it is routed on the same track, T-859) until
 * the word says otherwise. */
export function stationGoneShow(n: NetworkBuffers | null, node: number): Show {
  const w = world.peek(), lines = new Map<number, Iterable<number> | null>();
  if (w && n) for (const l of linesByNum(w).values()) {
    const stops = l.stops.map(Number), k = stops.indexOf(node);
    if (k < 0 || (k !== 0 && k !== stops.length - 1) || w.lineStats[l.id]?.bus) continue;
    const keep = edgesWithoutEnd(n, l.num, k, stops.length);
    if (keep) lines.set(l.num, keep);
  }
  return { hideStations: [node], lines };
}

/** Track `edge` removed: hidden, with the lines over it, until the word says where
 * they are routed instead. */
export function trackGoneShow(edge: number): Show {
  return { hideEdges: [edge] };
}

/** Station `node` as drawn in `n` with `changes` to its box (`plat` metres, `built`; `side`, the side of its axis its
 * one platform is on in place of its laid faces, 0 none), laid along the drawn track at its node as the station tool's
 * ghost is; null where it is not drawn. */
export function drawnBox(n: NetworkBuffers, node: number, changes: { plat?: number; side?: number; built?: boolean }): StationBox | null {
  const w = world.peek(), i = stationIndexOf(n, String(node)), nd = w?.nodes.get(node);
  if (!w || !nd || i < 0) return null;
  // (T-4671: a station inside a piece has no track end at it: the two ways out of its place along that piece)
  const piece = nd.anchor !== undefined ? n.edgePts.get(nd.anchor) : undefined;
  const ways: ArrayLike<number>[] = piece ? waysThrough(piece, n.stations[i * 3], n.stations[i * 3 + 1]) : w.edges.filter((e) => e.a === node || e.b === node).flatMap((e) => {
    const p = n.edgePts.get(e.id);
    return p ? [e.a === node ? p : reversed(p)] : [];
  });
  if (!ways.length) return null;
  const f = Math.round(n.stations[i * 3 + 2]);
  const side = (f & ST_ONE) === 0 ? 0 : (f & ST_ONE_NEG) !== 0 ? -1 : 1;
  // (T-4857, T-5063, T-5429: one box per contiguous run of tracks on pieces of 3 or more / spread / wide)
  const slotPiece = nd.anchor ?? nd.slotsOn;
  const ae = slotPiece !== undefined ? w.edges.find((e) => e.id === slotPiece) : undefined;
  const slotPts = slotPiece !== undefined ? n.edgePts.get(slotPiece) : undefined;
  const end = !piece && ae && slotPts ? { first: ways[0], pts: slotPts, atA: ae.a === node } : undefined;
  // (T-5891: one box where the map draws one, or on the side `changes` holds, from the drawn side where no face says)
  const want = changes.side ?? side, look = f & ST_LOOK, tram = look === ST_TRAM;
  const one = want ? oneBox(changes.side !== undefined ? { ...nd, faces: undefined } : nd, () => want, tram, end) : null;
  const spans = one ? [one.span] : stationSpans(nd.slotOffs, nd.slots, (f & ST_SPAN) !== 0, end, nd.lineOffs, nd.faces, { lat: nd.lat, beside: nd.beside, tram });
  return { lx: n.stations[i * 3], ly: n.stations[i * 3 + 1], ways, perM: 1 / Math.cos((nd.lat * Math.PI) / 180), plat: changes.plat ?? nd.platform, side: one?.side ?? 0, look, built: changes.built ?? ((f & ST_BLUEPRINT) === 0), ...(spans.length ? { spans } : {}) };
}

/** T-5159: blueprint preview box for a constructed station with held platform edges (`PlatformPicture` `right`, `edges`). */
export function heldStationBox(n: NetworkBuffers | null, node: number, right: number, edges: number, rows: number): StationBox | null {
  if (!n) return null;
  const i = stationIndexOf(n, String(node));
  if (i < 0) return null;
  if (rows === 1 && n.stationAxis) {
    const up = (edges & 3) > 0, down = (edges >> 2) > 0;
    const ax = n.stationAxis[i * 2], ay = n.stationAxis[i * 2 + 1];
    const sameWay = ax * Math.cos(right) - ay * Math.sin(right) >= 0;
    if (up && down) return drawnBox(n, node, { side: 0, built: false });
    if (up) return drawnBox(n, node, { side: sameWay ? -1 : 1, built: false });
    if (down) return drawnBox(n, node, { side: sameWay ? 1 : -1, built: false });
  }
  return drawnBox(n, node, { built: false });
}

/** Station `node`'s platform set to `platform` m for `cost` (US$M): the panel's figure, and its box drawn at that length
 * in place of the drawn one. */
export function platformShow(n: NetworkBuffers | null, node: number, platform: number, cost: number): Show {
  const out: Show = { fields: new Map([[stationRecord(node), { platform }]]), cost };
  const box = n ? drawnBox(n, node, { plat: platform }) : null;
  if (box) Object.assign(out, { stations: [box], hideStations: [node] });
  return out;
}

/** The station panel's other figures at the click, by station node (one track or both, the way of a one-track station,
 * upgrades: `StationInput`'s fields), for `cost` (US$M). */
export function fieldsShow(fields: [node: number, fields: { one?: number; oneHeading?: number; upgrades?: number }][], cost = 0): Show {
  return { fields: new Map(fields.map(([node, f]) => [stationRecord(node), f])), cost };
}

/** Station `s` as the panels show it: its figures still on their way to the world (`fieldsShow`, `platformShow`) in place. */
export function shownStation(s: StationInput): StationInput {
  const r = stationRecord(s.num);
  const length = shown(r, "platform", s.length), one = shown(r, "one", s.one), oneHeading = shown(r, "oneHeading", s.oneHeading), upgrades = shown(r, "upgrades", s.upgrades);
  return length === s.length && one === s.one && oneHeading === s.oneHeading && upgrades === s.upgrades ? s : { ...s, length, one, oneHeading, upgrades };
}

/** What a station or delete edit shows at its click (game/editGuess.ts), or null. Its price, where the panel quoted one,
 * is the caller's (`ahead({ cost })`); a platform's comes with the worker's word. */
export function stationGuess(op: EditOp): Show | null {
  const net = () => live.overlay?.renderer.net ?? null;
  switch (op.op) {
    case "removeStation": return stationGoneShow(net(), op.node);
    case "removeEdge": return trackGoneShow(op.edge);
    case "stationProps": {
      // (a rename alone is answered with its rows and no network, which a box drawn ahead would wait for)
      const nd = world.peek()?.nodes.get(op.node);
      return nd && op.platform !== shown(stationRecord(op.node), "platform", nd.platform) ? platformShow(net(), op.node, op.platform, 0) : null;
    }
    case "stationTracks": return fieldsShow([[op.node, { one: op.one ? 2 : 0 }]]);
    case "stationWay": return fieldsShow([[op.node, { one: 1, oneHeading: op.heading }]]);
    case "stationUpgrade": {
      const byNum = new Map((world.peek()?.save.stations ?? []).map((s) => [s.num, s]));
      return fieldsShow(op.nodes.flatMap((num) => {
        const s = byNum.get(num);
        if (!s) return [];
        const was = shown(stationRecord(num), "upgrades", s.upgrades) ?? 0;
        return [[num, { upgrades: op.on ? was | op.bit : was & ~op.bit }]];
      }));
    }
    default: return null;
  }
}
