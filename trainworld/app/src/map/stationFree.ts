// T-3999: a station on track, placed on open ground (brought back from T-794/T-907, which T-1820 took out): the first
// click is one end of the platform, the second sets only its direction, and the station lays its own straight piece
// of track, the set station length plus FREE_MARGIN_M at each end, at the level and of the track type picked.

import { TRACK_SPECS } from "../game/trackKinds";
import { LEVEL_M } from "../game/types";
import { t as tr } from "../i18n";
import type { MapMouseEvent } from "maplibre-gl";
import { EARTH_R, lonGap } from "../game/frame";
import { lngLatToPack } from "../game/coords";
import { describeIssues } from "../game/issues";
import { length, moneyShort } from "../game/format";
import { buildLevel, stationLength, stationTrack, trackType } from "../game/ui";
import { buildMode } from "../game/buildMode";
import { edit, say, world } from "../game/world";
import type { StationAt } from "../workers/protocol";
import { drawnEdge } from "./networkEdges";
import { F_BAD, F_BLUEPRINT, F_PLACEMENT } from "./networkTypes";
import { strokesFromDrawnPiece } from "./trackStrokes";
import { platformSpans, stationLook, type PlatformSpan } from "./stationGeometry";
import { anchor, toLngLat, toLocal } from "./geo";
import { playBuild } from "./buildSound";
import { touchInput } from "./touch";
import type { Snap } from "./toolParts";
import type { Tools } from "./tools";
import { ahead } from "../game/pending";
import type { Naming } from "./stationTool";

/** The look (`stationLook`) of the station the tool places now. */
export const newLook = () => stationLook({ kind: stationTrack.peek().id });

/** the piece runs this far past each platform end: the track model wants a metre clear, and room for a later route
 * to join without a short piece at the end */
const FREE_MARGIN_M = 10;
/** the pointer this near the first end keeps the last heading */
const SAME_PX = 8;

type Free = Extract<Snap, { kind: "free" }>;

/** the first end once clicked, in degrees (local units go stale when the draw anchor moves); the heading of the last
 * station placed so (radians from east, ground) */
let first: { lng: number; lat: number } | null = null;
const firstAt = (): Free | null => {
  if (!first) return null;
  const [lx, ly] = toLocal(first.lng, first.lat);
  return { kind: "free", lx, ly };
};
let lastHeading = 0;
/** the worker's answer for the last piece asked about, and the piece drawn as the track preview (its key) */
let ans: { key: string; plat: number; ver: number | undefined; tracks: number; ok: boolean; why: string; cost: number; drawn?: { rails: Float32Array[]; offs: Float64Array } } | null = null;
let asked = "";
let drawn = "";

export const freeStarted = () => first !== null;
export const freeFirst = () => first;
/** whether the piece under the pointer would be placed (null: not known yet) */
export const freeOk = () => (ans && ans.key === asked ? ans.ok : null);

/** The first click on open ground: the platform's first end. */
export function freeStart(tk: Tools, h: Free) {
  const [lng, lat] = toLngLat(h.lx, h.ly);
  first = { lng, lat };
  ans = null;
  asked = "";
  tk.place();
}

/** Drop the first end and the piece's preview. */
export function freeCancel(tk: Tools) {
  first = null;
  ans = null;
  asked = "";
  clearPreview(tk);
}

function clearPreview(tk: Tools) {
  if (!drawn) return;
  drawn = "";
  tk.overlay.renderer.setPreview(null);
  tk.overlay.invalidate();
}

// T-4010: the kind picked decides, not the track tool's type (a tram stop is its own kind); only a train station
// follows it, between Regular and High speed
const pieceKind = () => (stationTrack.peek() === TRACK_SPECS.regular && trackType.peek() === "hsr" ? TRACK_SPECS.highSpeed : stationTrack.peek());

/** The heading from the first end towards the pointer. */
function heading(tk: Tools, a: Free): number {
  const p = tk.pointer;
  if (!p) return lastHeading;
  const [sx, sy] = tk.screen(a.lx, a.ly);
  if (Math.hypot(p.px - sx, p.py - sy) < SAME_PX) return lastHeading;
  const [lng0, lat0] = toLngLat(a.lx, a.ly);
  return Math.atan2(p.lat - lat0, lonGap(lng0, p.lng) * Math.cos((lat0 * Math.PI) / 180));
}

function piece(h: Free, phi: number) {
  const plat = stationLength.peek();
  const [lng0, lat0] = toLngLat(h.lx, h.ly);
  const cos = Math.cos((lat0 * Math.PI) / 180), deg = 180 / Math.PI;
  // T-5447: a tram stop's piece takes the track bar's count as a station's does
  const kind = pieceKind(), level = Math.max(buildLevel.peek(), kind.lowestLevel), tracks = Math.max(2, buildMode(true).count), z = level * LEVEL_M;
  // ground metres east and north of the first end to lng, lat
  const at = (e: number, n: number): [number, number] => [lng0 + (e / (EARTH_R * cos)) * deg, lat0 + (n / EARTH_R) * deg];
  const ce = Math.cos(phi), sn = Math.sin(phi);
  const s0 = -FREE_MARGIN_M, s1 = plat + FREE_MARGIN_M, sm = plat / 2;
  const a = at(s0 * ce, s0 * sn), b = at(s1 * ce, s1 * sn);
  const loc = (p: [number, number]) => toLocal(p[0], p[1]);
  const [ax, ay] = loc(a), [bx, by] = loc(b), [mx, my] = loc(at(sm * ce, sm * sn));
  const line = new Float32Array([ax, ay, z, bx, by, z]);
  const ways = [new Float32Array([mx, my, z, bx, by, z]), new Float32Array([mx, my, z, ax, ay, z])];
  const pa = lngLatToPack(...a), pb = lngLatToPack(...b);
  const stationAt: StationAt = { kind: "free", x0: pa.x, y0: pa.y, x1: pb.x, y1: pb.y, level, tracks, track: kind.id };
  const key = `${JSON.stringify(stationAt)}:${plat}:${world.peek()?.version}:${anchor().version}`;
  const hit = ans?.key === key ? ans.drawn : undefined;
  // Capture the drawn rails once here so `freeClick` can clear `ans` before calling `p.track(false)`.
  const drawnPiece = hit ? drawnEdge(false, line, hit.rails, hit.rails.map((_, i) => i)) : null;
  // T-4776 / T-5858: box span from the sim's station slot offsets (same width for any heading, so the newest answer for
  // this track count serves the next spot too).
  const offs = tracks > 2 && ans?.tracks === tracks && ans.drawn?.offs.length === tracks ? Array.from(ans.drawn.offs) : null;
  const span: PlatformSpan | null = offs ? (platformSpans(offs, Array.from({ length: tracks }, (_, k) => k))[0] ?? null) : null;
  /** the piece's track as the preview (`ghost`) or drawn ahead of the network */
  const track = (ghost: boolean, bad = false) =>
    strokesFromDrawnPiece(line, 0xffffffff, F_BLUEPRINT | (ghost ? F_PLACEMENT : 0) | (bad ? F_BAD : 0), tracks, 0, drawnPiece);
  const mid: Free = { kind: "free", lx: mx, ly: my };
  return { stationAt, plat, mid, track, ways, span, perM: 1 / cos, lengthM: s1 - s0, key, hasRails: !!drawnPiece };
}

/** After the first click: the station and its piece as they would be placed toward the pointer, the worker asked
 * whether it would be taken. `box` draws the platform ghost. */
export function freeGhost(tk: Tools, box: (lx: number, ly: number, ways: ArrayLike<number>[], perM: number, bad: boolean, plat: number, look: number, span: PlatformSpan | null) => void): { ok: boolean | null; why: string; text: string; mid: Free } | null {
  const freeAt = firstAt();
  if (!freeAt) return null;
  const p = piece(freeAt, heading(tk, freeAt));
  const ver = world.peek()?.version;
  if (asked !== p.key) {
    asked = p.key;
    tk.client.checkStation(p.stationAt, p.plat, (ok, issues, cost, _pick, _boxes, drawn) => {
      ans = { key: p.key, plat: p.plat, ver, tracks: p.stationAt.tracks, ok, why: ok ? "" : describeIssues(issues, undefined, true) || tr("tools.cannotPlace"), cost, drawn };
      if (first) tk.place();
    });
  }
  const a = ans?.key === p.key ? ans : null;
  const staleBad = !a && !!ans && !ans.ok && ans.plat === p.plat && ans.ver === ver;
  const bad = a?.ok === false || staleBad;
  const d = `${p.key}:${bad}:${p.hasRails}`;
  if (drawn !== d) {
    drawn = d;
    tk.overlay.renderer.setPreview(p.track(true, bad));
    tk.overlay.invalidate();
  }
  box(p.mid.lx, p.mid.ly, p.ways, p.perM, bad, p.plat, newLook(), p.span);
  return { ok: a ? a.ok : staleBad ? false : null, why: a ? a.why : staleBad ? ans!.why : "", text: a?.ok ? tr("tools.freePiece", { track: length(p.lengthM), cost: moneyShort(a.cost * 1e6) }) : "", mid: p.mid };
}

/** The instruction for the next click on open ground. */
export const freeHint = () => tr(first ? "tools.freeTurn" : "tools.freeStart", { touch: touchInput.peek() });

/** The second click: the station and its own piece of track, one edit. */
export async function freeClick(tk: Tools, e: MapMouseEvent, nameLater: (mid: { lx: number; ly: number }, phi: number) => Naming) {
  const h = firstAt();
  if (!h) return;
  tk.pointer = { px: e.point.x, py: e.point.y, lng: e.lngLat.lng, lat: e.lngLat.lat };
  const phi = heading(tk, h), p = piece(h, phi), bad = ans?.key === p.key && ans.ok === false;
  if (!bad) playBuild("station");
  first = null;
  ans = null;
  asked = "";
  lastHeading = phi;
  clearPreview(tk);
  // T-4146: the station and its piece drawn at the click, gone again if refused
  const shown = ahead(bad ? {} : { stations: [{ lx: p.mid.lx, ly: p.mid.ly, ways: p.ways, perM: p.perM, plat: p.plat, side: 0, look: newLook(), span: p.span }], track: [p.track(false)] });
  tk.place();
  // T-4214: sent at once, its name after it
  const naming = nameLater(p.mid, phi);
  const r = await shown.send(() => edit({ op: "addStation", at: p.stationAt, platform: p.plat, name: "", ticket: naming.ticket }, true, true, "click"));
  naming.placed(r.ok);
  if (r.ok) {
    tk.lastPlaced = toLngLat(p.mid.lx, p.mid.ly);
    void naming.name.then((name) => say(tr("tools.blueprintStation", { name })));
  } else if (r.issues.length) say(describeIssues(r.issues, undefined, true), true);
}
