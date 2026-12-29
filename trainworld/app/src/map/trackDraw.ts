// Track drawing, segment placement, chaining, and ghost previews (T-5108, moved out of tools.ts).

import { t as tr } from "../i18n";
import { type MapMouseEvent } from "maplibre-gl";
import { lngLatToPack, packToLngLat } from "../game/coords";
import { distance, money } from "../game/format";
import { buildMode } from "../game/buildMode";
import { metresBetween } from "../game/frame";
import { describeIssues } from "../game/issues";
import { autoRamp, buildWaysFor, trackSettings, trackType, designSpeed, flyoverSpeed, keepPlacing, previewSlotWays, singleTrack, snapRealTram, snapRoads, snapStreets, snapping, tool, trackGhostRefusal, drawingSpacing } from "../game/ui";
import { drawingSpec, TRACK_SPECS } from "../game/trackKinds";
import { edgesNear } from "./snapIndex";
import { clickWorld } from "./clickMap";
import { edit, say } from "../game/world";
import { type PiInput, type RouteEnd, type RouteTrackPick } from "../workers/protocol";
import { type PreviewAnswer } from "../workers/clockClient";
import { kAtY, toLngLat, toLocal } from "./geo";
import { endHeading } from "./curveCircle";
import { ahead, asRun, editsSentCount, lastSentSeq, type Ahead } from "../game/pending";
import { facing, ghostTangent, laidStrokes, leaveOf, LOCAL_PX, sameRoute, type Leave, type TangentSpec } from "./ghostLocal";
import type { Strokes } from "./networkTypes";
import { ghostChevrons, strokeLook, strokesFromPreview } from "./trackStrokes";
import { type RealClick, type RealRoute } from "./realSnap";
import { type StreetClick, type StreetRoute } from "./streetSnap";
import { touchInput } from "./touch";
import { playBuild } from "./buildSound";
import { HELD_NEAR_PX, HELD_START_PX, MAX_PIECE_KM, WAIT_MS, doubleClick, placedAt, standInPts, tooFarText, type LngLatish, type Placed, type Snap } from "./toolParts";
import { clickWaiting, tryClicks } from "./toolWait";
import type { Tools } from "./tools";
import { besideFor, edgeById, nearestWindow, onStart } from "./trackSnap";

export function trackClick(tk: Tools, e: MapMouseEvent) {
  // T-445: a double click ends a run; its first click placed the last segment
  if (doubleClick(e.originalEvent) && (tk.placing || tk.chain.length)) {
    if (tk.placing) tk.endRun = true;
    else tk.reset();
    return;
  }
  let s = tk.snap(e.point.x, e.point.y, e.lngLat);
  if (!tk.start) {
    // T-727d: on open ground near a real line the start goes on the line (the ring)
    const ring = snapping.peek() ? tk.real.ring(e.point.x, e.point.y) : null;
    if (ring && s.kind === "free") {
      const [lx, ly] = toLocal(ring[0], ring[1]);
      s = { kind: "free", lx, ly };
    }
    // T-2927: with the street snap on, open ground near a street starts on it
    if (tk.street.isOn && s.kind === "free") {
      const [lx, ly] = toLocal(...tk.street.landing(e.lngLat.lng, e.lngLat.lat));
      s = { kind: "free", lx, ly };
    }
    // T-1685: open ground beside track starts on the line beside it
    const by = besideFor(tk, s, e.point.x, e.point.y, ring);
    if (by) s = { kind: "free", lx: by.lx, ly: by.ly };
    tk.start = placedAt(tk.endOf(s), s.lx, s.ly, ring);
    tk.run++;
    tk.start.beside = by?.edge ?? null;
    if (s.kind !== "free" && s.pick) tk.start.pick = s.pick;
    tk.real.begin(ring);
    tk.street.begin([tk.start.lng, tk.start.lat]);
    requestPreview(tk);
    tk.place();
    return;
  }
  void tk.segmentClick(e, tk.straight(s));
}

/** Place the segment from the start to this click; with Shift held or keepPlacing on, the next
 * starts at its end. T-4214 stage D: the next one starts there at once, named to the worker as the end of this edit
 * (`endOf`, workers/clockRunEnds.ts), so a run's segments go one per click with no wait for the answer before. */
export async function segmentClick(tk: Tools, e: MapMouseEvent, s: Snap) {
  const from = tk.start;
  if (!from || tk.placing) return;
  // T-707: a click on the start ends the run, as a double click does, or drops a start with no
  // segment yet; a segment can never end where it starts, so a loop's end is never this point
  if (onStart(tk, e.point.x, e.point.y, s)) {
    tk.reset();
    return;
  }
  // T-1811: a segment that joins track (a node, or mid-piece of track or blueprint) ends the run
  // under keep placing; Shift held still carries on from the join
  const chain = e.originalEvent.shiftKey || (keepPlacing.peek() && s.kind === "free");
  const run = tk.run;
  tk.placing = true;
  tk.waitFrom(true);
  tk.endRun = false;
  let rc: RealClick, sc: StreetClick = null, p: PreviewAnswer | null = null, sent: Promise<Awaited<ReturnType<typeof edit>>> | null = null, by: { edge: number } | null = null, mark: Ahead | null = null;
  let ow: NonNullable<Tools["clicked"]>["onward"] = null, pts: Float32Array | null = null, seq = -1;
  /** the run goes on from this segment's end before its answer (stage D); `hold`: the run waits for the answer as before
   * (a segment sent on a ghost already refused, which the worker will most likely refuse too) */
  let onward = false, hold = false;
  // T-1001: whatever happens to this click, later clicks are not ignored
  try {
    // T-727d: near real track at both clicks, the real route (waited for if still being found)
    rc = await tk.real.click(e.point.x, e.point.y);
    if (rc?.kind === "refuse" || tk.start !== from) {
      if (rc?.kind === "refuse") say(tr("tools.noRealTrack"), true);
      return;
    }
    // T-2927: tram track with the street snap on follows the streets
    if (!rc && tk.street.isOn) {
      sc = await tk.street.click(...streetAt(tk, e.point.x, e.point.y, s));
      if (sc?.kind === "refuse" || tk.start !== from) {
        if (sc?.kind === "refuse") say(sc.text, true);
        return;
      }
    }
    if (!rc && !sc && tk.tooFar(s)) {
      say(tooFarText(), true);
      return;
    }
    by = !rc && !sc ? besideFor(tk, s, e.point.x, e.point.y, null) : null;
    const req = rc ? realReq(tk, rc.route, s) : sc ? streetReq(tk, sc.route, s) : routeReq(tk, tk.endOf(s), by, s);
    // T-830: the quote of this very request; an answer for an earlier pointer position (a slow
    // preview landing late) would give another segment's length and cost
    p = tk.previewKey === JSON.stringify(req) ? tk.lastPreview : null;
    // T-1474: heard at the click, not at the worker's answer; not when the ghost already shows a refusal
    if (p?.ok !== false) playBuild("snap");
    // (where it lies as drawn, for a click on it before its answer: `flying`; a route with no ghost of its own, through its
    // route's points)
    const [ex, ey] = tk.clickEnd(s, rc, sc), route = rc?.kind === "route" ? rc.route : sc?.kind === "route" ? sc.route : null;
    pts = p?.pts ?? (route ? null : startLocal(tk, s)?.a.pts ?? tk.shownPreview?.pts) ?? sentLine(from, route, ex, ey);
    // T-4208: shown placed at the click, the ghost going on from its end; a ghost already refused stays as it is
    if (p?.ok !== false && !rc && !sc && !tk.snapped) {
      const stamp = clickAhead(tk, p, s, chain);
      mark = stamp ? ahead({ track: [stamp] }) : null;
      ow = tk.clicked?.onward ?? null;
    } else if (p?.ok !== false && (rc || sc)) {
      // T-4214 stage D: a real or street route's ghost as its snap shows it, the run going on from its end at once
      const st = tk.overlay.renderer.previewSrc;
      mark = st?.count ? ahead({ track: [{ ...st, marks: undefined, chevrons: undefined }] }) : null;
    }
    // T-1407: answered before its state, so the next ghost is asked at once
    const go = () => asRun(run, () => edit({ op: "route", ...req }, false, true, true));
    const n0 = editsSentCount();
    sent = mark ? mark.send(go) : go();
    if (editsSentCount() > n0) seq = lastSentSeq();
    onward = chain && !tk.endRun && seq >= 0 && p?.ok !== false;
    hold = chain && !onward && !tk.endRun;
  } finally {
    tk.placing = hold;
    tk.clicked = null;
    tk.place();
    // T-4214: a click waiting for this one goes after the rest of it (the run's new start)
    if (!hold) queueMicrotask(() => tryClicks(tk));
  }
  const chainWas = tk.chain.slice();
  const next = onward ? goOn(tk, from, { kind: "endOf", seq }, s, rc, sc, ow, p, by, e) : null;
  // the run ends at this segment (T-445, T-1811): at once, and back as it was if the segment is refused
  if (!onward && !hold) tk.reset();
  if (next && pts) tk.flying.push({ seq, pts });
  // (the click is done once sent: a touch confirm waits only for this, stage D; a run waiting for the answer waits for it)
  const answered = async () => {
    let a: Awaited<ReturnType<typeof edit>>;
    try {
      a = await sent;
    } finally {
      // (a click waiting on this segment goes now: its patch, if it has one, came before this answer)
      tk.flying = tk.flying.filter((f) => f.seq !== seq);
      if (hold) tk.placing = false;
      queueMicrotask(() => tryClicks(tk));
    }
    if (a.ok && a.node !== undefined && seq >= 0) noteRunNode(seq, a.node);
    // T-4208: the stand-in kept at the click goes with a refusal. T-4210: otherwise it stays until the network holding the
    // segment is drawn (game/pending.ts takes it in that frame, never with an earlier edit's network); a click that beat
    // its answer, with nothing laid on the page, has it swapped for the worker's own edges now (the ghost as shown was bent)
    if (mark && !a.ok) mark.drop();
    // T-1407: until the state lands, the ghost just placed stands in for the blueprint it made
    if (a.ok && a.early && tk.run === run) {
      if (!mark && p && p.pts.length >= 6) tk.overlay.renderer.addPlaced(tk.ghostStrokes(p));
      tk.overlay.invalidate();
      if (a.node !== undefined) tk.earlyNode = a.node;
    }
    const inRun = (st: Placed | null) => !!st && (tk.start === st || tk.chain.includes(st));
    if (!a.ok) {
      if (!a.issues.length && p && !p.ok) say(describeIssues(p.issues) || tr("trackTagRows.cannotPlace"), true);
      if (tk.run !== run || tool.peek() !== "track") return;
      // T-4208: a refused click's run goes on from where it was; stage D: the segments sent on from it are refused with it
      // (the worker refuses a run end of a refused edit), so the run goes back to its start
      if (next && inRun(next)) {
        const i = tk.chain.indexOf(from);
        if (i >= 0) tk.chain.length = i;
        backTo(tk, from);
      } else if (!next && !hold && !tk.start) {
        tk.chain = chainWas;
        backTo(tk, from);
      } else if (mark && tk.start === from) {
        requestPreview(tk);
        drawGhost(tk);
      }
      return;
    }
    say(p ? tr("tools.blueprintCost", { distance: distance(p.lengthM), cost: money(p.cost * 1e6) }) : tr("tools.blueprint"));
    if (next) {
      // (a route the worker took with no end node: the segments from it are refused, so the run ends here)
      if (a.node === undefined && inRun(next)) tk.reset();
      return;
    }
    if (!hold || tk.start !== from) return;
    if (tk.endRun || a.node === undefined) {
      tk.reset();
      return;
    }
    goOn(tk, from, { kind: "node", node: a.node }, s, rc, sc, ow, p, by, e);
  };
  if (hold) return answered();
  void answered();
}

/** The run goes on from the end of the segment just placed from `from` (T-445), `end` naming it to the worker. */
function goOn(tk: Tools, from: Placed, end: RouteEnd, s: Snap, rc: RealClick, sc: StreetClick, ow: NonNullable<Tools["clicked"]>["onward"], p: PreviewAnswer | null, by: { edge: number } | null, e: MapMouseEvent): Placed {
  tk.chain.push(from);
  const [ex, ey] = tk.clickEnd(s, rc, sc);
  const st = placedAt(end, ex, ey, rc?.kind === "route" ? rc.route.last : snapping.peek() ? tk.real.ring(e.point.x, e.point.y) : null);
  st.beside = by?.edge ?? null; // a run beside track carries on beside it
  // T-4210: the heading the ghost from the click took, so nothing jumps as the answer lands
  const eh = !ow?.dir && p ? endHeading(p.verts, p.pts, p.arc, p.speeds) : null;
  st.dir = ow?.dir ?? (eh ? [eh.ux, eh.uy] : undefined);
  st.z = ow?.z;
  tk.start = st;
  tk.real.begin(st.ring);
  tk.street.begin([st.lng, st.lat]);
  tk.lastPreview = null;
  tk.previewKey = tk.wantKey = "";
  tk.clearPreview();
  requestPreview(tk);
  tk.place();
  return st;
}

/** T-4214 stage D: the run drawn on from `st` again (a segment refused, and those sent on from it with it). */
function backTo(tk: Tools, st: Placed) {
  tk.start = st;
  tk.real.begin(st.ring);
  tk.street.begin([st.lng, st.lat]);
  tk.lastPreview = null;
  tk.previewKey = tk.wantKey = "";
  tk.clearPreview();
  requestPreview(tk);
  drawGhost(tk);
  tk.place();
}

/** Backspace while chaining: the last segment undone, drawing on from its start again. */
export async function takeBackSegment(tk: Tools) {
  // a segment still being placed is not on the undo stack yet, nor a click waiting or being carried out (T-4214)
  if (tk.placing || tk.clickOnWay()) return;
  const prev = tk.chain[tk.chain.length - 1];
  if (!prev) {
    tk.reset();
    return;
  }
  // (sent before `placing` is set: an undo waits while it is, game/world.ts)
  const sent = asRun(tk.run, () => edit({ op: "undo" }, true));
  tk.placing = true;
  const a = await sent.finally(() => {
    tk.placing = false;
    queueMicrotask(() => tryClicks(tk));
  });
  // T-4311: refused, nothing was taken back: the segment it meant was refused, and that answer took the run back already.
  // A run ended or taken back past this segment meanwhile stays as it is.
  const i = tk.chain.indexOf(prev);
  if (!a.ok || i < 0) return;
  tk.chain.length = i;
  // the undone segment's early node is gone with it
  tk.earlyNode = -1;
  tk.start = prev;
  tk.real.begin(prev.ring);
  tk.street.begin([prev.lng, prev.lat]);
  tk.lastPreview = null;
  tk.previewKey = tk.wantKey = "";
  requestPreview(tk);
  tk.place();
}

function routeSettings(streetLine?: number[]) {
  const tracks = buildMode(true).count, ways = buildWaysFor(tracks);
  const spec = drawingSpec(trackType.peek(), streetLine !== undefined);
  const common = { tracks, through: true, design: designSpeed.peek(), ...(ways ? { ways } : {}), track: spec.id };
  return spec === TRACK_SPECS.streetTram ? { ...common, streetLine, ramp: false }
    : { ...common, flyover: flyoverSpeed.peek(), spacing: drawingSpacing.peek(), ramp: autoRamp.peek() && trackSettings.peek().ramps };
}

export function routeReq(tk: Tools, to: RouteEnd, by: { edge: number } | null = tk.hoverBeside, at: Snap | null = tk.hover) {
  // T-5437: a start placed beside track is on the line there whatever the end is
  const from = tk.start!.beside ?? 0xffffffff, end = by && to.kind === "free" ? by.edge : 0xffffffff;
  const beside: { beside?: [number, number] } = from !== 0xffffffff || end !== 0xffffffff ? { beside: [from, end] } : {};
  return { from: tk.start!.end, to, pis: [], ...routeSettings(), ...beside, ...joinReq(tk, at) };
}

/** T-5172 (Slice 4): a route's `RouteAsk.pick`, from the start's and `at`'s `Snap.pick`; nothing when neither has one */
export function joinReq(tk: Tools, at: Snap | null): { pick?: [RouteTrackPick | null, RouteTrackPick | null] } {
  const a = tk.start?.pick ?? null, b = at && at.kind !== "free" ? at.pick ?? null : null;
  if (!a && !b) return {};
  return { pick: [a, b] };
}

/** T-2927: the pointer's spot for the street snap: the track it would end on, else where it is. */
export function streetAt(tk: Tools, px: number, py: number, h: Snap | null = tk.hover): [number, number, number, number, boolean] {
  if (h && h.kind !== "free") return [px, py, ...toLngLat(h.lx, h.ly), true];
  const p = tk.pointer;
  return [px, py, p?.lng ?? 0, p?.lat ?? 0, false];
}

export function streetMove(tk: Tools, px: number, py: number) {
  if (!tk.street.isOn) return;
  const [x, y, lng, lat, on] = streetAt(tk, px, py);
  tk.street.move(x, y, lng, lat, on);
}

/** T-2927: a street route's request: from the start, to the tram track under the pointer, else the
 * route's last point (on the street); street tram track. */
export function streetReq(tk: Tools, r: StreetRoute, at: Snap | null = tk.hover) {
  const free = ([lng, lat]: [number, number]): RouteEnd => ({ kind: "free", ...lngLatToPack(lng, lat), level: tk.freeLevel() });
  const to = at && at.kind !== "free" ? tk.endOf(at) : free(r.last);
  return { from: tk.start!.end, to, pis: r.pis, ...routeSettings(r.line), ...joinReq(tk, at) };
}

/** A real route's request (T-727d): from the start, or on open ground from the route's first
 * point; to the player's own track under the pointer, else the route's last point. */
export function realReq(tk: Tools, r: RealRoute, at: Snap | null = tk.hover) {
  const free = ([lng, lat]: [number, number]): RouteEnd => ({ kind: "free", ...lngLatToPack(lng, lat), level: tk.freeLevel() });
  const se = tk.start!.end;
  return { from: se.kind === "free" ? free(r.first) : se, to: at && at.kind !== "free" ? tk.endOf(at) : free(r.last), pis: r.pis, ...routeSettings(), ...joinReq(tk, at) };
}

/** Ask for the ghost of a segment from the start to the pointer; true if asked. */
export function requestPreview(tk: Tools): boolean {
  if (!tk.start || tk.snapped || tk.clicked) return false;
  const sn = endNode(tk.start.end);
  const nodes = clickWorld()?.nodes;
  if (tk.earlyNode >= 0 && nodes?.has(tk.earlyNode)) tk.earlyNode = -1;
  // undone meanwhile; a segment's end answered ahead of its state (T-1407) is not in yet, nor one not yet answered (stage D)
  if (sn !== undefined && sn !== tk.earlyNode && !nodes?.has(sn)) return tk.reset(), false;
  const h = tk.hover, p = tk.pointer;
  if (!h) return false;
  // too far for one piece: not asked for, the tag says why (T-1020); T-4870: none on the start, where a click ends the run
  if (tk.tooFar(h) || (p && onStart(tk, p.px, p.py, h))) {
    tk.wantKey = "";
    tk.lastPreview = null;
    tk.previewKey = "";
    tk.clearPreview();
    return false;
  }
  const req = routeReq(tk, tk.endOf(h), undefined, h);
  const key = JSON.stringify(req);
  if (!tk.wantKey || tk.wantKey === tk.previewKey) tk.waitFrom(false);
  tk.wantKey = key;
  // T-4210: the ghost laid on the page for this request, to hold its answer against
  const held = laidFromStart(tk, h)?.a.verts;
  const from = tk.start, tangent = tangentTo(tk, h), spec = JSON.stringify(tangentSpec(tk, h));
  tk.client.preview(req, (a) => {
    // T-3260: a ghost from a start on track leaves along its heading (its lead-in or tangent corner); T-5443: and the
    // ghosts laid until the next answer leave as this one does, where it is a tangent route from a heading
    const lv = from === tk.start ? leaveOf(a) : null;
    if (lv && !from.dir && from.end.kind !== "free") from.dir = lv.dir;
    if (lv && tangent && from.dir) tk.leave = { st: from, spec, ...lv };
    // T-4136: an answer for this run is newer than the one shown (one in flight, answered in order), so it is shown
    // even when the pointer has moved on since it was asked, its figures on the ghost laid for the pointer until the
    // newest lands (T-830's click still takes only the answer for its own spot)
    if (tk.start !== from || tk.snapped || !tk.wantKey) return;
    // T-4210, T-5443: the ghost is laid on the page while the newest answer is the route laid for its own request (during a
    // sweep every answer lands after the next request is sent, so never held against the newest request's)
    if (a.offLine) tk.localOff = from;
    else if (held && a.verts.length >= 8) tk.localOff = sameRoute(held, a.verts, (x, y) => tk.screen(x, y), LOCAL_PX) ? null : from;
    tk.showPreview(a, key, tk.wantKey === key);
  });
  if (!tk.lastPreview) drawStandIn(tk, h);
  return true;
}

/** T-4210, T-5443: the drawing tool's settings for a ghost laid on the page, as `routeReq` sends them */
export function tangentSpec(tk: Tools, h = tk.hover): TangentSpec {
  const { kind } = trackSettings.peek();
  return { level: tk.freeLevel(h), design: designSpeed.peek(), kind: kind.id, tracks: buildMode(true).count, spacing: drawingSpacing.peek() };
}

/** T-5443: whether the worker lays the segment to `h` as the tangent route from its start, which the page can lay too:
 * to open ground, not beside track, not a real or street route */
export function tangentTo(tk: Tools, h: Snap | null): h is Snap & { kind: "free" } {
  return h?.kind === "free" && !tk.snapped && !tk.real?.active && !tk.street?.isOn && !tk.hoverBeside;
}

/** T-4210, T-5443: the segment from `o` to `h` laid on the page; null where the worker lays another route
 * (`tangentTo`) or the code is not loaded yet */
export function localGhost(tk: Tools, o: Leave, h: Snap | null) {
  return tangentTo(tk, h) ? ghostTangent(o, h.lx, h.ly, heightOf(tk, tk.endOf(h), h.lx, h.ly), tangentSpec(tk, h)) : null;
}

/** T-5443: `localGhost` from the start to `h`: leaving as the newest tangent answer from this start under these
 * settings does (a start on wide track moves aside by their width), else from the rails drawn at the start along its
 * heading as the page knows it; from track that runs both ways, the way nearer the pointer. None from open ground beside track (T-5437):
 * only the worker knows where on the line there that start goes, and the answers' start must not move */
function laidFromStart(tk: Tools, h: Snap | null) {
  const st = tk.start;
  if (!st || !h || !tangentTo(tk, h) || (st.end.kind === "free" && st.beside != null)) return null;
  return localGhost(tk, leaveStart(tk, st, h), h);
}

/** how a ghost to `h` leaves start `st`: as its newest answer does, else from the rails drawn there */
function leaveStart(tk: Tools, st: Placed, h: Snap): Leave {
  const [lx, ly] = toLocal(st.lng, st.lat), lv = tk.leave;
  const known = lv?.st === st && lv.spec === JSON.stringify(tangentSpec(tk, h)) ? lv : null;
  const o = known ?? { lx, ly, dir: st.dir ?? trackHeading(tk, st, lx, ly, h), z: st.z ?? heightOf(tk, st.end, lx, ly) };
  const f = twoWay(st) ? facing(o, lx, ly, h.lx, h.ly) : o;
  return known ? f : onRails(tk, st, f, h);
}

/** T-7247: `o` from a node moved onto the drawn ends of the rails its picked track carries on, each rail easing to the
 * tool's spacing by `h`: only the worker knows how long the ramp is, so until it answers the ghost's two ends are right */
function onRails(tk: Tools, st: Placed, o: Leave, h: Snap): Leave {
  const { w, n } = tk.snapMap, node = endNode(st.end), e = w && st.pick && edgeById(tk, w).get(st.pick.piece);
  if (!o.dir || !n || !e || !st.pick || (e.a !== node && e.b !== node)) return o;
  const { tracks, spacing } = tangentSpec(tk), ends = tk.trackEndPts(n, e, node), { slot, slot2 = slot } = st.pick;
  const p = ends[slot], q = ends[slot2];
  if (ends.length < tracks || !p || !q) return o;
  const i = nearestWindow(ends, tracks, (p.x + q.x) / 2, (p.y + q.y) / 2, slot), rails = ends.slice(i, i + tracks);
  const lx = (rails[0].x + rails[tracks - 1].x) / 2, ly = (rails[0].y + rails[tracks - 1].y) / 2;
  // m left of the way out (local y runs south), in whole cm as the sim's offsets are: 32-bit points put a 4 m double over 4 m
  const [ux, uy] = o.dir, left = rails.map((r) => Math.round(((r.x - lx) * uy - (r.y - ly) * ux) / kAtY(ly) * 100) / 100).sort((a, b) => b - a);
  const ramp = Math.hypot(h.lx - lx, h.ly - ly) / kAtY(ly);
  const rows = left.flatMap((d, k) => { const own = ((tracks - 1) / 2 - k) * spacing; return [own, d - own, 0, ramp, 0]; });
  return { ...o, lx, ly, startRows: tracks > 1 ? Float64Array.from(rows) : undefined };
}

/** whether track can leave start `st` both ways along it (as the worker resolves it, draw.rs `resolve`): on a piece
 * or a node of two or more ports; a track end (one port) only away from its track */
function twoWay(st: Placed): boolean {
  if (st.end.kind === "free") return false;
  if (st.end.kind === "edge") return true;
  const n = endNode(st.end), ports = n === undefined ? undefined : clickWorld()?.nodes.get(n)?.ports;
  return ports !== undefined && ports !== 1;
}

/** `laidFromStart`, unless the newest answer it was held against was another route */
export function startLocal(tk: Tools, h: Snap | null = tk.hover) {
  return tk.localOff === tk.start ? null : laidFromStart(tk, h);
}

/** T-4210: answer `a`'s figures on the shape laid on the page for the pointer's spot */
export function localAs(tk: Tools, a: PreviewAnswer): PreviewAnswer | null {
  const g = startLocal(tk);
  return g ? { ...g.a, ok: a.ok, cost: a.cost, mult: a.mult, issues: a.issues, ground: a.ground, noFlyover: a.noFlyover } : null;
}

/** T-4143: before the run's first answer there is nothing to bend, and the worker can be busy for seconds (a whole
 * state after a pan's street speeds land, an hour's trips): the ghost is drawn from what the page has, the start, its
 * heading if it has one and the pointer, until the checked answer replaces it. A click still waits for its own. */
export function drawStandIn(tk: Tools, h: Snap) {
  const g = startLocal(tk, h);
  if (g) return drawLaid(tk, g.a);
  const o = leaveStart(tk, tk.start!, h);
  tk.standIn(o.lx, o.ly, h, o.dir, o.z);
}

/** the stand-in ghost from (sx, sy), leaving along `dir` when given, at height `z` (m), to the pointer's `h` */
export function standIn(tk: Tools, sx: number, sy: number, h: Snap, dir: [number, number] | undefined, z: number) {
  const pts = standInPts(sx, sy, h.lx, h.ly, dir, z, heightOf(tk, tk.endOf(h), h.lx, h.ly));
  tk.bent = null;
  tk.overlay.renderer.setPreview(strokesFromPreview(pts, false, undefined, true, undefined, singleTrack.peek() ? 0 : 255, strokeLook(trackSettings.peek().kind.id)));
  tk.overlay.invalidate();
}

/** T-4210: a ghost laid on the page, drawn as it is (no answer to bend yet) */
export function drawLaid(tk: Tools, a: PreviewAnswer) {
  tk.bent = null;
  tk.overlay.renderer.setPreview(laidStrokes(a, tangentSpec(tk)));
  tk.overlay.invalidate();
}

/** where a click's segment ends (local units): a real or street route's last point on open ground, else the click's snap */
export function clickEnd(s: Snap, rc: RealClick, sc: StreetClick): [number, number] {
  return rc?.kind === "route" && s.kind === "free" ? toLocal(...rc.route.last) : sc?.kind === "route" && s.kind === "free" ? toLocal(...sc.route.last) : [s.lx, s.ly];
}

/** T-4208: at a click, the segment's stand-in (T-4210: drawn ahead of the worker by the caller, game/pending.ts, until
 * the network holding it is drawn): this request's own answer when it is in, else the segment laid on the page for
 * the click's spot, else the ghost as shown; and the run's onward start set for the ghost until the answer */
export function clickAhead(tk: Tools, p: PreviewAnswer | null, s: Snap, chain: boolean): Strokes | null {
  const r = tk.overlay.renderer;
  const laid = startLocal(tk, s), shown = tk.bent?.a ?? tk.lastPreview;
  const q = p ?? laid?.a ?? null;
  tk.stampExact = !!q;
  const st = q ? (q.pts.length < 6 ? null : q === p ? tk.ghostStrokes(q) : laidStrokes(q, tangentSpec(tk))) : r.previewSrc;
  const stamp = st?.count ? { ...st, marks: undefined, chevrons: undefined } : null;
  tk.bent = null;
  // the heading the next start takes (segmentClick), so the ghost keeps its shape when the answer lands: the laid
  // segment's end (the track model's own), else the answer's or the ghost's as shown
  const eh = laid ? { ux: laid.end[0], uy: laid.end[1] } : (q ?? shown) ? endHeading((q ?? shown)!.verts, (q ?? shown)!.pts, (q ?? shown)!.arc, (q ?? shown)!.speeds) : null;
  const { lx, ly } = s, [lng, lat] = toLngLat(lx, ly);
  tk.clicked = { onward: chain ? { lx, ly, lng, lat, dir: eh ? [eh.ux, eh.uy] : undefined, z: heightOf(tk, tk.endOf(s), lx, ly) } : null };
  drawOnward(tk);
  tk.place();
  return stamp;
}

/** T-4208: the ghost while a click's answer is awaited, from the click's end to the pointer; none when the run ends there */
export function drawOnward(tk: Tools) {
  const o = tk.clicked?.onward, h = tk.hover;
  if (o && h && !tk.endRun && !tk.tooFar(h, o)) {
    const [ax, ay] = tk.screen(o.lx, o.ly), [bx, by] = tk.screen(h.lx, h.ly);
    if (Math.hypot(ax - bx, ay - by) >= 3) {
      const g = localGhost(tk, o, h);
      return g ? drawLaid(tk, g.a) : tk.standIn(o.lx, o.ly, h, o.dir, o.z);
    }
  }
  tk.clearPreview();
}

/** T-4143: the way track leaves a start on track before any answer says (local units, unit length): along the track
 * there, toward the pointer; none on open ground */
export function trackHeading(tk: Tools, st: Placed, sx: number, sy: number, h: Snap): [number, number] | undefined {
  const { n } = tk.snapMap;
  if (st.end.kind === "free" || !n) return undefined;
  let best = 5 * kAtY(sy), dir: [number, number] | undefined;
  for (const { pts } of edgesNear(n, sx, sy, best) ?? [])
    for (let k = 0; k + 5 < pts.length; k += 3) {
      const x0 = pts[k], y0 = pts[k + 1], dx = pts[k + 3] - x0, dy = pts[k + 4] - y0, l2 = dx * dx + dy * dy;
      if (!l2) continue;
      const t = Math.max(0, Math.min(1, ((sx - x0) * dx + (sy - y0) * dy) / l2)), d = Math.hypot(x0 + t * dx - sx, y0 + t * dy - sy);
      if (d >= best) continue;
      const l = Math.sqrt(l2), sg = dx * (h.lx - sx) + dy * (h.ly - sy) < 0 ? -1 : 1;
      best = d;
      dir = [(sg * dx) / l, (sg * dy) / l];
    }
  return dir;
}

/** a route end's height as the page knows it, m: a node's level, the track's height at (lx, ly), the level picked */
export function heightOf(tk: Tools, e: RouteEnd, lx: number, ly: number): number {
  const node = endNode(e);
  const { w, n } = tk.snapMap;
  if (node !== undefined) return (w?.nodes.get(node)?.level ?? tk.freeLevel()) * 8;
  if (e.kind === "edge" && n) {
    let best = Infinity, z = tk.freeLevel() * 8;
    for (const { edge, pts } of edgesNear(n, lx, ly, kAtY(ly)) ?? []) {
      if (edge !== e.edge) continue;
      for (let k = 0; k + 2 < pts.length; k += 3) {
        const d = Math.hypot(pts[k] - lx, pts[k + 1] - ly);
        if (d < best) [best, z] = [d, pts[k + 2]];
      }
    }
    return z;
  }
  return (e.kind === "free" ? e.level : tk.freeLevel()) * 8;
}

/** T-3260: Ctrl held while a segment is drawn on from track: the segment runs straight on from its start.
 * T-3608: only with the street snap switch off; with it on, Ctrl just pauses the snap and the end is free. */
export function straightOn(tk: Tools): boolean {
  const snaps = trackSettings.peek().snaps;
  const switchOn = snaps === "tram" ? snapStreets.peek() && !snapRealTram.peek() : snaps === "rail" && snapRoads.peek();
  return tk.noSnap && !!tk.start?.dir && !tk.real.active && !tk.street.isOn && !switchOn;
}

/** T-3260: `s` with Ctrl held: open ground moved onto the straight line on from the start (either way, so a
 * branch off the middle of track goes straight either way); anything else as it is */
export function straight(tk: Tools, s: Snap): Snap {
  const st = tk.start;
  if (!st?.dir || s.kind !== "free" || s.level !== undefined || !straightOn(tk)) return s;
  const [sx, sy] = toLocal(st.lng, st.lat), [ux, uy] = st.dir;
  const t = (s.lx - sx) * ux + (s.ly - sy) * uy;
  return { kind: "free", lx: sx + t * ux, ly: sy + t * uy };
}

/** whether one of the polylines `lines` (local x, y, z) is within HELD_NEAR_PX of (px, py), away from the start */
export function nearPts(tk: Tools, lines: Float32Array[], px: number, py: number): boolean {
  if (tk.start) {
    const [sx, sy] = tk.screen(...toLocal(tk.start.lng, tk.start.lat));
    if (Math.hypot(sx - px, sy - py) < HELD_START_PX) return false;
  }
  const r2 = HELD_NEAR_PX * HELD_NEAR_PX;
  for (const pts of lines)
    for (let k = 0; k + 5 < pts.length; k += 3) {
      const [x0, y0] = tk.screen(pts[k], pts[k + 1]), [x1, y1] = tk.screen(pts[k + 3], pts[k + 4]);
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / l2)) : 0;
      if ((x0 + t * dx - px) ** 2 + (y0 + t * dy - py) ** 2 < r2) return true;
    }
  return false;
}

/** T-4311: what of this run's own track at map point `at` the tools' map lacks yet, which a click there waits for in the
 * click queue (map/toolWait.ts) so its snap finds it: a segment sent and not answered ("sent", `flying`); null for none */
export function ownTrackOut(tk: Tools, at: LngLatish | null): "sent" | null {
  if (!at || !tk.flying.length) return null;
  const p = tk.map.project([at.lng, at.lat]);
  return nearPts(tk, tk.flying.map((f) => f.pts), p.x, p.y) ? "sent" : null;
}

/** T-4311: a segment's line from `from` through a real or street route's points (none: straight) to (ex, ey), local x, y, z
 * (z left 0: only `nearPts` reads it) */
function sentLine(from: Placed, r: { first: [number, number]; last: [number, number]; pis: PiInput[] } | null, ex: number, ey: number): Float32Array {
  const via = r ? [r.first, ...r.pis.map((q) => packToLngLat(q.x, q.y)), r.last].map(([lng, lat]) => toLocal(lng, lat)) : [];
  return Float32Array.from([toLocal(from.lng, from.lat), ...via, [ex, ey]].flatMap(([x, y]) => [x, y, 0]));
}

/** T-4311: the node the run goes on from may be gone (game/pending.ts `breakRun`: an undo or redo from outside the run,
 * the worker's model rebuilt after a panic): the run ends, and the answers still to come for its segments no longer act
 * on the tool (a refused one would put the run back) */
export function dropRun(tk: Tools) {
  tk.run++;
  if (tk.start) tk.reset();
}

/** T-4208: the camera moved: a track or station ghost's end follows the still pointer to the map spot now under it. A
 * zoom about the pointer leaves that spot but not what is within the snap's pixel reach, so it is found again too. */
export function cameraMoved(tk: Tools) {
  const p = tk.pointer, t = tool.peek();
  if (!p || touchInput.peek()) return;
  if (t !== "point" && ((t !== "track" && t !== "station") || !tk.followingPointer)) return;
  const h = tk.hoverInput, map = tk.map;
  if (h && h.tool === t && h.zoom === map.getZoom() && h.pitch === map.getPitch() &&
      h.bearing === map.getBearing() && h.world === clickWorld()) {
    const spot = map.project(h);
    if (Math.hypot(spot.x - p.px, spot.y - p.py) <= 0.5) return;
  }
  tk.move({ point: { x: p.px, y: p.py }, lngLat: map.unproject([p.px, p.py]) } as MapMouseEvent);
}

export function waitFrom(tk: Tools, click: boolean) {
  if (click) tk.placingAt = performance.now();
  else tk.askedAt = performance.now();
  clearTimeout(tk.waitSpinTimer);
  tk.waitSpinTimer = setTimeout(() => { tk.waitSpinTimer = 0; tk.place(); }, WAIT_MS + 20) as unknown as number;
}

/** T-1039: a click or the ghost has waited on the worker more than WAIT_MS; the tag shows a spinner. */
export function waiting(tk: Tools): boolean {
  const now = performance.now();
  return (tk.placing && now - tk.placingAt > WAIT_MS) || (!!tk.wantKey && tk.wantKey !== tk.previewKey && now - tk.askedAt > WAIT_MS) || !!tk.street?.slow || !!tk.real?.slow || clickWaiting(tk);
}

/** Whether a free-drawn piece from the start to `s` would be longer than MAX_PIECE_KM. */
export function tooFar(tk: Tools, s: Snap, from: { lng: number; lat: number } | null = tk.start): boolean {
  if (!from) return false;
  const [lng, lat] = toLngLat(s.lx, s.ly);
  // (track over 180 is refused, docs/world.md "The seam": until then a preview of it would ask for the ground the long way round)
  return Math.abs(from.lng - lng) > 180 || metresBetween(from.lng, from.lat, lng, lat) > MAX_PIECE_KM * 1000;
}

/** T-4142: coalesce ghost GL rebuilds and DOM mark updates from move() / showPreview() to once per animation frame */
export function schedulePaint(tk: Tools, ghost: boolean) {
  if (ghost) tk.paintGhost = true;
  if (tk.paintRaf) return;
  tk.paintRaf = requestAnimationFrame(() => {
    tk.paintRaf = 0;
    const g = tk.paintGhost;
    tk.paintGhost = false;
    if (g) drawGhost(tk);
    tk.place();
  });
}

export function clearPreview(tk: Tools) {
  tk.paintGhost = false;
  tk.bent = null;
  trackGhostRefusal.value = null;
  previewSlotWays.value = [];
  tk.overlay.renderer.setPreview(null);
  tk.overlay.invalidate();
}

/** `newest`: the answer for the newest request (a real or street route's always is); an older one is shown too, and
 * the wait for the newest counts again from it */
export function showPreview(tk: Tools, a: PreviewAnswer, key: string, newest = true) {
  tk.lastPreview = a;
  tk.previewKey = key;
  trackGhostRefusal.value = a.ok ? null : (describeIssues(a.issues) || tr("trackTagRows.cannotPlace"));
  previewSlotWays.value = a.ok && a.slotWays?.length ? a.slotWays : [];
  // a real route's preview (T-727d) answers what the ghost waits for too
  if (newest) tk.wantKey = key;
  else tk.waitFrom(false);
  schedulePaint(tk, true);
}

/** T-4136, T-5443: the ghost drawn: the newest answer, or while the pointer has moved on from its spot the segment laid
 * on the page for the pointer's (`localAs`), else that answer as it came: never an answer bent to the pointer, which
 * keeps its old heading near the start and so draws an S behind the pointer */
export function drawGhost(tk: Tools) {
  const a = tk.lastPreview;
  if (!a || tk.clicked) return;
  const b = tk.previewKey !== tk.wantKey && !tk.snapped ? localAs(tk, a) : null;
  tk.bent = b ? { from: a, a: b } : null;
  tk.overlay.renderer.setPreview(b ? laidStrokes(b, tangentSpec(tk)) : a.pts.length >= 6 ? tk.ghostStrokes(a) : null);
  tk.overlay.invalidate();
}

/** T-5171 (Slice 3): every route preview comes from the sim's unified trial-network evaluator (`preview_route_pieces`),
 * carrying exact per-track polylines, end easing/tapering, spreads, and `member` flags, plus one-way chevrons (`ways`). */
export function ghostStrokes(a: PreviewAnswer) {
  const s = strokesFromPreview(a.pts, !a.ok, a.speeds, true, a.marks, a.lanes ?? 255, strokeLook(trackSettings.peek().kind.id), !!a.member);
  s.chevrons = ghostChevrons(s, a.ways);
  return s;
}

/** T-4214 stage D: the node each of this session's route edits ended at, by seq, once answered (the newest 64) */
const runNodes = new Map<number, number>();
export function noteRunNode(seq: number, node: number) {
  runNodes.set(seq, node);
  if (runNodes.size > 64) runNodes.delete(runNodes.keys().next().value!);
}

/** a route end's node: its own, or the node the edit it names ended at once that edit is answered */
export function endNode(e: RouteEnd): number | undefined {
  return e.kind === "node" ? e.node : e.kind === "endOf" ? runNodes.get(e.seq) : undefined;
}
