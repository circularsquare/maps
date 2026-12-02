// Track drawing, segment placement, chaining, and ghost previews (T-5108, moved out of tools.ts).

import { t as tr } from "../i18n";
import { type MapMouseEvent } from "maplibre-gl";
import { lngLatToPack, packToLngLat } from "../game/coords";
import { distance, money } from "../game/format";
import { buildMode } from "../game/buildMode";
import { metresBetween } from "../game/walks";
import { describeIssues } from "../game/issues";
import { autoRamp, buswayTrack, designSpeed, flyoverSpeed, highSpeed, keepPlacing, quadTrack, singleTrack, snapRealTram, snapRoads, snapStreets, snapping, tool, trackGhostRefusal, trackSpacing, tramTrack } from "../game/ui";
import { edgesNear } from "./snapIndex";
import { clickWorld, patchFresh } from "./clickMap";
import { edit, say } from "../game/world";
import { type PiInput, type RouteEnd, type RouteTrackPick } from "../workers/protocol";
import { type PreviewAnswer } from "../workers/clockClient";
import { kAtY, toLngLat, toLocal } from "./geo";
import { endHeading } from "./curveCircle";
import { ahead, asRun, editsSentCount, lastSentSeq, type Ahead, type Show } from "../game/pending";
import { ghostTangent, LOCAL_PX, sameLine, type TangentSpec } from "./ghostLocal";
import type { Strokes } from "./networkTypes";
import { ghostChevrons, strokesFromPreview } from "./trackStrokes";
import { type RealClick, type RealRoute } from "./realSnap";
import { type StreetClick, type StreetRoute } from "./streetSnap";
import { touchInput } from "./touch";
import { playBuild } from "./buildSound";
import { HELD_NEAR_PX, HELD_START_PX, MAX_PIECE_KM, WAIT_MS, placedAt, standInPts, tooFarText, type LngLatish, type Placed, type Snap } from "./toolParts";
import { clickWaiting, tryClicks } from "./toolWait";
import type { Tools } from "./tools";

export function trackClick(tk: Tools, e: MapMouseEvent) {
  // T-445: a double click ends a run; its first click placed the last segment
  if (e.originalEvent.detail >= 2 && (tk.placing || tk.chain.length)) {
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
    const by = tk.besideFor(s, e.point.x, e.point.y, ring);
    if (by) s = { kind: "free", lx: by.lx, ly: by.ly };
    tk.start = placedAt(tk.endOf(s), s.lx, s.ly, ring);
    tk.run++;
    tk.start.beside = by?.edge ?? null;
    if (s.kind !== "free" && s.pick) tk.start.pick = s.pick;
    tk.real.begin(ring);
    tk.street.begin([tk.start.lng, tk.start.lat]);
    tk.requestPreview();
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
  if (tk.onStart(e.point.x, e.point.y, s)) {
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
  // T-4214 stage E: from its word on, the segment is drawn as the tools' map has it (its patch's new edges, by id), so an
  // edit after it (a delete, a station cutting it) draws on it at once
  const fromMap = (laid: number): Show | null => {
    const f = laid >= 0 ? patchFresh(laid) : null;
    if (!f?.size) return null;
    return { track: [], pieces: new Map(f) };
  };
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
      sc = await tk.street.click(...tk.streetAt(e.point.x, e.point.y, s));
      if (sc?.kind === "refuse" || tk.start !== from) {
        if (sc?.kind === "refuse") say(sc.text, true);
        return;
      }
    }
    if (!rc && !sc && tk.tooFar(s)) {
      say(tooFarText(), true);
      return;
    }
    by = !rc && !sc ? tk.besideFor(s, e.point.x, e.point.y, null) : null;
    const req = rc ? tk.realReq(rc.route, s) : sc ? tk.streetReq(sc.route, s) : tk.routeReq(tk.endOf(s), by, s);
    // T-830: the quote of this very request; an answer for an earlier pointer position (a slow
    // preview landing late) would give another segment's length and cost
    p = tk.previewKey === JSON.stringify(req) ? tk.lastPreview : null;
    // T-1474: heard at the click, not at the worker's answer; not when the ghost already shows a refusal
    if (p?.ok !== false) playBuild("snap");
    // (where it lies as drawn, for a click on it before its answer: `flying`; a route with no ghost of its own, through its
    // route's points)
    const [ex, ey] = tk.clickEnd(s, rc, sc), route = rc?.kind === "route" ? rc.route : sc?.kind === "route" ? sc.route : null;
    pts = p?.pts ?? (route ? null : tk.startLocal(s)?.a.pts ?? tk.shownPreview?.pts) ?? sentLine(from, route, ex, ey);
    // T-4208: shown placed at the click, the ghost going on from its end; a ghost already refused stays as it is
    if (p?.ok !== false && !rc && !sc && !tk.snapped) {
      const stamp = tk.clickAhead(p, s, chain, s.kind === "free" && !by);
      mark = stamp ? ahead({ track: [stamp] }, { atWord: fromMap }) : null;
      ow = tk.clicked?.onward ?? null;
    } else if (p?.ok !== false && (rc || sc)) {
      // T-4214 stage D: a real or street route's ghost as its snap shows it, the run going on from its end at once
      const st = tk.overlay.renderer.previewSrc;
      mark = st?.count ? ahead({ track: [{ ...st, marks: undefined, chevrons: undefined }] }, { atWord: fromMap }) : null;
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
        tk.requestPreview();
        tk.drawGhost();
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
  // T-4210: the heading (and bare end) the ghost from the click took, so nothing jumps as the answer lands
  const eh = !ow?.dir && p ? endHeading(p.verts, p.pts, p.arc, toLngLat, toLocal, p.speeds) : null;
  st.dir = ow?.dir ?? (eh ? [eh.ux, eh.uy] : undefined);
  st.tangent = ow?.tangent;
  st.z = ow?.z;
  tk.start = st;
  tk.real.begin(st.ring);
  tk.street.begin([st.lng, st.lat]);
  tk.lastPreview = null;
  tk.previewKey = tk.wantKey = "";
  tk.clearPreview();
  tk.requestPreview();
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
  tk.requestPreview();
  tk.drawGhost();
  tk.place();
}

/** Backspace while chaining: the last segment undone, drawing on from its start again. */
export async function takeBackSegment(tk: Tools) {
  // a segment still being placed is not on the undo stack yet, nor a click waiting or being carried out (T-4214)
  if (tk.placing || tk.waitingClicks.length || tk.clicksOut) return;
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
  tk.requestPreview();
  tk.place();
}

export function routeReq(tk: Tools, to: RouteEnd, by: { edge: number } | null = tk.hoverBeside, at: Snap | null = tk.hover) {
  const beside: { beside?: [number, number] } = by && to.kind === "free" ? { beside: [tk.start!.beside ?? 0xffffffff, by.edge] } : {};
  return { from: tk.start!.end, to, pis: [], tracks: buildMode(true).count, through: true, design: designSpeed.peek(), flyover: flyoverSpeed.peek(), spacing: trackSpacing.peek(), hsr: highSpeed.peek(), tram: tramTrack.peek(), busway: buswayTrack.peek(), ramp: autoRamp.peek() && !buswayTrack.peek(), ...beside, ...tk.joinReq(at) };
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
  const [x, y, lng, lat, on] = tk.streetAt(px, py);
  tk.street.move(x, y, lng, lat, on);
}

/** T-2927: a street route's request: from the start, to the tram track under the pointer, else the
 * route's last point (on the street); street tram track. */
export function streetReq(tk: Tools, r: StreetRoute, at: Snap | null = tk.hover) {
  const free = ([lng, lat]: [number, number]): RouteEnd => ({ kind: "free", ...lngLatToPack(lng, lat), level: tk.freeLevel() });
  const to = at && at.kind !== "free" ? tk.endOf(at) : free(r.last);
  // T-3129: rail on roads is an ordinary route through the fitted corners, as the real snap's
  if (!tramTrack.peek()) return { from: tk.start!.end, to, pis: r.pis, tracks: buildMode(true).count, through: true, design: designSpeed.peek(), flyover: flyoverSpeed.peek(), spacing: trackSpacing.peek(), hsr: highSpeed.peek(), tram: false, ramp: autoRamp.peek(), ...tk.joinReq(at) };
  return { from: tk.start!.end, to, pis: r.pis, tracks: singleTrack.peek() ? 1 : 2, through: true, design: designSpeed.peek(), hsr: false, tram: true, street: true, streetLine: r.line, ramp: false, ...tk.joinReq(at) };
}

/** A real route's request (T-727d): from the start, or on open ground from the route's first
 * point; to the player's own track under the pointer, else the route's last point. */
export function realReq(tk: Tools, r: RealRoute, at: Snap | null = tk.hover) {
  const free = ([lng, lat]: [number, number]): RouteEnd => ({ kind: "free", ...lngLatToPack(lng, lat), level: tk.freeLevel() });
  const se = tk.start!.end;
  return { from: se.kind === "free" ? free(r.first) : se, to: at && at.kind !== "free" ? tk.endOf(at) : free(r.last), pis: r.pis, tracks: buildMode(true).count, through: true, design: designSpeed.peek(), flyover: flyoverSpeed.peek(), spacing: trackSpacing.peek(), hsr: highSpeed.peek(), tram: tramTrack.peek(), busway: buswayTrack.peek(), ramp: autoRamp.peek() && !buswayTrack.peek(), ...tk.joinReq(at) };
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
  if (tk.tooFar(h) || (p && tk.onStart(p.px, p.py, h))) {
    tk.wantKey = "";
    tk.lastPreview = null;
    tk.previewKey = "";
    tk.clearPreview();
    return false;
  }
  const req = tk.routeReq(tk.endOf(h), undefined, h);
  const key = JSON.stringify(req);
  if (!tk.wantKey || tk.wantKey === tk.previewKey) tk.waitFrom(false);
  tk.wantKey = key;
  const g = tk.startLocal(h);
  tk.localFor = g ? { key, pts: g.a.pts } : null;
  const from = tk.start;
  tk.client.preview(req, (a) => {
    // T-3260: a ghost from a start on track leaves along its heading (its lead-in or tangent corner)
    if (from === tk.start && !from.dir && from.end.kind !== "free" && a.verts.length >= 8) {
      const ux = a.verts[4] - a.verts[0], uy = a.verts[5] - a.verts[1], l = Math.hypot(ux, uy);
      if (l > 1e-9) from.dir = [ux / l, uy / l];
    }
    // T-4136: an answer for this run is newer than the one shown (one in flight, answered in order), so it is shown
    // even when the pointer has moved on since it was asked, bent to the pointer until the newest lands (T-830's
    // click still takes only the answer for its own spot)
    if (tk.start === from && !tk.snapped && tk.wantKey) tk.showPreview(a, key, tk.wantKey === key);
  });
  if (!tk.lastPreview) tk.drawStandIn(h);
  return true;
}

/** T-4210: the drawing tool's settings for a ghost laid on the page; null for the track it does not lay (quad, tram,
 * busway) */
export function tangentSpec(tk: Tools): TangentSpec | null {
  if (quadTrack.peek() || tramTrack.peek() || buswayTrack.peek() || buildMode(true).count > 2 || Math.abs(trackSpacing.peek() - 4) > 1e-3) return null;
  return { level: tk.freeLevel(), design: designSpeed.peek(), hsr: highSpeed.peek(), single: singleTrack.peek() };
}

/** T-4210: the tangent segment from a run's bare end `o` (local units, its heading and level) to open ground `h`, laid
 * on the page; null where the worker lays another route (a snap, track or a beside spot under the pointer, another
 * build level) or the code is not loaded yet */
export function localGhost(tk: Tools, o: { lx: number; ly: number; dir?: [number, number]; tangent?: { level: number } }, h: Snap | null) {
  const sp = tk.tangentSpec();
  if (!sp || !o.dir || !o.tangent || o.tangent.level !== sp.level || h?.kind !== "free" || tk.snapped || tk.real?.active || tk.street?.isOn || tk.hoverBeside) return null;
  return ghostTangent(o.lx, o.ly, o.dir, h.lx, h.ly, sp);
}

/** `localGhost` from the start to `h` (once per pointer spot), unless an answer from this start differed from it */
export function startLocal(tk: Tools, h: Snap | null = tk.hover) {
  const st = tk.start;
  if (!st?.tangent || tk.localOff === st || !h) return null;
  const l = tk.lastLocal;
  if (l?.st === st && l.h === h) return l.g;
  const [lx, ly] = toLocal(st.lng, st.lat);
  const g = tk.localGhost({ lx, ly, dir: st.dir, tangent: st.tangent }, h);
  tk.lastLocal = { st, h, g };
  return g;
}

/** T-4210: answer `a`'s figures on the shape laid on the page for the pointer's spot, in place of bending `a` */
export function localAs(tk: Tools, a: PreviewAnswer): PreviewAnswer | null {
  const g = tk.startLocal();
  return g ? { ...g.a, ok: a.ok, cost: a.cost, mult: a.mult, issues: a.issues, ground: a.ground, noFlyover: a.noFlyover } : null;
}

/** T-4143: before the run's first answer there is nothing to bend, and the worker can be busy for seconds (a whole
 * state after a pan's street speeds land, an hour's trips): the ghost is drawn from what the page has, the start, its
 * heading if it has one and the pointer, until the checked answer replaces it. A click still waits for its own. */
export function drawStandIn(tk: Tools, h: Snap) {
  const g = tk.startLocal(h);
  if (g) return tk.drawLaid(g.a);
  const st = tk.start!, [sx, sy] = toLocal(st.lng, st.lat);
  tk.standIn(sx, sy, h, st.dir ?? tk.trackHeading(st, sx, sy, h), st.z ?? tk.heightOf(st.end, sx, sy));
}

/** the stand-in ghost from (sx, sy), leaving along `dir` when given, at height `z` (m), to the pointer's `h` */
export function standIn(tk: Tools, sx: number, sy: number, h: Snap, dir: [number, number] | undefined, z: number) {
  const pts = standInPts(sx, sy, h.lx, h.ly, dir, z, tk.heightOf(tk.endOf(h), h.lx, h.ly));
  tk.bent = null;
  tk.overlay.renderer.setPreview(strokesFromPreview(pts, false, undefined, true, undefined, singleTrack.peek() ? 0 : 255, highSpeed.peek(), tramTrack.peek()));
  tk.overlay.invalidate();
}

/** T-4210: a ghost laid on the page, drawn as it is (no answer to bend yet) */
export function drawLaid(tk: Tools, a: PreviewAnswer) {
  tk.bent = null;
  tk.overlay.renderer.setPreview(tk.ghostStrokes(a));
  tk.overlay.invalidate();
}

/** where a click's segment ends (local units): a real or street route's last point on open ground, else the click's snap */
export function clickEnd(s: Snap, rc: RealClick, sc: StreetClick): [number, number] {
  return rc?.kind === "route" && s.kind === "free" ? toLocal(...rc.route.last) : sc?.kind === "route" && s.kind === "free" ? toLocal(...sc.route.last) : [s.lx, s.ly];
}

/** T-4208: at a click, the segment's stand-in (T-4210: drawn ahead of the worker by the caller, game/pending.ts, until
 * the network holding it is drawn): this request's own answer when it is in, else the segment laid on the page for
 * the click's spot, else the ghost as shown; and the run's onward start set for the ghost until the answer */
export function clickAhead(tk: Tools, p: PreviewAnswer | null, s: Snap, chain: boolean, bare: boolean): Strokes | null {
  const r = tk.overlay.renderer;
  const laid = tk.startLocal(s), shown = tk.bent?.a ?? tk.lastPreview;
  const q = p ?? laid?.a ?? null;
  tk.stampExact = !!q;
  const st = q ? (q.pts.length >= 6 ? tk.ghostStrokes(q) : null) : r.previewSrc;
  const stamp = st?.count ? { ...st, marks: undefined, chevrons: undefined } : null;
  tk.bent = null;
  // the heading the next start takes (segmentClick), so the ghost keeps its shape when the answer lands: the laid
  // segment's end (the track model's own), else the answer's or the ghost's as shown
  const eh = laid ? { ux: laid.end[0], uy: laid.end[1] } : (q ?? shown) ? endHeading((q ?? shown)!.verts, (q ?? shown)!.pts, (q ?? shown)!.arc, toLngLat, toLocal, (q ?? shown)!.speeds) : null;
  const { lx, ly } = s, [lng, lat] = toLngLat(lx, ly);
  // the click on open ground is the new segment's bare end, so the next one from it is a tangent route too
  const sp = bare ? tk.tangentSpec() : null;
  tk.clicked = { onward: chain ? { lx, ly, lng, lat, dir: eh ? [eh.ux, eh.uy] : undefined, z: tk.heightOf(tk.endOf(s), lx, ly), tangent: sp ? { level: sp.level } : undefined } : null };
  tk.drawOnward();
  tk.place();
  return stamp;
}

/** T-4208: the ghost while a click's answer is awaited, from the click's end to the pointer; none when the run ends there */
export function drawOnward(tk: Tools) {
  const o = tk.clicked?.onward, h = tk.hover;
  if (o && h && !tk.endRun && !tk.tooFar(h, o)) {
    const [ax, ay] = tk.screen(o.lx, o.ly), [bx, by] = tk.screen(h.lx, h.ly);
    if (Math.hypot(ax - bx, ay - by) >= 3) {
      const g = tk.localGhost(o, h);
      return g ? tk.drawLaid(g.a) : tk.standIn(o.lx, o.ly, h, o.dir, o.z);
    }
  }
  tk.clearPreview();
}

/** T-4143: the way track leaves a start on track before any answer says (local units, unit length): along the track
 * there, toward the pointer; none on open ground */
export function trackHeading(tk: Tools, st: Placed, sx: number, sy: number, h: Snap): [number, number] | undefined {
  const n = tk.pickNet;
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
  if (node !== undefined) return (clickWorld()?.nodes.get(node)?.level ?? tk.freeLevel()) * 8;
  const n = tk.pickNet;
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
  return tk.freeLevel() * 8;
}

/** T-3260: Ctrl held while a segment is drawn on from track: the segment runs straight on from its start.
 * T-3608: only with the street snap switch off; with it on, Ctrl just pauses the snap and the end is free. */
export function straightOn(tk: Tools): boolean {
  const switchOn = tramTrack.peek() ? snapStreets.peek() && !snapRealTram.peek() : snapRoads.peek();
  return tk.noSnap && !!tk.start?.dir && !tk.real.active && !tk.street.isOn && !switchOn;
}

/** T-3260: `s` with Ctrl held: open ground moved onto the straight line on from the start (either way, so a
 * branch off the middle of track goes straight either way); anything else as it is */
export function straight(tk: Tools, s: Snap): Snap {
  const st = tk.start;
  if (!st?.dir || s.kind !== "free" || !tk.straightOn()) return s;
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
  return tk.nearPts(tk.flying.map((f) => f.pts), p.x, p.y) ? "sent" : null;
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

/** T-4208: the camera moved: a track or station ghost's end follows the still pointer to the map spot now under it */
export function cameraMoved(tk: Tools) {
  const p = tk.pointer, t = tool.peek();
  if (!p || touchInput.peek() || (t !== "track" && t !== "station") || (!tk.hover && !tk.hoverBeside)) return;
  const q = tk.map.project([p.lng, p.lat]);
  if (Math.hypot(q.x - p.px, q.y - p.py) < 0.5) return;
  tk.move({ point: { x: p.px, y: p.py }, lngLat: tk.map.unproject([p.px, p.py]) } as MapMouseEvent);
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
  return metresBetween(from.lng, from.lat, lng, lat) > MAX_PIECE_KM * 1000;
}

/** T-4142: coalesce ghost GL rebuilds and DOM mark updates from move() / showPreview() to once per animation frame */
export function schedulePaint(tk: Tools, ghost: boolean) {
  if (ghost) tk.paintGhost = true;
  if (tk.paintRaf) return;
  tk.paintRaf = requestAnimationFrame(() => {
    tk.paintRaf = 0;
    const g = tk.paintGhost;
    tk.paintGhost = false;
    if (g) tk.drawGhost();
    tk.place();
  });
}

export function clearPreview(tk: Tools) {
  tk.paintGhost = false;
  tk.bent = null;
  trackGhostRefusal.value = null;
  tk.overlay.renderer.setPreview(null);
  tk.overlay.invalidate();
}

/** `newest`: the answer for the newest request (a real or street route's always is); an older one is shown too, and
 * the wait for the newest counts again from it */
export function showPreview(tk: Tools, a: PreviewAnswer, key: string, newest = true) {
  // T-4210: an answer whose route is not the one laid on the page (water, a ramp, a refusal's) turns that off for the start
  const lf = tk.localFor;
  if (lf?.key === key && tk.start && a.pts.length >= 6 && !sameLine(lf.pts, a.pts, (x, y) => tk.screen(x, y), LOCAL_PX)) tk.localOff = tk.start;
  tk.lastPreview = a;
  tk.previewKey = key;
  trackGhostRefusal.value = a.ok ? null : (describeIssues(a.issues) || tr("trackTagRows.cannotPlace"));
  // a real route's preview (T-727d) answers what the ghost waits for too
  if (newest) tk.wantKey = key;
  else tk.waitFrom(false);
  schedulePaint(tk, true);
}

/** T-4136: the ghost drawn: the answer held, bent to the pointer while the pointer has moved on from its spot */
export function drawGhost(tk: Tools) {
  const a = tk.lastPreview;
  if (!a || tk.clicked) return;
  const b = tk.previewKey !== tk.wantKey && !tk.snapped ? tk.localAs(a) ?? tk.bend(a) : null;
  tk.bent = b ? { from: a, a: b } : null;
  const g = b ?? a;
  tk.overlay.renderer.setPreview(g.pts.length >= 6 ? tk.ghostStrokes(g) : null);
  tk.overlay.invalidate();
}

/** T-4136: answer `a` moved so its end is at the pointer's spot: everything in it turned and scaled about the
 * start, a point by its distance from the start eased from none to all of it when the start has a heading (so the
 * ghost still leaves along it, and the part near the start stays as checked), all of it from a free start (whose
 * segment is straight). The figures are the answer's. Null with nothing to move or the pointer on the start. */
export function bend(tk: Tools, a: PreviewAnswer): PreviewAnswer | null {
  const h = tk.hover, st = tk.start, nv = a.verts.length;
  if (!h || !st || nv < 8) return null;
  // T-5128: pivot about the preview's actual start vertex so a shifted extension (off a wider bundle or a shifted
  // piece) stays pinned to its track end instead of swinging around the node centre
  const [sx, sy] = st.end.kind === "free" ? toLocal(st.lng, st.lat) : [a.verts[0], a.verts[1]];
  const qx = a.verts[nv - 4] - sx, qy = a.verts[nv - 3] - sy, q2 = qx * qx + qy * qy;
  const [ax, ay] = tk.screen(sx, sy), [bx, by] = tk.screen(h.lx, h.ly);
  if (q2 < 1e-6 || Math.hypot(ax - bx, ay - by) < 3) return null;
  // the factor (a complex number) that takes the answer's end to the pointer about the start
  const px = h.lx - sx, py = h.ly - sy, kr = (px * qx + py * qy) / q2, ki = (py * qx - px * qy) / q2;
  const reach = Math.sqrt(q2), eased = !!st.dir || st.end.kind !== "free";
  const moved = <T extends Float32Array | Float64Array>(src: T | undefined, stride: number): T | undefined => {
    if (!src) return src;
    const out = src.slice() as T;
    for (let k = 0; k + 1 < out.length; k += stride) {
      const dx = out[k] - sx, dy = out[k + 1] - sy;
      let w = 1;
      if (eased) {
        const t = Math.min(1, Math.hypot(dx, dy) / reach);
        w = t * t * (3 - 2 * t);
      }
      out[k] += w * (kr * dx - ki * dy - dx);
      out[k + 1] += w * (ki * dx + kr * dy - dy);
    }
    return out;
  };
  const arc = moved(a.arc, 4);
  if (arc) arc[2] *= Math.hypot(kr, ki);
  return { ...a, pts: moved(a.pts, 3)!, verts: moved(a.verts, 4)!, arc, marks: moved(a.marks, 3), legs: moved(a.legs, 4), ramps: moved(a.ramps, 3) };
}

/** T-5171 (Slice 3): every route preview comes from the sim's unified trial-network evaluator (`preview_route_pieces`),
 * carrying exact per-track polylines, end easing/tapering, spreads, and `member` flags, plus one-way chevrons (`ways`). */
export function ghostStrokes(a: PreviewAnswer) {
  const s = strokesFromPreview(a.pts, !a.ok, a.speeds, true, a.marks, a.lanes ?? 255, highSpeed.peek(), tramTrack.peek(), !!a.member);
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
