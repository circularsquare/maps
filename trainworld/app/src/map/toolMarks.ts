// The tools' marks on the map: the curve circle and tangent, the band, the marks and the tag (T-2374, moved out of tools.ts).

import { render } from "preact";
import { t as tr } from "../i18n";
import { Icon } from "./icons";
import { distance, unitMetres } from "../game/format";
import { legsRevision } from "./cellLegs";
import { clickWaiting } from "./toolWait";
import { metresBetween } from "../game/frame";
import { besideOn, singleTrack, stationKind, tool, trackType } from "../game/ui";
import { clickWorld } from "./clickMap";
import { endNode } from "./trackDraw";
import { pinned, reachOn } from "./trackReach";
import { pointAlong } from "./stationSnap";
import { slotLines } from "./trackStrokes";
import { slotTargetsAt } from "./trackSnap";
import { deleteTag } from "./toolDelete";
import { realStationUnder } from "./realStations";
import { world } from "../game/world";
import { type PreviewAnswer } from "../workers/clockClient";
import { anchor, edgeBox, toLngLat, toLocal } from "./geo";
import { pointerLocal } from "./pick";
import { edgesNear } from "./snapIndex";
import { screenRatio } from "./graphicsInfo";
import { boxVisibility } from "./strokeLod";
import { localCamera, viewPlanes } from "./gl";
import { arcOnScreen, drawTangent, endHeading } from "./curveCircle";
import { keepKids, placeAt, placeDirectionTag, shiftPlaced } from "./screenPlace";
import { curveLabels, legCurveLabels, placeCurveLabels, placementTag, rampLabels, slowestFirst, wayArrow } from "./trackTagRows";
import { STATION_KINDS } from "../game/modes";
import { drawingSpec } from "../game/trackKinds";
import { logShare } from "./modeBar";
import { NEAR_BAR_LO, NEAR_BAR_HI, BESIDE_PX, type Snap, tooFarText, withName } from "./toolParts";
import { tripsNear, lastPlacedName, el, svgMark, stationGhost, stationRings, checkGhost, brtRoads, brtSpot, boxGhost, BRT_STATION_PLATFORM, pickWords, roadCheck, boxSpot } from "./stationTool";
import { hidePortGhost, portMarks } from "./stationPort";
import { freeFirst, freeGhost, freeHint, freeStarted } from "./stationFree";
import { wrongTrack } from "./wrongTrack";
import { ST_TRAM } from "./stationGeometry";
import type { Tools } from "./tools";

export function curveCircle(tk: Tools, pv: PreviewAnswer | null) {
  const c = pv ? arcOnScreen(pv.arc, pv.verts, (x, y) => tk.screen(x, y)) : null;
  if (!c) {
    if (tk.circle) tk.circle.style.display = "none";
    return;
  }
  tk.circle ??= svgMark(tk, ["circle"], true);
  tk.circle.style.display = "";
  tk.circle.setAttribute("class", "curve-circle" + (pv!.ok ? "" : " bad"));
  placeAt(tk.circle, c.x, c.y, 0, 0, false);
  tk.circle.firstElementChild!.setAttribute("r", String(c.r));
}

export function curveTangent(tk: Tools, pv: PreviewAnswer | null) {
  const straightFromFree = tk.start?.end.kind === "free" && !(pv?.arc && pv.arc.length >= 3 && pv.arc[2] > 0);
  const h = pv && !straightFromFree ? endHeading(pv.verts, pv.pts, pv.arc, pv.speeds) : null;
  if (!h) {
    if (tk.tangent) tk.tangent.style.display = "none";
    return;
  }
  tk.tangent ??= svgMark(tk, ["line"], true);
  return drawTangent(tk.tangent, h, pv!.ok, (x, y) => tk.screen(x, y));
}

const bandBoxes = new WeakMap<Float32Array, Float64Array>();

export function drawBand(tk: Tools) {
  const { cam, renderer: { net: n } } = tk.overlay;
  const on = tool.peek() === "track" && !reachOn.peek() && besideOn.peek() && !!n && !!cam;
  if (!on) {
    if (tk.bandEl) {
      tk.bandEl.style.display = "none";
      tk.bandEl.width = tk.bandEl.height = 0; // T-3497: no backing store while hidden
    }
    tk.bandKey = "";
    return;
  }
  const c = tk.map.getCenter(), W = tk.overlay.cssW, H = tk.overlay.cssH, dpr = screenRatio();
  const key = `${c.lng},${c.lat},${tk.map.getZoom()},${tk.map.getBearing()},${tk.map.getPitch()},${W},${H},${world.peek()?.version},${document.documentElement.dataset.shade}`;
  if (tk.bandEl && key === tk.bandKey) return;
  tk.bandKey = key;
  if (!tk.bandEl) {
    tk.bandEl = document.createElement("canvas");
    tk.bandEl.className = "beside-band";
    tk.box.prepend(tk.bandEl);
  }
  const el = tk.bandEl;
  el.style.display = "";
  if (el.width !== Math.round(W * dpr) || el.height !== Math.round(H * dpr)) {
    el.width = Math.round(W * dpr);
    el.height = Math.round(H * dpr);
    el.style.width = `${W}px`;
    el.style.height = `${H}px`;
  }
  const g = el.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  g.beginPath();
  // Only the flat camera has one scale across the whole padded view, even when rotated.
  const at = tk.overlay.globe ? null : pointerLocal(tk.overlay, W / 2, H / 2);
  const reach = Math.hypot(W / 2 + BESIDE_PX, H / 2 + BESIDE_PX);
  const near = at && edgesNear(n, at[0], at[1], reach * at[2]);
  const view = viewPlanes(localCamera(cam, anchor()), W, H, BESIDE_PX);
  const xy = [0, 0];
  for (const pts of near ? near.map(e => e.pts) : n.edgePts.values()) {
    let box = bandBoxes.get(pts);
    if (!box) bandBoxes.set(pts, box = edgeBox(pts));
    if (boxVisibility(box, 0, view) === "outside") continue;
    for (let k = 0; k + 2 < pts.length; k += 3) {
      tk.overlay.toScreenInto(pts[k], pts[k + 1], xy);
      if (k === 0) g.moveTo(xy[0], xy[1]);
      else g.lineTo(xy[0], xy[1]);
    }
  }
  g.lineWidth = BESIDE_PX * 2;
  g.lineCap = g.lineJoin = "round";
  g.strokeStyle = getComputedStyle(el).getPropertyValue("--beside").trim() || "#3d82d6";
  g.globalAlpha = 0.1;
  g.stroke();
}

function stationKey(tk: Tools, real: string | null) {
  // Only a flat, pitch-free map translates every mark by the same amount.
  if (tk.overlay.cam?.globe !== null || freeStarted()) return null;
  const s = tk.overlay.renderer.stationStyle;
  return [
    tk.hover, tk.verdict(), real, clickWaiting(tk),
    clickWorld(), tk.pickNet, legsRevision(), tk.lastPlaced, unitMetres(), stationKind.peek(),
    tk.map.getZoom(), tk.map.getBearing(),
    s.ringPx, s.linePx, s.halfPitchPx, s.trackHalfPx, s.doubleOuterPx,
  ];
}

function shiftStationMarks(tk: Tools, real: string | null) {
  const kept = tk.stationKept;
  if (!kept) return false;
  const key = stationKey(tk, real);
  if (!key || !key.every((value, i) => value === kept.key[i])) return false;
  const [x, y] = tk.screen(kept.lx, kept.ly);
  const dx = x - kept.x, dy = y - kept.y;
  if (dx || dy) {
    for (const el of [tk.ghost, tk.rings, tk.ring, tk.tag]) {
      if (el && el.style.display !== "none" && el.style.visibility !== "hidden") shiftPlaced(el, dx, dy);
    }
    kept.x = x;
    kept.y = y;
  }
  return true;
}

export function placeMarks(tk: Tools) {
  const t = tool.peek();
  // Real station names can load while the pointer is still.
  const real = t === "station" && tk.pointer ? realStationUnder(tk.pointer.lng, tk.pointer.lat) : null;
  if (t === "station" && shiftStationMarks(tk, real)) return;
  tk.stationKept = null;
  let k = 0;
  const put = (m: HTMLDivElement, lx: number, ly: number, dx = 0, dy = 0) => {
    const [x, y] = tk.screen(lx, ly);
    placeAt(m, x, y, dx, dy);
  };
  const start = t === "track" ? tk.ghostStart : null;
  const { w, n } = tk.snapMap;
  if (t === "point" && tk.pointSpot) put(el(tk, k++, "pi-mark"), tk.pointSpot.lx, tk.pointSpot.ly);
  const pin = pinned.peek();
  const pts = pin && n?.edgePts.get(pin.edge);
  if (pin && pts) {
    const rail = slotLines(pts, { id: pin.edge })[pin.slot];
    if (rail) put(el(tk, k++, "pi-mark hot"), ...pointAlong(rail, pin.at));
  }
  const hTrack = t === "track" ? tk.hover : null;
  const slotTargets =
    hTrack?.kind === "node" &&
    singleTrack.peek() &&
    w &&
    n &&
    !(tk.start && endNode(tk.start.end) === hTrack.node)
      ? slotTargetsAt(tk, w, n, hTrack.node, true)
      : null;
  const activeSlot = slotTargets && hTrack?.kind === "node" && hTrack.pick?.piece === slotTargets.edge.id ? hTrack.pick.slot : -1;
  let endPick = activeSlot >= 0;
  let activeSlotConflict = false;
  if (start) {
    const pv = tk.shownPreview;
    // where the segment starts, which from a station is past its platform (T-1155)
    if (pv && pv.verts.length >= 2) put(el(tk, k++, "pi-mark"), pv.verts[0], pv.verts[1]);
    else put(el(tk, k++, "pi-mark"), ...toLocal(start.lng, start.lat));
    if (pv) {
      // T-4994: dots on the tracks of a wider piece the route joins (`TrackApi::preview_dots`)
      if (pv.dots) {
        for (let i = 0; i + 2 < pv.dots.length; i += 3) {
          if (pv.dots[i + 2] === 1 && activeSlot >= 0) continue;
          put(el(tk, k++, "snap-ring join pick"), pv.dots[i], pv.dots[i + 1]);
          if (pv.dots[i + 2] === 1) endPick = true;
        }
      }
      const from = k;
      const top = drawingSpec(trackType.peek(), tk.street.active).vCapKmh;
      k += placeCurveLabels(slowestFirst(legCurveLabels(pv.legs, top), rampLabels(pv.ramps), curveLabels(pv.verts, top)), (x, y) => tk.screen(x, y), tk.overlay.cssW, tk.overlay.cssH, (i) => el(tk, from + i, "pi-label"));
    }
  }
  // T-5255 / T-6189: hovering adjacent tracks of a wider piece (end or mid-way) shows one yellow dot per chosen track
  const pvDots = start ? tk.shownPreview?.dots : undefined;
  if (
    !endPick &&
    !slotTargets &&
    (hTrack?.kind === "node" || hTrack?.kind === "edge") &&
    hTrack.dots?.length &&
    !(pvDots?.length && tk.start && hTrack.kind === "node" && endNode(tk.start.end) === hTrack.node)
  ) {
    endPick = true;
    for (const [dx, dy] of hTrack.dots) put(el(tk, k++, "snap-ring join pick"), dx, dy);
  }
  // T-5185: per-slot snap targets with direction arrows (and direction-match state) at multi-track end nodes
  if (slotTargets) {
    for (const s of slotTargets.slots) {
      const active = s.slot === activeSlot;
      if (active && s.match === "conflict") activeSlotConflict = true;
      const cls = "slot-target" + (active ? " active" : "") + (s.match ? ` ${s.match}` : "");
      const m = el(tk, k++, cls);
      m.dataset.slot = String(s.slot);
      if (s.match) m.dataset.match = s.match;
      else delete m.dataset.match;
      keepKids(m, [wayArrow(s.deg, s.flow === "both", "")]);
      placeAt(m, s.sx, s.sy, 0, 0);
    }
  }
  for (let i = k; i < tk.marks.length; i++) tk.marks[i].style.display = "none";
  curveCircle(tk, start ? tk.shownPreview : null);
  const tangent = curveTangent(tk, start ? tk.shownPreview : null);

  // the platform ghost shows only while the station tool snaps (below)
  if (tk.ghost) tk.ghost.style.display = "none";
  if (tk.rings && !(t === "line" && tk.busStops?.placingStop)) stationRings(tk, null);
  const draw = tk.drawTool(t);
  if (draw) {
    tk.ring.style.display = "none";
    draw.place();
    return;
  }
  if (t === "point") {
    tk.ring.style.display = tk.tag.style.display = "none";
    return;
  }
  // the delete tool: a ring on the station or flyover, and what a click removes by the cursor
  if (t === "delete") {
    const d = tk.delHover, tag = deleteTag(tk);
    if (d && d.kind !== "track" && d.kind !== "bus" && d.kind !== "building") {
      tk.ring.className = "snap-ring";
      tk.ring.style.display = "";
      put(tk.ring, d.lx, d.ly);
    } else tk.ring.style.display = "none";
    if (tag) showTag(tk, tag.text, tag.bad, ...tk.delAt);
    else tk.tag.style.display = "none";
    return;
  }
  // the snap ring and the cursor tag
  const kind = t === "station" ? stationKind.peek() : null;
  if (kind !== "port") hidePortGhost();
  if (t === "station" && !kind) {
    // Auto with nothing of any mode's under the pointer: no ghost, no tag
    tk.ring.style.display = "none";
    tk.tag.style.display = "none";
    tk.shown = null;
    return;
  }
  if (kind === "port") {
    tk.ring.style.display = "none";
    tk.shown = null;
    // T-1777: a pointer gone off the map (no hover) leaves no ghost or tag
    if (!tk.hover) return void (hidePortGhost(), (tk.tag.style.display = "none"));
    return portMarks(tk, (c, bad, x, y) => showTag(tk, c, bad, x, y));
  }
  if (kind === "bus") {
    // T-3378: a BRT station's ghost along the road or bus route by the pointer; T-3999: the bus kind only
    tk.ring.style.display = "none";
    tk.shown = null;
    const p = tk.pointer;
    if (!p || !tk.hover) return void (tk.tag.style.display = "none");
    const b = brtSpot(tk, p.lng, p.lat, brtRoads()), here: Snap = { kind: "free", lx: 0, ly: 0 };
    if (b) {
      // T-4989: refused where the sim would refuse the click's edit
      const c = roadCheck(tk, { kind: "brt", x: b.x, y: b.y, heading: b.heading });
      boxGhost(tk, b.lx, b.ly, b.ways, b.perM, c.ok === false, BRT_STATION_PLATFORM, 0, ST_TRAM);
      stationRings(tk, { ...here, lx: b.lx, ly: b.ly });
      const lines = helpLines(tk, { ...here, lx: b.lx, ly: b.ly }, null);
      if (c.ok === false) showTag(tk, c.why, true, p.px, p.py);
      else if (lines.length) showTag(tk, lines, false, p.px, p.py);
      else tk.tag.style.display = "none";
    } else if (b === null) showTag(tk, ...withName(real, tr("tools.notBesideRoad")), p.px, p.py);
    else tk.tag.style.display = "none";
    return;
  }
  const row = (s: string) => Object.assign(document.createElement("div"), { textContent: s });
  if (t === "station" && freeStarted()) {
    // T-3999 (T-794, T-907): after the first click on open ground, the station and its own piece toward the pointer
    tk.ring.style.display = "none";
    tk.shown = null;
    const g = freeGhost(tk, (lx, ly, ways, perM, bad, plat, look, span) => boxGhost(tk, lx, ly, ways, perM, bad, plat, 0, look, span));
    const p = tk.pointer;
    if (!g || !p) return void (tk.tag.style.display = "none");
    stationRings(tk, g.mid);
    if (g.ok === false) {
      const first = freeFirst(), q = first && tk.map.project([first.lng, first.lat]);
      const why = q ? wrongTrack(tk, q.x, q.y) : null;
      return void showTag(tk, why ? [row(g.why), row(why)] : g.why, true, p.px, p.py);
    }
    const lines = helpLines(tk, g.mid, freeHint());
    if (g.text) lines.splice(1, 0, row(g.text));
    showTag(tk, lines, false, p.px, p.py);
    return;
  }
  if (t === "station") checkGhost(tk);
  const h = t === "station" ? tk.stationSpot() : tk.hover;
  const v = t === "station" ? tk.verdict() : null;
  if (t === "station") tk.shown = h && h.kind !== "free" ? v : null;
  if (t === "station" && h?.kind === "free") {
    // T-3999: open ground takes a station by two clicks (its first end, then its direction); the ring marks the first
    tk.ring.className = "snap-ring";
    tk.ring.style.display = "";
    put(tk.ring, h.lx, h.ly);
    const lines = helpLines(tk, h, real);
    const why = tk.rested() ? wrongTrack(tk, tk.pointer!.px, tk.pointer!.py) : null;
    lines.splice(real ? 1 : 0, 0, row(why ?? freeHint()));
    showTag(tk, lines, false, ...tk.screen(h.lx, h.ly));
    return;
  }
  // T-1721: the track tool's point: red branching off a piece, yellow joining at a node, blue beside track
  const hb = t === "track" && h?.kind === "free" ? tk.hoverBeside : null;
  tk.ring.className = "snap-ring" + (t !== "track" ? "" : hb ? " beside" : h?.kind === "edge" ? " branch" : h?.kind === "node" ? " join" : ""); // i18n-ignore: diagnostics, not shown to players
  if (t === "station" && h && h.kind !== "free") {
    // (a station shows its box, or nothing before its track's first answer, never the snap ring; T-6067: a station
    // refused for room has the red dot on what it runs into)
    const mark = v?.ok === false ? v.mark : undefined;
    tk.ring.style.display = "none";
    stationRings(tk, boxSpot(h, v) ?? h);
    stationGhost(tk, h);
    if (mark) {
      tk.ring.className = "snap-ring branch"; // i18n-ignore: class names
      tk.ring.style.display = "";
      put(tk.ring, ...mark);
    }
  } else if (t === "track" && h && !endPick && (h.kind !== "free" || h.level !== undefined)) {
    tk.ring.style.display = "";
    put(tk.ring, h.lx, h.ly, ...(h.kind === "node" && h.dot ? h.dot : [0, 0]));
  } else if (hb) {
    tk.ring.style.display = "";
    put(tk.ring, hb.lx, hb.ly);
  } else if (t === "track" && h && tk.real.ringAt) {
    tk.ring.style.display = "";
    put(tk.ring, ...toLocal(...tk.real.ringAt));
  } else if (t === "track" && !tk.start && h?.kind === "free" && tk.street.ringAt) {
    tk.ring.style.display = "";
    put(tk.ring, ...toLocal(...tk.street.ringAt));
  } else tk.ring.style.display = "none";
  const pv = tk.shownPreview, rt = t === "track" && tk.start && h ? tk.real.tag() ?? tk.street.tag() : null;
  const at = h ? tk.screen(h.lx, h.ly) : null;
  const refusal = !rt && t === "track" && tk.ghostStart && h && !tk.snapped && tk.tooFar(h, tk.ghostStart);
  const trackWhy = t === "track" && h?.kind === "free" && h.level === undefined && !hb && !tk.real.ringAt && !tk.street.ringAt && !tk.snapped && tk.rested()
    ? wrongTrack(tk, tk.pointer!.px, tk.pointer!.py) : null;
  if (rt) {
    // T-727d: a real route still being found (the spinner once it takes a while), or none
    const kids: (string | Node)[] = [];
    if (rt.spin) kids.push(Object.assign(document.createElement("i"), { className: "spin" }));
    if (rt.text) kids.push(rt.text);
    if (kids.length) showTag(tk, kids, rt.bad, ...at!, tangent);
    else tk.tag.style.display = "none";
  } else if (refusal) {
    showTag(tk, tooFarText(refusal), true, ...at!, tangent);
  } else if (t === "track" && tk.ghostStart && h && (pv || tk.waiting())) {
    const rows: HTMLDivElement[] = pv ? placementTag(pv, tk.freeLevel(h), drawingSpec(trackType.peek(), tk.street.active)) : [document.createElement("div")];
    if (activeSlotConflict) {
      const warn = document.createElement("div");
      warn.className = "bad";
      warn.textContent = tr("tools.oppositeWay");
      rows.push(warn);
    }
    if (trackWhy) rows.push(row(trackWhy));
    // T-1039: still working on the newest ghost or the click
    if (tk.waiting()) rows[0].prepend(Object.assign(document.createElement("i"), { className: "spin row-dot" }));
    showTag(tk, rows, false, ...at!, tangent);
  } else if (t === "station" && h && h.kind !== "free") {
    if (v?.ok === false) showTag(tk, ...withName(real, v.why), ...at!, tangent);
    else {
      const lines = helpLines(tk, h, real);
      if (lines.length) showTag(tk, lines, false, ...at!, tangent);
      else tk.tag.style.display = "none";
    }
    const key = stationKey(tk, real);
    if (key) tk.stationKept = { key, lx: h.lx, ly: h.ly, x: at![0], y: at![1] };
  } else if (t === "track" && !tk.start && h?.kind === "node" && h.connect) {
    showTag(tk, tr("tools.connectTrack"), false, ...at!, tangent);
  } else if (trackWhy) {
    showTag(tk, trackWhy, false, ...at!, tangent);
  } else tk.tag.style.display = "none";
}

/** The cursor tag with `content`, red when `bad`, by the screen point (x, y). */
export function showTag(tk: Tools, content: string | (string | Node)[], bad: boolean, x: number, y: number, tangent?: ReturnType<typeof drawTangent>) {
  tk.tag.style.display = "";
  tk.tag.className = "tool-tag build-tag" + (bad ? " bad" : "");
  const nodes = (typeof content === "string" ? [content] : content).map(
    (item) => typeof item === "string" ? document.createTextNode(item) : item);
  if (clickWaiting(tk) && !nodes.some((n) => n instanceof Element && (n.matches(".spin") || n.querySelector(".spin")))) {
    const spin = Object.assign(document.createElement("i"), { className: "spin row-dot" });
    const row = nodes.find((n): n is Element => n instanceof Element);
    if (row) row.prepend(spin);
    else nodes.unshift(spin);
  }
  keepKids(tk.tag, nodes);
  placeDirectionTag(tk.tag, x, y, tangent);
}

/** The station tool's tag lines: `first` if any, how far from the station placed last (T-312),
 * the trips near (T-412) over a bar of their size on a log scale (T-2271). */
export function helpLines(tk: Tools, h: Snap, first: string | null): HTMLDivElement[] {
  const row = (s: string) => Object.assign(document.createElement("div"), { textContent: s });
  const lines = first ? [row(first)] : [];
  for (const w of pickWords(tk)) lines.push(row(w));
  const last = lastPlacedName(tk), [lng, lat] = toLngLat(h.lx, h.ly);
  if (last) lines.push(row(tr("tools.fromLast", { distance: distance(metresBetween(lng, lat, last.lng, last.lat)), name: last.name })));
  const trips = tripsNear(tk, lng, lat), kind = stationKind.peek();
  if (trips && kind) {
    const { colour, icon: kindIcon } = STATION_KINDS[kind];
    const waiting = trips.coming && !trips.legs;
    const text = row(waiting ? tr("networkTips.calculating") : trips.text);
    // T-4105, T-4135: the row starts with the icon of the kind a click would place; no row names the kind
    const icon = Object.assign(document.createElement("span"), { className: "kind-icon" });
    icon.style.color = colour;
    render(Icon[kindIcon](), icon);
    text.prepend(icon);
    text.className = "near-row";
    lines.push(text);
    if (!waiting) {
      const bar = Object.assign(document.createElement("div"), { className: "size-bar" });
      bar.style.setProperty("--kind", colour);
      const fill = document.createElement("i");
      fill.style.width = `${(100 * logShare(trips.legs, NEAR_BAR_LO, NEAR_BAR_HI)).toFixed(1)}%`;
      bar.append(fill);
      lines.push(bar);
      if (trips.coming) lines.push(row(tr("networkTips.calculating")));
    }
  }
  return lines;
}
