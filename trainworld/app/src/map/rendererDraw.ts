import { placeScale } from "./linePlace";
// The renderer's per-frame draw, one function a pass, moved out of renderer.ts (T-2374).

import { rgbf } from "../game/palette";
import { trace, tracing } from "../game/freezeTrace";
import { ANNEX_ROOM, ST_ROOM, BOX_WIDTH_ZOOM, boxHalfPxAtBoxZoom, BRIDGE_HALF_PX, connectorHalfPx, dotRing, spanningPairs, PLATFORM_HALF_M, PLATFORM_POINTS, SEL_GLOW_PX, SEL_OUTLINE_PX, shapePoints, STATION_BOX_ZOOM, STATIONS_ZOOM, TRAINS_ZOOM, stationMarginPx, stationRadii, stationRing, stationShape, type Project, type StationShape } from "./stationGeometry";
import { SHADES, shadeColours } from "../game/shades";
import { world } from "../game/world";
import { MOVING_PLACE_MS } from "./moving";
import { anchor, anchorPsi, EARTH_C, kAtY, pxPerUnitAt, unitPerPxAt, type Anchor } from "./geo";
import { clipToCss, copiesOf, interp, localCamera, mercToCss, setCamera, viewCentreMerc, type Camera, type LocalCamera } from "./gl";
import { StrokeCache } from "./strokeCache";
import type { Around, StrokeSet } from "./strokeCheck";
import { STENCIL_BIT } from "./buildingFloors";
import { backBaseOf } from "./networkEval";
import { trainsDrawn, type NetworkBuffers } from "./networkTypes";
import { bandGapPx, BAND_SHARE } from "./bandConstants";
import { profileLine } from "./profiles";
import { drawnCars, TrainGather, type TrainCpu } from "./trainCull";
import { BridgeGather, PlatGather, StationGather } from "./stationCull";
import { HOT_STATIONS, SEL_MAX, SEL_STRIDE, STROKE_STATION_UNITS as units, setTrackPaint, type TrackPaint } from "./rendererShaders";
import { headingTable } from "./directionColour";
import { bpRailsPx, bpTrackPx, casingPx, railHalfPx, LINE_PX, lineCapPx, linePx, lineRampPx, lineWidthPx, pairXoFade, pieceOuterPx, trackPx, trackRampPx, TRAM_WIDTH } from "./strokeWidth";
import { flatMode, TOWER_FADE_M } from "./gradeMarks";
import { sizeAt } from "./stopMarkers";
import { hidden as vis } from "./visibility";
import { TRACK_RGB, BAD_RGB, BP_MID_RGB, BP_RAIL_RGB, BP_RAIL_SHARE, TRAIN_PX, HSR_WIDTH, HSR_STRIPE_PX, setSelLines, GHOST_MIN_PX, MUTE, smoothstep, laneState, laneOffPx, laneModes, viewStrokeSetup, CONFLICT_ZOOM, CROWD_RGB, TRACK_IN_BOX, StationGroups, DrawOptions, StrokeVao, GHOST_OUTLINE_PX, type PickedStrokes } from "./rendererParts";
import { seqFloats, type NetworkRenderer } from "./renderer";
import { buffer, attrib, pickStrokes, bindAt } from "./rendererStrokes";
import { drawnSelected, flushCrowdBuf, flushStationSelBuf, hotPairs, selectedDrawn, syncExtraSel } from "./rendererSelect";
import { applyHidden, sampleLevels } from "./rendererHidden";
import { flushLagBuf, freshFill, putLevels, releaseStaged } from "./rendererTrains";

// The low bits identify station whites (1 or 2). Replacing a white resets its grey but preserves building floors.
const PLATFORM_BIT = 0x40;
const STATION_MASK = ~STENCIL_BIT & 0xff;
const WHITE_MASK = STATION_MASK & ~PLATFORM_BIT;

type Ctx1 = NonNullable<ReturnType<typeof frameSetup>>;
type Ctx2 = Ctx1 & ReturnType<typeof strokeUniforms>;
type Ctx3 = Ctx2 & ReturnType<typeof strokeDraws>;

function frameSetup(rnd: NetworkRenderer, cam: Camera, time: number, zoom: number, dpr: number, opt: DrawOptions, view: readonly [number, number] | undefined, copy: number, first: boolean) {
  const gl = rnd.gl;
  rnd.quiet = false;
  releaseStaged(rnd, time);
  const n = rnd.net;
  if (!n) return null;
  freshFill(rnd);
  if (rnd.hiddenFor !== n || rnd.hiddenV !== vis.v) applyHidden(rnd, n);
  const uTime = rnd.sync(time);
  rnd.bubbles.hide();
  // the network's buffers are relative to the anchor they were built at (T-307)
  const a = n.anchor ?? anchor();
  const lc = localCamera(cam, a, copy);
  rnd.cam = cam;
  const vp = view ?? ([gl.drawingBufferWidth, gl.drawingBufferHeight] as const);
  const pxPerUnit = pxPerUnitAt(zoom) * dpr;

  if (first) rnd.timer.begin();

  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.STENCIL_TEST);
  gl.disable(gl.CULL_FACE);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  const k = opt.lineScale ?? 1;
  // the ramps STROKE_VS scales a stroke's width from (strokeWidth.ts)
  const wLine = lineRampPx(zoom, dpr, k);
  const wTrack = trackRampPx(zoom, dpr, k, false);
  const wSel = interp(zoom, [[9, 0.5], [12, 2.1], [15, 3]]) * dpr * k;
  const casing = casingPx(zoom, dpr, k);
  // the stations' sizes this frame, which the track through their boxes needs (T-236)
  const boxes = zoom >= STATION_BOX_ZOOM;
  const hidden = zoom < STATIONS_ZOOM;
  // a dot's rim is thinner than a box's (T-322)
  const ring = boxes ? stationRing(zoom) : dotRing(zoom);
  const boxLinePx = interp(BOX_WIDTH_ZOOM, LINE_PX), boxRingPx = stationRing(BOX_WIDTH_ZOOM);
  const wl = wLine / dpr;
  const lanes = laneState(zoom);
  rnd.stationStyle = { boxes, halfPitchPx: 0.5 * lanes.gap, radius: stationRadii(zoom, opt.dotScale ?? 1), linePx: wl, ringPx: ring, boxLinePx, boxRingPx, hidden };
  const project = projector(cam, a, vp[0] / dpr, vp[1] / dpr, copy);
  // T-3481: on-screen sizes are measured at the view's middle (local units), never at a station,
  // which can be in another city behind the globe (NaN) or where the globe's blend squeezes it
  const mid = viewCentreMerc(cam);
  const midX = mid ? (mid[0] - copy - a.merc[0]) * EARTH_C : n.stations[0] ?? 0, midY = mid ? (mid[1] - a.merc[1]) * EARTH_C : n.stations[1] ?? 0;
  // The track through the boxes (T-236, Anita: "maybe the track on top of the station"): the
  // track and line strokes drawn again, no wider than TRACK_IN_BOX of the box's white and
  // without casing (a Line view line at its stored place as outside, `lineCapPx`), where the stencil marks a station's white (1 the unselected, 2 the selected).
  const through = n.stationCount > 0 && boxes && rnd.hasStencil;
  // every box has one width on the ground (T-239): a plain box at the view's middle gives it on screen
  const kMid = kAtY(midY, a);
  const boxWhite = 2 * ((boxes && n.stationCount ? stationShape(midX, midY, { mx: 0, my: 0, ax: kMid, ay: 0, phi: 0 }, PLATFORM_HALF_M * kMid, project, rnd.stationStyle, false).halfWidth : 0) - ring);
  const trackCap = Math.max(1, TRACK_IN_BOX * boxWhite) * dpr;
  // T-1638: everything up to the stations changes only with the camera, the network and how it is
  // styled, so it is kept in a texture (layer 0, the track through the boxes layer 1) and drawn
  // again only when one of those changes; GL uploads outside the per-frame passes count as a change
  // (a second copy of the world is in view only over 180 or far out: drawn each frame, with no picture to hold for it)
  const kept = first && !rnd.gl.isContextLost() && Math.max(vp[0], vp[1]) <= rnd.cacheMax ? (view ? (rnd.snapCache ??= new StrokeCache(gl, 2)) : (rnd.mainCache ??= new StrokeCache(gl, 2))) : null;
  // (asked before the key below is put together: remaking the buffers counts in `rnd.uploads`)
  const cache = kept?.fits(vp[0], vp[1]) ? kept : null;
  const buses = !view && rnd.buses.any;
  if (!view) rnd.busesShown = buses;
  const stationsOff = opt.showStations === false;
  rnd.stationsOff = stationsOff;
  const flat = flatMode(opt.flatMarks, opt.allFlatMarks);
  const paintCode: TrackPaint["mode"] = opt.paint === "level" ? 1 : opt.paint === "speed" ? 2 : opt.paint === "profit" ? 3 : opt.paint === "direction" ? 4 : opt.paint === "reach" ? 5 : 0; // view: trackOverlay
  const moved = !cache || cache.stale([zoom, dpr, ...lc.m, ...lc.globe, ...lc.plane, ...lc.at, k, opt.dotScale ?? 1, paintCode, rnd.reachVersion, ...rnd.reachOffsets, opt.selLine, (opt.selLines ?? []).reduce((h, v) => (h * 31 + v + 1) | 0, 7), opt.selEdges.reduce((h, v) => (h * 31 + v + 1) | 0, 7), rnd.pickShapesV, opt.hotLine ?? -1, opt.hotEdge ?? -1, (opt.hotBuses ?? []).reduce((h, v) => (h * 31 + v + 1) | 0, 7), (opt.hotStops ?? []).reduce((h, v) => (h * 31 + v + 1) | 0, 7), opt.dimOthers ?? 1, flat, opt.showOneWayTrack ? 1 : 0, opt.rampMarks !== false ? 1 : 0, buses ? rnd.buses.version : -1, through ? 1 : 0, rnd.uploads, rnd.lineBands ? 1 : 0, stationsOff ? 1 : 0, vis.v], shadeColours()); // view: trackOverlay
  // T-7650: the map's own picture, not the complex map's or one drawn only to be counted
  const main = first && !view && !opt.recount;
  const at = `${zoom}/${mid}`;
  const again = main ? rnd.strokeCheck.answer(moved, performance.now()) : null;
  const redraw = moved || !!again;
  return { cam, time, lanes, zoom, dpr, opt, flat, paintCode, view, gl, n, uTime, a, lc, vp, pxPerUnit, k, wLine, wTrack, wSel, casing, boxes, hidden, ring, boxLinePx, boxRingPx, project, midX, midY, through, boxWhite, trackCap, cache, buses, stationsOff, main, at, again, redraw }; // view: trackOverlay
}

function beginStrokes(rnd: NetworkRenderer, c: Ctx1) {
  const { zoom, dpr, opt, n, a, lc, vp, wLine, wSel, casing, cache, buses, stationsOff, redraw } = c;
  rnd.quiet = true;
  if (cache && redraw) cache.begin(0);
  // the complexes' car parks under everything else (T-1528)
  if (redraw && !stationsOff) rnd.floors.draw(lc, vp, dpr, zoom);
  if (redraw && !stationsOff && zoom >= STATION_BOX_ZOOM) rnd.lots.draw(lc, vp, dpr);
  // bus lines have no strokes: their own pass, under the track (T-1464, busLayer.ts)
  if (redraw && buses) {
    const sh = shadeColours();
    rnd.buses.draw(lc, a, vp, zoom, dpr, { wLine, casing, wSel, bpMid: BP_MID_RGB, rail: BP_RAIL_RGB, railShare: BP_RAIL_SHARE, sel: opt.selLine, hot: opt.hotLine ?? -1, lit: opt.hotBuses ?? [], litStops: opt.hotStops ?? [], dim: opt.dimOthers ?? 1, shades: sh, fill: rgbf(sh.casing), casingRgb: rgbf(sh.casing),
      paint: opt.paint ?? null, phases: n.phases, meta: n.meta, trackRgb: TRACK_RGB, // view: trackOverlay
      // (the strokes' cache has a stencil; the canvas has one when `hasStencil`; another target is asked)
      stencil: cache ? true : c.view ? undefined : rnd.hasStencil });
  }
}

function strokeUniforms(rnd: NetworkRenderer, c: Ctx1) {
  const { zoom, dpr, opt, gl, lc, vp, k, wLine, lanes } = c;
  gl.useProgram(rnd.strokeProg);
  const u = rnd.strokeU;
  setCamera(gl, u, lc);
  gl.uniform2f(u.u_viewport, vp[0], vp[1]);
  gl.uniform1i(u.u_sel_line, opt.selLine);
  setSelLines(gl, u, opt.selLines);
  rnd.selectEdges(opt.selEdges);
  gl.uniform1i(u.u_sel_edge_n, rnd.selEdgesN);
  gl.activeTexture(gl.TEXTURE0 + units.selectedEdges);
  gl.bindTexture(gl.TEXTURE_2D, rnd.selEdgesTex);
  gl.uniform1i(u.u_sel_edges, units.selectedEdges);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform2i(u.u_hot, opt.hotLine ?? -1, opt.hotEdge ?? -1);
  // T-4145: what is drawn ahead of the network hides the network's own strokes (map/lineAhead.ts)
  gl.uniform2i(u.u_ahead_n, rnd.aheadLinesTex ? rnd.aheadN[0] : 0, rnd.aheadEdgesTex ? rnd.aheadN[1] : 0);
  gl.activeTexture(gl.TEXTURE0 + units.aheadLines);
  gl.bindTexture(gl.TEXTURE_2D, rnd.aheadLinesTex);
  gl.uniform1i(u.u_ahead_lines, units.aheadLines);
  gl.activeTexture(gl.TEXTURE0 + units.aheadEdges);
  gl.bindTexture(gl.TEXTURE_2D, rnd.aheadEdgesTex);
  gl.uniform1i(u.u_ahead_edges, units.aheadEdges);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform1i(u.u_ahead, 0);
  gl.uniform1i(u.u_mode_hide, vis.modes);
  // T-2058: the other lines thinner, faded and solid
  const mute = (opt.dimOthers ?? 1) < 1 ? MUTE : null;
  gl.uniform1f(u.u_dim, mute ? 1 : opt.dimOthers ?? 1);
  gl.uniform2f(u.u_mute, mute?.[0] ?? 0, mute?.[1] ?? 0);
  const shades = shadeColours();
  const paint: TrackPaint = {
    mode: c.paintCode, // view: trackOverlay
    levelColours: rnd.levelColours,
    headingColours: headingTable(shades),
    casingRgb: rgbf(shades.casing),
    profitTex: c.paintCode === 5 ? rnd.reachTex : rnd.profitTex, // view: trackOverlay
    profitN: c.paintCode === 5 ? rnd.reachN : rnd.profitN, // view: trackOverlay
    reachOffsets: rnd.reachOffsets,
    trackRgb: TRACK_RGB,
    bpOffRail: rgbf(shades.offRail),
    bpOffFade: rgbf(shades.offFade),
    levelHide: vis.levels,
  };
  setTrackPaint(gl, u, paint);
  // Lines sharing track are drawn over each other, the last on top (T-190); picking knows the
  // line width, and that no line strokes are drawn when the track is coloured by height, speed, profit or direction.
  rnd.slotPx = opt.paint ? 0 : wLine / dpr; // view: trackOverlay
  // T-1799: lines sharing track side by side, onto their own tracks as double track opens into its two close in;
  // in the Traffic view each its riders' width
  const view = rnd.trafficWidths ? "traffic" : "line"; // view: ridersWidth
  const setup = viewStrokeSetup(view, zoom, lanes, k, {
    lineBands: !!rnd.lineBands,
    paint: !!opt.paint, // view: trackOverlay
    hasTrafficPlaces: rnd.placeLook === 1,
  });
  const bandOn = setup.bandOn;
  rnd.bandPx = bandOn * wLine / dpr;
  rnd.bandShiftM = rnd.bandPx / (pxPerUnitAt(zoom) * kAtY(0));
  rnd.bandOn = bandOn;
  rnd.placesClosed = setup.closed;
  rnd.pickEase = {
    lt: lanes.share * lanes.gap,
    extra: c.wSel / dpr,
    t: lanes.t,
    muteW: mute ? mute[0] : 1,
    selLine: opt.selLine,
    selLines: opt.selLines?.length ? opt.selLines : null,
  };
  gl.uniform1f(u.u_band, bandOn);
  // The train pass reuses this unit for float data. Pick highlights can draw before any ordinary stroke.
  gl.activeTexture(gl.TEXTURE0 + units.places);
  gl.bindTexture(gl.TEXTURE_2D, rnd.lines!.placeTex!.tex);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform1i(u.u_line_places, units.places);
  rnd.placeScale = placeScale(zoom, k);
  gl.uniform1f(u.u_place_scale, rnd.placeScale);
  gl.uniform1f(u.u_place_closed, rnd.placesClosed);
  gl.uniform1f(u.u_band_m, pxPerUnitAt(zoom) * kAtY(0) * dpr);
  gl.uniform1i(u.u_band_traffic, setup.trafficUniform); // view: ridersWidth
  gl.uniform1f(u.u_band_gap, bandGapPx(BAND_SHARE * wLine / dpr) * dpr);
  gl.uniform3fv(u.u_bad, BAD_RGB);
  gl.uniform3fv(u.u_sel, rgbf(shades.mapInk));
  // T-819, T-1284, T-1549, T-1663: red dashes either side, outside the casing, of a line on full
  // track (this base, plus a share of the line's width in the shader), 0.5 px of casing colour round
  // them; the base scaled down with zoom, so far out they stay a hairline
  const fullPass = rnd.anyFull;
  const fullScale = interp(zoom, [[9, 0.3], [12, 0.6], [15, 1]]) * dpr * k;
  gl.uniform1i(u.u_full_pass, 0);
  gl.uniform1i(u.u_roads, 0);
  gl.uniform1f(u.u_full_px, 1.75 * fullScale);
  gl.uniform1f(u.u_full_out, 1 * fullScale);
  gl.uniform1f(u.u_full_dash, 16 * dpr);
  gl.uniform3fv(u.u_full_rgb, rgbf(shades.fullTrack));
  gl.uniform1i(u.u_ghost, 0);
  gl.uniform3fv(u.u_ghost_rgb, rgbf(shades.ghost));
  gl.uniform1i(u.u_ghost_layer, -1);
  gl.uniform2f(u.u_ghost_min, GHOST_MIN_PX * dpr, 2 * GHOST_OUTLINE_PX * dpr);
  gl.uniform3f(u.u_hsr, interp(zoom, HSR_WIDTH), HSR_STRIPE_PX[0] * dpr, HSR_STRIPE_PX[1] * dpr);
  gl.uniform3fv(u.u_wire, rgbf(shades.tramWire));
  gl.uniform3fv(u.u_maglev_mid, rgbf(shades.maglevMid));
  gl.uniform1f(u.u_pillar, shades === SHADES.light ? 0 : 1);
  // blueprint track (T-322): a light blue middle between two thin dark blue rails
  const { mid: bpMid, rail: bpRail } = bpRailsPx(wLine, dpr);
  gl.uniform2f(u.u_bp, bpMid, bpRail);
  gl.uniform3fv(u.u_bp_mid, BP_MID_RGB);
  gl.uniform3fv(u.u_bp_rail, BP_RAIL_RGB);
  gl.uniform3fv(u.u_bp_off_mid, rgbf(shades.offMid));
  gl.activeTexture(gl.TEXTURE0 + units.colours);
  gl.bindTexture(gl.TEXTURE_2D, rnd.tex.colours);
  gl.uniform1i(u.u_line_colours, units.colours);
  rnd.laneReachPx = lanes.reach;
  const G = lanes.gap * dpr;
  // (track-rules R38) every track lies at its true offset; a double is drawn track by track once its two no longer
  // touch (`bareApart`), before which one stroke covers the same pixels. It moves nothing: it decides how a double is
  // drawn and when each track's own chevrons and Direction colours show.
  const byOverlay = !!opt.paint; // view: trackOverlay
  const singlePx = trackPx(zoom, dpr, k, byOverlay), bareApart = G > singlePx; // view: trackOverlay
  rnd.builtRailHalfPx = railHalfPx(zoom, dpr, k, lanes, false, byOverlay); // view: trackOverlay
  rnd.bpRailHalfPx = railHalfPx(zoom, dpr, k, lanes, true, byOverlay); // view: trackOverlay
  rnd.laneOffPx = laneOffPx(lanes, bareApart);
  gl.uniform1f(u.u_lane_off, rnd.laneOffPx * dpr);
  gl.uniform4f(u.u_lanes, G, lanes.t, lanes.grow, lanes.share * G);
  // Thin or muted lines open a gap before lanes.t > 0; interleaving keeps unused crossovers visible above line casing (DECISIONS.md 12-02).
  const narrowest = rnd.trafficWidths ? Infinity : lineWidthPx(zoom, dpr, k, lanes, TRAM_WIDTH) * (mute?.[0] ?? 1); // view: ridersWidth
  return { u, mute, bandOn, setup, shades, paint, fullPass, bpMid, bpRail, G, bareApart, singlePx, narrowest };
}

function strokeDraws(rnd: NetworkRenderer, c: Ctx2) {
  const { zoom, dpr, opt, gl, n, vp, wLine, wTrack, wSel, casing, lc, redraw, u, setup, lanes, fullPass, G, bareApart, main, at, again, cache } = c;
  const ribbon = rnd.trafficWidths && setup.closed < 1; // view: paleBand
  const linesApart = lanes.t > 0 || ribbon || G >= c.narrowest;
  const picked = new Map<StrokeVao, PickedStrokes>();
  let around: Around = (_, draw) => draw();
  if (redraw) {
    const second: StrokeSet[] = [];
    rnd.strokeInstances = 0;
    rnd.strokeRedraws++;
    for (const [s, src, isLines] of [[rnd.track, n.track, false], [rnd.lines, n.lines, true]] as const) {
      const set = isLines ? "lines" : "track", whole = !!opt.recount || !!again?.includes(set) || rnd.strokeCheck.fails(set, at);
      const p = pickStrokes(rnd, s, src, isLines, whole, zoom, dpr, lanes.grow, lc, vp[0] / dpr, vp[1] / dpr);
      if (s && p) picked.set(s, p);
      if (p && p.from !== "whole" && p.ranges?.length !== 0 && (!isLines || rnd.linesShown)) second.push(set);
      if (main) rnd.mapStrokesFrom[set] = isLines && opt.paint ? null : p?.from ?? null; // view: trackOverlay
    }
    if (main && cache) around = rnd.strokeCheck.ask(again ?? second, !!again, at, performance.now());
  }
  // `cap` > 0: the track drawn through station boxes (T-236), no wider than that and no casing
  const stroke = (s0: StrokeVao | null, kind: number, width: number, sel: boolean, cap = 0, phase: "all" | "under" | "over" = "all", blueprint = false) => {
    if (!s0 || !s0.count) return;
    const { vao, ranges } = picked.get(s0) ?? { vao: s0, ranges: null };
    // (sent whole, every built stroke in view costs its vertices only for the shader to leave it out)
    const s = blueprint && vao.planned !== undefined ? vao.planned : vao;
    if (!s?.count) return;
    const placed = setup.placed && !!s0.placeTex;
    gl.uniform1i(u.u_places, placed ? 1 : 0);
    gl.activeTexture(gl.TEXTURE0 + units.places);
    gl.bindTexture(gl.TEXTURE_2D, (s0.placeTex ?? rnd.lines!.placeTex!).tex);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(u.u_kind, kind);
    // each track's width once apart: a line's share of the gap, bare track as much thinner
    gl.uniform3f(u.u_width, width, wSel, lanes.share * G * width / wLine);
    gl.uniform1f(u.u_cap, cap);
    // a station's box is too narrow for Traffic's places
    gl.uniform1i(u.u_place_look, cap > 0 ? 0 : rnd.placeLook);
    gl.bindVertexArray(s.vao);
    const drawAll = () => {
      if (!ranges) {
        // (a network's set in slots: every slot up to its last segment's, the holes drawing nothing, T-4262)
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, s.drawn ?? s.count);
        rnd.strokeInstances += s.drawn ?? s.count;
        return;
      }
      for (let r = 0; r < ranges.length; r += 2) {
        bindAt(rnd, s, ranges[r]);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, ranges[r + 1]);
        rnd.strokeInstances += ranges[r + 1];
      }
    };
    // [casing px, selected only, T-819's red band under the lines on full track (1), and under it (2) its outline in the casing's colour, T-1284]
    const passes: [number, number, number][] = cap > 0 ? [[0, 0, 0]] : [[casing, 0, 0], [0, 0, 0]];
    // (T-2184's red edges of bands with riders waiting are drawn by the colour pass, in the line's order, T-2347)
    if (kind === 1 && fullPass && cap === 0) passes.unshift([casing, 0, 2], [casing, 0, 1]);
    if (sel) passes.push(...(cap > 0 ? [[0, 1, 0]] as [number, number, number][] : [[casing, 1, 0], [0, 1, 0]] as [number, number, number][]));
    const look = kind === 0 ? "rails" : kind === 1 && (!blueprint || placed) ? "line" : "band";
    const apart = look === "rails" ? bareApart : lanes.t > 0 || (look === "line" && ribbon);
    const strokeModes = laneModes(apart, look);
    for (const [cas, only, full] of passes) {
      if (phase === "over" && cas > 0) continue;
      gl.uniform1f(u.u_casing, cas);
      gl.uniform1i(u.u_only_sel, only);
      gl.uniform1i(u.u_full_pass, full);
      // At city scale parallel rail strokes can overlap almost completely. Reach keeps the nearer centre, Speed the higher
      // level, then the faster trains, equals in drawing order (STROKE_FS).
      const byDepth = (opt.paint === "reach" || opt.paint === "speed") && s0 === rnd.track && cas === 0; // view: trackOverlay
      const drawModes = () => {
        for (const mode of strokeModes) {
          if (cap > 0 && mode === 1) continue;
          if (look === "band" && mode > 1 && (cas > 0 || full)) continue;
          if (look === "line" && (cas > 0 || full) && mode === 1) continue;
          if (phase === "under" && cas === 0 && mode !== 1) continue;
          if (phase === "over" && mode === 1) continue;
          gl.uniform1i(u.u_lane_mode, mode);
          drawAll();
        }
      };
      // a built busway's see-through road goes first, once a pixel (STROKE_FS), and other track over it
      const roads = rnd.hasRoads && kind === 0 && cas === 0 && phase !== "under" && !blueprint;
      if (roads) {
        gl.uniform1i(u.u_roads, 1);
        gl.enable(gl.DEPTH_TEST);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        drawModes();
        gl.uniform1i(u.u_roads, 2);
        gl.disable(gl.DEPTH_TEST);
      }
      if (byDepth) {
        gl.enable(gl.DEPTH_TEST);
        if (opt.paint === "speed") gl.depthFunc(gl.LEQUAL); // view: trackOverlay
        gl.clear(gl.DEPTH_BUFFER_BIT);
      }
      drawModes();
      if (byDepth) {
        gl.depthFunc(gl.LESS);
        gl.disable(gl.DEPTH_TEST);
      }
      if (roads) gl.uniform1i(u.u_roads, 0);
    }
    if (ranges) bindAt(rnd, s, 0);
    gl.uniform1i(u.u_full_pass, 0);
    gl.uniform1i(u.u_lane_mode, 0);
  };
  // Colour by height: the track itself, at line width, and no line strokes over it. Blueprint
  // track and the lines planned on it go over built track and its lines (T-695).
  const trackStrokes = (cap = 0) => {
    const byOverlay = !!opt.paint; // view: trackOverlay
    const trackW = byOverlay ? wLine : wTrack; // view: trackOverlay
    const selTrack = opt.selEdges.length > 0;
    // (T-5735: a selected track's lines are drawn selected too)
    const selLine = opt.selLine >= 0 || !!opt.selLines?.length || selTrack;
    // (what goes under is not asked about: the strokes themselves come over it)
    const asked = (set: StrokeSet, phase: "all" | "under" | "over", draw: () => void) => (cap > 0 || phase === "under" ? draw() : around(set, draw));
    const drawTrack = (c: number, phase: "all" | "under" | "over", blueprint = false) => {
      asked("track", phase, () => stroke(rnd.track, 0, trackW, selTrack, c, phase, blueprint));
      // T-4145: track drawn ahead of the network
      if (rnd.aheadTrackVao) {
        gl.uniform1i(u.u_ahead, 1);
        stroke(rnd.aheadTrackVao, 0, trackW, selTrack, c, phase, blueprint);
        gl.uniform1i(u.u_ahead, 0);
      }
    };
    const drawLines = (c: number, phase: "all" | "under" | "over", blueprint = false) => {
      asked("lines", phase, () => stroke(rnd.lines, 1, wLine, selLine, c, phase, blueprint));
      // T-4114: lines drawn ahead of the network, over the others
      if (rnd.aheadVao) {
        gl.uniform1i(u.u_ahead, 1);
        stroke(rnd.aheadVao, 1, wLine, selLine, c, phase, blueprint);
        gl.uniform1i(u.u_ahead, 0);
      }
    };
    for (const part of rnd.hasBlueprint ? (vis.blueprints ? [1] : [1, 2]) : [0]) {
      gl.uniform1i(u.u_bp_part, part);
      // through a station's box blueprint track is drawn whole (rails and middle) over a blueprint box
      const c = part === 2 ? 0 : cap, lineCap = lineCapPx(c, setup.boxLimit);
      // T-5198: built track strokes draw above inter-track corridor fill (mode 1) and below line tracks (modes 2, 3)
      if (!byOverlay && linesApart && lineCap === 0 && part !== 2) { // view: trackOverlay
        drawTrack(c, "under");
        drawLines(lineCap, "under");
        drawTrack(c, "over");
        drawLines(lineCap, "over");
      } else {
        drawTrack(c, "all", part === 2);
        if (!byOverlay) drawLines(lineCap, "all", part === 2); // view: trackOverlay
      }
      // T-4864: pending built-track moves (`MovePlan`) drawn in blueprint blue over laid track and lines
      if (rnd.movePlan && !vis.blueprints && (part === 2 || part === 0)) {
        gl.uniform1i(u.u_ahead, 1);
        stroke(rnd.movePlan, 0, trackW, selTrack, 0);
        gl.uniform1i(u.u_ahead, 0);
      }
    }
    gl.uniform1i(u.u_bp_part, 0);
  };
  return { stroke, trackStrokes };
}

/** One built and one blueprint track's width in the Level view, device px: every look one width, narrowing to its lane as the
 * tracks part. */
function levelTrackPx({ wLine, lanes, G, dpr, zoom, k }: Ctx3): [number, number] {
  const track = (w: number) => w + (lanes.share * G - w) * lanes.t;
  return [track(trackPx(zoom, dpr, k, true)), track(bpTrackPx(wLine, dpr, lanes.grow))];
}

/** T-3899: the track level view's ramp ends: the drawn width (device px) of built and blueprint, single and
 * double bare track as the stroke shader works it out (its width, grown to the pair's outer edges once double
 * track opens), and the line's thickness, 1/8 of the built double width, at least a pixel. */
function rampEndSizes(c: Ctx3) {
  const { G, dpr, zoom } = c;
  const pair = ([b, p]: number[]) => [b, p, pieceOuterPx(b, G, 2), pieceOuterPx(p, G, 2)];
  // slots: variant (rail, tram, high speed) * 4 + built single, blueprint single, built double, blueprint double
  const rail = levelTrackPx(c);
  // tram track takes rail's widths (T-7001)
  const tram = rail;
  // high-speed built track is wider by u_hsr.x as one stroke; blueprint is drawn as rail
  const h = interp(zoom, HSR_WIDTH);
  const dBuilt = pieceOuterPx(rail[0], G, 2);
  return { w: [...pair(rail), ...pair(tram), ...pair([rail[0] * h, rail[1]])], thick: Math.max(dpr, dBuilt / 8) };
}

/** What a cable tower is drawn from (`u_tower`), device px: its two tracks' spacing, one built and one blueprint track's width,
 * and `TOWER_FADE_M`. The Level view's widths in every view: in Line view a line covers its bare track. */
const towerSizes = (c: Ctx3): [number, number, number, number] =>
  [c.G, ...levelTrackPx(c), TOWER_FADE_M * pxPerUnitAt(c.zoom) * kAtY(0) * c.dpr];

/** T-1679: picked track gets a selected station's look under the network, an ink outline (2 px) apart from the track by
 * a casing-coloured band (3 px), so it reads apart from a selected line's wider stroke; over it the pieces a rebuild
 * would refuse in red (T-3059). Kind 2 placement strokes in a casing pass take u_sel. */
function pickBand(rnd: NetworkRenderer, c: Ctx3) {
  const { gl, u, dpr, lanes, G, bpMid, bpRail, wLine, shades } = c;
  if (!rnd.highlight && !rnd.refused) return;
  gl.uniform1i(u.u_kind, 2);
  gl.uniform1f(u.u_cap, 0);
  gl.uniform1i(u.u_only_sel, 0);
  gl.uniform1f(u.u_casing, 0.01 * dpr);
  // round both tracks once they part
  gl.uniform1i(u.u_lane_mode, lanes.t > 0 ? 1 : 0);
  const base = Math.max(bpMid + 2 * bpRail, wLine), pair = lanes.share * G;
  const ink = rgbf(shades.mapInk), casing = rgbf(shades.casing);
  for (const [s, rgb] of [[rnd.highlight, ink], [rnd.refused, rgbf(shades.fullTrack)]] as const) {
    if (!s) continue;
    gl.bindVertexArray(s.vao);
    for (const [px, col] of [[10, rgb], [6, casing]] as const) {
      gl.uniform3fv(u.u_sel, col);
      gl.uniform3f(u.u_width, base + px * dpr, 0, pair + px * dpr);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, s.count);
    }
  }
  gl.uniform3fv(u.u_sel, ink);
  gl.uniform1i(u.u_lane_mode, 0);
}

function strokesPass(rnd: NetworkRenderer, c: Ctx3) {
  const { zoom, dpr, opt, gl, lc, vp, wLine, through, trackCap, cache, redraw, u, mute, lanes, bandOn, G, trackStrokes } = c;
  if (redraw) {
  pickBand(rnd, c);
  trackStrokes();
  const xo: [number, number, number, number] = [linePx(zoom, dpr, c.k), 1 - pairXoFade(wLine, G, lanes), pxPerUnitAt(zoom) * dpr, Math.max(rnd.stationStyle.radius[1], 0.5 * sizeAt(zoom) + 1) * dpr];
  rnd.marks.draw(lc, vp, zoom, dpr, rnd.levelColours, c.flat, opt.rampMarks !== false, opt.paint === "level" ? rampEndSizes(c) : null, towerSizes(c), xo, "built"); // view: trackOverlay
  // T-2991: one-way loops' chevrons on the Line view's strokes (the Traffic view's bands move apart)
  if (c.setup.oneWayChevrons)
    rnd.oneWay.draw(lc, vp, zoom, dpr, { wLine, band: bandOn, places: rnd.lines!.placeTex!.tex, placeScale: c.setup.placed ? rnd.placeScale : undefined, mPx: pxPerUnitAt(zoom) * kAtY(0) * dpr, sel: mute ? opt.selLine : -1 });
  // T-5264, T-6069: track chevrons, shown in the Direction view and while placing track/stations, editing stops, or deleting
  if (opt.showOneWayTrack) {
    rnd.oneWayTrack.draw(lc, vp, zoom, dpr, { wLine: Math.min(24 * dpr, Math.max(wLine * 1.6, lanes.share * G * 1.25)), band: 0, places: rnd.lines!.placeTex!.tex, mPx: pxPerUnitAt(zoom) * kAtY(0) * dpr, sel: -1, track: trackChevronStyle(c, c.paintCode === 5 ? 0 : c.paintCode) }); // view: trackOverlay
  }
  }
  if (cache) {
    if (redraw) {
      cache.end(0, vp);
      if (through) {
        cache.begin(1);
        gl.useProgram(rnd.strokeProg);
        trackStrokes(trackCap);
        gl.uniform1f(u.u_cap, 0);
        cache.end(1, vp);
      }
    }
    cache.draw(0);
  }
  if (redraw && c.main) rnd.mapStrokes = rnd.strokeInstances;
  if (c.main && rnd.strokeCheck.waiting) rnd.onDirty?.();
  ghostPass(rnd, c);
}

/** The ghost, and a placed segment's stand-in until its network is drawn (T-1407), over the strokes' cached layer
 * (T-4136): a ghost that follows the pointer every frame redraws only itself, never the network under it. */
function ghostPass(rnd: NetworkRenderer, c: Ctx3) {
  const { zoom, dpr, opt, gl, lc, vp, wLine, u, bareApart, stroke } = c;
  if (!rnd.placed.length && !rnd.preview?.count && !rnd.marks.previewing) return;
  gl.useProgram(rnd.strokeProg);
  // (the cache's layer was drawn from the profit view's texture unit)
  gl.activeTexture(gl.TEXTURE0 + units.profit);
  gl.bindTexture(gl.TEXTURE_2D, c.paint.profitTex);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform1i(u.u_ghost, 1);
  for (const g of [...rnd.placed, rnd.preview]) {
    stroke(g, 2, wLine, false);
    if (!g?.count) continue;
    // the ghost: blueprint's outline, rails and middle, each over the last (T-1054), its tracks parting where track's do
    gl.uniform1f(u.u_casing, 0);
    gl.uniform1f(u.u_cap, 0);
    gl.uniform1i(u.u_only_sel, 0);
    gl.bindVertexArray(g.vao);
    for (let layer = 0; layer < 3; layer++) {
      gl.uniform1i(u.u_ghost_layer, layer);
      for (const mode of laneModes(bareApart, "rails")) {
        gl.uniform1i(u.u_lane_mode, mode);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, g.count);
      }
    }
    gl.uniform1i(u.u_ghost_layer, -1);
    gl.uniform1i(u.u_lane_mode, 0);
  }
  gl.uniform1i(u.u_ghost, 0);
  rnd.marks.draw(lc, vp, zoom, dpr, rnd.levelColours, c.flat, opt.rampMarks !== false, opt.paint === "level" ? rampEndSizes(c) : null, towerSizes(c), [0, 0, 0, 0], "drawing"); // view: trackOverlay
  if (rnd.preview) rnd.oneWayGhost.draw(lc, vp, zoom, dpr, { wLine: Math.min(24 * dpr, Math.max(wLine * 1.6, c.lanes.share * c.G * 1.25)), band: 0, places: rnd.lines!.placeTex!.tex, mPx: pxPerUnitAt(zoom) * kAtY(0) * dpr, sel: -1, track: trackChevronStyle(c, 0) });
}

function trackChevronStyle(c: Ctx3, mode: TrackPaint["mode"]) {
  const isLight = c.shades === SHADES.light;
  return {
    paint: mode === c.paint.mode ? c.paint : { ...c.paint, mode },
    bpRgb: isLight ? BP_RAIL_RGB : rgbf(c.shades.markBlueprint),
    darken: isLight ? 0.25 : mode === 4 ? -0.35 : 0,
    // (a track's own chevrons show once its neighbour is drawn apart from it, `bareApart`)
    apartPx: c.singlePx,
  };
}

function stationsPass(rnd: NetworkRenderer, c: Ctx3) {
  const { zoom, dpr, opt, view, gl, n, uTime, lc, vp, wLine, wTrack, boxes, hidden, ring, boxLinePx, boxRingPx, project, midX, midY, through, boxWhite, trackCap, cache, buses, stationsOff, u, lanes, shades, trackStrokes } = c;
  rnd.stationInstances = 0;
  rnd.bridgeInstances = 0;
  rnd.crowds.shown = false;
  // the station buildings' hall crowds (T-2219), over the track and under the boxes
  if (!stationsOff) rnd.floors.drawHall(lc, vp, dpr, zoom, rnd.board && !hidden ? rnd.crowds.hall : null);

  // (a game's first station is drawn ahead while the network has none)
  if ((n.stationCount || rnd.standCount || rnd.movePlanStCount) && !stationsOff) {
    // Platforms along the track from STATION_BOX_ZOOM, each one shape at every zoom (T-204), dots
    // further out (T-189), one for a whole complex (T-217), and below STATIONS_ZOOM only the
    // selected ones (T-205).
    syncGroups(rnd, n, opt.groups ?? null);
    const also = (opt.selStations ?? []).filter((i) => i >= 0 && i < n.stationCount);
    const alsoKey = also.join(",");
    const changed = opt.selStation !== rnd.selectedStation || alsoKey !== rnd.selectedAlsoKey;
    rnd.selectedStation = opt.selStation;
    if (alsoKey !== rnd.selectedAlsoKey) {
      rnd.selectedAlso = new Set(also);
      rnd.selectedAlsoKey = alsoKey;
    }
    syncSelection(rnd, n);
    if (changed) rnd.onSelectionDrawn();
    const [r, rx] = rnd.stationStyle.radius.map((v) => v * dpr);
    const su = rnd.stationU;
    gl.useProgram(rnd.stationProg);
    setCamera(gl, su, lc);
    gl.uniform2f(su.u_viewport, vp[0], vp[1]);
    gl.uniform2f(su.u_radius, r, rx);
    gl.uniform1f(su.u_ring, ring * dpr);
    gl.uniform3fv(su.u_ink, rnd.ink);
    gl.uniform3fv(su.u_bad, BAD_RGB);
    gl.uniform3fv(su.u_crowd_rgb, CROWD_RGB);
    gl.uniform3fv(su.u_bp_mid, BP_MID_RGB);
    gl.uniform3fv(su.u_bp_rail, BP_RAIL_RGB);
    gl.uniform1f(su.u_line, wLine);
    // (half a single track's drawn width, `wl` in the stroke shader's lane modes; a double's track lies 2 m off its middle)
    const G = lanes.gap * dpr, lt = lanes.share * G * wTrack / wLine, tr = Math.min(trackPx(zoom, dpr, c.k, false), trackCap);
    const singleHalf = 0.5 * (lanes.t * lt + (1 - lanes.t) * tr), doubleOuter = 0.5 * G + singleHalf;
    gl.uniform2f(su.u_lanes, G, singleHalf);
    gl.uniform1f(su.u_boxes, boxes ? 1 : 0);
    gl.uniform1i(su.u_no_bp, vis.blueprints ? 1 : 0);
    // T-5748: with track selected the stations not selected fade as the other track does (the stroke shader's `muted`)
    const casingRgb = rgbf(shades.casing), fade = opt.selEdges.length && (opt.dimOthers ?? 1) < 1 ? MUTE[1] : 0;
    const faded = (pass: number, rgb: ArrayLike<number>) => (pass === 0 && fade ? Array.from(rgb, (v, i) => v + (casingRgb[i] - v) * fade) : Array.from(rgb));
    gl.uniform4f(su.u_fade, casingRgb[0], casingRgb[1], casingRgb[2], fade);
    gl.useProgram(rnd.bridgeProg);
    gl.uniform4f(rnd.bridgeU.u_fade, casingRgb[0], casingRgb[1], casingRgb[2], fade);
    gl.useProgram(rnd.stationProg);
    const hotSt =(opt.hotStations ?? []).filter((i) => i >= 0 && i < n.stationCount);
    rnd.hotList.fill(-1);
    hotSt.slice(0, HOT_STATIONS).forEach((i, k) => (rnd.hotList[k] = i));
    gl.uniform1iv(su.u_hot_st, rnd.hotList);
    gl.uniform1i(su.u_hot_n, Math.min(hotSt.length, HOT_STATIONS));
    // each platform's track line (T-254)
    gl.activeTexture(gl.TEXTURE0 + units.stationLine);
    gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
    gl.uniform1i(su.u_stline, units.stationLine);
    gl.activeTexture(gl.TEXTURE0);
    // local units per px at BOX_WIDTH_ZOOM (the box's width, T-204)
    const unitAtBox = unitPerPxAt(BOX_WIDTH_ZOOM) / dpr;
    gl.uniform3f(su.u_fixed, (boxHalfPxAtBoxZoom({ boxLinePx, boxRingPx }) - (opt.boxShrinkPx ?? 0)) * dpr, unitAtBox, 0.5 * G);
    gl.bindVertexArray(rnd.stationVao);
    gl.uniform1f(su.u_pixel, dpr);
    gl.uniform1i(su.u_layer, 0);
    // the player's links as bridges between platforms (T-217)
    const bridges = boxes && rnd.bridgeProg ? (n.stationLinkIdx?.length ?? 0) / 2 : 0;
    if (bridges) {
      useBridges(rnd, lc, vp, ring * dpr, BRIDGE_HALF_PX * dpr * unitAtBox);
      hotPairs(rnd, rnd.bridgeU, n.stationLinkIdx!, hotSt);
    }
    // zoomed out, the connectors between a complex's dots and the player's links (T-313, Anita:
    // "it should look like its made of the same material"): the dots' rim, and their white
    // drawn in the same layer, so dots and connectors are one white shape with one outline
    const connectors = !boxes && rnd.bridgeProg && rnd.connVao ? rnd.connPairs.length / 2 : 0;
    if (connectors) {
      const [x0, y0] = project(midX, midY), [x1, y1] = project(midX + 1, midY);
      const pxPerLoc = Math.max(1e-9, Math.hypot(x1 - x0, y1 - y0));
      useBridges(rnd, lc, vp, ring * dpr, (connectorHalfPx(rnd.stationStyle) - ring) / pxPerLoc);
      hotPairs(rnd, rnd.bridgeU, rnd.connPairs, hotSt);
    }
    // Riders waiting on the platforms (T-164, T-219), where platforms are drawn; zoomed out a pie
    // in each dot (T-228, T-553).
    rnd.crowds.shown = !!rnd.board && !hidden;
    let any = false;
    if (rnd.crowds.shown) {
      const now = performance.now();
      if (rnd.moving && now - rnd.crowdsAt < MOVING_PLACE_MS) any = rnd.crowdsAny;
      else {
        rnd.crowdsAt = now;
        any = rnd.crowdsAny = rnd.crowds.update(n, rnd.board!, uTime, () => {
          rnd.crowdVersion++;
          rnd.crowdBufStale = true;
        });
      }
    }
    const fills = any && boxes;
    // T-5092: faint platform rectangles inside zoomed-in station boxes, matching side/island layout
    const platAlpha = through && ((rnd.platCount > 0 && rnd.platVao && rnd.platProg) || rnd.wedgeCount > 0) ? 0.12 * smoothstep(14.5, 15.5, zoom) : 0;
    // T-1763 Stages 2–3: cull Pass 0 stations, platforms, bridges & connectors to the view (cached while camera is still)
    let p0Vao = rnd.stationVao, p0Count = n.stationCount, p0Annexes = rnd.annexes, p0HasCrowd = any, p0Culled = false;
    let p0PlatVao = rnd.platVao, p0PlatCount = rnd.platCount;
    let p0BridgeVao = rnd.bridgeVao, p0BridgeCount = bridges, p0ConnVao = rnd.connVao, p0ConnCount = connectors;
    if (!hidden && n.stationCount > 0) {
      const margin = stationMarginPx(rnd.stationStyle);
      const minLevel = zoom < 11 ? 1 : 0;
      const q = rnd.stationIndex.query(n, lc, vp[0] / dpr, vp[1] / dpr, margin, minLevel, !!view);
      if (q.count >= 0) {
        p0Culled = true;
        const sg = (rnd.stationGather ??= new StationGather(gl, rnd.stationProg));
        sg.sync(n, q.idx, q.count, q.seq, rnd.stationSelFlags, rnd.selVersion, rnd.crowds.crowds, rnd.crowds.dotCrowds, rnd.crowdVersion);
        p0Vao = sg.vao;
        p0Count = sg.count;
        p0Annexes = sg.annexes;
        p0HasCrowd = any && sg.hasCrowd;
        if (platAlpha > 0 && rnd.platCount > 0 && rnd.platProg) {
          const pg = (rnd.platGather ??= new PlatGather(gl, rnd.platProg));
          pg.sync(n, rnd.stationIndex, q.idx, q.count, q.seq, rnd.stationSelFlags, rnd.selVersion);
          p0PlatVao = pg.vao;
          p0PlatCount = pg.count;
        }
        if (bridges > 0 && n.stationLinks && n.stationLinkIdx) {
          const bg = (rnd.bridgeGather ??= new BridgeGather(gl, rnd.bridgeProg));
          bg.sync(n.stationLinks, n.stationLinkIdx, q.seq, rnd.bridgeFlags, rnd.selVersion, (_k, i, j) => rnd.stationIndex.isVisible(i) || rnd.stationIndex.isVisible(j));
          p0BridgeVao = bg.vao;
          p0BridgeCount = bg.count;
        }
        if (connectors > 0) {
          const cg = (rnd.connGather ??= new BridgeGather(gl, rnd.bridgeProg));
          cg.sync(rnd.connEnds, rnd.connPairs, q.seq, rnd.connFlags, rnd.selVersion, (k, i, j) => rnd.stationIndex.isVisible(i) || rnd.stationIndex.isVisible(j) || rnd.connLong.has(k));
          p0ConnVao = cg.vao;
          p0ConnCount = cg.count;
        }
      } else {
        flushStationSelBuf(rnd);
        flushCrowdBuf(rnd);
      }
    }
    let p1Vao = rnd.stationVao, p1Count = n.stationCount, p1Annexes = rnd.annexes, p1HasCrowd = any;
    let p1PlatVao = rnd.platVao, p1PlatCount = rnd.platCount;
    let p1BridgeVao = rnd.bridgeVao, p1BridgeCount = bridges, p1ConnVao = rnd.connVao, p1ConnCount = connectors;
    const connDraw = (pass: number, layer: number) => {
      const cVao = pass === 0 ? p0ConnVao : p1ConnVao;
      const cCount = pass === 0 ? p0ConnCount : p1ConnCount;
      if (!cCount || !cVao) return;
      gl.useProgram(rnd.bridgeProg);
      gl.uniform1i(rnd.bridgeU.u_pass, pass);
      gl.uniform1i(rnd.bridgeU.u_layer, layer);
      gl.bindVertexArray(cVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, cCount);
      rnd.bridgeInstances += cCount;
    };
    gl.useProgram(rnd.stationProg);
    gl.uniform1f(su.u_tint, any && !boxes ? 1 : 0);
    gl.uniform1f(su.u_mask, 0);
    if (through || (boxes && rnd.hasStencil)) {
      gl.clearStencil(0);
      gl.clear(gl.STENCIL_BUFFER_BIT);
    }
    // T-2219: a station building's floor in the stencil, where its members' rims are not drawn
    const floored = boxes && rnd.hasStencil && rnd.floors.markStencil(lc);
    gl.useProgram(rnd.stationProg);
    // the annexes joined to the boxes (T-1416), in the same layers so box and annex are one
    // shape; no track runs through them
    const layerDraw = (pass: number, layer: number, withBridges: boolean, annexes = true) => {
      const stVao = pass === 0 ? p0Vao : p1Vao;
      const stCount = pass === 0 ? p0Count : p1Count;
      const stAnnexes = pass === 0 ? p0Annexes : p1Annexes;
      const hasExtra = (boxes && rnd.extraCount > 0) || (pass === 0 && (rnd.standCount > 0 || rnd.movePlanStCount > 0 || rnd.planCount > 0 || rnd.heldCount > 0));
      if (stCount > 0 || hasExtra) {
        gl.useProgram(rnd.stationProg);
        gl.uniform1i(su.u_pass, pass);
        gl.uniform1i(su.u_layer, layer);
        if (stCount > 0) {
          gl.bindVertexArray(stVao);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, stCount);
          rnd.stationInstances += stCount;
        }
      }
      // T-5063: additional platform boxes for stations with non-adjacent slot runs (`boxes` mode only; both passes)
      if (boxes && rnd.extraCount && rnd.extraVao && n.extraBoxes) {
        const eb = n.extraBoxes;
        let hn = 0;
        if (hotSt.length) {
          rnd.hotList.fill(-1);
          for (let k = 0; k < eb.count && hn < HOT_STATIONS; k++) if (hotSt.includes(eb.owner[k])) rnd.hotList[hn++] = k;
          gl.uniform1iv(su.u_hot_st, rnd.hotList);
        }
        gl.uniform1i(su.u_hot_n, hn);
        gl.activeTexture(gl.TEXTURE0 + units.stationLine);
        gl.bindTexture(gl.TEXTURE_2D, rnd.extraLineTex);
        gl.bindVertexArray(rnd.extraVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, rnd.extraCount);
        rnd.stationInstances += rnd.extraCount;
        gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
        gl.activeTexture(gl.TEXTURE0);
        if (hotSt.length) {
          rnd.hotList.fill(-1);
          hotSt.slice(0, HOT_STATIONS).forEach((i, k) => (rnd.hotList[k] = i));
          gl.uniform1iv(su.u_hot_st, rnd.hotList);
        }
        gl.uniform1i(su.u_hot_n, Math.min(hotSt.length, HOT_STATIONS));
        if (stCount > 0) gl.bindVertexArray(stVao);
      }
      // T-4145: station boxes drawn ahead of the network, their centre lines from their own texture, never hovered
      if (rnd.standCount && rnd.standVao && pass === 0) {
        gl.uniform1i(su.u_hot_n, 0);
        gl.activeTexture(gl.TEXTURE0 + units.stationLine);
        gl.bindTexture(gl.TEXTURE_2D, rnd.standLineTex);
        gl.bindVertexArray(rnd.standVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, rnd.standCount);
        gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(su.u_hot_n, Math.min(hotSt.length, HOT_STATIONS));
        if (stCount > 0) gl.bindVertexArray(stVao);
      }
      // T-4864: planned station boxes under MovePlan, drawn in blueprint blue alongside laid stations
      if (rnd.movePlanStCount && rnd.movePlanStVao && pass === 0) {
        gl.uniform1i(su.u_hot_n, 0);
        gl.activeTexture(gl.TEXTURE0 + units.stationLine);
        gl.bindTexture(gl.TEXTURE_2D, rnd.movePlanStLineTex);
        gl.bindVertexArray(rnd.movePlanStVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, rnd.movePlanStCount);
        gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(su.u_hot_n, Math.min(hotSt.length, HOT_STATIONS));
        if (stCount > 0) gl.bindVertexArray(stVao);
      }
      // T-5066: blueprint boxes for platforms added beside a constructed station
      if (rnd.planCount && rnd.planVao && pass === 0) {
        gl.uniform1i(su.u_hot_n, 0);
        gl.activeTexture(gl.TEXTURE0 + units.stationLine);
        gl.bindTexture(gl.TEXTURE_2D, rnd.planLineTex);
        gl.bindVertexArray(rnd.planVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, rnd.planCount);
        gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(su.u_hot_n, Math.min(hotSt.length, HOT_STATIONS));
        if (stCount > 0) gl.bindVertexArray(stVao);
      }
      // T-5159: blueprint preview boxes for constructed stations with pending held platform-face edits
      if (rnd.heldCount && rnd.heldVao && pass === 0) {
        gl.uniform1i(su.u_hot_n, 0);
        gl.activeTexture(gl.TEXTURE0 + units.stationLine);
        gl.bindTexture(gl.TEXTURE_2D, rnd.heldLineTex);
        gl.bindVertexArray(rnd.heldVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, rnd.heldCount);
        gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(su.u_hot_n, Math.min(hotSt.length, HOT_STATIONS));
        if (stCount > 0) gl.bindVertexArray(stVao);
      }
      if (annexes && boxes && stCount > 0 && stAnnexes) {
        for (const [kind, bit] of [[ANNEX_ROOM, ST_ROOM]]) {
          if (!(stAnnexes & bit)) continue;
          gl.uniform1i(su.u_room, kind);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, stCount);
          rnd.stationInstances += stCount;
        }
        gl.uniform1i(su.u_room, 0);
      }
      const bVao = pass === 0 ? p0BridgeVao : p1BridgeVao;
      const bCount = pass === 0 ? p0BridgeCount : p1BridgeCount;
      if (bCount && bVao && withBridges) {
        gl.useProgram(rnd.bridgeProg);
        gl.uniform1i(rnd.bridgeU.u_pass, pass);
        gl.uniform1i(rnd.bridgeU.u_layer, layer);
        gl.bindVertexArray(bVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, bCount);
        rnd.bridgeInstances += bCount;
      }
      // T-3979: tapering wedge polygons fused with their two anchors' boxes
      if (boxes && rnd.wedgeCount > 0 && n.stationWedges && (layer === 0 || layer === 1)) {
        const wedges = n.stationWedges, vertsPer = (PLATFORM_POINTS - 1) * 6;
        if (layer === 0 && withBridges && rnd.wedgeRimVao) {
          gl.useProgram(rnd.wedgeRimProg);
          setCamera(gl, rnd.wedgeRimU, lc);
          gl.uniform2f(rnd.wedgeRimU.u_viewport, vp[0], vp[1]);
          gl.uniform1f(rnd.wedgeRimU.u_half, ring * dpr);
          gl.bindVertexArray(rnd.wedgeRimVao);
          for (let k = 0; k < wedges.length; k++) {
            const w = wedges[k], fl = w.flags;
            if (pass === 0 && p0Culled && !rnd.stationIndex.isVisible(w.a) && !rnd.stationIndex.isVisible(w.b)) continue;
            if ((vis.blueprints && (fl & 2) !== 0) || drawnSelected(rnd, w.a) !== (pass === 1) || rnd.stationHidden(w.a)) continue;
            const bp = (fl & 2) !== 0, off = (fl & 8) !== 0;
            gl.uniform3fv(rnd.wedgeRimU.u_rgb, faded(pass, off ? [0.55, 0.55, 0.58] : bp ? BP_RAIL_RGB : rnd.ink));
            gl.uniform1f(rnd.wedgeRimU.u_alpha, off ? 0.55 : 1.0);
            gl.drawArrays(gl.TRIANGLES, k * 12, 12);
          }
        } else if (layer === 1 && rnd.wedgeFillVao) {
          gl.useProgram(rnd.wedgeFillProg);
          setCamera(gl, rnd.wedgeFillU, lc);
          gl.bindVertexArray(rnd.wedgeFillVao);
          for (let k = 0; k < wedges.length; k++) {
            const w = wedges[k], fl = w.flags;
            if (pass === 0 && p0Culled && !rnd.stationIndex.isVisible(w.a) && !rnd.stationIndex.isVisible(w.b)) continue;
            if ((vis.blueprints && (fl & 2) !== 0) || drawnSelected(rnd, w.a) !== (pass === 1) || rnd.stationHidden(w.a)) continue;
            const bp = (fl & 2) !== 0, off = (fl & 8) !== 0;
            gl.uniform3fv(rnd.wedgeFillU.u_rgb, faded(pass, bp && !off ? BP_MID_RGB : [1, 1, 1]));
            gl.uniform1f(rnd.wedgeFillU.u_alpha, off ? 0.65 : 1.0);
            gl.drawArrays(gl.TRIANGLES, k * vertsPer, vertsPer);
          }
        }
      }
    };
    // the dark shapes; a station building's members' only off its floor (T-2219)
    const rims = (pass: number) => {
      if (!floored) return layerDraw(pass, 0, true);
      gl.useProgram(rnd.stationProg);
      gl.uniform1i(su.u_bld, 1);
      layerDraw(pass, 0, true);
      gl.enable(gl.STENCIL_TEST);
      gl.stencilMask(0);
      gl.stencilFunc(gl.EQUAL, 0, STENCIL_BIT);
      gl.useProgram(rnd.stationProg);
      gl.uniform1i(su.u_bld, 2);
      layerDraw(pass, 0, false);
      gl.useProgram(rnd.stationProg);
      gl.uniform1i(su.u_bld, 0);
      gl.stencilMask(0xff);
      gl.disable(gl.STENCIL_TEST);
    };
    rnd.stationStyle.trackHalfPx = singleHalf / dpr;
    rnd.stationStyle.doubleOuterPx = doubleOuter / dpr;
    const drawPlatforms = (stPass: number) => {
      if (platAlpha <= 0) return;
      const pVao = stPass === 0 ? p0PlatVao : p1PlatVao;
      const pCount = stPass === 0 ? p0PlatCount : p1PlatCount;
      const hasPlats = pCount > 0 && pVao && rnd.platProg;
      const hasExtraPlats = rnd.extraPlatCount > 0 && rnd.extraPlatVao && rnd.platProg;
      const hasWedges = rnd.wedgeCount > 0 && rnd.wedgePlatVao && n.stationWedges;
      if (!hasPlats && !hasExtraPlats && !hasWedges) return;
      const pu = rnd.platU;
      gl.enable(gl.STENCIL_TEST);
      gl.stencilFunc(gl.EQUAL, stPass + 1, STATION_MASK);
      gl.stencilMask(PLATFORM_BIT);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.INVERT);
      if (hasPlats || hasExtraPlats) {
        gl.useProgram(rnd.platProg);
        setCamera(gl, pu, lc);
        gl.uniform2f(pu.u_viewport, vp[0], vp[1]);
        gl.uniform1f(pu.u_ring, ring * dpr);
        gl.uniform3f(pu.u_fixed, (boxHalfPxAtBoxZoom({ boxLinePx, boxRingPx }) - (opt.boxShrinkPx ?? 0)) * dpr, unitAtBox, 0.5 * G);
        gl.uniform1i(pu.u_pass, stPass);
        gl.uniform1i(pu.u_no_bp, vis.blueprints ? 1 : 0);
        gl.uniform1f(pu.u_pixel, dpr);
        gl.uniform2f(pu.u_track_w, singleHalf, doubleOuter);
        gl.activeTexture(gl.TEXTURE0 + units.platformOffsets);
        gl.bindTexture(gl.TEXTURE_2D, rnd.tex.platformOffsets);
        gl.uniform1i(pu.u_offsets, units.platformOffsets);
        gl.uniform1i(pu.u_stline, units.stationLine);
        gl.uniform3f(pu.u_rgb, 0, 0, 0);
        gl.uniform1f(pu.u_alpha, platAlpha);
      }
      const strips = (step: number) => {
        if (!hasPlats && !hasExtraPlats) return;
        gl.useProgram(rnd.platProg);
        gl.uniform1i(pu.u_step, step);
        if (hasPlats) {
          gl.activeTexture(gl.TEXTURE0 + units.stationLine);
          gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindVertexArray(pVao);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2 * PLATFORM_POINTS, pCount);
        }
        if (hasExtraPlats) {
          gl.activeTexture(gl.TEXTURE0 + units.stationLine);
          gl.bindTexture(gl.TEXTURE_2D, rnd.extraLineTex);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindVertexArray(rnd.extraPlatVao);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2 * PLATFORM_POINTS, rnd.extraPlatCount);
          gl.activeTexture(gl.TEXTURE0 + units.stationLine);
          gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stationLine);
          gl.activeTexture(gl.TEXTURE0);
        }
      };
      strips(0);
      if (hasWedges) {
        const vertsPer = (PLATFORM_POINTS - 1) * 6;
        gl.useProgram(rnd.wedgeFillProg);
        setCamera(gl, rnd.wedgeFillU, lc);
        gl.uniform3f(rnd.wedgeFillU.u_rgb, 0, 0, 0);
        gl.uniform1f(rnd.wedgeFillU.u_alpha, platAlpha);
        gl.bindVertexArray(rnd.wedgePlatVao);
        for (let k = 0; k < n.stationWedges!.length; k++) {
          const w = n.stationWedges![k], fl = w.flags;
          if (stPass === 0 && p0Culled && !rnd.stationIndex.isVisible(w.a) && !rnd.stationIndex.isVisible(w.b)) continue;
          if ((vis.blueprints && (fl & 2) !== 0) || drawnSelected(rnd, w.a) !== (stPass === 1) || rnd.stationHidden(w.a)) continue;
          gl.drawArrays(gl.TRIANGLES, k * vertsPer, vertsPer);
        }
      }
      // Soft edges must yield to every solid interior. Chevrons can cross any painted surface.
      gl.stencilMask(0);
      strips(1);
      gl.stencilFunc(gl.EQUAL, stPass + 1, WHITE_MASK);
      strips(2);
      gl.stencilMask(0xff);
      gl.disable(gl.STENCIL_TEST);
    };
    // every station, then the selected ones over them with their outline and glow; each pass the
    // dark shapes, then the white inside every rim, so stations drawn over each other are one white
    // shape with one outline (T-217), then the crowds and the track through them (T-236)
    for (const pass of [0, 1]) {
      if (pass === 0 && hidden) continue;
      if (pass === 0 && p0Culled && p0Count === 0 && !(boxes && rnd.extraCount) && !rnd.standCount && !rnd.movePlanStCount && !rnd.planCount && !rnd.heldCount && !p0BridgeCount && !p0ConnCount && !rnd.wedgeCount) continue;
      if (pass === 1) {
        const shapes = rnd.selectedShapes(project);
        if (!shapes.length) break;
        if (n.stationCount > 0) {
          const selList = selectedDrawn(rnd);
          if (selList.length > 1) selList.sort((x, y) => x - y);
          const sg = (rnd.selStationGather ??= new StationGather(gl, rnd.stationProg));
          sg.sync(n, selList, selList.length, rnd.selVersion, rnd.stationSelFlags, rnd.selVersion, rnd.crowds.crowds, rnd.crowds.dotCrowds, rnd.crowdVersion);
          p1Vao = sg.vao;
          p1Count = sg.count;
          p1Annexes = sg.annexes;
          p1HasCrowd = any && sg.hasCrowd;
          if (platAlpha > 0 && rnd.platCount > 0 && rnd.platProg) {
            const pg = (rnd.selPlatGather ??= new PlatGather(gl, rnd.platProg));
            pg.sync(n, rnd.stationIndex, selList, selList.length, rnd.selVersion, rnd.stationSelFlags, rnd.selVersion);
            p1PlatVao = pg.vao;
            p1PlatCount = pg.count;
          }
          if (bridges > 0 && n.stationLinks && n.stationLinkIdx) {
            const bg = (rnd.selBridgeGather ??= new BridgeGather(gl, rnd.bridgeProg));
            bg.sync(n.stationLinks, n.stationLinkIdx, rnd.selVersion, rnd.bridgeFlags, rnd.selVersion, (k) => rnd.bridgeFlags[k * 2] > 0.5);
            p1BridgeVao = bg.vao;
            p1BridgeCount = bg.count;
          }
          if (connectors > 0) {
            const cg = (rnd.selConnGather ??= new BridgeGather(gl, rnd.bridgeProg));
            cg.sync(rnd.connEnds, rnd.connPairs, rnd.selVersion, rnd.connFlags, rnd.selVersion, (k) => rnd.connFlags[k * 2] > 0.5);
            p1ConnVao = cg.vao;
            p1ConnCount = cg.count;
          }
        }
        // a selected building's outline goes round its floor, not its members' boxes (T-2219)
        if (floored) rnd.floors.drawSelected(new Set(selectedDrawn(rnd)), project, vp, dpr, zoom, rnd.ink);
        drawGlow(rnd, floored ? rnd.selectedShapes(project, true) : shapes, dpr, vp);
      }
      // zoomed out the connectors' white goes under the dots' white, so a dot's crowd pie (T-228)
      // stays whole (T-313)
      if (connectors) connDraw(pass, 0);
      rims(pass);
      if (connectors) connDraw(pass, 1);
      layerDraw(pass, 1, true);
      if (!boxes) continue;
      if (through) {
        // mark this pass's white, no colour
        gl.enable(gl.STENCIL_TEST);
        gl.stencilMask(STATION_MASK);
        gl.stencilFunc(gl.ALWAYS, pass + 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        gl.colorMask(false, false, false, false);
        gl.useProgram(rnd.stationProg);
        gl.uniform1f(su.u_mask, 1);
        const maskBridges = pass === 0 ? p0BridgeCount : p1BridgeCount;
        if (maskBridges) {
          gl.useProgram(rnd.bridgeProg);
          gl.uniform1f(rnd.bridgeU.u_mask, 1);
        }
        layerDraw(pass, 1, true, false);
        gl.useProgram(rnd.stationProg);
        gl.uniform1f(su.u_mask, 0);
        if (maskBridges) {
          gl.useProgram(rnd.bridgeProg);
          gl.uniform1f(rnd.bridgeU.u_mask, 0);
        }
        gl.colorMask(true, true, true, true);
        gl.stencilMask(0xff);
        gl.disable(gl.STENCIL_TEST);
      }
      if (platAlpha > 0) drawPlatforms(pass);
      if (fills && (pass === 0 ? p0HasCrowd : p1HasCrowd)) layerDraw(pass, 2, false);
      if (through) {
        gl.enable(gl.STENCIL_TEST);
        gl.stencilFunc(gl.EQUAL, pass + 1, WHITE_MASK);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        if (cache) cache.draw(1);
        else {
          gl.useProgram(rnd.strokeProg);
          trackStrokes(trackCap);
          gl.uniform1f(u.u_cap, 0);
        }
        gl.disable(gl.STENCIL_TEST);
      }
    }
    // riders changing trains walking between stations (T-1124), with the platform crowds
    const placed = rnd.crowds.stationOfQueue;
    if (rnd.crowds.shown && boxes && placed) {
      rnd.bubbles.sync(rnd.board, n, placed, rnd.stationHid);
      rnd.bubbles.draw(lc, vp, uTime, 0.5 * boxWhite * dpr, rgbf(shades.walkers), rgbf(shades.casing), dpr);
    }
  }

  // a bus line's stops at train stations, over the stations (T-2948)
  if (buses && !stationsOff) rnd.buses.drawStationStops(lc, vp, dpr);
}

function trainsPass(rnd: NetworkRenderer, c: Ctx3) {
  const { cam, time, zoom, dpr, opt, view, gl, n, uTime, a, lc, vp, pxPerUnit, k, project, lanes } = c;
  // No trains zoomed far out (T-205).
  rnd.trainsHidden = zoom < TRAINS_ZOOM;
  rnd.trainInstances = 0;
  if (opt.showTrains && rnd.tripCount && !rnd.trainsHidden) {
    rnd.detailedTrains = zoom >= STATION_BOX_ZOOM && !opt.hollowTrains;
    const tw = interp(zoom, TRAIN_PX) * dpr * k;
    const wCss = vp[0] / dpr, hCss = vp[1] / dpr;
    // over every copy at once: the trains in view are held once a frame
    const over = copiesOf(cam).length > 1;
    guardTrains(rnd, time, cam, over ? localCamera(cam, a) : lc, over ? projector(cam, a, wCss, hCss) : project, wCss, hCss, zoom >= CONFLICT_ZOOM);
    const sel = opt.selTrain;
    let gathered = false, pass0Count = rnd.tripCount, pass0Cars = rnd.maxCars, selIdx = -1, selCars = rnd.maxCars;
    const lag = rnd.follow ? rnd.guard.lag : null;
    const margin = 96 + rnd.bandReach * pxPerUnitAt(zoom) * kAtY(0);
    const q = rnd.trainIndex.query(n, rnd.trips, rnd.tripCount, rnd.tripEnds, lag, vis.lines, uTime, a, lc, wCss, hCss, margin, !!view);
    if (sel) selIdx = rnd.tripIndex(sel.profile, sel.dep - rnd.tripEpoch);
    if (q.count === 0 && selIdx < 0) return;
    const cpu: TrainCpu = { trips: rnd.trips, ends: rnd.tripEnds, loads: rnd.tripLoads, stands: rnd.tripStands, lag, bays: rnd.tripBays };
    if (q.count >= 0) {
      gathered = true;
      pass0Count = q.count;
      pass0Cars = q.maxCars;
      const gather = (rnd.trainGather ??= new TrainGather(gl, rnd.trainProg));
      if (q.count > 0) gather.fill(cpu, q.idx, q.count);
      if (selIdx >= 0) {
        gather.fillOne(cpu, selIdx);
        selCars = drawnCars(n.lineCars?.[profileLine(sel!.profile)] ?? 8);
      }
    } else {
      flushLagBuf(rnd);
      if (selIdx >= 0) {
        const gather = (rnd.trainGather ??= new TrainGather(gl, rnd.trainProg));
        gather.fillOne(cpu, selIdx);
        selCars = drawnCars(n.lineCars?.[profileLine(sel!.profile)] ?? 8);
      }
    }
    gl.useProgram(rnd.trainProg);
    gl.uniform1i(rnd.trainU.u_hollow, opt.hollowTrains ? 1 : 0);
    setCamera(gl, rnd.trainU, lc);
    gl.uniform2f(rnd.trainU.u_viewport, vp[0], vp[1]);
    gl.uniform1f(rnd.trainU.u_time, uTime);
    gl.uniform1f(rnd.trainU.u_px_per_unit, pxPerUnit);
    gl.uniform1f(rnd.trainU.u_psi0, anchorPsi(a));
    // a pill is never shorter than about 2.9 times its width
    gl.uniform2f(rnd.trainU.u_min_px, tw * 2.2 / 0.75, tw);
    bindTrainTextures(rnd, rnd.trainU);
    gl.uniform1i(rnd.trainU.u_line_colours, units.colours);
    gl.uniform1i(rnd.trainU.u_sel_line, opt.selLine);
    setSelLines(gl, rnd.trainU, opt.selLines);
    gl.uniform1f(rnd.trainU.u_dim, opt.dimOthers ?? 1);
    gl.activeTexture(gl.TEXTURE6);
    gl.bindTexture(gl.TEXTURE_2D, rnd.tex.fill);
    gl.uniform1i(rnd.trainU.u_fill, 6);
    gl.uniform3fv(rnd.trainU.u_bad, BAD_RGB);
    gl.uniform1i(rnd.trainU.u_detail, rnd.detailedTrains ? 1 : 0);
    gl.uniform1f(rnd.trainU.u_dpr, dpr);
    gl.activeTexture(gl.TEXTURE7);
    gl.bindTexture(gl.TEXTURE_2D, rnd.tex.cars);
    gl.uniform1i(rnd.trainU.u_cars, 7);
    gl.activeTexture(gl.TEXTURE8);
    gl.bindTexture(gl.TEXTURE_2D, rnd.loadTex);
    gl.uniform1i(rnd.trainU.u_loads, 8);
    gl.activeTexture(gl.TEXTURE9);
    gl.bindTexture(gl.TEXTURE_2D, rnd.tex.stretch);
    gl.uniform1i(rnd.trainU.u_stretch, 9);
    gl.activeTexture(gl.TEXTURE12);
    gl.bindTexture(gl.TEXTURE_2D, rnd.tex.curve);
    gl.uniform1i(rnd.trainU.u_curve, 12);
    gl.uniform1f(rnd.trainU.u_lane, lanes.t);
    // on its line's band (T-1799)
    gl.uniform1f(rnd.trainU.u_bands, rnd.bandPx * dpr);
    // T-3420: cars on a hidden level, by their sample's height
    gl.uniform1i(rnd.trainU.u_level_hide, vis.levels);
    if (vis.levels && !rnd.tex.slevel) putLevels(rnd, sampleLevels(n));
    gl.activeTexture(gl.TEXTURE13);
    gl.bindTexture(gl.TEXTURE_2D, rnd.tex.slevel);
    gl.uniform1i(rnd.trainU.u_slevel, 13);
    // (bound with places off too: WebGL refuses a draw whose whole-number sampler finds the strokes' float texture)
    gl.activeTexture(gl.TEXTURE15);
    gl.bindTexture(gl.TEXTURE_2D, rnd.lines!.placeTex!.tex);
    gl.uniform1i(rnd.trainU.u_line_places, 15);
    gl.uniform1i(rnd.trainU.u_places, rnd.place ? 1 : 0);
    gl.uniform1f(rnd.trainU.u_place_scale, rnd.placeScale);
    gl.uniform1f(rnd.trainU.u_place_closed, rnd.placesClosed);
    gl.uniform1i(rnd.trainU.u_place_look, rnd.placeLook);
    // every train but the selected; then the selected one's halo, round the whole consist as one
    // pill; then the selected train over it (T-242)
    gl.uniform2f(rnd.trainU.u_sel_trip, sel ? sel.profile : -1, sel ? sel.dep - rnd.tripEpoch : 0);
    const halo = shadeColours();
    gl.uniform3fv(rnd.trainU.u_ink, rgbf(halo.mapInk));
    gl.uniform3fv(rnd.trainU.u_band, rgbf(halo.casing));
    gl.uniform1i(rnd.trainU.u_pass, 0);
    const draw = (cars: number, count: number) => gl.drawArraysInstanced(rnd.detailedTrains ? gl.TRIANGLES : gl.TRIANGLE_STRIP, 0, rnd.detailedTrains ? 6 * cars : 4, count);
    if (pass0Count > 0) {
      gl.bindVertexArray(gathered ? rnd.trainGather!.vao : rnd.trainVao);
      draw(pass0Cars, pass0Count);
      rnd.trainInstances += pass0Count;
    }
    if (sel && selIdx >= 0 && trainsDrawn(n, profileLine(sel.profile), rnd.detailedTrains)) {
      gl.bindVertexArray(rnd.trainGather!.selVao);
      gl.uniform1i(rnd.trainU.u_pass, 1);
      gl.uniform1i(rnd.trainU.u_detail, 0);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, 1);
      gl.uniform1i(rnd.trainU.u_pass, 2);
      gl.uniform1i(rnd.trainU.u_detail, rnd.detailedTrains ? 1 : 0);
      draw(selCars, 1);
      rnd.trainInstances += 1;
    }
  }
}

export function drawFrame(rnd: NetworkRenderer, cam: Camera, time: number, zoom: number, dpr: number, opt: DrawOptions, view?: readonly [number, number]) {
  const copies = copiesOf(cam), gl = rnd.gl;
  // the copy nearest the middle last, so what picking and the counts read of a draw is its own
  for (let i = copies.length - 1; i > 0; i--) {
    drawCopy(rnd, cam, time, zoom, dpr, opt, view, copies[i], false);
    gl.clearStencil(0);
    gl.clear(gl.STENCIL_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }
  drawCopy(rnd, cam, time, zoom, dpr, opt, view, copies[0], true);
}

/** One copy of the world (`Camera.copies`); `first`: the one nearest the view's middle. */
function drawCopy(rnd: NetworkRenderer, cam: Camera, time: number, zoom: number, dpr: number, opt: DrawOptions, view: readonly [number, number] | undefined, copy: number, first: boolean) {
  const c1 = frameSetup(rnd, cam, time, zoom, dpr, opt, view, copy, first);
  if (!c1) return;
  const gl = c1.gl;
  try {
    beginStrokes(rnd, c1);
    const c2 = { ...c1, ...strokeUniforms(rnd, c1) };
    const c3 = { ...c2, ...strokeDraws(rnd, c2) };
    strokesPass(rnd, c3);
    stationsPass(rnd, c3);
    trainsPass(rnd, c3);
    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  } catch (e) {
    // a half-drawn picture isn't kept, and the next frame clears the canvas, not the picture's buffer
    c1.cache?.clear();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    throw e;
  } finally {
    if (first) rnd.timer.end();
    rnd.quiet = false;
  }
}

/** T-1965: hold trains in view back behind those ahead on their track (`TrainGuard`), and upload
 * their lags when they change. `w`, `h`: the view, CSS px; `close`: zoomed in to CONFLICT_ZOOM. */
export function guardTrains(rnd: NetworkRenderer, time: number, cam: Camera, lc: LocalCamera, project: Project, w: number, h: number, close: boolean) {
  const t0 = performance.now();
  guardTrainsOn(rnd, time, cam, lc, project, w, h, close);
  rnd.guardMs = performance.now() - t0;
}

let countPending = false;
type SteadyCounts = NetworkRenderer["guard"]["steadyCounts"];
let posted: SteadyCounts | undefined;
function postSteadyCounts(counts: SteadyCounts) {
  if (!tracing() || countPending) return;
  if (posted && counts.hide === posted.hide && counts.back === posted.back && counts.jump === posted.jump) return;
  countPending = true;
  // Flush the last batch even if the player pauses before the next draw.
  setTimeout(() => {
    for (const kind of Object.keys(counts) as (keyof SteadyCounts)[]) {
      const n = counts[kind] - (posted?.[kind] ?? 0);
      if (!posted || n) trace("count", { key: "trains:steady:" + kind, n });
    }
    posted = { ...counts };
    countPending = false;
  }, 1000);
}

export function guardTrainsOn(rnd: NetworkRenderer, time: number, cam: Camera, lc: LocalCamera, globeProject: Project, w: number, h: number, close: boolean) {
  let changed = rnd.lagDirty;
  rnd.lagDirty = false;
  if (rnd.follow) {
    // the flat map's projection without an array a call (`projector` makes one each)
    const m = cam.globe || copiesOf(cam).length > 1 ? null : lc.m, out = rnd.guardOut;
    const project = m ? (x: number, y: number) => { clipToCss(m, x, y, w, h, out); return out; } : globeProject;
    const frame = { time, epoch: rnd.tripEpoch, trips: rnd.trips, ends: rnd.tripEnds, nexts: rnd.tripNexts, bays: rnd.tripBays, project, w, h, close };
    changed = rnd.guard.draw(frame, lc, rnd.tripVersion) || changed;
    postSteadyCounts(rnd.guard.steadyCounts);
  } else changed = rnd.guard.clearLag() || changed;
  if (!changed || rnd.guard.lag.length !== rnd.tripCount || !rnd.tripCount) return;
  rnd.lagBufStale = true;
}

/** Select the bridge program and set its uniforms for this frame: `ring` and `half` (a bridge's
 * half width in local units) as the caller works them out. */
export function useBridges(rnd: NetworkRenderer, lc: LocalCamera, vp: readonly [number, number], ring: number, half: number) {
  const gl = rnd.gl, bu = rnd.bridgeU;
  gl.useProgram(rnd.bridgeProg);
  setCamera(gl, bu, lc);
  gl.uniform2f(bu.u_viewport, vp[0], vp[1]);
  gl.uniform1f(bu.u_ring, ring);
  gl.uniform1f(bu.u_bridge, half);
  gl.uniform3fv(bu.u_ink, rnd.ink);
  gl.uniform3fv(bu.u_bad, BAD_RGB);
  gl.uniform3fv(bu.u_crowd_rgb, CROWD_RGB);
  gl.uniform3fv(bu.u_bp_mid, BP_MID_RGB);
  gl.uniform3fv(bu.u_bp_rail, BP_RAIL_RGB);
  gl.uniform1f(bu.u_mask, 0);
  gl.uniform1i(bu.u_no_bp, vis.blueprints ? 1 : 0);
}

/** Local units of anchor `a` to CSS px on the canvas (y down) through the draw's camera, in copy `copy` of the
 * world, or without it each place in the copy nearest the view's middle; NaN behind the globe's horizon. */
function projector(cam: Camera, a: Anchor, w: number, h: number, copy?: number): Project {
  if (!cam.globe && copy !== undefined) {
    // the flat map: one matrix, as the shaders' u_matrix
    const m = localCamera(cam, a, copy).m;
    return (x, y) => {
      const out: [number, number] = [0, 0];
      clipToCss(m, x, y, w, h, out);
      return out;
    };
  }
  return (x, y) => {
    const out: [number, number] = [0, 0];
    mercToCss(cam, a.merc[0] + x / EARTH_C, a.merc[1] + y / EARTH_C, w, h, out, 0, copy);
    return out;
  };
}

/** The outline and glow round the selected shapes' union (T-189, T-217), under them. */
export function drawGlow(rnd: NetworkRenderer, shapes: StationShape[], dpr: number, vp: readonly [number, number]) {
  const gl = rnd.gl;
  const count = Math.min(shapes.length, SEL_MAX), d = rnd.selData;
  const reach = SEL_OUTLINE_PX + SEL_GLOW_PX + 1;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < count; i++) {
    const s = shapes[i];
    const o = i * SEL_STRIDE * 4;
    d.fill(0, o, o + SEL_STRIDE * 4);
    d.set([s.x, s.y, s.ux, s.uy, s.nx, s.ny, s.halfLength, s.halfWidth, s.dot, ...(s.bulge ? [s.bulge.cy, s.bulge.hl, s.bulge.hw] : [])], o);
    if (!(s.dot > 0)) d.set(shapePoints(s), o + 12);
    // every point of a shape is within its half length plus half width of its middle
    const r = (s.dot > 0 ? s.dot : Math.max(s.halfLength, s.bulge?.hl ?? 0) + s.halfWidth + (s.bulge ? s.bulge.hw + Math.abs(s.bulge.cy) : 0)) + reach;
    x0 = Math.min(x0, s.x - r); y0 = Math.min(y0, s.y - r); x1 = Math.max(x1, s.x + r); y1 = Math.max(y1, s.y + r);
  }
  const w = vp[0] / dpr, h = vp[1] / dpr;
  x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(w, x1); y1 = Math.min(h, y1);
  if (x1 <= x0 || y1 <= y0) return;
  gl.activeTexture(gl.TEXTURE10);
  gl.bindTexture(gl.TEXTURE_2D, rnd.selTex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, count * SEL_STRIDE, 1, gl.RGBA, gl.FLOAT, d, 0);
  const u = rnd.selU;
  gl.useProgram(rnd.selProg);
  gl.uniform1i(u.u_shapes, 10);
  gl.uniform1i(u.u_count, count);
  gl.uniform4f(u.u_bbox, x0, y0, x1, y1);
  gl.uniform2f(u.u_css, w, h);
  gl.uniform1f(u.u_dpr, dpr);
  gl.uniform1f(u.u_height, vp[1]);
  gl.uniform3fv(u.u_ink, rnd.ink);
  gl.uniform1f(u.u_outline, SEL_OUTLINE_PX);
  gl.uniform1f(u.u_glow, SEL_GLOW_PX);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.activeTexture(gl.TEXTURE0);
}

/** The connectors between dots zoomed out (T-313, Anita: "if the dots don't touch, we draw the
 * connector"): within each group of `groups` (game/complexView.ts `dotGroups`, the complex rule's
 * distances) the shortest joins linking all its dots, and each of the player's links (T-197)
 * between two groups from one linked station's dot to the other's. Each runs centre to centre;
 * where dots overlap it is hidden inside them. Rebuilt when the groups or the network change. */
export function syncGroups(rnd: NetworkRenderer, n: NetworkBuffers, groups: StationGroups | null) {
  if (rnd.groupSrc.groups === groups && rnd.groupSrc.net === n) return;
  rnd.groupSrc = { groups, net: n };
  const S = n.stations, sh = n.stationShape;
  const mid = (i: number): [number, number] => [S[i * 3] + (sh?.[i * 4] ?? 0), S[i * 3 + 1] + (sh?.[i * 4 + 1] ?? 0)];
  const pairs: number[] = [];
  const groupOf = new Int32Array(Math.max(1, n.stationCount)).fill(-1);
  let brt = new Set<string>();
  if (groups) {
    // T-4079: a BRT station's joins with no passage are the bus layer's dashed lines (`brtJoins`)
    for (const s of world.peek()?.save.stations ?? []) if (s.brt) brt.add(s.id);
    // T-4260: no connector across a pair the player separated
    const apart = new Set((world.peek()?.save.apart ?? []).map(([a, b]) => (a < b ? `${a}|${b}` : `${b}|${a}`)));
    let index: Map<(typeof n.stationIds)[number], number> | null = null;
    groups.members.forEach((ids, k) => {
      // (T-4460: a station alone in its group has no join in it, and is the same as one in no group to the player's links)
      if (ids.length < 2) return;
      if (!index) {
        index = new Map();
        for (let i = 0; i < n.stationIds.length; i++) index.set(n.stationIds[i], i);
      }
      const ix = index;
      const m = ids.map((id) => ix.get(id)).filter((i): i is number => i !== undefined);
      for (const i of m) groupOf[i] = k;
      const sep = (a: number, b: number) => { const x = n.stationIds[m[a]], y = n.stationIds[m[b]]; return apart.has(x < y ? `${x}|${y}` : `${y}|${x}`); };
      for (const [a, b] of spanningPairs(m.map(mid), apart.size ? sep : undefined)) if (!brt.has(n.stationIds[m[a]]) && !brt.has(n.stationIds[m[b]])) pairs.push(m[a], m[b]);
    });
  }
  const idx = n.stationLinkIdx;
  for (let k = 0; idx && k < idx.length / 2; k++) {
    const i = idx[k * 2], j = idx[k * 2 + 1];
    if (groupOf[i] < 0 || groupOf[i] !== groupOf[j] || brt.has(n.stationIds[i]) || brt.has(n.stationIds[j])) pairs.push(i, j);
  }
  rnd.connPairs = Int32Array.from(pairs);
  const count = pairs.length / 2;
  const ce = (rnd.connEnds = new Float32Array(Math.max(1, count) * 4));
  rnd.connLong.clear();
  for (let k = 0; k < count; k++) {
    const a = mid(pairs[k * 2]), b = mid(pairs[k * 2 + 1]);
    ce[k * 4] = a[0]; ce[k * 4 + 1] = a[1]; ce[k * 4 + 2] = b[0]; ce[k * 4 + 3] = b[1];
    if (Math.abs(b[0] - a[0]) > 600 || Math.abs(b[1] - a[1]) > 600) rnd.connLong.add(k);
  }
  // its own buffers and VAO, replaced with the connectors
  for (const r of rnd.connRes) r.del();
  rnd.connRes = [];
  rnd.connVao = null;
  rnd.connFlagBuf = null;
  if (rnd.gl && rnd.bridgeProg) {
    const gl = rnd.gl;
    const cv = (rnd.connVao = gl.createVertexArray()!);
    rnd.connRes.push({ del: () => gl.deleteVertexArray(cv) });
    gl.bindVertexArray(cv);
    attrib(rnd, rnd.bridgeProg, "a_ends", buffer(rnd, ce, rnd.connRes), 4, gl.FLOAT, 1);
    rnd.connFlagBuf = buffer(rnd, new Float32Array(Math.max(1, count) * 2), rnd.connRes);
    attrib(rnd, rnd.bridgeProg, "a_bflag", rnd.connFlagBuf, 2, gl.FLOAT, 1);
    attrib(rnd, rnd.bridgeProg, "a_idx", buffer(rnd, seqFloats(count), rnd.connRes), 1, gl.FLOAT, 1);
    gl.bindVertexArray(null);
  }
  rnd.selDrawnKey = "";
}

/** Which stations and bridges are drawn selected (`a_sel`, `a_bflag`), when that changed. */
export function syncSelection(rnd: NetworkRenderer, n: NetworkBuffers) {
  const key = `${rnd.selectedStation}/${rnd.selectedAlsoKey}/${vis.v}`;
  if (key === rnd.selDrawnKey) return;
  rnd.selDrawnKey = key;
  const flags = rnd.stationSelFlags.length >= n.stationCount ? rnd.stationSelFlags : (rnd.stationSelFlags = new Float32Array(Math.max(1, n.stationCount)));
  for (let i = 0; i < n.stationCount; i++) flags[i] = rnd.stationHidden(i) ? -1 : drawnSelected(rnd, i) ? 1 : 0;
  // a bridge or connector is selected with both its stations, and faded when either is a blueprint
  const fillPairFlags = (idx: ArrayLike<number>, dst: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> => {
    const need = Math.max(2, idx.length);
    const b = dst.length >= need ? dst : new Float32Array(need);
    for (let k = 0; k < idx.length / 2; k++) {
      const i = idx[k * 2], j = idx[k * 2 + 1];
      b[k * 2] = drawnSelected(rnd, i) && drawnSelected(rnd, j) ? 1 : 0;
      b[k * 2 + 1] = (Math.round(n.stations[i * 3 + 2]) | Math.round(n.stations[j * 3 + 2])) & 2 ? 1 : 0;
    }
    return b;
  };
  const idx = n.stationLinkIdx;
  if (idx?.length) rnd.bridgeFlags = fillPairFlags(idx, rnd.bridgeFlags);
  if (rnd.connPairs.length) rnd.connFlags = fillPairFlags(rnd.connPairs, rnd.connFlags);
  rnd.selVersion++;
  syncExtraSel(rnd);
  rnd.selBufStale = true;
}

export function bindTrainTextures(rnd: NetworkRenderer, u: Record<string, WebGLUniformLocation | null>) {
  const gl = rnd.gl;
  const bind = (unit: number, tex: WebGLTexture | null, loc: WebGLUniformLocation | null) => {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(loc, unit);
  };
  bind(3, rnd.tex.phases, u.u_phases);
  bind(4, rnd.tex.meta, u.u_meta);
  bind(0, rnd.tex.samples, u.u_samples);
  bind(10, rnd.tex.lane, u.u_lane_tex);
  // (units the stroke and station passes bind for themselves before they draw)
  bind(5, rnd.tex.bendAt, u.u_bend_at);
  bind(14, rnd.tex.bends, u.u_bends);
  bind(1, rnd.tex.lines, u.u_lines);
  bind(11, rnd.tex.tail, u.u_tail);
  const backBase = rnd.net ? backBaseOf(rnd.net.lineTable, rnd.net.meta) : 0;
  gl.uniform1i(u.u_tail_rows, rnd.net?.lineTail?.length ? (backBase || rnd.net.lineTable.length / 4) : 0);
  gl.uniform1i(u.u_back_base, backBase);
  gl.activeTexture(gl.TEXTURE0 + units.colours);
  gl.bindTexture(gl.TEXTURE_2D, rnd.tex.colours);
}
