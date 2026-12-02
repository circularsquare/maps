// The map tools (T-023, T-024): what a click does while drawing track, placing stations or adding
// stops to a line. Selecting (picking) is map/pick.ts; main.ts routes clicks here when a tool is
// on.
//
// Track, drawn through points (T-418): the second click places a
// segment from the first, one curve leaving along the track there and passing through the click,
// at once and never changed by later clicks; with Shift held or keepPlacing on (T-445) the next
// segment starts at its end, until a double click, Escape or Enter.
// The first click may start on a track end or on track (a new junction, flat, T-080); a click on
// track or a node joins it there. Backspace takes the last segment of a chain back, Escape, Enter or a
// right click on the map (T-3441) stops. On quad track a segment from a loose quad end carries both pairs on (T-423). While
// drawing, the worker previews the segment (one request in flight): its cost, whether it can be
// built and why not, and the radius and speed of its curve.
//
// Delete (T-096): hovering shows what a click removes (a station or flyover ringed, a stretch of
// track drawn red, its name by the cursor); a click removes blueprint at once and asks first for
// anything constructed (game/remove.ts).
//
// On a touch screen (T-1260) a tap previews and a second tap on it, or the control bar's confirm,
// is the click; the bar and its handle are placed here, drawn by ui/TouchBar.tsx.
//
// Everything drawn is blueprint until constructed (SPEC 6.4).

import { t as tr } from "../i18n";
import { effect } from "@preact/signals";
import { type Map as MlMap, type MapMouseEvent } from "maplibre-gl";
import { lngLatToPack } from "../game/coords";
import { buildMode } from "../game/buildMode";
import { activeCity, worldFrameEpoch } from "../game/cities";
import { demandView } from "../game/demand";
import { metresBetween } from "../game/walks";
import { ask, autoRamp, buildLevel, buildPlatform, buildTramPlatform, designSpeed, exactRowAdd, flyoverSpeed, highSpeed, inClickOrder, lineDraft, moreTracks, newLine, quadTrack, selection, singleTrack, besideOn, snapMode, snapRealTram, snapRoads, snapStreets, stationKind, stationOnTram, stationTemplate, stationTracks, TEMPLATE_CODE, tool, trackSpacing, tramTrack } from "../game/ui";
import { type Removable } from "../game/remove";
import { loadPlacesAt } from "../game/placeList";
import { warmStreetNames } from "./stationNames";
import { loadRealStationsAt } from "./realStations";
import { clickNet, clickWorld } from "./clickMap";
import { afterStopEdits, clearBadNotice, edit, stopsQueued, world } from "../game/world";
import { hideBusy, showBusy } from "../game/busy";
import { type RouteEnd, type RouteTrackPick } from "../workers/protocol";
import { gameStamp, onRoadsLanded, type ClockClient, type PreviewAnswer } from "../workers/clockClient";
import { roadTileTemplate } from "./busRoads";
import { toLngLat, toLocal } from "./geo";
import { laneState } from "./renderer";
import { planStopsOf, type Level, type TrackEdge } from "../game/types";
import { setRunBreak } from "../game/pending";
import { ghostTangent, warmGhostLocal, type TangentSpec } from "./ghostLocal";
import type { Strokes } from "./networkTypes";
import { type PlatformShape, type PlatformSpan } from "./stationGeometry";
import { type Overlay } from "./overlay";
import { marksLayer } from "./screenPlace";
import { type StopMarkers, type StopTier } from "./stopMarkers";
import { type BusStopMarkers } from "./busStops";
import { type Layout } from "./stationSnap";
import { RealSnap, type RealClick, type RealRoute } from "./realSnap";
import { StreetSnap, type StreetClick, type StreetRoute } from "./streetSnap";
import { SAME_TAP_PX, touchActions, touchInput } from "./touch";
import { BusDraw } from "./busDraw";
import { FerryDraw } from "./ferryDraw";
import { BuildingDraw } from "./buildingDraw";
import { startBuildingFloors } from "./buildingFloors";
import { perfOff } from "../perfFlags";
import { type LngLatish, type Snap, type Spot, type Verdict, type Placed } from "./toolParts";
import { nearTouch, touchConfirm, touchBack, touchStop, dragHandle, placeTouch } from "./toolTouch";
import { autoPick } from "./stationAuto";
import { checkGhost, nameAhead, stationClick, askLegs, placePending, layout } from "./stationTool";
import { freeCancel, freeStarted } from "./stationFree";
import { drawBack, drawCancel, drawClick, drawKey, drawLeave, drawMove, drawPlatformMode, drawStarted, drawTap } from "./stationDraw";
import { clearDelHover, deleteHover, deleteClick } from "./toolDelete";
import { dropClicks, startClickWait, tryClicks, waitClick, waitSpin, type WaitingClick } from "./toolWait";
import { drawBand, placeMarks } from "./toolMarks";
import { besideAt, besideFor, buswayEdgeSet, doubleEnds, edgeById, edgeTrackJoin, joinPoint, looseAt, looseIndex, nearestEnd, nodeWideEdges, onStart, outerTracks, pointerJoin, pxPerMetre, snap, trackEndPts, tramEdgeSet, tramSpot, withJoin } from "./trackSnap";
import { bend, cameraMoved, clearPreview, clickAhead, clickEnd, drawGhost, drawLaid, drawOnward, drawStandIn, dropRun, endNode, ghostStrokes, heightOf, joinReq, localAs, localGhost, nearPts, ownTrackOut, realReq, requestPreview, routeReq, schedulePaint, segmentClick, showPreview, standIn, startLocal, straight, straightOn, streetAt, streetMove, streetReq, takeBackSegment, tangentSpec, tooFar, trackClick, trackHeading, waitFrom, waiting } from "./trackDraw";
import { addVia, autoFast, dropVia, lineClick, loopStop, moveVia, noteFast, platformStop, queueStop, toggle, toggleStop, viaTrack } from "./lineTool";

export class Tools {
  start: Placed | null = null;
  /** the starts of the segments placed with Shift, for Backspace (T-418) */
  chain: Placed[] = [];
  /** a segment being worked out before it is sent (a real or street route found first), or one sent on a refused ghost
   * until its answer: clicks wait for it */
  placing = false;
  /** T-4214 stage D: the run's segments sent and not yet answered, where each lies as drawn: a click on one waits for it
   * (`ownTrackOut`) */
  flying: { seq: number; pts: Float32Array }[] = [];
  /** T-4214: map clicks waiting for the map to hold every edit sent before them, in order (map/toolWait.ts) */
  waitingClicks: WaitingClick[] = [];
  waitTimer = 0;
  /** T-4214: clicks being carried out whose tool has not finished sending (a station's name looked up first) */
  clicksOut = 0;
  /** T-4214: the track run being drawn, numbered from 1: its own segments hold none of its clicks */
  run = 0;
  /** T-1407: the end node of a segment answered before its state, until the tools' world has it (-1: none) */
  earlyNode = -1;
  /** a double click's second click came while the segment was still being placed (T-445) */
  endRun = false;
  hover: Snap | null = null;
  /** the track the pointer is beside, while drawing from beside track (T-1685) */
  hoverBeside: { edge: number; lx: number; ly: number } | null = null;
  /** the delete tool: what a click would remove, and the pointer (map px) */
  delHover: (Removable & { lx: number; ly: number }) | null = null;
  delAt: [number, number] = [0, 0];
  /** what the hover last drew (toolDelete.ts), so the same pick under the same Shift is not drawn again */
  delKey = "";
  lastPreview: PreviewAnswer | null = null;
  /** T-4136: while the pointer has moved on from the spot `lastPreview` answers, the ghost drawn is that answer bent
   * so its end is at the pointer (`bend`), `from` the answer it was made from */
  bent: { from: PreviewAnswer; a: PreviewAnswer } | null = null;
  /** T-4208: from a click's segment being sent until its answer: where the run goes on from (null when it ends at the
   * click). The ghost is drawn from there meanwhile, never from the start being left, which the worker may take a
   * second to answer behind a network it is building. */
  clicked: { onward: { lx: number; ly: number; lng: number; lat: number; dir?: [number, number]; z: number; tangent?: { level: number } } | null } | null = null;
  /** T-4210: a start whose worker answer differed from the ghost laid on the page (water, a ramp): bent from there on */
  localOff: Placed | null = null;
  /** T-4210: the last click's stand-in is the segment as laid (its answer or the page's), not the ghost bent to it */
  stampExact = false;
  /** T-4210: the ghost laid on the page for the newest request, to hold its answer against; the last one laid */
  localFor: { key: string; pts: Float32Array } | null = null;
  lastLocal: { st: object; h: Snap; g: ReturnType<typeof ghostTangent> } | null = null;
  /** the preview the ghost, its marks and its tag show: the bent one while it stands in */
  get shownPreview(): PreviewAnswer | null {
    if (this.clicked) return null; // T-4208: no answer yet for the ghost going on from the click
    return this.bent && this.bent.from === this.lastPreview ? this.bent.a : this.lastPreview;
  }
  /** where the ghost starts: the run's start, or from a click until its answer where the run goes on from (null: it
   * ends there), T-4208 */
  get ghostStart(): { lng: number; lat: number } | null {
    return this.clicked ? this.clicked.onward : this.start;
  }
  /** snapping to the real network (T-727d) */
  readonly real: RealSnap;
  /** snapping tram track to streets (T-2927) */
  readonly street: StreetSnap;
  /** the route between the clicks is a snapped one, real or street, not an ordinary segment */
  get snapped() {
    return this.real.active || this.street.active;
  }
  /** the bus line tool (T-1464) */
  readonly bus: BusDraw;
  /** the ferry line tool (T-2194) */
  readonly ferry: FerryDraw;
  /** the station building tool (T-2218) */
  readonly building: BuildingDraw;
  /** the request `lastPreview` answers, as JSON */
  previewKey = "";
  /** the newest request asked for (T-830: a click takes only the answer for its own spot) */
  wantKey = "";
  /** where the last station of this session was placed (lng, lat), T-312 */
  lastPlaced: [number, number] | null = null;
  box: HTMLDivElement;
  marks: HTMLDivElement[] = [];
  tag: HTMLDivElement;
  ring: HTMLDivElement;
  editingLine: number | null = null;
  /** the toggle markers on every station while a line's stops are edited (T-233); set by main.ts */
  stops: StopMarkers | null = null;
  busStops: BusStopMarkers | null = null;
  /** T-3731: the busy tag's token while stop clicks are still being sent after stop editing ended */
  savingStops = 0;
  /** T-1260, on touch: the tap whose preview waits to be confirmed (the track's end, a station's
   * spot, what the delete tool would remove) */
  touchAt: LngLatish | null = null;
  /** a station just placed by touch: no ghost at that point until the finger moves or taps elsewhere (T-1756) */
  ghostSpent = false;
  /** the touch control bar's host (ui/TouchBar.tsx draws into it), and the drag handle on `touchAt` */
  readonly touchHost: HTMLDivElement;
  handle: HTMLDivElement;
  touchKey = "";

  constructor(readonly map: MlMap, readonly overlay: Overlay, readonly client: ClockClient) {
    for (const k of ["keydown", "keyup"] as const) window.addEventListener(k, (e) => this.noSnapFrom(e));
    window.addEventListener("blur", () => this.noSnapFrom({ ctrlKey: false, metaKey: false }));
    // T-4871, T-5164: Ctrl pressed or let go over a track the delete tool shows toggles one-track preview, with no pointer move
    for (const k of ["keydown", "keyup", "blur"] as const) window.addEventListener(k, (e) => {
      if (tool.peek() === "delete" && this.delHover && !touchInput.peek()) {
        const ke = e as KeyboardEvent;
        deleteHover(this, ...this.delAt, k !== "blur" && (ke.ctrlKey || ke.metaKey));
      }
    });
    this.box = marksLayer(map);
    this.tag = document.createElement("div");
    this.tag.className = "tool-tag build-tag";
    this.tag.style.display = "none";
    this.ring =document.createElement("div");
    this.ring.className = "snap-ring";
    this.box.append(this.ring);
    // outside the marks' layer, so no demand tag covers it (T-526)
    map.getContainer().appendChild(this.tag);
    // T-1464: drawing a bus line (map/busDraw.ts); it uses this tag, and the touch bar below
    this.bus = new BusDraw(map, this.box, this.tag, client, overlay, { exit: () => this.exit() });
    effect(() => { if (tool.value !== "bus") this.bus.clear(); });
    this.ferry = new FerryDraw(map, this.box, this.tag, overlay, { exit: () => this.exit() });
    effect(() => { if (tool.value !== "ferry") this.ferry.clear(); });
    this.building = new BuildingDraw(map, this.box, this.tag, overlay, { exit: () => this.exit() });
    effect(() => { if (tool.value !== "building") this.building.clear(); });
    effect(() => { if (tool.value === "track") warmGhostLocal(); });
    startBuildingFloors(overlay);
    overlay.afterMapFrame.push(() => this.place());
    // T-1777: a pointer gone off the map leaves no ghost, ring or tag where it was; T-3130: a segment being
    // drawn keeps its ghost, and so its tag with the price or why it can't be built
    map.getContainer().addEventListener("mouseleave", () => {
      if (drawPlatformMode()) return drawLeave(this);
      if (touchInput.peek() || (!this.hover && !this.hoverBeside && !this.delHover)) return;
      if (tool.peek() === "track" && this.start) return;
      this.hover = this.hoverBeside = null;
      clearDelHover(this);
      this.place();
    });
    effect(() => { buildPlatform.value; buildTramPlatform.value; stationKind.value; stationTemplate.value; stationTracks.value; if (tool.value === "station") this.place(); });
    // T-3999: an open-ground station's first end goes with the tool or the kind
    effect(() => { if (tool.value !== "station" || (stationKind.value !== "rail" && stationKind.value !== "tram") || stationTemplate.value === "draw") this.cancelFreeStation(); });
    // T-3979: drop an in-progress drawn platform polygon when leaving Draw platform mode
    effect(() => {
      if (tool.value !== "station" || stationTemplate.value !== "draw" || (stationKind.value !== "rail" && stationKind.value !== "tram")) drawCancel(this);
    });
    // the place lists name stations where the tiles have no streets (T-065); the view's zones' are
    // fetched when the station tool is picked, not at startup (T-400)
    // and the real stations of the view's region, which name a station on one (T-3571)
    effect(() => { if (tool.value === "station") { const c = this.map.getCenter(); void loadPlacesAt(c.lng, c.lat); void loadRealStationsAt(c.lng, c.lat); warmStreetNames(this.map); } });
    // T-2430: the trips near are asked for when the tool is picked and when the demand shown changes,
    // so the figure is in hand when the pointer gets to the track
    effect(() => { demandView.value; activeCity.value; worldFrameEpoch.value; if (tool.value === "station") askLegs(this); });
    map.on("idle", () => {
      if (tool.peek() !== "station") return;
      warmStreetNames(map);
      const c = map.getCenter();
      void loadRealStationsAt(c.lng, c.lat);
    });
    // T-4208: the camera moving under a still pointer (the keys, the zoom buttons, a fly to) left the ghost's end at the
    // pointer's old place on the map, far off once zoomed: it is taken again at the pointer's screen point. A drag of the
    // map moves the pointer too, so its screen point is kept up while a button is held (no hover then).
    addEventListener("mousemove", (e) => {
      if (!e.buttons || !this.pointer) return;
      const r = map.getContainer().getBoundingClientRect();
      [this.pointer.px, this.pointer.py] = [e.clientX - r.left, e.clientY - r.top];
    }, { capture: true, passive: true });
    map.on("move", () => this.cameraMoved());
    // T-1778: the snap ring and ghost are in local units, stale once the draw anchor moves: taken again where the pointer rests
    worldFrameEpoch.subscribe(() => {
      const p = this.pointer;
      if (p && (this.hover || this.hoverBeside) && !touchInput.peek()) this.move({ point: { x: p.px, y: p.py }, lngLat: { lng: p.lng, lat: p.lat } } as MapMouseEvent);
    });
    // T-3441: a right click on empty map is Escape (a run ends, then the tool); a right drag is the map's own
    let rightDown: { x: number; y: number } | null = null;
    map.getContainer().addEventListener("mousedown", (e) => { rightDown = e.button === 2 ? { x: e.clientX, y: e.clientY } : null; }, true);
    map.on("contextmenu", (e) => {
      if (touchInput.peek()) return;
      if (drawPlatformMode()) {
        e.originalEvent.preventDefault();
        const d = rightDown;
        if (d && Math.hypot(e.originalEvent.clientX - d.x, e.originalEvent.clientY - d.y) > 4) return;
        if (drawStarted()) drawBack(this);
        else this.exit();
        return;
      }
      if (tool.peek() !== "track") return;
      e.originalEvent.preventDefault();
      const d = rightDown;
      if (d && Math.hypot(e.originalEvent.clientX - d.x, e.originalEvent.clientY - d.y) > 4) return;
      if (this.start) this.reset();
      else this.exit();
    });
    effect(() => { buildLevel.value; autoRamp.value; highSpeed.value; tramTrack.value; quadTrack.value; moreTracks.value; singleTrack.value; designSpeed.value; flyoverSpeed.value; trackSpacing.value; if (tool.peek() === "track" && this.start) this.real?.active ? this.real.again() : this.street?.active ? this.street.again() : this.requestPreview(); });
    // T-1929: the worker prices road crossings from the basemap's own zoom 14 tiles; the ghost is
    // asked again when more of them land
    let roadsSent = false;
    const sendRoadTiles = () => {
      if (!roadsSent && !perfOff("roads")) void roadTileTemplate(map).then((t) => {
        if (t && !roadsSent) client.post({ kind: "roadTiles", template: t });
        roadsSent ||= !!t;
      });
    };
    map.on("styledata", sendRoadTiles);
    sendRoadTiles();
    onRoadsLanded(() => { if (tool.peek() === "track" && this.start) this.real?.active ? this.real.roadsLanded() : this.requestPreview(); });
    // T-727d: the snap switch's routes along the real network
    this.real = new RealSnap(map, overlay, client, (r) => this.realReq(r), (a, req) => {
      if (a) return this.start && this.showPreview(a, req ? JSON.stringify(req) : "");
      this.lastPreview = null;
      this.clearPreview();
      if (!this.real.active) this.requestPreview();
      this.place();
    }, () => this.place(), () => this.freeLevel());
    effect(() => this.real.setOn(snapMode.value));
    // T-2927: the street snap for tram track, its own route and preview as the real snap's
    this.street = new StreetSnap(map, overlay, client, (r) => this.streetReq(r), (a, req) => {
      if (a) return this.start && this.showPreview(a, req ? JSON.stringify(req) : "");
      // T-2996: an ordinary segment's ghost asked for replaces the street route's when it comes
      if (this.snapped || !this.requestPreview()) {
        this.lastPreview = null;
        this.clearPreview();
      }
      this.place();
    }, () => this.place(), () => this.freeLevel(), () => ({ design: designSpeed.peek(), hsr: highSpeed.peek(), tracks: buildMode(true).count, spacing: trackSpacing.peek() }));
    effect(() => { tool.value; tramTrack.value; snapStreets.value; snapRoads.value; snapRealTram.value; this.streetSwitch(); });
    effect(() => { besideOn.value; this.place(); });
    // T-1260: the touch control bar and the handle that drags the point being previewed
    this.touchHost = document.createElement("div");
    this.touchHost.className = "touch-bar-host";
    this.touchHost.style.display = "none";
    this.handle = document.createElement("div");
    this.handle.className = "touch-handle";
    this.handle.style.display = "none";
    for (const el of [this.touchHost, this.handle]) {
      for (const k of ["pointerdown", "mousedown", "touchstart", "click", "dblclick", "contextmenu"]) el.addEventListener(k, (e) => e.stopPropagation());
    }
    // the bar over everything on the map column (the demand buttons, the search glass)
    document.body.appendChild(this.touchHost);
    map.getContainer().appendChild(this.handle);
    this.handle.addEventListener("pointerdown", (e) => dragHandle(this, e));
    Object.assign(touchActions, { confirm: () => { if (!waitClick(this, "confirm", null)) this.carrying(touchConfirm(this)); }, back: () => touchBack(this), stop: () => touchStop(this), drawn: () => placeTouch(this) });
    startClickWait(this);
    setRunBreak(() => this.dropRun());
    effect(() => {
      tool.value;
      touchInput.value;
      this.touchAt = null;
      this.ghostSpent = false;
      if (tool.value !== "delete") clearDelHover(this);
      this.place();
    });
    // T-1039: a run ends with the track tool however it is left (a game loaded sets the tool directly)
    effect(() => { if (tool.value !== "track" && this.start) setTimeout(() => tool.peek() !== "track" && this.start && this.reset()); });
    effect(() => {
      const active = tool.value === "line" ? lineDraft.value.line : null;
      const w = world.value;
      if (active !== this.editingLine) {
        const prev = this.editingLine;
        this.editingLine = active;
        // T-5049: finalize auto-placed blueprint crossovers on built track when leaving Edit stops
        if (prev !== null) {
          clearBadNotice();
          const game = gameStamp.peek();
          void afterStopEdits().then(() => {
            if (game === gameStamp.peek() && this.editingLine !== prev) void edit({ op: "finalizeLineCrossovers", line: prev }, false, false, false, game);
          });
        }
        // T-1899: a line is new until its first stop editing ends, and its clicks still out are sent (T-3731)
        const was = newLine.peek()?.line;
        if (was !== undefined && was !== active) void afterStopEdits().then(() => {
          if (newLine.peek()?.line === was && this.editingLine !== was) newLine.value = null;
        });
      }
      if (active === null || !w) return;
      const line = w.save.lines.find((l) => Number(l.id) === active);
      const bus = line && w.lineStats[line.id]?.bus;
      // T-2891: a bus line's stops are edited only while it is by hand
      if (!line || (bus && !bus.hand)) {
        this.exitNow();
        return;
      }
      const stops = planStopsOf(line).map(Number);
      if (!sameStops(stops, lineDraft.peek().stops)) lineDraft.value = { line: active, stops };
    });
    // T-3731: stop editing left with clicks still being sent: the tag says they are on their way
    effect(() => {
      const waiting = stopsQueued.value > 0 && !(tool.value === "line" && lineDraft.value.line !== null);
      if (waiting && !this.savingStops) this.savingStops = showBusy(tr("tools.savingStops"));
      else if (!waiting && this.savingStops) {
        hideBusy(this.savingStops);
        this.savingStops = 0;
      }
    });
  }

  get drawing() {
    return this.start !== null;
  }

  /** The tool's own tag is by the pointer (the track hover moves above it, T-526). */
  get tagShown() {
    return this.tag.style.display !== "none";
  }

  // ---------------------------------------------------------------- snapping

  /** T-1887: Ctrl (Cmd on a Mac) held: the track tool snaps to no track, node or beside spot. T-4070: the station tool
   * moves no station along its track to where the platform has room (`roomSnap`). */
  noSnap = false;

  /** Follow Ctrl or Cmd from a pointer or key event; a change redraws the ghost where the pointer is. */
  noSnapFrom(e: { ctrlKey: boolean; metaKey: boolean }) {
    const on = e.ctrlKey || e.metaKey;
    if (on === this.noSnap) return;
    this.noSnap = on;
    this.streetSwitch();
    const p = this.pointer;
    if (tool.peek() === "line" && this.busStops?.active && p) this.busStops.hover(p.px, p.py, on); // T-4069
    if ((tool.peek() === "track" || tool.peek() === "station") && p) this.move({ point: { x: p.px, y: p.py }, lngLat: { lng: p.lng, lat: p.lat }, originalEvent: e } as unknown as MapMouseEvent);
  }

  /** T-2927: Ctrl is the free click only for rail; with Tram it flips the street snap */
  get freeClick() {
    return this.noSnap && !tramTrack.peek();
  }

  /** T-2927: the street snap on while the track tool holds Tram, its switch flipped while Ctrl is held. */
  streetSwitch() {
    if (!this.street) return;
    // T-3129: rail follows the roads with Snap to roads on and Ctrl not held
    // T-3069: with tram track snapping to the real network Ctrl does not bring the streets in
    const tram = tramTrack.peek(), on = tool.peek() === "track" && (tram ? !snapRealTram.peek() && snapStreets.peek() !== this.noSnap : snapRoads.peek() && !this.noSnap);
    const profile = tram ? "tram" : "rail";
    if (on === this.street.isOn && (!on || profile === this.street.snapProfile)) return;
    this.street.setOn(on, profile);
    if (on && this.start) this.street.begin([this.start.lng, this.start.lat]);
    if (!on && this.start) this.requestPreview();
  }

  screen(lx: number, ly: number) {
    return this.overlay.toScreen(lx, ly);
  }

  /** T-4214: the network the tools pick on: the drawn one with the edits patched in since (map/clickMap.ts) */
  get pickNet() {
    return clickNet(this.overlay.renderer.net);
  }

  snap(px: number, py: number, lngLat: { lng: number; lat: number }, nodes = true): Snap { return snap(this, px, py, lngLat, nodes); }
  withJoin(hit: Snap, px: number, py: number): Snap { return withJoin(this, hit, px, py); }
  joinPoint(hit: Spot, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number]; connect?: true } | undefined { return joinPoint(this, hit, px, py); }
  edgeById_: { edges: unknown; map: Map<number, TrackEdge> } | null = null;
  edgeById(w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge> { return edgeById(this, w); }
  edgeTrackJoin(w: NonNullable<ReturnType<typeof world.peek>>, n: NonNullable<Tools["pickNet"]>, hit: Extract<Spot, { kind: "edge" }>, px: number, py: number, lanes: ReturnType<typeof laneState>): { pick?: RouteTrackPick; dot: [number, number] } | undefined { return edgeTrackJoin(this, w, n, hit, px, py, lanes); }
  pointerJoin(hit: Extract<Spot, { kind: "node" }>, px: number, py: number): { pick?: RouteTrackPick; dot?: [number, number] } | undefined { return pointerJoin(this, hit, px, py); }
  nodeWideEdges_: { edges: unknown; at: Map<number, TrackEdge[]> } | null = null;
  nodeWideEdges(w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge[]> { return nodeWideEdges(this, w); }
  trackEndPts(n: NonNullable<Tools["pickNet"]>, e: TrackEdge, node: number): { x: number; y: number; slot: number; idx: number; s: number }[] { return trackEndPts(n, e, node); }
  looseAt(w: NonNullable<ReturnType<typeof world.peek>>, n: NonNullable<Tools["pickNet"]>, hit: Extract<Spot, { kind: "node" }>, px: number, py: number): { pick: RouteTrackPick; dot: [number, number]; connect: true } | undefined { return looseAt(this, w, n, hit, px, py); }
  nearestEnd(w: NonNullable<ReturnType<typeof world.peek>>, n: NonNullable<Tools["pickNet"]>, node: number, px: number, py: number): { d: number; x: number; y: number; loose: boolean; pick: RouteTrackPick } | null { return nearestEnd(this, w, n, node, px, py); }
  outerTracks_: { edges: unknown; byEdge: Map<number, number>; max: number } | null = null;
  outerTracks(w: NonNullable<ReturnType<typeof world.peek>>): { byEdge: Map<number, number>; max: number } { return outerTracks(this, w); }
  pxPerMetre(lx: number, ly: number): number { return pxPerMetre(this, lx, ly); }
  looseIndex_: { edges: unknown; at: Map<number, TrackEdge[]> } | null = null;
  looseIndex(w: NonNullable<ReturnType<typeof world.peek>>): Map<number, TrackEdge[]> { return looseIndex(this, w); }
  doubleIndex: { edges: unknown; ids: Set<number>; byNode: Map<number, number[]>; loose: Map<number, { edge: number; fromA: boolean }>; singles: Set<number> } | null = null;
  doubleEnds(w: NonNullable<ReturnType<typeof world.peek>>) { return doubleEnds(this, w); }
  /** T-4105: set while Auto's probe snaps, so the nearest track of either kind answers */
  autoProbe = false;
  autoPick(at?: { px: number; py: number; lng: number; lat: number }) { return autoPick(this, at); }
  tramEdges: { edges: unknown; set: Set<number> } | null = null;
  tramEdgeSet(w: NonNullable<ReturnType<typeof world.peek>>): Set<number> { return tramEdgeSet(this, w); }
  buswayEdges: { edges: unknown; set: Set<number> } | null = null;
  buswayEdgeSet(w: NonNullable<ReturnType<typeof world.peek>>): Set<number> { return buswayEdgeSet(this, w); }
  tramSpot(s: Snap | null | undefined): boolean { return tramSpot(this, s); }
  /** the platform length a new station gets at a spot: tram stops have their own (T-2926) */
  platFor(_s?: Snap | null): number { return stationOnTram.peek() ? buildTramPlatform.peek() : buildPlatform.peek(); }
  besideAt(px: number, py: number): { edge: number; lx: number; ly: number } | null { return besideAt(this, px, py); }
  besideFor(s: Snap, px: number, py: number, ring: [number, number] | null): { edge: number; lx: number; ly: number } | null { return besideFor(this, s, px, py, ring); }
  onStart(px: number, py: number, s: Snap): boolean { return onStart(this, px, py, s); }

  /** what the station tool would try at the pointer, in order (T-671) */
  alts: Spot[] = [];
  stationTrack: { at: [number, number]; version: number; edges: Set<number> } | null = null;

  /** The edges of the track the last station placed this session is on (T-469): from its node
   * along the track both ways, through plain joints and stations, up to junctions. */
  lastStationTrack(): Set<number> {
    const out = new Set<number>();
    const w = clickWorld();
    const at = this.lastPlaced;
    if (!w || !at) return out;
    // kept per placement and network version: this runs per pointer move
    const kept = this.stationTrack;
    if (kept?.at === at && kept.version === w.version) return kept.edges;
    this.stationTrack = { at, version: w.version, edges: out };
    let start: number | null = null, bd = 2; // metres
    for (const n of w.nodes.values()) {
      if (n.platform <= 0) continue;
      const d = metresBetween(at[0], at[1], n.lng, n.lat);
      if (d < bd) bd = d, start = n.id;
    }
    if (start === null) return out;
    const { byNode, byId: edges } = layout(this, w); // kept per network version: this runs per pointer move
    const todo = [start];
    const seen = new Set(todo);
    while (todo.length && out.size < 2000) {
      const k = todo.pop()!;
      for (const id of byNode.get(k) ?? []) {
        if (out.has(id)) continue;
        out.add(id);
        const e = edges.get(id)!;
        const o = e.a === k ? e.b : e.a;
        if (!seen.has(o) && (w.nodes.get(o)?.ports ?? 0) <= 2) seen.add(o), todo.push(o);
      }
    }
    return out;
  }

  /** T-3963: the station bar's template and the pointer (sim x, y), which picks the tracks (T-3332: a single
   * platform goes on the track nearer it); T-4774: the bar's track count */
  pickAt(): { pick?: { template: 0 | 1 | 2; count: number; x: number; y: number } } {
    const p = this.pointer;
    const tpl = stationTemplate.peek();
    return p && tpl !== "draw" ? { pick: { template: TEMPLATE_CODE[tpl], count: stationTracks.peek(), ...lngLatToPack(p.lng, p.lat) } } : {};
  }

  /** T-4774: what of the station bar changes the worker's answer at a spot besides its length: the template and the count */
  pickScope(): string {
    return `${stationTemplate.peek()}:${stationTracks.peek()}`;
  }

  /** T-3963: the pointer to 2 m, for the station verdict's key: on 3 or more tracks it picks the tracks */
  pickKey(): string {
    const p = this.pointer;
    if (!p) return "";
    const q = lngLatToPack(p.lng, p.lat);
    return `${Math.round(q.x / 2)},${Math.round(q.y / 2)}`;
  }

  /** T-3332: which side of a platform shape's axis the pointer is on for a one-track ghost on double
   * track (`oneSideShape`'s side), 0 for a platform on both tracks or on single track */
  oneSideAt(lx: number, ly: number, sh: PlatformShape, double: boolean): number {
    const p = this.pointer;
    if (stationTemplate.peek() !== "single" || !double || !p) return 0;
    const [px, py] = toLocal(p.lng, p.lat);
    return Math.sign(-sh.ay * (px - lx) + sh.ax * (py - ly)) || 1;
  }

  pack(lx: number, ly: number) {
    const [lng, lat] = toLngLat(lx, ly);
    return lngLatToPack(lng, lat);
  }

  endOf(s: Snap): RouteEnd {
    if (s.kind === "node") return { kind: "node", node: s.node };
    const p = this.pack(s.lx, s.ly);
    if (s.kind === "edge") return { kind: "edge", edge: s.edge, x: p.x, y: p.y };
    return { kind: "free", x: p.x, y: p.y, level: this.freeLevel() };
  }

  /** The elevation of a segment's end on open ground: the one picked. */
  freeLevel(): Level {
    return buildLevel.peek();
  }

  // ---------------------------------------------------------------- events

  move(e: MapMouseEvent) {
    const t = tool.peek();
    if (t === "select") return;
    if (t === "delete") return deleteHover(this, e.point.x, e.point.y, !!(e.originalEvent?.ctrlKey || e.originalEvent?.metaKey));
    if (t === "bus") return this.bus.move(e);
    if (t === "ferry") return this.ferry.move(e);
    if (t === "building") return this.building.move(e);
    if (drawPlatformMode()) return drawMove(this, e);
    if (e.originalEvent) this.noSnap = e.originalEvent.ctrlKey || e.originalEvent.metaKey;
    if (t === "line") (this.busStops?.active ? this.busStops.hover(e.point.x, e.point.y, this.noSnap) : this.stops?.hover(e.point.x, e.point.y, !!e.originalEvent?.shiftKey, () => !!this.viaTrack(e.point.x, e.point.y))); // T-233: the toggle markers' tag
    this.streetSwitch();
    this.ghostSpent = false;
    this.pointer = { px: e.point.x, py: e.point.y, lng: e.lngLat.lng, lat: e.lngLat.lat };
    const picked = t === "station" ? this.autoPick() : null;
    this.hover = t === "line" ? null : picked ?? this.snap(e.point.x, e.point.y, e.lngLat);
    if (t === "track" && this.hover) this.hover = this.straight(this.hover);
    if (t === "track") this.streetMove(e.point.x, e.point.y);
    if (t === "track") this.real.move(e.point.x, e.point.y);
    // T-1721: from any start, and before the first click for the ring
    this.hoverBeside = t === "track" && this.hover ? this.besideFor(this.hover, e.point.x, e.point.y, this.real.ringAt) : null;
    let ghost = false;
    if (t === "track" && this.clicked) this.drawOnward();
    else if (t === "track" && this.start) {
      this.requestPreview();
      // T-4136: the ghost follows the pointer at once, its checked shape after
      if (this.lastPreview && this.previewKey !== this.wantKey) ghost = true;
    }
    if (t === "station") {
      // T-5163: start the worker station check immediately on mousemove instead of waiting for the next animation frame
      const k = stationKind.peek();
      if (k !== "bus" && k !== "port" && !freeStarted()) checkGhost(this);
      nameAhead(this, e.point.x, e.point.y);
    }
    this.schedulePaint(ghost);
  }

  /** A click with a tool: carried out now, or once the map holds every edit sent before it (T-4214). */
  click(e: MapMouseEvent) {
    if (!waitClick(this, "click", e)) this.clickNow(e);
  }

  clickNow(e: MapMouseEvent) {
    const t = tool.peek();
    if (t === "track") {
      this.noSnap = e.originalEvent.ctrlKey || e.originalEvent.metaKey;
      this.streetSwitch();
      this.trackClick(e);
    } else if (t === "station") {
      if (drawPlatformMode()) return drawClick(this, e);
      this.noSnap = e.originalEvent.ctrlKey || e.originalEvent.metaKey;
      this.autoPick({ px: e.point.x, py: e.point.y, lng: e.lngLat.lng, lat: e.lngLat.lat });
      this.carrying(stationClick(this, e));
    }
    else if (t === "line") this.lineClick(e);
    else if (t === "delete") this.carrying(deleteClick(this, e));
    else if (t === "bus") this.bus.click(e);
    else if (t === "ferry") this.ferry.click(e);
    else if (t === "building") this.building.click(e);
  }

  // ---------------------------------------------------------------- touch (T-1260)

  /** A tap with a tool on a touch screen: a preview where a click would act, which a second tap
   * on the same spot or the bar's confirm carries out. The first point of a run of track is set at
   * once, as a click sets it; so is a tap on open ground with the station tool (it is refused). */
  tap(e: MapMouseEvent) {
    if (!waitClick(this, "tap", e)) this.tapNow(e);
  }

  tapNow(e: MapMouseEvent) {
    const t = tool.peek();
    if (t === "line") return this.clickNow(e);
    if (t === "bus") return this.bus.tap(e);
    if (t === "ferry") return this.ferry.tap(e);
    if (t === "building") return this.building.tap(e);
    if (this.touchAt && nearTouch(this, e.point.x, e.point.y)) return this.carrying(touchConfirm(this));
    const ll = { lng: e.lngLat.lng, lat: e.lngLat.lat };
    if (t === "track") {
      if (this.placing) return;
      if (!this.start) {
        this.move(e);
        this.trackClick(e);
        return;
      }
      // the start tapped with nothing waiting ends the run, as a click on it does (T-707)
      const [sx, sy] = this.screen(...toLocal(this.start.lng, this.start.lat));
      if (!this.touchAt && Math.hypot(sx - e.point.x, sy - e.point.y) < SAME_TAP_PX) return this.reset();
      this.touchAt = ll;
      this.move(e);
    } else if (t === "station") {
      if (drawPlatformMode()) return drawTap(this, e);
      this.autoPick({ px: e.point.x, py: e.point.y, lng: e.lngLat.lng, lat: e.lngLat.lat });
      if (stationKind.peek() === "bus" || stationKind.peek() === "port" || freeStarted() || this.snap(e.point.x, e.point.y, e.lngLat).kind === "free") {
        this.touchAt = null;
        this.move(e);
        this.carrying(stationClick(this, e));
        return;
      }
      this.touchAt = ll;
      this.move(e);
    } else if (t === "delete") {
      this.touchAt = ll;
      this.move(e);
    }
  }

  /** T-4214: a click is being carried out until `p` settles (its edit sent, or none): the clicks after it wait. */
  carrying(p: Promise<unknown> | undefined) {
    if (!p) return;
    this.clicksOut++;
    void p.finally(() => {
      this.clicksOut--;
      tryClicks(this);
    });
  }

  /** Keys while a tool is on; true if used. */
  key(e: KeyboardEvent): boolean {
    const t = tool.peek();
    if (t === "select") return false;
    if (t === "bus") return this.bus.key(e);
    if (t === "ferry") return this.ferry.key(e);
    if (t === "building") return this.building.key(e);
    if (drawPlatformMode() && drawKey(this, e)) return true;
    if (e.key === "Escape") {
      dropClicks(this);
      if (t === "line" && exactRowAdd.peek()) exactRowAdd.value = null;
      else if (t === "track" && this.start) this.reset();
      else if (t === "station" && freeStarted()) {
        freeCancel(this);
        this.place();
      }
      else this.exit();
      return true;
    }
    if (t === "track" && this.start) {
      if (e.key === "Backspace" || e.key === "Delete") {
        void this.takeBackSegment();
        return true;
      }
      if (e.key === "Enter") {
        // (after the clicks still waiting, whose segments belong to the run it ends, T-4311)
        inClickOrder(() => this.reset());
        return true;
      }
    }
    if (t === "line" && e.key === "Enter") {
      this.exit();
      return true;
    }
    return false;
  }

  /** Leave the current tool (back to selecting), in its turn after map clicks still waiting (T-4214). */
  exit() {
    inClickOrder(() => this.exitNow());
  }

  exitNow() {
    clearBadNotice();
    const d = lineDraft.peek();
    if (tool.peek() === "line" && d.line !== null) selection.value = { kind: "line", line: String(d.line) };
    this.reset();
    lineDraft.value = { line: null, stops: [] };
    ask.value = null;
    tool.value = "select";
  }

  /** Drop the route being drawn (and what the delete tool points at). */
  reset() {
    // T-1039: a ghost asked for this run and not yet worked out is not worked out
    if (this.start) this.client.dropPreview();
    freeCancel(this);
    this.flying = [];
    this.start = null;
    this.clicked = null;
    this.chain = [];
    this.delHover = null;
    this.lastPreview = null;
    this.previewKey = this.wantKey = "";
    this.real.reset();
    this.street.reset();
    this.touchAt = null;
    cancelAnimationFrame(this.paintRaf);
    this.paintRaf = 0;
    this.paintGhost = false;
    this.clearPreview();
    this.place();
  }

  /** T-5159: drop an in-progress open-ground standalone station placement ghost and its preview track. */
  cancelFreeStation() {
    if (!freeStarted()) return;
    freeCancel(this);
    this.place();
  }

  /** A node was dragged (T-734): a route drawn from it starts at its old place, so it is dropped. */
  nodeMoved(node: number) {
    const at = (p: Placed) => endNode(p.end) === node;
    if (this.start && (at(this.start) || this.chain.some(at))) this.reset();
    else if (this.start) this.requestPreview();
  }

  // ---------------------------------------------------------------- track

  trackClick(e: MapMouseEvent) { trackClick(this, e); }
  segmentClick(e: MapMouseEvent, s: Snap) { return segmentClick(this, e, s); }
  takeBackSegment() { return takeBackSegment(this); }
  routeReq(to: RouteEnd, by: { edge: number } | null = this.hoverBeside, at: Snap | null = this.hover) { return routeReq(this, to, by, at); }
  joinReq(at: Snap | null): { pick?: [RouteTrackPick | null, RouteTrackPick | null] } { return joinReq(this, at); }
  streetAt(px: number, py: number, h: Snap | null = this.hover): [number, number, number, number, boolean] { return streetAt(this, px, py, h); }
  streetMove(px: number, py: number) { streetMove(this, px, py); }
  streetReq(r: StreetRoute, at: Snap | null = this.hover) { return streetReq(this, r, at); }
  realReq(r: RealRoute, at: Snap | null = this.hover) { return realReq(this, r, at); }
  requestPreview(): boolean { return requestPreview(this); }
  tangentSpec(): TangentSpec | null { return tangentSpec(this); }
  localGhost(o: { lx: number; ly: number; dir?: [number, number]; tangent?: { level: number } }, h: Snap | null) { return localGhost(this, o, h); }
  startLocal(h: Snap | null = this.hover) { return startLocal(this, h); }
  localAs(a: PreviewAnswer): PreviewAnswer | null { return localAs(this, a); }
  drawStandIn(h: Snap) { drawStandIn(this, h); }
  standIn(sx: number, sy: number, h: Snap, dir: [number, number] | undefined, z: number) { standIn(this, sx, sy, h, dir, z); }
  drawLaid(a: PreviewAnswer) { drawLaid(this, a); }
  clickEnd(s: Snap, rc: RealClick, sc: StreetClick): [number, number] { return clickEnd(s, rc, sc); }
  clickAhead(p: PreviewAnswer | null, s: Snap, chain: boolean, bare: boolean): Strokes | null { return clickAhead(this, p, s, chain, bare); }
  drawOnward() { drawOnward(this); }
  trackHeading(st: Placed, sx: number, sy: number, h: Snap): [number, number] | undefined { return trackHeading(this, st, sx, sy, h); }
  heightOf(e: RouteEnd, lx: number, ly: number): number { return heightOf(this, e, lx, ly); }
  straightOn(): boolean { return straightOn(this); }
  straight(s: Snap): Snap { return straight(this, s); }
  nearPts(lines: Float32Array[], px: number, py: number): boolean { return nearPts(this, lines, px, py); }
  ownTrackOut(at: LngLatish | null): "sent" | null { return ownTrackOut(this, at); }
  dropRun() { dropRun(this); }
  cameraMoved() { cameraMoved(this); }
  /** since when the ghost has been behind the pointer, and since when a click has waited (ms) */
  askedAt = 0;
  placingAt = 0;
  waitSpinTimer = 0;
  waitFrom(click: boolean) { waitFrom(this, click); }
  waiting(): boolean { return waiting(this); }
  tooFar(s: Snap, from: { lng: number; lat: number } | null = this.start): boolean { return tooFar(this, s, from); }
  /** T-4142: coalesce ghost GL rebuilds and DOM mark updates from move() / showPreview() to once per animation frame */
  paintRaf = 0;
  paintGhost = false;
  private schedulePaint(ghost: boolean) { schedulePaint(this, ghost); }
  clearPreview() { clearPreview(this); }
  showPreview(a: PreviewAnswer, key: string, newest = true) { showPreview(this, a, key, newest); }
  drawGhost() { drawGhost(this); }
  bend(a: PreviewAnswer): PreviewAnswer | null { return bend(this, a); }
  ghostStrokes(a: PreviewAnswer) { return ghostStrokes(a); }

  // ---------------------------------------------------------------- stations

  /** The name a station placed where the pointer rests would get, worked out while it rests, so a
   * click does not wait 10-20 ms for it (T-496); used only if the view, world and tiles are as they
   * were, so it is the name the click would have found. */
  named: { key: string; name: Promise<string> } | null = null;
  namedTimer = 0;
  /** Local trip legs a day per cell, homes and destinations together (T-412), for the demand shown. */
  legs: { key: string; xy: Float32Array; legs: Float32Array; seq: number } | null = null;
  legsAsked = "";
  legsSeq = 0;

  nearKept: { legs: object; lng: number; lat: number; r: number; out: { text: string; legs: number } | null } | null = null;

  // ---------------------------------------------------------------- delete (T-096)

  // ---------------------------------------------------------------- lines

  lineClick(e: MapMouseEvent) { lineClick(this, e); }
  viaTrack(px: number, py: number): { edge: number; slot: number; at: number } | null { return viaTrack(this, px, py); }
  addVia(at: { edge: number; slot: number; at: number }, afterRun?: number, afterHop?: number, afterFrom?: number, afterTo?: number) { addVia(this, at, afterRun, afterHop, afterFrom, afterTo); }
  dropVia(index: number) { dropVia(this, index); }
  moveVia(index: number, at: { edge: number; slot: number; at: number }) { moveVia(this, index, at); }
  toggleStop(station: number, oneWay = false) { toggleStop(this, station, oneWay); }
  loopStop(station: number, tier: StopTier) { loopStop(this, station, tier); }
  queueStop(station: number, tier?: StopTier, oneWay = false) { queueStop(this, station, tier, oneWay); }
  platformStop(station: number, side: number, place: number) { platformStop(this, station, side, place); }
  toggle(station: number, id: number, game: number, tier?: StopTier, oneWay = false) { return toggle(this, station, id, game, tier, oneWay); }
  autoFast(id: number): boolean { return autoFast(id); }
  noteFast(id: number) { noteFast(id); }

  // ---------------------------------------------------------------- markers

  /** T-2763: the box of the ghost last drawn, kept for a click to stand in for the station it places */
  lastBox: { lx: number; ly: number; ways: ArrayLike<number>[]; perM: number; plat: number; side: number; tram: boolean; mid: boolean; span: PlatformSpan | null; spans?: readonly PlatformSpan[] } | null = null;
  /** T-4214 stage E: the spot `lastBox` was laid at (a station clicked before its ghost's verdict is drawn from it) */
  lastBoxAt: Snap | null = null;
  /** T-2763: stations clicked and not yet in the world (the worker takes 0.3 to 3 s on a big network),
   * drawn where they were clicked; the worker's answer takes them away, and a refusal leaves none */
  pendingSt: { b: NonNullable<Tools["lastBox"]>; el: SVGSVGElement }[] = [];
  /** The placement ghost: the platform as it will be drawn, at the configured length along the
   * snapped track and curved with it, as built stations are (T-144, T-189). */
  ghost: SVGSVGElement | null = null;
  /** the last pointer position, in screen px and degrees */
  pointer: { px: number; py: number; lng: number; lat: number } | null = null;

  /** Faint rings 1 and 2 km, or miles in US units (ground distance), round the station being placed (T-312), under the
   * ghost, labelled at their tops; 0.5 and 1 for a tram stop, spaced closer (T-3001). */
  rings: SVGSVGElement | null = null;
  /** Where a station would go and whether a click there is taken (T-311, T-671, T-695). `guess`
   * comes at once from the track's layout (`likelyFirst`), so the first frame is right; `answer`
   * when the worker has tried the same `addStation` the click sends, rolled back, and overrides it.
   * A refused spot stays where the guess put it. */
  guess: Verdict | null = null;
  answer: Verdict | null = null;
  /** what the ghost last showed (null: nothing) */
  shown: Verdict | null = null;
  /** the worker's last answer for each track or node (null: taken) and where it was tried, for
   * this network and platform length (T-695) */
  tried: { scope: string; at: Map<string, { issues: string[] | null; lx: number; ly: number; pick?: number[]; pk?: string }> } = { scope: "", at: new Map() };
  /** the track's layout as `layoutIssues` reads it, for the world it was made from, with the flat
   * crossings on each edge from the map's marks */
  lay: (Layout & { version: number }) | null = null;
  /** the spots the pointer's candidates (`alts`) are tried at, and the world and platform they were tried in */
  altsKey(h: Spot | null = this.hover as Spot | null) {
    const spots=this.alts.length?this.alts:h?[h]:[];
    return spots.map((h)=>`${h.kind==="node"?`n${h.node}`:`e${h.edge}`}:${h.lx.toFixed(1)}:${h.ly.toFixed(1)}`).join("|")+`:${buildPlatform.peek()}:${buildTramPlatform.peek()}:${this.pickScope()}:${this.pickKey()}:${clickWorld()?.version}:${this.noSnap}`;
  }

  /** the worker's answer for the pointer's candidates, else the layout's guess */
  verdict(): Verdict | null {
    const h=this.hover;
    if (!h || h.kind==="free") return null;
    const key=this.altsKey(h);
    return this.answer?.key===key ? this.answer : this.guess?.key===key ? this.guess : null;
  }

  /** Where a station would go (T-695): the worker's spot, else the guessed one. */
  stationSpot(): Snap | null {
    const h=this.hover;
    if (!h || h.kind==="free") return h;
    const v=this.verdict();
    return v ? v.spot : h;
  }

  /** The faint circle the segment being placed curves along (T-418), red when it is refused. */
  circle: SVGSVGElement | null = null;
  /** T-1895: beside the circle, a short line on from the segment's end the way it arrives, where a
   * straight drawn on from there would go; for a straight segment too, except one from a free start,
   * whose line on is its own continuation (T-2008). */
  tangent: SVGSVGElement | null = null;
  /** Move the DOM markers to the camera (after each MapLibre frame and each change). */
  place() {
    if (this.paintRaf && !this.paintGhost) {
      cancelAnimationFrame(this.paintRaf);
      this.paintRaf = 0;
    }
    // on touch the pointer is a tap, a place on the map: its screen point follows the camera
    const p = this.pointer;
    if (p && touchInput.peek()) {
      const s = this.map.project([p.lng, p.lat]);
      p.px = s.x;
      p.py = s.y;
      if (this.touchAt && tool.peek() === "delete") this.delAt = [s.x, s.y];
    }
    placeMarks(this);
    waitSpin(this);
    if (this.pendingSt.length) placePending(this);
    placeTouch(this);
    drawBand(this);
  }

  /** T-1721: with the track tool and Snap beside on, a faint blue band BESIDE_PX either side of all
   * track, where drawing snaps beside it; redrawn when the view or the network changes. */
  bandEl: HTMLCanvasElement | null = null;
  bandKey = "";
}


function sameStops(a: readonly number[], b: readonly number[]) {
  return a.length === b.length && a.every((s, i) => s === b[i]);
}
