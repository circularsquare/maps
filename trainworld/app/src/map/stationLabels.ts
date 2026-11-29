// Station names as DOM labels above the overlay canvas, in the UI font (Zen Maru Gothic). A
// MapLibre symbol layer would sit under the overlay, with track drawn through the names. Labels
// move on MapLibre's frames only (the camera does not change otherwise). A flat pan translates
// one compositor layer; other camera changes re-place names. A greedy pass hides any label that
// overlaps a more important one (transfers first, then lines, then constructed). Stations of one
// complex that share a name have one label between them (T-169, labelGroups below).
//
// Winning over basemap place names (T-032): an invisible symbol layer on top of the basemap holds
// the same names at the same spots. MapLibre places symbols from the top layer down, so basemap
// labels that would collide with a station name are dropped by MapLibre itself; the shadow is
// never drawn (opacity 0) and is only rebuilt when stations change.

import type { FeatureCollection } from "geojson";
import type { GeoJSONSource, Map as MlMap } from "maplibre-gl";
import { complexes } from "../game/complexView";
import { complexChanges } from "../game/complexBuilder";
import { ascendingBy, worldDiff } from "../game/worldDiff";
import { PATCH_MODE } from "../game/patchMode";
import type { StationId, StationInput, WorldView } from "../game/types";
import { NameIndex, labelGroups, linesAt, type NameGroup, type NameOp } from "./labelNames";
import { anchor, toLocal } from "./geo";
import type { Overlay } from "./overlay";
import { PlaceThrottle } from "./moving";
import { perfOff } from "../perfFlags";
import { BoxGrid, MIN_LABEL_ZOOM, BUS_NAME_ZOOM, labelFont, type LabelFont, TRAM_NAME_ZOOM, labelPadding } from "./labelLayout";
import { styleUp } from "./styleReady";
import { plainBoxHalfPx } from "./stationGeometry";
import { afterPaint } from "../game/busy";
import { buildingMembersById } from "../game/buildingView";
import { buildingFrame } from "../game/buildingLayout";
import { insideOutline } from "../game/buildings";
import { groundScale, packToLngLat } from "../game/coords";
import { listedLines, namedKeeps, stationsById, world } from "../game/world";
import { FLOOR_ZOOM } from "./buildingFloors";
import { hidden, MODE_BIT, stationOff } from "./visibility";
import { complexTitle } from "../game/complexLead";

/** a station building's name goes in its cross-hall from here in (the floor's full zoom) */
const FLOOR_FULL_ZOOM = 14;

/** ?perfOff=labels (T-045, measurement only): DOM labels never placed. */
const NO_LABELS = perfOff("labels");

interface Label {
  el: HTMLDivElement;
  /** its name group's name; the text shown is its complex's name instead far out (T-3759, `place`) */
  name?: string;
  x: number;
  y: number;
  /** label to the right of the dot (track runs north-south) or below it (east-west) */
  below: boolean;
  w: number;
  h: number;
  /** what was last written to its style, so a placement writes only what changed (T-689) */
  hidden?: boolean;
  transform?: string;
  /** its top left from its station's screen point at the last full placement (T-1621) */
  ox?: number;
  oy?: number;
}

/** Labels set aside to be used again, by their text and look. Several can share a key (the buildings of one complex
 * all show its name), and every one not taken leaves the DOM: one left behind stays on the map where it was last
 * placed (T-4229). */
class Spares<L extends Label> {
  private by = new Map<string, L[]>();
  put(key: string, l: L) {
    const v = this.by.get(key);
    if (v) v.push(l);
    else this.by.set(key, [l]);
  }
  take(key: string): L | undefined {
    return this.by.get(key)?.pop();
  }
  drop() {
    for (const v of this.by.values()) for (const l of v) l.el.remove();
    this.by.clear();
  }
}

const spareKey = (l: Label) => l.el.className + "\u0000" + (l.name ?? l.el.textContent);

const GAP = 10; // px from the station centre
const BUS_GAP = 7; // px from a bus stop's dot
/** more stations than this named unlike every label drawn wait for the paint (T-1357) */
const DEFER_NAMES = 200;
/** side of the screen grid the collision pass files placed names in, CSS px */
const SHADOW = "tw-station-shadow";
// Keep names beyond the viewport ready to enter during a pan. Rebase before this runs out.
const PAN_MARGIN = 256;

export class StationLabels {
  private box: HTMLDivElement;
  private plane: HTMLDivElement;
  private labels: Label[] = [];
  private visible = true;
  private shown = false;
  private shadow: FeatureCollection = { type: "FeatureCollection", features: [] };
  private deferred: WorldView | null = null;
  /** the names to draw, kept up to date from the stations that changed (T-1380); `labels` and the
   * shadow's features follow it index for index */
  private names = new NameIndex();
  /** the shadow's features' text, the same order as `labels`, to tell a change from none */
  private shadowKeys: string[] = [];
  private shadowKey = "";
  private placedMatrix: number[] | null = null;
  private placedSize: [number, number] = [0, 0];
  /** the draw anchor's version at the last full placement: a new anchor moves every local position, so it is no pan */
  private placedAv = -1;
  private anchor: [number, number] = [0, 0];
  private needsPlacement = true;
  /** the `hidden.v` the names were last placed for: a station hidden or shown places them again (T-4400) */
  private hiddenV = -1;
  /** Shown labels' boxes in screen px at the last full placement, before the pan offset. */
  /** The labels behind `placed`, same order, for `follow`. */
  private shownLabels: Label[] = [];
  private projected: [number, number] = [0, 0];

  private throttle: PlaceThrottle;
  /** T-2219: the station buildings' names: the cross-hall's middle, its ends across the short side
   * and the outline, local units */
  private bldLabels: (Label & { corners: [number, number][]; ends: [number, number][]; inside: boolean })[] = [];
  private bldKey = "";
  private bldSeen = "";

  constructor(container: HTMLElement, private overlay: Overlay, private map: MlMap) {
    this.throttle = new PlaceThrottle(() => overlay.moving);
    this.box = document.createElement("div");
    this.box.className = "stn-labels";
    this.box.style.display = "none";
    container.appendChild(this.box);
    this.plane = document.createElement("div");
    this.plane.className = "stn-label-plane";
    this.plane.style.willChange = "transform";
    this.box.appendChild(this.plane);
    overlay.afterMapFrame.push(() => this.place());
    // moveend can precede the final rendered camera: place on that frame, not the old matrix.
    map.on("moveend", () => {
      this.needsPlacement = true;
      map.triggerRepaint();
    });
    // widths measured before the web font arrived are wrong: measure again once it has
    const remeasure = () => {
      for (const l of this.labels) l.w = 0;
      for (const l of this.busLabels) l.w = 0;
      this.needsPlacement = true;
      this.place();
    };
    document.fonts?.ready.then(remeasure);
    document.addEventListener("tw-fontchange", remeasure);
    map.on("style.load", () => this.addShadow());
    if (map.isStyleLoaded()) this.addShadow();
  }

  /** The invisible copy of the names, above every basemap layer. */
  private addShadow() {
    const map = this.map;
    if (map.getLayer(SHADOW) || perfOff("shadow")) return;
    // The basemap's own label font, so the glyphs exist on its glyph server.
    const font = map.getStyle().layers.find((l) => l.type === "symbol" && (l.layout as any)?.["text-font"])?.layout as any;
    if (!map.getSource(SHADOW)) map.addSource(SHADOW, { type: "geojson", data: this.shadow });
    map.addLayer({
      id: SHADOW,
      minzoom: MIN_LABEL_ZOOM,
      type: "symbol",
      source: SHADOW,
      layout: {
        "text-field": ["get", "name"],
        "text-font": font?.["text-font"] ?? ["Noto Sans Regular"],
        "text-size": 13,
        "text-anchor": ["get", "anchor"],
        "text-offset": ["get", "offset"],
        "text-allow-overlap": true,
        "text-ignore-placement": false,
        "text-padding": 4,
        visibility: this.visible ? "visible" : "none",
      },
      paint: { "text-opacity": 0 },
    });
  }

  /** T-4150 stage 2: the world whose stations the names hold */
  private heldW: WorldView | null = null;

  /** T-4080: the names players gave bus stops, drawn small after every station's name */
  private busLabels: Label[] = [];
  private busKey = "";

  /** T-4378: one label for each named kept stop a bus stop takes its name from, at the spot the player named: a line laid
   * out again moves its stops, and a label for each of those drew one name several times, the one shown changing as the
   * map moved */
  private setBusNames(w: WorldView): boolean {
    // no kept stop, no name: the common game never works out its bus stops' names here
    const named = w.save.keeps?.length ? namedKeeps(w) : [];
    if (!named.length && !this.busLabels.length) return false;
    const key = named.map((k) => `${k.id}:${k.name}:${k.x}:${k.y}`).join("|") + (named.length ? `@${anchor().version}` : "");
    if (key === this.busKey) return false;
    this.busKey = key;
    const spare = new Spares<Label>();
    for (const l of this.busLabels) spare.put(l.name + "~" + l.x + "," + l.y, l);
    this.busLabels = [];
    for (const k of named) {
      const [x, y] = toLocal(...packToLngLat(k.x, k.y)), at = k.name + "~" + x + "," + y;
      const old = spare.take(at);
      if (old) { this.busLabels.push(old); continue; }
      const el = document.createElement("div");
      el.className = "stn-label bus";
      el.textContent = k.name;
      // hidden until placed: a label made between two placements would show at the corner
      el.style.visibility = "hidden";
      this.plane.appendChild(el);
      this.busLabels.push({ el, name: k.name, x, y, below: false, w: 0, h: 0, hidden: true });
    }
    spare.drop();
    this.needsPlacement = true;
    return true;
  }

  set(w: WorldView, painted = false) {
    // a name added or moved is placed now, not when the map next draws
    const busChanged = this.setBusNames(w);
    if (busChanged) this.place();
    // the build waiting for the paint takes the latest world
    if (this.deferred) { this.deferred = w; return; }
    const stations = w.save.stations;
    // Most edits leave the stations as they were, or change a few: only the names those are in or
    // join are worked out again, and only their labels and shadow features change (T-063, T-1380).
    // The names are per complex, so the world's complexes (game/complexView.ts, built once for every
    // user of this world) and the player's links count (T-209); so do the draw anchor, since the
    // names' positions are in its local units (T-307).
    const cx = complexes.peek();
    // T-4150 stage 2: what changed since the world whose stations the names hold, when the complexes say which of theirs
    const held = this.names.held, base = this.heldW;
    const roots = base && held.stations === base.save.stations && held.cx && PATCH_MODE !== "0" && ascendingBy(stations, (s) => s.num) ? complexChanges(held.cx, cx) : null;
    const hint = roots ? { from: held.stations!, fromCx: held.cx!, stations: worldDiff(base, w)!.stations, roots } : null;
    const plan = this.names.plan(stations, listedLines(w), cx, anchor().version, hint);
    try { this.take(w, plan, cx, painted); } finally { if (this.names.held.stations === stations) this.heldW = w; }
  }

  private take(w: WorldView, plan: ReturnType<NameIndex["plan"]>, cx: ReturnType<typeof complexes.peek>, painted: boolean) {
    const stations = w.save.stations;
    // a station building's name and outline (T-2219)
    const bk = (w.save.buildings ?? []).map((b) => `${b.id}:${b.name}:${b.corners.join(",")}`).join("|");
    if (bk !== this.bldSeen && !plan) {
      this.bldSeen = bk;
      this.needsPlacement = true;
      this.place();
    }
    this.bldSeen = bk;
    if (!plan) return;
    if (PATCH_MODE === "0") plan.full = true;
    // T-1357: many names not drawn before (a game's first network) are built once the network has
    // been painted
    let fresh = 0;
    if (plan.full && !painted && stations.length - this.labels.length > DEFER_NAMES) {
      const had = new Set(this.labels.map((l) => l.name));
      for (const s of stations) if (!had.has(s.name) && ++fresh > DEFER_NAMES) break;
    }
    if (fresh > DEFER_NAMES) {
      this.deferred = w;
      afterPaint(() => { const d = this.deferred!; this.deferred = null; this.set(d, true); });
      return;
    }
    const patch = this.names.apply(plan, cx);
    if (patch.full) this.rebuild();
    else if (patch.ops.length) this.patch(patch.ops);
    else return;
    this.needsPlacement = true;
    if (PATCH_MODE === "check") this.check(w);
    this.place();
  }

  /** The label for a name, from a removed one with the same text and look if there is one. A label
   * whose text and look are unchanged keeps its element and measured size (T-496): a new station
   * then costs one new element, not a rebuild and a layout of every name. Shown labels never
   * overlap, so their order in the DOM draws nothing differently. */
  private labelFor(g: NameGroup, spare: Spares<Label>): Label {
    const cls = "stn-label" + (g.built ? "" : " plan");
    const [x, y] = toLocal(g.lng, g.lat);
    const below = Math.abs(Math.cos(g.heading)) > Math.abs(Math.sin(g.heading));
    const old = spare.take(cls + "\u0000" + g.name);
    // the same object, so `shownLabels` (and `follow` until the next placement) moves it to its new place
    if (old) { old.x = x; old.y = y; old.below = below; return old; }
    const el = document.createElement("div");
    el.className = cls;
    el.textContent = g.name;
    this.plane.appendChild(el);
    return { el, name: g.name, x, y, below, w: 0, h: 0 };
  }

  /** Every label and the shadow made again from the whole list of names. */
  private rebuild() {
    const names = this.names.list;
    const spare = new Spares<Label>();
    for (const l of this.labels) spare.put(spareKey(l), l);
    this.labels = names.map((g) => this.labelFor(g, spare));
    spare.drop();
    // A stop edit changes a station's lines, mostly not the shadow: MapLibre then keeps its layout
    // instead of tiling and placing every name again (T-648). The features kept then keep their ids,
    // which are those the source holds.
    const keys = names.map((g, i) => shadowText(g, this.labels[i].below));
    const shadowKey = keys.join("\n");
    if (shadowKey !== this.shadowKey) {
      this.shadowKey = shadowKey;
      this.shadowKeys = keys;
      this.shadow = { type: "FeatureCollection", features: names.map((g, i) => shadowFeature(g, this.labels[i].below)) };
      (this.map.getSource(SHADOW) as GeoJSONSource | undefined)?.setData(this.shadow);
    }
  }

  /** The labels and shadow features followed through the names that left and entered (T-1380). */
  private patch(ops: NameOp[]) {
    const features = this.shadow.features, spare = new Spares<Label>();
    type Moved = { at: number; text: string; feature: (typeof features)[number] };
    const left: Moved[] = [], entered: Moved[] = [];
    for (const op of ops) {
      if (op.kind !== "remove") continue;
      const [l] = this.labels.splice(op.at, 1);
      spare.put(spareKey(l), l);
      left.push({ at: op.at, text: this.shadowKeys.splice(op.at, 1)[0], feature: features.splice(op.at, 1)[0] });
    }
    for (const op of ops) {
      if (op.kind !== "insert") continue;
      const l = this.labelFor(op.group, spare), text = shadowText(op.group, l.below), feature = shadowFeature(op.group, l.below);
      this.labels.splice(op.at, 0, l);
      this.shadowKeys.splice(op.at, 0, text);
      features.splice(op.at, 0, feature);
      entered.push({ at: op.at, text, feature });
    }
    spare.drop();
    left.reverse();
    if (left.length === entered.length && left.every((x, i) => x.at === entered[i].at && x.text === entered[i].text)) {
      // the same features in the same places: the source keeps the ones it has
      entered.forEach((x, i) => { features[x.at] = left[i].feature; });
      return;
    }
    this.shadowKey = "";
    const src = this.map.getSource(SHADOW) as GeoJSONSource | undefined;
    if (!src) return;
    const refill = () => { src.setData(this.shadow); };
    try {
      src.updateData({ remove: left.map((x) => x.feature.id!), add: entered.map((x) => x.feature) }).catch(refill);
    } catch {
      refill();
    }
  }

  /** `?patch=check`: the labels and shadow features against the names worked out from nothing. */
  private check(w: WorldView) {
    const want = labelGroups(w.save.stations, linesAt(listedLines(w)), complexes.peek());
    const feats = this.shadow.features;
    let bad = this.labels.length !== want.length || feats.length !== want.length || this.shadowKeys.length !== want.length ? "lengths" : "";
    for (let i = 0; !bad && i < want.length; i++) {
      const g = want[i], l = this.labels[i], below = Math.abs(Math.cos(g.heading)) > Math.abs(Math.sin(g.heading));
      const f = feats[i] as unknown as { properties: { name: string }; geometry: { coordinates: number[] } };
      if (l.name !== g.name || l.below !== below || l.el.className.includes("plan") === g.built) bad = `label ${i} (${g.name})`; // i18n-ignore
      else if (f.properties.name !== g.name || f.geometry.coordinates[0] !== g.lng || f.geometry.coordinates[1] !== g.lat || this.shadowKeys[i] !== shadowText(g, below)) bad = `shadow feature ${i} (${g.name})`; // i18n-ignore
    }
    if (bad) console.error(`T-1380 check: the station names patched from changes differ from a whole build: ${bad}`);
  }

  setVisible(on: boolean) {
    this.visible = on;
    if (styleUp(this.map) && this.map.getLayer(SHADOW)) this.map.setLayoutProperty(SHADOW, "visibility", on ? "visible" : "none");
    this.needsPlacement = true;
    this.place();
  }

  place() {
    const zoom = this.map.getZoom();
    const show = this.visible && zoom >= MIN_LABEL_ZOOM && !NO_LABELS;
    if (show !== this.shown) {
      this.shown = show;
      this.box.style.display = show ? "" : "none";
      this.needsPlacement = true;
    }
    if (!show || !this.overlay.camMatrix) return;
    if (hidden.v !== this.hiddenV) (this.hiddenV = hidden.v), (this.needsPlacement = true);
    const W = this.overlay.cssW, H = this.overlay.cssH;
    const m = this.overlay.camMatrix;
    const prev = this.placedMatrix;
    // A flat mercator pan changes only translation. Zoom, rotation, pitch, padding and resize
    // fall back to individual placement, using the same camera as the network's draw.
    const same = (a: number, b: number) => Math.abs(a - b) <= 1e-10 * Math.max(1, Math.abs(a), Math.abs(b));
    // while the camera moves, a full placement at most every MOVING_PLACE_MS (T-1207); a pan between
    // them moves the names as one, past the margin if need be
    const due = this.throttle.due();
    if ((!this.needsPlacement || !due) && prev && W === this.placedSize[0] && H === this.placedSize[1] && anchor().version === this.placedAv
      && m[3] === 0 && m[7] === 0
      && prev.every((v, i) => i === 12 || i === 13 || i === 14 || same(v, m[i]))) {
      const [x, y] = this.overlay.toScreen(0, 0);
      const dx = x - this.anchor[0], dy = y - this.anchor[1];
      if (!due || (Math.abs(dx) < PAN_MARGIN / 2 && Math.abs(dy) < PAN_MARGIN / 2)) {
        const transform = `translate(${dx}px, ${dy}px)`;
        if (this.plane.style.transform !== transform) this.plane.style.transform = transform;
        return;
      }
    }
    if (!due) return this.follow();
    this.throttle.done();
    this.needsPlacement = false;
    this.placedMatrix = Array.from(m);
    this.placedSize = [W, H];
    this.placedAv = anchor().version;
    this.anchor = this.overlay.toScreen(0, 0);
    this.plane.style.transform = "";
    this.shownLabels = [];
    const margin = PAN_MARGIN;
    // Reserve breathing room around each name, especially at neighbourhood scale.
    const [padX, padY] = labelPadding(zoom);
    const placedBoxes = new BoxGrid();
    const hide = (l: Label) => {
      if (l.hidden !== true) l.el.style.visibility = "hidden";
      l.hidden = true;
    };
    // T-3759: far out a complex shows one name, its own, even where some of its stations have names of their own
    const farOut = this.complexWide(zoom);
    // measure every new label first, then move them: reads between writes force a layout each
    let metrics: LabelFont | null | undefined;
    for (const l of this.labels) {
      if (!l.w) {
        if (metrics === undefined) metrics = labelFont(this.plane);
        if (metrics) {
          l.w = Math.round(metrics.ctx.measureText((l.el.textContent ?? "").trim()).width);
          l.h = metrics.h;
        } else {
          l.w = l.el.offsetWidth;
          l.h = l.el.offsetHeight;
        }
      }
    }
    // clear of a platform box, which widens as the map zooms in (T-204), or of a transfer dot (T-313)
    const ss = this.overlay.renderer.stationStyle;
    const gap = Math.max(GAP, plainBoxHalfPx(ss, zoom) + 4, ss.boxes ? 0 : ss.radius[1] + 3);
    // T-2219: a station building's name first, in its cross-hall when it fits, else beside it; its
    // stations' own names go
    const inBuilding = this.placeBuildings(zoom, W, H, margin, placedBoxes, padX, padY);
    const trams = zoom < TRAM_NAME_ZOOM ? this.tramStops() : null;
    // T-4400: a name whose stations are all hidden (on hidden levels or of hidden kinds) goes with them
    const offs = !!(hidden.levels || hidden.modes);
    for (let i = 0; i < this.labels.length; i++) {
      const l = this.labels[i];
      if (offs && this.names.list[i]?.members.every((m) => stationOff(m.id))) {
        hide(l);
        continue;
      }
      if (trams?.size && this.names.list[i]?.members.every((m) => trams.has(m.id))) {
        hide(l);
        continue;
      }
      if (inBuilding.size && this.names.list[i]?.members.every((m) => inBuilding.has(m.id))) {
        hide(l);
        continue;
      }
      if (farOut?.hidden.has(i)) {
        hide(l);
        continue;
      }
      const [sx, sy] = this.overlay.toScreen(l.x, l.y);
      const x = l.below ? sx - l.w / 2 : sx + gap;
      const y = l.below ? sy + gap - 2 : sy - l.h / 2;
      const r: [number, number, number, number] = [x, y, x + l.w, y + l.h];
      const collision: [number, number, number, number] = [r[0] - padX, r[1] - padY, r[2] + padX, r[3] + padY];
      // NaN: the far side of the globe (T-1777)
      const off = !Number.isFinite(sx + sy) || r[2] < -margin || r[0] > W + margin || r[3] < -margin || r[1] > H + margin;
      if (off || placedBoxes.hits(collision)) {
        hide(l);
        continue;
      }
      placedBoxes.add(collision);
      if (l.hidden !== false) l.el.style.visibility = "";
      l.hidden = false;
      const rx = Math.round(x), ry = Math.round(y);
      const transform = `translate(${rx}px, ${ry}px)`;
      if (l.transform !== transform) l.el.style.transform = l.transform = transform;
      this.shownLabels.push(l);
      l.ox = rx - sx;
      l.oy = ry - sy;
    }
    // T-4080: a bus stop's name comes after every station's, so a station's name wins a collision
    const busOff = (hidden.modes & MODE_BIT.bus) !== 0;
    for (const l of this.busLabels) {
      if (zoom < BUS_NAME_ZOOM || busOff) { hide(l); continue; }
      if (!l.w) { l.w = l.el.offsetWidth; l.h = l.el.offsetHeight; }
      const [sx, sy] = this.overlay.toScreen(l.x, l.y);
      const x = sx + BUS_GAP, y = sy - l.h / 2;
      const collision: [number, number, number, number] = [x - padX, y - padY, x + l.w + padX, y + l.h + padY];
      const off = !Number.isFinite(sx + sy) || x + l.w < -margin || x > W + margin || y + l.h < -margin || y > H + margin;
      if (off || placedBoxes.hits(collision)) { hide(l); continue; }
      placedBoxes.add(collision);
      if (l.hidden !== false) l.el.style.visibility = "";
      l.hidden = false;
      const rx = Math.round(x), ry = Math.round(y), transform = `translate(${rx}px, ${ry}px)`;
      if (l.transform !== transform) l.el.style.transform = l.transform = transform;
      this.shownLabels.push(l);
      l.ox = rx - sx;
      l.oy = ry - sy;
    }
  }

  /** some label shows its complex's name in place of its own (`complexWide`) */
  private farText = false;
  /** T-3759: far out (below FLOOR_ZOOM, where station buildings' names start) a complex has one label, with its
   * complex's name: the first of its names in the list (the most lines) shows it and the others hide; close in
   * each label shows its own name. Writes each label's text; the labels hidden far out, null close in. */
  private complexWide(zoom: number): { hidden: Set<number> } | null {
    const far = zoom < FLOOR_ZOOM;
    if (!far && !this.farText) return null;
    this.farText = far;
    const w = world.peek(), byId = far && w ? stationsById(w) : null, cx = complexes.peek();
    const hidden = new Set<number>(), seen = new Set<number | string>();
    for (let i = 0; i < this.labels.length; i++) {
      const l = this.labels[i], first = this.names.list[i]?.members[0];
      let text = l.name ?? "";
      if (far && first) {
        const k = cx.of.get(first.id) ?? first.id;
        if (seen.has(k)) hidden.add(i);
        else {
          seen.add(k);
          const s = byId?.get(first.id);
          if (s) text = complexTitle(s);
        }
      }
      if (l.el.textContent !== text) {
        l.el.textContent = text;
        l.w = 0;
      }
    }
    return far ? { hidden } : null;
  }

  private unboundSeen: { stations: readonly StationInput[]; ids: Set<StationId> } | null = null;
  /** T-3759: the stations not bound to their complex's name */
  private unboundIds(): Set<StationId> {
    const stations = world.peek()?.save.stations ?? [];
    if (this.unboundSeen?.stations !== stations) this.unboundSeen = { stations, ids: new Set(stations.filter((s) => s.unbound).map((s) => s.id)) };
    return this.unboundSeen.ids;
  }

  private tramSeen: { stations: readonly StationInput[]; ids: Set<StationId> } | null = null;
  /** the tram stops' ids (T-2926), whose names wait for TRAM_NAME_ZOOM */
  private tramStops(): Set<StationId> {
    const stations = world.peek()?.save.stations ?? [];
    if (this.tramSeen?.stations !== stations) this.tramSeen = { stations, ids: new Set(stations.filter((s) => s.tram).map((s) => s.id)) };
    return this.tramSeen.ids;
  }

  /** T-2219: the station buildings' names, placed before the stations' (`placed` takes their boxes);
   * the members of the buildings named, whose own names go. */
  private placeBuildings(zoom: number, W: number, H: number, margin: number, placed: BoxGrid, padX: number, padY: number): Set<string> {
    const w = world.peek(), bs = zoom >= FLOOR_ZOOM ? w?.save.buildings ?? [] : [], members = buildingMembersById.peek();
    const named = bs.filter((b) => (members.get(b.id)?.length ?? 0) > 0);
    const key = named.map((b) => `${b.id}:${b.name}:${b.corners.join(",")}`).join("|") + `@${anchor().version}`;
    if (key !== this.bldKey) {
      this.bldKey = key;
      const spare = new Spares<Label>();
      for (const l of this.bldLabels) spare.put(l.el.textContent ?? "", l);
      this.bldLabels = named.map((b) => {
        const n = b.corners.length / 2;
        let my = 0;
        for (let i = 0; i < n; i++) my += b.corners[2 * i + 1] / n;
        const f = buildingFrame(b.corners, groundScale(my));
        const um = (f.u0 + f.u1) / 2, vm = (f.v0 + f.v1) / 2, shortU = f.u1 - f.u0 < f.v1 - f.v0, half = Math.min(f.u1 - f.u0, f.v1 - f.v0) / 2;
        const local = (u: number, v: number) => { const [x, y] = f.back(u, v); return toLocal(...packToLngLat(x, y)); };
        const [x, y] = local(um, vm);
        const corners = Array.from({ length: n }, (_, i) => toLocal(...packToLngLat(b.corners[2 * i], b.corners[2 * i + 1])));
        const ends = shortU ? [local(um - half, vm), local(um + half, vm)] : [local(um, vm - half), local(um, vm + half)];
        const old = spare.take(b.name);
        const el = old?.el ?? document.createElement("div");
        if (!old) {
          el.className = "stn-label bld";
          el.textContent = b.name;
          this.plane.appendChild(el);
        }
        return { el, x, y, below: true, w: old?.w ?? 0, h: old?.h ?? 0, corners, ends, inside: insideOutline(b.corners, ...f.back(um, vm)) };
      });
      spare.drop();
    }
    // T-3759: a station unbound from its complex's name keeps its own label beside the building's
    const out = new Set<string>();
    if (named.length) {
      const unbound = this.unboundIds();
      for (const b of named) for (const id of members.get(b.id) ?? []) if (!unbound.has(id)) out.add(id);
    }
    const hide = (l: Label) => { if (l.hidden !== true) l.el.style.visibility = "hidden"; l.hidden = true; };
    for (const l of this.bldLabels) {
      if (!l.w) { l.w = l.el.offsetWidth; l.h = l.el.offsetHeight; }
      const [sx, sy] = this.overlay.toScreen(l.x, l.y);
      const [ax, ay] = this.overlay.toScreen(...l.ends[0]), [bx, by] = this.overlay.toScreen(...l.ends[1]);
      let x: number, y: number;
      // measured at the size it has on the floor, so the test does not flip with the size
      const wIn = l.el.classList.contains("inside") ? l.w : (l.w * 14) / 12;
      const inside = l.inside && zoom >= FLOOR_FULL_ZOOM && Math.hypot(bx - ax, by - ay) >= wIn + 24;
      if (l.el.classList.contains("inside") !== inside) {
        // the name is set larger on the floor
        l.el.classList.toggle("inside", inside);
        l.w = l.el.offsetWidth;
        l.h = l.el.offsetHeight;
      }
      if (inside) {
        x = sx - l.w / 2;
        y = sy - l.h / 2;
      } else {
        // beside the floor: below it, or right of it when it is taller than wide on the screen
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (const c of l.corners) {
          const [cx, cy] = this.overlay.toScreen(c[0], c[1]);
          x0 = Math.min(x0, cx); x1 = Math.max(x1, cx); y0 = Math.min(y0, cy); y1 = Math.max(y1, cy);
        }
        const below = x1 - x0 >= y1 - y0;
        x = below ? sx - l.w / 2 : x1 + 6;
        y = below ? y1 + 4 : sy - l.h / 2;
      }
      const off = !Number.isFinite(sx + sy) || x + l.w < -margin || x > W + margin || y + l.h < -margin || y > H + margin;
      if (off) { hide(l); continue; }
      placed.add([x - padX, y - padY, x + l.w + padX, y + l.h + padY]);
      if (l.hidden !== false) l.el.style.visibility = "";
      l.hidden = false;
      const rx = Math.round(x), ry = Math.round(y), transform = `translate(${rx}px, ${ry}px)`;
      if (l.transform !== transform) l.el.style.transform = l.transform = transform;
      this.shownLabels.push(l);
      l.ox = rx - sx;
      l.oy = ry - sy;
    }
    return out;
  }

  /** T-1621: between full placements, for a camera change other than a flat pan (zoom, rotation,
   * pitch, globe), every shown name keeps its place beside its station each frame. */
  /** The names shown, as boxes (left, top, right, bottom) in CSS px where they are this frame; T-3740: the fare zone
   * numbers keep clear of them. */
  shownBoxes(): number[][] {
    if (!this.shown) return [];
    const p = this.projected, out: number[][] = [];
    for (const l of this.shownLabels) {
      if (l.hidden) continue;
      this.overlay.toScreenInto(l.x, l.y, p);
      if (Number.isNaN(p[0])) continue;
      const x = p[0] + l.ox!, y = p[1] + l.oy!;
      out.push([x, y, x + l.w, y + l.h]);
    }
    return out;
  }

  private follow() {
    if (this.plane.style.transform) this.plane.style.transform = "";
    const p = this.projected;
    for (let i = 0; i < this.shownLabels.length; i++) {
      const l = this.shownLabels[i];
      this.overlay.toScreenInto(l.x, l.y, p);
      // gone behind the globe: hidden until the next full placement (a NaN transform would leave it in place, T-1777)
      const gone = Number.isNaN(p[0]);
      if (l.hidden !== gone) l.el.style.visibility = gone ? "hidden" : "";
      l.hidden = gone;
      if (gone) continue;
      const rx = Math.round(p[0] + l.ox!), ry = Math.round(p[1] + l.oy!);
      const transform = `translate(${rx}px, ${ry}px)`;
      if (l.transform !== transform) l.el.style.transform = l.transform = transform;
    }
  }
}

function shadowText(g: Omit<NameGroup, "uid">, below: boolean): string {
  return `${g.name}|${g.lng}|${g.lat}|${below}`;
}

function shadowFeature(g: NameGroup, below: boolean) {
  return {
    type: "Feature" as const,
    id: g.uid,
    geometry: { type: "Point" as const, coordinates: [g.lng, g.lat] },
    properties: { name: g.name, anchor: below ? "top" : "left", offset: below ? [0, 0.6] : [0.7, 0] },
  };
}
