// The trip explorer on the map (T-195; docs/ui-inspectors.md "The trip explorer"): the tool's clicks,
// asking the demand workers about the trip (game/trip.ts), and drawing its routes on a canvas of
// its own over the demand views' (2D: a few dozen points, projected on each MapLibre frame).
//
// Clicks with the trip tool alternate: the first sets where the trip starts, the next where it
// ends, the one after starts a new trip; a click on a station takes the station as that end
// (T-221). The trip stays selected when the tool is left (Esc), so
// it can be read in the inspector, until the selection is cleared.

import { t as tr, tNumber } from "../i18n";
import { escapeHtml } from "./hoverHtml";
import { computed, effect } from "@preact/signals";
import type { Map as MlMap, MapMouseEvent } from "maplibre-gl";
import { clock } from "../game/clock";
import { activeCity, CITIES, cityById } from "../game/cities";
import { groundScale, lngLatToPack, packToLngLat } from "../game/coords";
import { askZoneNear, cityCells, demandAskTurn, demandView, flows, intercitySelection, solving } from "../game/demand";
import { dealFlows } from "../game/farChunks";
import { distance, minutesText, roughDistance } from "../game/format";
import { loadMarketRows, rowsAnswer, stationNear } from "../game/marketRule";
import { pairKindsNow, shownMarket } from "../game/corridorFigures";
import { NET_INK } from "../game/palette";
import { shadeColours } from "../game/shades";
import { lineSetUp } from "../game/startDifficulty";
import { periodAt } from "../game/periods";
import { isLong, type LongKey, type PurposeFilter, type PurposeKey } from "../game/purposes";
import { askMarketTrip, askTrip, averageTrips, endsApartM, ownRoad, workedOut, busiestPeriod, mergeMarketPeriods, marketKinds, type CellPair, type MarketEnd, type TripCells, kindsOf, openRoute, routeLabel, stationName, stationPoint, tripKey, tripMix, tripOpenedFrom, tripPeriod, tripView, type MarketPeriod, type Trip, type TripLeg, type TripPeriod, type TripPlaces, type TripRoute, type TripShown } from "../game/trip";
import { marketRidden, tripRidden, withRiders } from "../game/ridden";
import { nobodyRides } from "../game/tripText";
import { purposeFilter, selection, shownDay } from "../game/ui";
import { lineVehicle, stationNames, stopsById, world } from "../game/world";
import { placeAt, zoneAt } from "../game/zones";
import { demandPending } from "../ui/Spinner";
import { heldLegs } from "./cellLegs";
import { addFinder } from "./demandHover";
import { anchor, eastStep, localToMerc, toLngLat, toLocal, unitPerPxAt } from "./geo";
import { worldStep } from "../game/frame";
import { fitSparse } from "./gl";
import type { NetworkBuffers } from "./networkTypes";
import type { Overlay } from "./overlay";
import { pick } from "./pick";
import { walksOf } from "./stationWalks";

/** The period the explorer shows: the player's pick, else the one with most of the trips shown
 * (T-586), else the one in force on the clock. */
export const shownPeriod = computed(() => tripPeriod.value ?? tripView.value?.busiest ?? periodAt(clock.local.value * 60)); // T-309: local in view

/** T-5906: whether anyone takes the route shown. Every note, percent and hover about it, in the panel and on the map,
 * reads this. */
export const routeRidden = computed(() => {
  const v = tripView.value, q = shownPeriod.value;
  const t = v?.trip?.periods[q], mt = v?.market?.periods[q];
  return t ? tripRidden(t, v!.mix) : mt ? marketRidden(mt) : false;
});

/** Hit distance for the hover, px. */
const HIT_PX = 6;
/** T-979: how long after an empty answer the trip is asked again, ms, and how many times with nothing calculating. */
const RETRY_MS = 3000;
const RETRIES = 3;
/** Trips are calculating, or the view's first figures are still to come. */
const calculating = () => solving() || demandPending.peek();
/** Opacity of the land-coloured veil over the map under a trip's routes. */
const VEIL = 0.6;
/** Ground-metre radius of one H3 res 9 cell (~174 m circumradius): clicks farther than this landed in an empty gap. */
const CELL_HIT_M = 200;
/** Ground-metre radius within which a click on a zero-demand cell or empty gap snaps to the nearest non-zero-demand cell. */
const SNAP_RADIUS_M = 1000;

/** Snap a non-station click in the viewed zone to the nearest non-zero-demand cell within
 * `SNAP_RADIUS_M` when the clicked spot has no non-zero-demand cell within `CELL_HIT_M`; clicks in
 * other zones, on a populated cell, or with no populated cell in range stay at the clicked point. */
function snapToDemandCell(pt: [number, number], lng: number, lat: number, scale: number): [number, number] {
  const L = heldLegs();
  if (!L || zoneAt(lng, lat) !== activeCity.peek()) return pt;
  const [px, py] = pt;
  let near = -1, nearD2 = (CELL_HIT_M * scale) ** 2;
  let best = -1, bestD2 = (SNAP_RADIUS_M * scale) ** 2;
  for (let c = 0; c < L.legs.length; c++) {
    const d2 = worldStep(L.xy[2 * c] - px) ** 2 + (L.xy[2 * c + 1] - py) ** 2;
    if (d2 < nearD2) (nearD2 = d2), (near = c);
    if (L.legs[c] > 0 && d2 < bestD2) (bestD2 = d2), (best = c);
  }
  return best >= 0 && best !== near ? [L.xy[2 * best], L.xy[2 * best + 1]] : pt;
}

interface Drawn {
  /** screen-independent polylines in local units (map/geo.ts), with what the hover says; a ride
   * follows its line's track (T-208) */
  parts: { pts: [number, number][]; colour: string; width: number; dash: boolean; alpha: number; tip: string[] }[];
  stops: { at: [number, number]; big: boolean; tip: string[]; label?: string }[];
}

export interface TripTool {
  click(e: MapMouseEvent): void;
  /** the same at a map point, screen px (a click on a DOM tag over the map) */
  clickAt(x: number, y: number): void;
  /** a station is under the pointer (screen px), for the cursor */
  stationAt(x: number, y: number): boolean;
}

export function startTripView(map: MlMap, overlay: Overlay): TripTool {
  const canvas = document.createElement("canvas");
  canvas.className = "overlay trip";
  // over the demand views' canvas (it comes right after the network's), under the station names
  (map.getContainer().querySelector("canvas.overlay.demand") ?? overlay.canvas).after(canvas);
  const ctx = canvas.getContext("2d")!;
  let drawn: Drawn | null = null;
  /** the straight line's hover, while one is drawn (T-1252) */
  let straight: string[] | null = null;
  let marks: { from: [number, number]; to: [number, number] | null; fromStation?: string; toStation?: string } | null = null;

  fitSparse(canvas, map, false);
  map.on("resize", () => draw());

  /** pack metres (the two ends) to screen */
  const screen = (p: [number, number]) => {
    const [lng, lat] = packToLngLat(p[0], p[1]);
    const s = map.project([lng, lat]);
    return [s.x, s.y] as [number, number];
  };
  /** local units (the drawn routes) to screen */
  const screenLocal = (p: [number, number]) => {
    const s = map.project(toLngLat(p[0], p[1]));
    return [s.x, s.y] as [number, number];
  };
  const screenPath = (points: [number, number][]) => {
    if (overlay.cam?.over == null) return points.map(screenLocal);
    const run = points.flatMap(([x, y]) => localToMerc(x, y));
    overlay.mercRunToScreen(run, run);
    return points.map((_, i): [number, number] => [run[2 * i], run[2 * i + 1]]);
  };

  const font = `600 12px ${getComputedStyle(map.getContainer()).fontFamily || "sans-serif"}`;
  /** T-1902: the main route's named stations, right of their dots on a halo of the land; a name
   * that would overlap one already drawn is left out. */
  function drawLabels(shades: ReturnType<typeof shadeColours>) {
    const taken: [number, number, number, number][] = [];
    ctx.font = font;
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    for (const s of drawn?.stops ?? []) {
      if (!s.label) continue;
      const [x, y] = screenLocal(s.at);
      const w = ctx.measureText(s.label).width, box: [number, number, number, number] = [x + 7, y - 8, x + 11 + w, y + 8];
      if (taken.some((b) => box[0] < b[2] && b[0] < box[2] && box[1] < b[3] && b[1] < box[3])) continue;
      taken.push(box);
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = shades.land;
      ctx.strokeText(s.label, x + 9, y);
      ctx.fillStyle = shades.mapInk;
      ctx.fillText(s.label, x + 9, y);
    }
  }

  function draw() {
    fitSparse(canvas, map, !!marks);
    if (!marks) return;
    // device px per CSS px as the canvas really is (see realStations.ts draw)
    const dpr = canvas.width / Math.max(1, overlay.cssW);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // a veil of the land colour over the network while a trip's routes are drawn, so they stand
    // out from the lines they ride
    if (drawn?.parts.length) {
      ctx.globalAlpha = VEIL;
      ctx.fillStyle = shadeColours().land;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 1;
    }
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const shades = shadeColours();
    for (const p of drawn?.parts ?? []) {
      const pts = screenPath(p.pts);
      if (pts.length < 2) continue;
      ctx.globalAlpha = p.alpha;
      const path = () => {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      };
      if (p.dash) {
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = shades.casing;
        ctx.lineWidth = p.width + 2;
        path();
        ctx.stroke();
        ctx.strokeStyle = p.colour === NET_INK ? shades.mapInk : p.colour;
        ctx.lineWidth = p.width;
        path();
        ctx.stroke();
        ctx.setLineDash([]);
      } else {
        ctx.strokeStyle = NET_INK;
        ctx.lineWidth = p.width + 4;
        path();
        ctx.stroke();
        ctx.strokeStyle = p.colour;
        ctx.lineWidth = p.width;
        path();
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    if (straight && marks.to) {
      const [[ax, ay], [bx, by]] = screenPath([packLocal(marks.from), packLocal(marks.to)]);
      ctx.setLineDash([0.1, 7]);
      for (const [colour, width] of [[shades.casing, 6], [shades.mapInk, 3.5]] as const) {
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.strokeStyle = colour;
        ctx.lineWidth = width;
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    for (const s of drawn?.stops ?? []) {
      const [x, y] = screenLocal(s.at);
      ctx.beginPath();
      ctx.arc(x, y, s.big ? 4.5 : 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = NET_INK;
      ctx.stroke();
    }
    drawLabels(shades);
    // the two ends: where the trip starts an open ring, where it ends a filled disc
    for (const [p, filled] of [[marks.from, false], [marks.to, true]] as const) {
      if (!p) continue;
      const [x, y] = screen(p);
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, 2 * Math.PI);
      ctx.fillStyle = filled ? NET_INK : "#ffffff";
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = filled ? "#ffffff" : NET_INK;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, 8.5, 0, 2 * Math.PI);
      ctx.lineWidth = 1;
      ctx.strokeStyle = NET_INK;
      ctx.stroke();
    }
  }
  overlay.afterMapFrame.push(() => { if (marks) draw(); });
  let raf = 0;
  const redraw = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); };

  // ---- asking: when the trip, the purpose filter or the demand result (and its day) changes ----
  let asked = "", askedMarket = shownMarket.peek();
  effect(() => {
    const sel = selection.value;
    const dv = demandView.value;
    const filter = purposeFilter.value;
    // what `exploreMarket` falls back on; a new one can land apart from the view
    const market = shownMarket.value;
    if (sel?.kind !== "trip") {
      if (marks) { marks = null; drawn = null; straight = null; redraw(); }
      tripView.value = null;
      asked = "";
      return;
    }
    marks = { from: sel.from, to: sel.to, fromStation: sel.fromStation, toStation: sel.toStation };
    if (!sel.to) {
      drawn = null;
      straight = null;
      tripView.value = null;
      asked = "";
      redraw();
      return;
    }
    const key = tripKey(sel.from, sel.to);
    const beforeLine = isLong(filter) && !lineSetUp.value;
    const ask = `${key}|${dv?.version}|${dv?.round}|${shownDay.value}|${filter}|${beforeLine}`;
    if (ask === asked && market === askedMarket) return;
    asked = ask;
    askedMarket = market;
    // keep the last answer for the same points drawn while the next is on its way
    const last = tripView.peek();
    const same = last?.key === key;
    if (!same) { tripPeriod.value = null; openRoute.value = null; }
    tripView.value = same ? { ...last!, asking: true, failed: false } : { key, trip: null, asking: true, mix: null, purpose: "work", busiest: null };
    if (!same) { drawn = null; straight = null; redraw(); }
    const opened = tripOpenedFrom.peek();
    const to = sel.to;
    const current = () => asked === ask && askedMarket === market;
    const run = async (retries: number): Promise<void> => {
      const turn = demandAskTurn.peek();
      const shown = beforeLine ? noLongTrips : await explore(sel.from, to, filter, opened?.trip === sel ? opened.places : null, sel.far, sel.near).catch((err) => { console.error("trip explorer:", err); return null; });
      if (!current()) return;
      if (shown) tripView.value = { key, ...shown, asking: false };
      else if (calculating() || retries < RETRIES) retry(retries + 1, turn);
      else tripView.value = { ...tripView.peek()!, asking: false, failed: true };
    };
    // T-7588: while trips calculate anywhere the workers can be past the figures shown, so an empty answer says
    // nothing about the trip: it isn't counted, and the trip is asked again once they are done (or, before that, when
    // the views' questions go elsewhere). Asking on a timer meanwhile would slow them. With nothing calculating a pack
    // may still be opening, so it is asked a few times more
    const retry = (retries: number, turn: number) => setTimeout(() => {
      if (!current()) return;
      if (!calculating()) void run(retries);
      else if (demandAskTurn.peek() !== turn) void run(0);
      else retry(0, turn);
    }, RETRY_MS);
    void run(0);
  });
  // ---- drawing: the shown period's routes ----
  // the network the rides were drawn along: a new one (it can land after `world`) redraws them
  let builtOn: NetworkBuffers | null = null;
  const rebuild = () => {
    const v = tripView.peek(), q = shownPeriod.peek(), w = world.peek();
    const t = v?.trip?.periods[q] ?? null;
    // T-866: between zones, the market's routes from the selection's point to the far end's
    const mt = v?.market?.periods[q] ?? null;
    const net = overlay.renderer.net ?? null;
    drawn = t && w ? build(t, marks?.from ?? t.from, marks?.to ?? t.to, net, routeRidden.peek()) : mt && w && marks?.to ? build(mt, marks.from, marks.to, net, routeRidden.peek()) : null;
    // nothing drawn keeps no network alive (T-5382)
    builtOn = drawn ? net : null;
    // T-1252: answered with no train route in the period shown, a straight line joins the two ends
    const answered = !!v && (!!v.trip || !!v.market || !!v.failed);
    if (answered && marks?.to && !drawn?.parts.length) {
      const anyRoute = (v.trip ?? v.market)?.periods.some((p) => p?.routes.length);
      const d = endsApartM(marks.from, marks.to);
      // T-4752: with the car's road km (the shown period's, else another's; none where no car goes) beside it
      const mk = v.market;
      const km = (v.trip ? [t, ...v.trip.periods].map((p) => (p && !p.apart ? p.driveRoadKm : NaN)) : mk ? [mt, ...mk.periods].map((p) => (p && ownRoad(mk, p) ? p.roadKm : NaN)) : []).find((x) => x > 0);
      straight = [tr(anyRoute ? "tripView.noRoutePeriod" : "tripView.noRoute"), km ? tr("tripView.straightRoad", { distance: distance(d), road: roughDistance(1000 * km) }) : tr("tripView.straight", { distance: distance(d) })];
    } else straight = null;
    redraw();
  };
  effect(() => {
    tripView.value;
    shownPeriod.value;
    world.value;
    openRoute.value;
    rebuild();
  });
  overlay.afterMapFrame.push(() => { if (drawn && (overlay.renderer.net ?? null) !== builtOn) rebuild(); });
  // ?debug=1: what is drawn, for the browser checks
  if (new URLSearchParams(location.search).get("debug") === "1") (window as any).twTrip = { drawn: () => drawn };

  addFinder(30, (p) => {
    // the routes are on the drawn network's anchor, which is the current one (T-307)
    if ((!drawn && !straight) || !marks) return null;
    const [lx, ly] = toLocal(p.lng, p.lat);
    const z = map.getZoom();
    const tol = HIT_PX * unitPerPxAt(z);
    for (const [p, tip, at, st] of [[marks.to, "tripView.endsWhere", "tripView.endsAt", marks.toStation], [marks.from, "tripView.startsWhere", "tripView.startsAt", marks.fromStation]] as const) {
      if (!p) continue;
      const [x, y] = packLocal(p);
      const name = stationName(st);
      if (Math.hypot(x - lx, y - ly) <= tol * 1.5) return [name ? tr(at, { name: escapeHtml(name) }) : tr(tip)];
    }
    const parts = drawn?.parts ?? [];
    for (const s of drawn?.stops ?? []) {
      const [x, y] = s.at;
      if (Math.hypot(x - lx, y - ly) <= tol) return s.tip;
    }
    // the topmost part first (drawn last)
    for (let i = parts.length - 1; i >= 0; i--) {
      const pts = parts[i].pts;
      for (let k = 1; k < pts.length; k++) if (segDist(lx, ly, pts[k - 1], pts[k]) <= tol) return parts[i].tip;
    }
    if (straight && marks.to && segDist(lx, ly, packLocal(marks.from), packLocal(marks.to)) <= tol) return straight;
    return null;
  });

  return {
    click(e) {
      this.clickAt(e.point.x, e.point.y);
    },
    clickAt(x, y) {
      // a click on a station picks the station (T-221): the end is at its position (game/trip.ts
      // stationPoint says why), else the point clicked (snapped off zero-demand cells)
      const hit = pick(overlay, x, y, false);
      const station = hit?.kind === "station" ? hit.station : undefined;
      const ll = map.unproject([x, y]);
      const p = lngLatToPack(ll.lng, ll.lat);
      const at: [number, number] = (station && stationPoint(station)) || snapToDemandCell([p.x, p.y], ll.lng, ll.lat, groundScale(p.y));
      const sel = selection.peek();
      selection.value = sel?.kind === "trip" && !sel.to
        ? { kind: "trip", from: sel.from, to: at, fromStation: sel.fromStation, toStation: station }
        : { kind: "trip", from: at, to: null, fromStation: station };
    },
    stationAt(x, y) {
      return pick(overlay, x, y, false)?.kind === "station";
    },
  };
}

// An empty selection is a finished answer. Returning null would retry the workers.
const noLongTrips = { trip: null, mix: null, purpose: "longer", busiest: null } as const;

/**
 * Everything the explorer shows for a trip from `from` to `to` under purpose filter `filter`
 * (T-586): the trips a day between the two places by mode as the view counts them (`places`, the
 * bubble pair it was opened from; else the two cells, as homes to destinations), the purpose with
 * most of them (or the filter's), and its trip read by the model in every period. Null while the
 * workers move on.
 */
async function explore(from: [number, number], to: [number, number], filter: PurposeFilter, places: TripPlaces | null, far?: MarketEnd, near?: MarketEnd): Promise<Omit<TripShown, "key" | "asking"> | null> {
  // another zone with the focus would read the trip's cell ids as its own: it is asked by the points
  const zone = activeCity.peek();
  if (places?.zone && places.zone !== zone) places = null;
  const known = (cells?: CellPair): TripCells | undefined => (cells && places?.zone ? { zone: places.zone, cells } : undefined);
  // T-866: a far end in another zone, picked as one of a bubble selection's far bubbles (T-885:
  // or several, or with a place as the near end too)
  const long = isLong(filter) ? filter : null;
  if (far && (places || near)) return exploreMarket(places?.end ?? "home", places?.near ?? new Uint32Array(0), places?.fars ?? [far], near, long);
  // the commute first: cheap, and it names the two cells
  const commute = long ? null : await askTrip(from, to, -1, known(places?.cells));
  if (!commute && !long) return null;
  if (!commute || commute.outside) {
    // T-866: the trip tool's end in another zone: the start's cell to the far 6 km zone (or place)
    // nearest the end
    const between = await farEnd(from, to, long);
    if (between === undefined) return null;
    if (between) return exploreMarket(between.end, between.cells, [between.far], between.near, long);
    return long ? noLongTrips : { trip: commute, mix: null, purpose: "work", busiest: null };
  }
  // the focus moved meanwhile: asked again, for the zone it is on now
  if (activeCity.peek() !== zone) return null;
  const p0 = commute.periods.find((p) => p);
  const at = places ?? (p0 ? { end: "home" as const, near: Uint32Array.of(p0.cells[0]), far: Uint32Array.of(p0.cells[1]) } : null);
  const asked = at ? await flows(at.end, at.near) : null;
  if (at && !asked) return null;
  // opened from far bubbles: their trips grouped as the bubbles draw them (T-909)
  const xy = asked && places ? (await cityCells())?.xy : null;
  const f = asked && xy ? dealFlows(asked, filter, xy) : asked;
  const mix = f && at ? tripMix(f, at.far, filter) : null;
  const top = mix?.purposes[0];
  const purpose: PurposeKey = filter !== "all" ? filter : top && top.rail + top.walk + top.drive > 0 ? top.key : "work";
  let trip = commute;
  if (purpose !== "work") {
    const best = await bestKind(from, to, purpose, known(places?.cells));
    if (best === null) return null;
    if (best) trip = best;
  }
  // T-865: an end of several bubbles: the same purpose over the sampled cell pairs, averaged
  const samples = places?.group?.samples ?? [];
  if (samples.length > 1) {
    const asked = await Promise.all(samples.map((s) => askTrip(s.from, s.to, trip.purpose, known(s.cells))));
    if (asked.some((t) => !t)) return null;
    const ok = (asked as Trip[]).map((t, i) => ({ trip: t, w: samples[i].w })).filter((x) => !x.trip.outside && x.trip.periods.some((p) => p));
    const names = new Map((world.peek()?.save.stations ?? []).map((s) => [s.id, s.name]));
    if (ok.length) trip = averageTrips(ok, routeLabel(names));
  }
  if (activeCity.peek() !== zone) return null;
  trip = { ...trip, periods: withRiders(trip.periods, mix) };
  return { trip, mix, purpose: trip.purpose < 0 ? "work" : purpose, busiest: f ? busiestPeriod(f, trip.purpose < 0 ? "work" : purpose) : null };
}

/** An everyday purpose's trip between two points; school counts university too, so the kind with
 * more trips between the two areas. Null while the workers move on, undefined where no kind has one. */
async function bestKind(from: [number, number], to: [number, number], purpose: PurposeKey, known?: TripCells): Promise<Trip | null | undefined> {
  const asked = await Promise.all(kindsOf(purpose).map((k) => askTrip(from, to, k, known)));
  if (asked.some((t) => !t)) return null;
  const trips = (t: Trip) => Math.max(0, ...t.periods.map((p) => p?.pairTrips ?? 0));
  return (asked as Trip[]).filter((t) => t.periods.some((p) => p)).sort((a, b) => trips(b) - trips(a))[0];
}

/** T-1436: one sampled rider's trip as the explorer reads it, in perceived minutes (its "Effective
 * time" by train and by car), for a trip of purpose `key` in period `q`. */
export interface RiderTrip {
  /** the two ends are in different zones: the regional market's figures, averaged over the zones */
  market: boolean;
  train: number | null;
  car: number | null;
  /** the chances of each mode for this trip (0-1) */
  pTrain: number | null;
  pDrive: number | null;
  pWalk: number | null;
  /** T-2214: the two ends are on two land parts no road joins (no car) */
  apart?: boolean;
}

/** Undefined while the workers move on (ask again); null where the two points have no answer. */
export async function riderTrip(from: [number, number], to: [number, number], key: PurposeKey, q: number): Promise<RiderTrip | null | undefined> {
  const commute = await askTrip(from, to);
  if (!commute) return undefined;
  const fin = (x: number) => (Number.isFinite(x) ? x : null);
  if (commute.outside) {
    const between = await farEnd(from, to);
    if (between === undefined) return undefined;
    if (!between) return null;
    const shown = await exploreMarket(between.end, between.cells, [between.far], between.near);
    if (!shown) return undefined;
    const m = shown.market?.periods[q];
    if (!m) return null;
    return { market: true, train: fin(m.railPerceived), car: fin(m.carPerceived), pTrain: m.trips > 0 ? m.rail / m.trips : null, pDrive: m.trips > 0 ? m.car / m.trips : null, pWalk: null };
  }
  let trip = commute;
  if (key !== "work" && !isLong(key)) {
    const best = await bestKind(from, to, key);
    if (best === null) return undefined;
    if (best) trip = best;
  }
  const t = trip.periods[q] ?? trip.periods.find((p) => p);
  if (!t) return null;
  return { market: false, train: t.railOffered ? fin(t.railPerceived) : null, car: t.apart ? null : fin(t.roadPerceived), pTrain: t.pTrain, pDrive: t.pDrive, pWalk: t.pWalk, apart: t.apart };
}

/** A period with one kind of its longer trips alone (T-7842): the holidays, or the rest. */
function longPart(p: MarketPeriod, long: LongKey): MarketPeriod {
  const share = p.trips > 0 ? p.holidays / p.trips : 0, f = long === "holidays" ? share : 1 - share;
  return {
    ...p, trips: p.trips * f, rail: p.rail * f, air: p.air * f, car: p.car * f, holidays: long === "holidays" ? p.holidays : 0,
    commute: { legs: 0, rail: 0, none: 0 }, everyday: { legs: 0, rail: 0, walk: 0, none: 0 },
  };
}

/** T-866: the longer trips between a selection's cells and a far place or 6 km zone, every period,
 * as the regional market chooses them; the period shown first is the one with most of them. */
async function exploreMarket(end: "home" | "work", cells: Uint32Array, fars: MarketEnd[], near?: MarketEnd, long: LongKey | null = null): Promise<Omit<TripShown, "key" | "asking"> | null> {
  // T-1148: whole places where no train is in play (no stop near one end of every pair)
  const w = world.peek();
  // every stop the player can build counts, bus stops too (they are not in the save's stations)
  const stations = w ? [...stopsById(w).values()] : [];
  const whole = !!near && near.gid < 0 && fars.every((f) => f.gid < 0);
  const bare = whole ? [near, ...fars].map((e) => e.place).filter((p) => !stationNear(p, stations)) : [];
  const noRail = near && (bare.includes(near.place) || fars.every((f) => bare.includes(f.place)));
  // T-4720: the workers first, and between two whole places where they worked nothing out (`workedOut`) the map's
  // figures, as the zone pair's hover takes them, so the two show one count
  let asked: ((MarketPeriod | null)[] | null)[] = await Promise.all(fars.map((f) => askMarketTrip(end, cells, f.place, f.gid, near)));
  let fromRows = false;
  // no answer at all can be passing (workers moved on, a pack opening): with stations the caller asks again
  const fallsBack = (a: (MarketPeriod | null)[] | null) => !workedOut(a) && (a !== null || noRail);
  if (whole && asked.some(fallsBack) && (await loadMarketRows())) {
    asked = await Promise.all(asked.map(async (a, i) => {
      if (!fallsBack(a)) return a;
      const rows = rowsAnswer(near, fars[i], shownDay.peek(), await pairKindsNow(near.place, fars[i].place));
      fromRows ||= !!rows;
      return rows ?? a;
    }));
  }
  if (asked.some((a) => !a)) return null;
  // Filter before merging so a group's route weights and busiest period follow the same trips.
  const all = asked.map((answer) => long ? answer!.map((p) => p && longPart(p, long)) : answer!);
  // T-885: a group of far ends as one
  const names = new Map((world.peek()?.save.stations ?? []).map((s) => [s.id, s.name]));
  const periods = all.length === 1 ? all[0] : all[0].map((_, q) => mergeMarketPeriods(all.map((a) => a[q]), routeLabel(names))); // i18n-ignore
  let busiest: number | null = null;
  const n = (p: MarketPeriod) => marketKinds([p]).total;
  periods.forEach((p, q) => { if (p && n(p) > 0 && (busiest === null || n(p) > n(periods[busiest]!))) busiest = q; });
  if (long && busiest === null) return noLongTrips;
  return { trip: null, mix: null, purpose: "longer", busiest, market: { far: fars[0], periods, end, ...(fars.length > 1 ? { fars } : {}), ...(near ? { near } : {}), ...(noRail ? { unbuilt: bare } : {}), ...(fromRows ? { fromRows } : {}), ...(long ? { long } : {}) } };
}

/** How far a trip tool's end may be from a far 6 km zone's centre and still be read as in it, m. */
const FAR_ZONE_M = 6000;
/** How far a trip tool's end outside every zone may be from a city's centre and still be read as in it, m. */
const FAR_PLACE_M = 60000;

/**
 * T-866, T-885: a trip tool trip with an end outside the focused zone's cells. Each end belongs to the
 * place clicked (that of the zone it is in, else the one whose centre is nearest); the trips worked out
 * so far only decide how closely it is answered. One end in the cells: its own cell (as homes for the
 * start, destinations for the end) and the other place's 6 km zone with longer trips with it nearest
 * that end, else that place whole, else (T-1902) the two places whole. Neither: the two places, as the
 * ends' own 6 km areas where both have one within FAR_ZONE_M and the pair has a road answer (T-4753).
 * Null when nothing fits; undefined while the workers move on.
 */
async function farEnd(from: [number, number], to: [number, number], long: LongKey | null = null): Promise<{ end: "home" | "work"; cells: Uint32Array; far: MarketEnd; near?: MarketEnd } | null | undefined> {
  const cells = await cityCells();
  if (!cells) return undefined;
  const cellAt = (pt: [number, number]) => {
    let best = -1, bestD = 600 * 600;
    for (let c = 0; c < cells.real; c++) {
      const d = worldStep(cells.xy[2 * c] - pt[0]) ** 2 + (cells.xy[2 * c + 1] - pt[1]) ** 2;
      if (d <= bestD) (bestD = d), (best = c);
    }
    return best;
  };
  const a = cellAt(from), b = a < 0 ? cellAt(to) : -1;
  // the market place of the zone a point is in, else the one whose centre is nearest within FAR_PLACE_M
  const placeOf = (pt: [number, number]) => {
    const id = placeAt(...packToLngLat(pt[0], pt[1]));
    if (id) return cityById(id).place;
    let best = -1, bestD = FAR_PLACE_M;
    for (const c of CITIES) {
      const p = lngLatToPack(c.center[0], c.center[1]), d = Math.hypot(worldStep(p.x - pt[0]), p.y - pt[1]);
      if (d <= bestD) (bestD = d), (best = c.place);
    }
    return best;
  };
  // A nearby flow may belong to a different city from the one clicked.
  const pair = [placeOf(from), placeOf(to)];
  if (pair[0] < 0 || pair[1] < 0 || pair[0] === pair[1]) return null;
  // T-1902: the two places whole, when the points' own cells and areas give no far end (a city
  // centre where few people live has no longer trips of its own to a far area). T-4753: but first the two points' own
  // 6 km areas, so the answer (its trips, its road km) is the one between these points whichever zone is focused;
  // whole places where an end has no area within FAR_ZONE_M or the pair has no road answer
  const places = async () => {
    const [pa, pb] = pair;
    const [ga, gb] = await Promise.all([askZoneNear(pa, from[0], from[1], FAR_ZONE_M), askZoneNear(pb, to[0], to[1], FAR_ZONE_M)]);
    if (ga === null || gb === null) return undefined;
    const cells = new Uint32Array(0);
    if (ga >= 0 && gb >= 0) {
      const ps = await askMarketTrip("home", cells, pb, gb, { place: pa, gid: ga });
      if (!ps) return undefined;
      if (workedOut(ps)?.some((p) => p && p.roadKm > 0)) return { end: "home" as const, cells, near: { place: pa, gid: ga }, far: { place: pb, gid: gb } };
    }
    return { end: "home" as const, cells, near: { place: pa, gid: -1 }, far: { place: pb, gid: -1 } };
  };
  if (a < 0 && b < 0) return places();
  const end = a >= 0 ? "home" : "work", near = Uint32Array.of(a >= 0 ? a : b), other = a >= 0 ? to : from;
  const ic = await intercitySelection(end, near);
  if (!ic) return undefined;
  const selected = long ? ic.byPurpose?.get(long) : ic;
  if (!selected) return places();
  const flowsOf = end === "home" ? selected.starts : selected.ends;
  const dist = (p: { x: number; y: number }) => Math.hypot(worldStep(p.x - other[0]), p.y - other[1]);
  const theirs = pair[a >= 0 ? 1 : 0];
  const matches = (z: { all: number; place: number }) => z.all > 0 && z.place === theirs;
  const zone = flowsOf.zones.filter(matches).sort((p, q) => dist(p) - dist(q))[0];
  if (zone && dist(zone) <= FAR_ZONE_M) return { end, cells: near, far: { place: theirs, gid: zone.gid } };
  return flowsOf.places.some(matches) ? { end, cells: near, far: { place: theirs, gid: -1 } } : places();
}

function segDist(x: number, y: number, a: [number, number], b: [number, number]): number {
  const step = b[0] - a[0], dx = anchor().round ? eastStep(step) : step, dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / l2)) : 0;
  return Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy);
}

const minutes = minutesText;

/** Pack metres to local units. */
function packLocal(p: [number, number]): [number, number] {
  const [lng, lat] = packToLngLat(p[0], p[1]);
  return toLocal(lng, lat);
}

/** How far (local units) a ride's track may end from its stations' dots and still be taken as
 * theirs; farther, the drawn network is not the one the solve saw, and the ride is drawn straight. */
const TRACK_TOL = 60;

/**
 * Each line's stroke segments (network.ts `lines`), in path order, by line id: what a ride is
 * drawn along. A segment's `stretch` is the stop-to-stop stretch of run 0 it is on.
 */
function strokesByLine(net: NetworkBuffers | null): Map<number, number[]> {
  const by = new Map<number, number[]>();
  if (!net?.lines.stretch) return by;
  const s = net.lines;
  for (let c = 0; c < s.count; c++) {
    const v = by.get(s.colour[c]);
    if (v) v.push(c);
    else by.set(s.colour[c], [c]);
  }
  return by;
}

/**
 * A ride's track between its two stops (T-208): the line's stroke segments over the stretches
 * between stop `k0` and stop `k1` of run 0, joined into one polyline (reversed for run 1, so it
 * runs from where the ride boards), in local units. Null when the drawn network does not have it
 * as the solve saw it (the line not drawn, or the ends not at the stations' dots).
 */
function rideTrack(net: NetworkBuffers | null, segs: number[] | undefined, k0: number, k1: number, a: [number, number] | null, b: [number, number] | null, wrapN = 0): [number, number][] | null {
  if (!net?.lines.stretch || !segs || k0 < 0 || k1 < 0 || k0 === k1) return null;
  const s = net.lines, stretch = s.stretch!;
  const span = (lo: number, hi: number) => {
    const pts: [number, number][] = [];
    for (const c of segs) {
      const k = stretch[c];
      if (k < lo || k >= hi) continue;
      if (!pts.length) pts.push([s.seg[c * 4], s.seg[c * 4 + 1]]);
      pts.push([s.seg[c * 4 + 2], s.seg[c * 4 + 3]]);
    }
    return pts;
  };
  let pts: [number, number][];
  if (wrapN) {
    // T-798: round a circle through its first stop, from the higher stop to the closing one and on
    // from the first; run 1 the same way reversed
    const [from, to] = k0 > k1 ? [k0, k1] : [k1, k0];
    pts = [...span(from, wrapN - 1), ...span(0, to).slice(1)];
    if (k0 < k1) pts.reverse();
  } else {
    pts = span(Math.min(k0, k1), Math.max(k0, k1));
    if (k0 > k1) pts.reverse();
  }
  if (pts.length < 2) return null;
  const near = (p: [number, number], q: [number, number] | null) => !q || Math.hypot(p[0] - q[0], p[1] - q[1]) <= TRACK_TOL;
  return near(pts[0], a) && near(pts[pts.length - 1], b) ? pts : null;
}

/** The shown period's routes as polylines in local units: the main route on top at full strength,
 * the others thinner and faint under it. Rides follow their line's track when the drawn network
 * has it, else run straight between the stations they call at. */
function build(t: Pick<TripPeriod, "routes" | "pairs"> | MarketPeriod, fromPack: [number, number], toPack: [number, number], net: NetworkBuffers | null, ridden: boolean): Drawn {
  const w = world.peek()!;
  const st = stopsById(w), names = stationNames(w);
  const ln = new Map(w.save.lines.map((l) => [l.id, l]));
  // a station's dot on the track (network.ts), else its position
  const dot = new Map<string, [number, number]>();
  if (net) net.stationIds.forEach((id, i) => dot.set(id, [net.stations[i * 3], net.stations[i * 3 + 1]]));
  const pos = (id: string): [number, number] | null => {
    const d = dot.get(id);
    if (d) return d;
    const s = st.get(id);
    return s ? toLocal(s.lng, s.lat) : null;
  };
  const name = (id: string) => names.get(id) ?? tr("tripView.aStation");
  const tipName = (id: string) => escapeHtml(name(id));
  const from = packLocal(fromPack), to = packLocal(toPack);
  const segs = strokesByLine(net);
  const track = (l: TripLeg) => rideTrack(net, segs.get(Number(l.line)), l.k0, l.k1, pos(l.from), pos(l.to), l.wrapN ?? 0);
  const out: Drawn = { parts: [], stops: [] };
  const share = (r: TripRoute) => (ridden ? tr("tripView.share", { share: tNumber(Math.round(100 * r.share)) }) : nobodyRides(false));
  // the main one on top, then the route opened in the inspector (T-870) over it
  const label = routeLabel(names);
  const open = openRoute.peek();
  const isOpen = (r: TripRoute) => open !== null && r !== t.routes[0] && label(r) === open;
  const routes = t.routes.slice(0, ridden ? undefined : 1).reverse().sort((a, b) => Number(isOpen(a)) - Number(isOpen(b)));
  const walk = routes.some((r) => r.legs.some((l) => l.kind === "walk")) ? walksOf(net) : null;
  const labelled = new Set<string>();
  for (const r of routes) {
    const shown = isOpen(r);
    const main = r === t.routes[0] || shown;
    const pair = t.pairs[r.pair];
    const alpha = main ? 1 : 0.35, width = r === t.routes[0] ? 5 : shown ? 4 : 3;
    const legs = r.legs;
    const first = legs[0], last = legs[legs.length - 1];
    const a = first ? pos(first.from) : null, b = last ? pos(last.to) : null;
    // T-866: a market trip's ends are areas, reached on foot or by car, with felt minutes only
    const area = pair && !Number.isFinite(pair.accessM);
    // T-865: an averaged trip's pair walks from its own cells
    const start = pair?.from ? packLocal(pair.from) : from, end = pair?.to ? packLocal(pair.to) : to;
    if (a && pair) out.parts.push({ pts: [start, a], colour: NET_INK, width: main ? 2.5 : 1.5, dash: true, alpha, tip: area
      ? [tr("tripView.to", { name: tipName(first.from) }), tr("tripView.accessArea", { time: minutes(pair.accessPerceived) })]
      : [tr("tripView.access", { drive: !!pair.accessRide, distance: distance(pair.accessM), name: tipName(first.from), time: minutes(pair.accessMin) }), tr(pair.accessRide ? "tripView.straightHomes" : "tripView.straightHome")] });
    for (const l of legs) out.parts.push(legPart(l, main, alpha, width, ln, pos, tipName, share(r), track, walk));
    if (b && pair) out.parts.push({ pts: [b, end], colour: NET_INK, width: main ? 2.5 : 1.5, dash: true, alpha, tip: area
      ? [tr("tripView.from", { name: tipName(last.to) }), tr("tripView.egressArea", { time: minutes(pair.egressPerceived) })]
      : [tr("tripView.egress", { distance: distance(pair.egressM), name: tipName(last.to), time: minutes(pair.egressMin) }), tr("tripView.straightPlace")] });
    if (main) {
      for (const l of legs) {
        if (l.kind !== "ride") continue;
        l.stations.forEach((id, k) => {
          const p = pos(id);
          const ends = k === 0 || k === l.stations.length - 1;
          const line = ln.get(l.line)?.name ?? tr("tripView.theLine");
          // T-1902: the main route's boardings, changes and last stop named on the map, as in the inspector's rows
          const label = ends && r === t.routes[0] && !labelled.has(name(id)) ? name(id) : undefined;
          if (label) labelled.add(label);
          if (p) out.stops.push({ at: p, big: ends, tip: [tipName(id), k === 0 ? tr("tripView.board", { line: escapeHtml(line) }) : k === l.stations.length - 1 ? tr("tripView.leave", { line: escapeHtml(line) }) : tr("tripView.stopsHere", { line: escapeHtml(line) })], label });
        });
      }
    }
  }
  return out;
}

function legPart(l: TripLeg, main: boolean, alpha: number, width: number, ln: Map<string, { name: string; colour: string }>, pos: (id: string) => [number, number] | null, name: (id: string) => string, share: string, track: (l: TripLeg) => [number, number][] | null, walk: ((from: string, to: string) => [number, number][] | null) | null) {
  if (l.kind === "walk") {
    const a = pos(l.from), b = pos(l.to), via = walk?.(l.from, l.to);
    // Stored walks end at platform middles while rides end at station dots (which differ at dead ends); replace the ends so the line neither gaps nor doubles back past the passage.
    const pts: [number, number][] = via && via.length >= 2
      ? [a ?? via[0], ...via.slice(1, -1), b ?? via[via.length - 1]]
      : [a, b].filter((p): p is [number, number] => !!p);
    return { pts, colour: NET_INK, width: main ? 2.5 : 1.5, dash: true, alpha, tip: [tr("tripView.walk", { from: name(l.from), to: name(l.to), time: minutes(l.min) }), share] };
  }
  const line = ln.get(l.line);
  const pts = track(l) ?? l.stations.map(pos).filter((p): p is [number, number] => !!p);
  const crowd = l.perceived - l.min;
  return {
    pts, colour: line?.colour ?? NET_INK, width, dash: false, alpha,
    tip: [
      tr("tripView.ride", { line: escapeHtml(line?.name ?? tr("tripView.aLine")), from: name(l.from), to: name(l.to) }),
      tr("tripView.rideDetail", { stops: l.stops, time: minutes(l.min), vehicle: lineVehicle(l.line), wait: minutes(l.waitMin), crowded: crowd >= 0.5, perceived: minutes(l.perceived) }),
      share,
    ],
  };
}
