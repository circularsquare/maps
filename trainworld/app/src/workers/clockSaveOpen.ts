// Save encoding, memory-pressure retries, slot thumbnails, save opening, new game, and
// import/export whole-game handlers extracted from workers/clock.worker.ts (T-5109).
import { knownPurchases } from "../game/shop";
import { TrackApi } from "../wasm/track/sim";
import { anchor, anchorGrid, EARTH_C, makeAnchor, netAnchor, setAnchor, toLocal, westEdge } from "../map/geo";
import { CITIES, cityWithin, isCity, WORLD_ID } from "../game/cities";
import { MERC_FRAME_KIND } from "../game/frame";
import { activeBuilds, inactiveAt, inactiveCities, isActive } from "../game/inactiveCities";
import { hexOf } from "../game/palette";
import { loanFromSave, loanToSave } from "../game/loan";
import { shapesFrom } from "../game/lineShape";
import { SHADES } from "../game/shadeTable";
import { shiftAt } from "../game/localTime";
import { canvasReadsTrue } from "../map/canvasRead";
import { saveNetKey } from "./demandCache";
import { LEGACY_SAVE_CITY as city, FLEET_FIELDS, cleanLineage, currentZones, decodeSave, encodeSave, savedBorders, encodeSaveParts, isThisWorld, isRetiredTrackFormat, isOldTrackModel, newGameId, SAVE_NEWER, isMercTrack, SAVE_FORMAT, START_CASH, NEW_LINE_CARS, START_CLOCK, listSlots, NO_CITIES, newGameName, WHOLE_PANEL, type NewGameSpec, type SlotSummary, type SaveHeader, cleanDrawings, cleanNewHeadways } from "./saveFile";
import type { ToClock } from "./protocol";
import { isMemoryFailure } from "../game/loadText";
import { intoNewSlot, newClipBox, NO_MEMORY_TO_SAVE, saves } from "./slots";
import { countedSymbols, savedLineRecords } from "./clockEdits";
import { goneLineFares, loadFares, startFares, tidyStationFares } from "./clockFares";
import { settleOwedNow } from "./clockFollowUp";
import { forgetTrackGround, openNetwork } from "./clockGround";
import { openInactive, putInactive } from "./clockInactive";
import { drawnEdge, drawnLine, game, mainState, restart } from "./clockMain";
import { gameNow, lineDays, loadLineDays, rounded, savedLineDays, settle, todayState, unsettleAfter } from "./clockMoney";
import { clearLedgers, ledgerDays, ledgerHours, loadLedgers, savedRegions } from "./ledgerStore";
import { afterRebuild, isPanic, kept, savedLines, MODEL_RESTORED, openFailReason, panicNow, panicState, panicWhy, recover, SAVE_PANIC } from "./clockPanic";
import { ranInV04 } from "./ranInV04";
import { copyOf, cs, dayPinned, dayShift, heldCharges, ledgerDay, lineage, mode, packLngLat, putLineage, send, setMode, setStartZone, startZone, withModded } from "./clockState";
import { EDGE_INFO_STRIDE, LINE_COL, LINE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE } from "./infoRows";
import { runningRelease } from "../game/release";
import { LEGACY_04_LEVEL } from "./cloud";

/** `m`: the network and counts kept after the last edit, for a model that has stopped (a download still works) */
function header(m: typeof kept = null): SaveHeader {
  const a = cs.api!;
  const counts = m?.fleets ?? a.fleets();
  const { lineIds, running } = m ?? savedLines(a);
  const fleets: Partial<SaveHeader> = {}, inactive = savedInactive();
  FLEET_FIELDS.forEach((key, i) => { if (counts[i]) fleets[key] = counts[i]; });
  return {
    ...(cs.drawings.length ? { drawings: cs.drawings } : {}),
    game: "anitabuilder", format: SAVE_FORMAT, level: TrackApi.save_level(), release: runningRelease(), city, region: WORLD_ID, cities: CITIES.map(c => c.id), clock: cs.clk.t,cash: m?.cash ?? a.cash(), ...loanToSave(cs.loan), ...fleets, ledger: ledgerDays().map(rounded), hours: ledgerHours().map(rounded), regions: savedRegions(rounded), stars: Object.fromEntries(cs.stars), goals: Object.fromEntries(cs.goals), running, ...savedLineRecords(lineIds, cs.fares, lineDays.size ? savedLineDays(true) : undefined, cs.lineNotes, m ? null : a), ...(cs.diagramCities.length ? { schematic: [...cs.diagramCities] } : {}), mode, start: startZone, ...(dayPinned ? { dayShift } : {}), opened: cs.opened && [...cs.opened], ...(cs.demandFine ? { demandFine: cs.demandFine } : {}), ...(cs.demandBuilt?.length ? { demandBuilt: cs.demandBuilt } : {}), ...(cs.demandCosts && Object.keys(cs.demandCosts).length ? { demandCosts: cs.demandCosts } : {}), newCars: cs.newLineCars, ...(Object.keys(cs.newLineHeadway).length ? { newHeadway: cs.newLineHeadway } : {}), ...(cs.newLineWeekendShare !== null ? { newWeekendShare: cs.newLineWeekendShare } : {}), ...(cs.guide ? { guide: cs.guide } : {}), ...(cs.achievements ? { achievements: Object.fromEntries(cs.achievements) } : {}), ...(cs.bought.size ? { bought: [...cs.bought] } : {}), ...(cs.home ? { home: cs.home } : {}), ...(copyOf ? { copy: copyOf } : {}), ...(lineage ? { lineage } : {}), ...(cs.modded ? { modded: cs.modded } : {}), ...(mode === "sandbox" && Object.keys(cs.borders).length ? { borders: { ...cs.borders } } : {}), ...(inactive.length ? { inactive } : {}), ...(cs.legacyAsked ? { legacyAsked: true as const } : {}), ...(cs.typesAsked ? { typesAsked: true as const } : {}) };
}
/** The inactive cities a save made now opens with. */
const savedInactive = () => saves.nextInactive?.ids ?? inactiveCities();

/** The game as file bytes. The network and header are taken at once, before anything awaits. */
export async function saveBytes(): Promise<Uint8Array> {
  await afterRebuild(); // an autosave's retry for want of memory can come while a recovery is half made (T-4764)
  settle();
  settleOwedNow();
  const h = header(), track = cs.api!.save();
  // (with other inactive cities picked, the trips on screen aren't those of the network this save opens with)
  if (!saves.nextInactive) void sendNetKey(track, h, true);
  return encodeSave(h, track);
}

/** T-5453: the `saveNetKey` last sent, so a save of an unchanged network sends none */
let netKeySent = "";
/** T-1539: the key a load of these save inputs looks its kept trips up by; T-5453: `saved`, of the game just written, so
 * the kept trips of its network are found ahead of it at the next load after an edit too */
async function sendNetKey(track: Uint8Array, h: SaveHeader, saved: boolean): Promise<void> {
  try {
    const key = await saveNetKey(track, { ...h, borders: savedBorders(h.borders) });
    if (saved && key === netKeySent) return;
    netKeySent = key;
    send(saved ? { kind: "netAhead", key, saved } : { kind: "netAhead", key });
  } catch { /* the lookup ahead is only a shortcut */ }
}

/** T-3869: the same in parts of at most 64 KB, never joined (a download) */
export function saveParts(): Uint8Array[] {
  if (panicState.modelDown) {
    if (!kept) throw new Error("no network was kept");
    return encodeSaveParts(header(kept), kept.net);
  }
  settle();
  settleOwedNow();
  return encodeSaveParts(header(), cs.api!.save());
}

// T-3869: a save that finds no memory. A browser short of memory refuses new buffers while the rest of the game runs
// on, so making the save and writing it are tried again: after a moment (other threads' garbage collected), then just
// after the page has replaced its demand workers, which gives back most of a big game's memory until the
// replacements have reopened what they held.
/** a failure for want of memory, not a panic (which the model's recovery handles) */
export function outOfRoom(err: unknown): boolean { return !isPanic(err) && isMemoryFailure(String((err as Error | null)?.message ?? err)); }
/** the page answered "room": its demand workers were replaced (checks' refused buffers are given while it holds) */
let roomMade = false;
export function isRoomMade(): boolean { return roomMade; }
/** the saves waiting on the replaced workers, and the page's answer they wait for */
let roomUsers = 0;
let roomAsked: Promise<void> | null = null;
let roomAnswered: (() => void) | null = null;
/** when the demand workers were last replaced for a save (wall ms): an autosave has them replaced at most once in
 * ROOM_GAP_MS, so a game always short of memory is not solved again at every autosave */
let roomAt = -Infinity;
const ROOM_GAP_MS = 10 * 60_000;
/** the wait before the second try, ms */
const ROOM_WAIT_MS = 1000;
/** the waits before each try after the workers were replaced, ms (an old worker's memory goes back as its thread
 * ends; the replacements take it again as they reopen) */
const ROOM_TRIES_MS = [250, 500, 1000, 2000];
const pause = (ms: number) => new Promise<void>((go) => setTimeout(go, ms));
/** `make` run, and tried again as above while it fails for want of memory; `always`: a save the player asked for (or
 * a download), which has the workers replaced however recently they were. Throws the last failure. */
export async function roomFor<T>(make: () => Promise<T>, always: boolean): Promise<T> {
  let last: unknown;
  const attempt = async (): Promise<{ v: T } | null> => {
    try { return { v: await make() }; } catch (err) { if (!outOfRoom(err)) throw err; last = err; return null; }
  };
  let got = await attempt();
  if (got) return got.v;
  await pause(ROOM_WAIT_MS);
  if ((got = await attempt())) return got.v;
  if (!always && Date.now() - roomAt < ROOM_GAP_MS) throw last;
  roomAt = Date.now();
  if (roomUsers++ === 0) {
    console.warn("T-3869: a save found no memory; the demand workers are replaced:", String(last)); // i18n-ignore
    roomAsked = new Promise<void>((go) => { roomAnswered = go; setTimeout(go, 15_000); });
    send({ kind: "room" });
  }
  try {
    await roomAsked;
    for (const ms of ROOM_TRIES_MS) {
      await pause(ms);
      if ((got = await attempt())) return got.v;
    }
    throw last;
  } finally {
    if (--roomUsers === 0) {
      roomMade = false;
      roomAsked = roomAnswered = null;
    }
  }
}
export function roomIsMade() {
  roomMade = true;
  roomAnswered?.();
}

// T-251: drawn at twice the size the saves list shows it (240 x 160, T-894), for sharp lines on high-density screens
const THUMB_W = 480, THUMB_H = 320;
/** T-894: one panel per city, the most stations first, at most four; fractions of the picture */
const THUMB_LAYOUTS: [number, number, number, number][][] = [
  [[0, 0, 1, 1]],
  [[0, 0, 0.5, 1], [0.5, 0, 0.5, 1]],
  [[0, 0, 0.6, 1], [0.6, 0, 0.4, 0.5], [0.6, 0.5, 0.4, 0.5]],
  [[0, 0, 0.5, 0.5], [0.5, 0, 0.5, 0.5], [0, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]],
];
/** canvas px: between panels; a panel's margin, with room at the top for the HTML name over it */
const THUMB_GAP = 4, THUMB_PAD = 14, THUMB_TOP = 34;
/** the theme the page is in (main.ts sends it): a thumbnail is drawn on that theme's land (T-543) */
let thumbShade: "light" | "dark" = "light";
export function setThumbShade(shade: "light" | "dark") { thumbShade = shade; }
/** T-3869: the game's last card, for a save whose card found no memory */
let lastSummary: { game: number; summary: SlotSummary } | null = null;
/** T-241: the saves list's picture of the network and its figures. Read at once, before anything
 * awaits (call it straight after saveBytes); a failure leaves the picture out, never the save. T-3869: a card that
 * finds no memory is the game's last one. */
export async function slotSummary(): Promise<SlotSummary> {
  const g = game, inactive = savedInactive();
  try {
    lastSummary = { game: g, summary: await drawSummary() };
  } catch (err) {
    if (!outOfRoom(err) || lastSummary?.game !== g) throw err;
  }
  // (never part of the card kept: it is this save's list, which the next may not have)
  return { ...lastSummary.summary, ...(inactive.length ? { inactive } : {}) };
}
async function drawSummary(): Promise<SlotSummary> {
  // a save never waits long on them: without them a station takes the nearest centre's name
  await Promise.race([cs.outlinesRead, new Promise((go) => setTimeout(go, 3000))]);
  await afterRebuild();
  const a = cs.api!;
  // A network cut elsewhere than at 180 (docs/world.md "The seam") is drawn whole, held from there eastward. Nothing waits
  // before `anchorBack`.
  const drawAnchor = anchor(), { lng: lng0, lat: lat0, cut } = drawAnchor;
  let moved = cut !== -180;
  if (moved) setAnchor(makeAnchor(lng0 < cut ? lng0 + 360 : lng0, lat0, drawAnchor.version, false, cut));
  const anchorBack = () => { if (moved) setAnchor(drawAnchor); moved = false; };
  const ni = a.nodes_info();
  const byCity = new Map<string, number>();
  const stationXY: { city: string | null; x: number; y: number }[] = [], cityAt = new Map<string, number>();
  let over = false;
  for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) {
    if (ni[i + NODE_COL.platform] <= 0) continue;
    const [lng, lat] = packLngLat(ni[i + NODE_COL.x], ni[i + NODE_COL.y]);
    const c = cityWithin(lng, lat); // T-318: a station over dead space is in no city
    if (c) byCity.set(c, (byCity.get(c) ?? 0) + 1);
    const [x, y] = toLocal(lng, lat);
    // over 180 from the first of its city, on that one's side
    const first = c === null ? undefined : cityAt.get(c);
    if (c !== null && first === undefined) cityAt.set(c, x);
    const by = first === undefined ? 0 : EARTH_C * Math.round((first - x) / EARTH_C);
    if (by) over = true;
    stationXY.push({ city: c, x: x + by, y });
  }
  const stations = stationXY.length;
  const cities = [...byCity].sort((x, y) => y[1] - x[1]).map(([c]) => c);
  const li = a.lines_info();
  const hops = lineage?.hops, parent = hops?.at(-1), orig = hops && hops.length > 1 ? hops[0] : undefined;
  const summary: SlotSummary = {
    cities, lines: li.length / LINE_INFO_STRIDE, stations, cash: a.cash(), mode, release: runningRelease(),
    ...(copyOf ? {
      copy: true,
      ...(parent?.by ? { copyBy: parent.by } : {}),
      ...(parent?.title ? { copyTitle: parent.title } : {}),
      ...(orig?.by && orig.share !== parent?.share ? { origBy: orig.by } : {}),
    } : {}),
  };
  try {
    // T-3705: a browser that makes up a canvas's pixels gets no picture rather than a made-up one
    if (typeof OffscreenCanvas === "undefined" || !canvasReadsTrue()) return anchorBack(), summary;
    // track (grey) and each line's route (its colour), in local units: what the renderer draws
    const track: ArrayLike<number>[] = [];
    const ei = a.edges_info();
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
      const id = ei[i];
      const d = drawnEdge(a, id);
      const xy = new Float32Array((d.length / 3) * 2);
      for (let k = 0, j = 0; k < d.length; k += 3, j += 2) { xy[j] = d[k]; xy[j + 1] = d[k + 1]; }
      track.push(xy);
    }
    const routes: { colour: string; xy: ArrayLike<number> }[] = [];
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
      if (li[i + LINE_COL.ok] !== 1) continue;
      const id = li[i];
      const d = drawnLine(a, id);
      routes.push({ colour: hexOf(li[i + LINE_COL.colour]), xy: d });
    }
    type Box = [number, number, number, number];
    const boxOf = (pts: Iterable<[number, number]>): Box => {
      const b: Box = [Infinity, Infinity, -Infinity, -Infinity];
      for (const [x, y] of pts) { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); }
      return b;
    };
    function* points(xy: ArrayLike<number>): Generator<[number, number]> { for (let k = 0; k < xy.length; k += 2) yield [xy[k], xy[k + 1]]; }
    const drawn = [...track.map((xy) => ({ xy, colour: "" })), ...routes].map((p) => ({ ...p, box: boxOf(points(p.xy)) })).filter((p) => p.box[2] >= p.box[0]);
    // with a ferry that runs on over 180, or a city on both sides of it, each piece is held on the side of the world nearest the rest
    const west = westEdge();
    over ||= drawn.some((p) => p.box[0] < west - 1 || p.box[2] > west + EARTH_C + 1);
    anchorBack();
    const middle = (b: Box) => (b[0] + b[2]) / 2;
    const east = (b: Box, to: Box) => (over ? EARTH_C * Math.round((middle(to) - middle(b)) / EARTH_C) : 0);
    const all = drawn.slice(1).reduce<Box>((b, { box }) => {
      const by = east(box, b);
      return [Math.min(b[0], box[0] + by), Math.min(b[1], box[1]), Math.max(b[2], box[2] + by), Math.max(b[3], box[3])];
    }, drawn[0]?.box ?? boxOf([]));
    if (!(all[2] >= all[0])) return summary;
    // T-894: the biggest cities by stations, each framed on its own stations; a city with under 8%
    // of the biggest's stations is a fringe of its network, not a panel. A network with no station
    // in a city is one panel over all of it, unnamed. T-2394: with more than 3 cities to show, the
    // last panel is everything built, named, in place of the fourth city.
    const most = cities.length ? byCity.get(cities[0])! : 0;
    const big = cities.filter((c) => byCity.get(c)! >= 0.08 * most);
    const whole = big.length > 3;
    const shown = big.slice(0, THUMB_LAYOUTS.length - (whole ? 1 : 0));
    const frames = shown.length
      ? shown.map((c) => ({ city: c, stations: byCity.get(c)!, box: boxOf(stationXY.filter((p) => p.city === c).map((p) => [p.x, p.y] as [number, number])) }))
      : [{ city: "", stations, box: all }];
    if (whole) frames.push({ city: WHOLE_PANEL, stations, box: all });
    const layout = THUMB_LAYOUTS[frames.length - 1];
    const sh = SHADES[thumbShade];
    const canvas = new OffscreenCanvas(THUMB_W, THUMB_H);
    const ctx = canvas.getContext("2d")!;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.fillStyle = sh.casing;
    ctx.fillRect(0, 0, THUMB_W, THUMB_H);
    summary.shade = thumbShade;
    summary.panels = [];
    frames.forEach((f, n) => {
      const [fx, fy, fw, fh] = layout[n];
      // panel in canvas px, the gap split between neighbours
      const px0 = fx * THUMB_W + (fx > 0 ? THUMB_GAP / 2 : 0), py0 = fy * THUMB_H + (fy > 0 ? THUMB_GAP / 2 : 0);
      const px1 = (fx + fw) * THUMB_W - (fx + fw < 1 ? THUMB_GAP / 2 : 0), py1 = (fy + fh) * THUMB_H - (fy + fh < 1 ? THUMB_GAP / 2 : 0);
      const pw = px1 - px0, ph = py1 - py0;
      summary.panels!.push({ city: f.city, stations: f.stations, x: px0 / THUMB_W, y: py0 / THUMB_H, w: pw / THUMB_W, h: ph / THUMB_H });
      // the frame: the city's stations inside the margins, at least 3 km across so a short stretch is not blown up
      const top = f.city ? THUMB_TOP : THUMB_PAD;
      const iw = pw - 2 * THUMB_PAD, ih = ph - top - THUMB_PAD;
      const [x0, y0, x1, y1] = f.box;
      const s = iw / Math.max(x1 - x0, (y1 - y0) * iw / ih, 3000);
      const ox = px0 + THUMB_PAD + iw / 2 - ((x0 + x1) / 2) * s, oy = py0 + top + ih / 2 - ((y0 + y1) / 2) * s;
      // what lies inside the panel, in local units
      const v: Box = [(px0 - ox) / s, (py0 - oy) / s, (px1 - ox) / s, (py1 - oy) / s];
      const inside = (b: Box) => b[2] >= v[0] && b[0] <= v[2] && b[3] >= v[1] && b[1] <= v[3];
      ctx.save();
      ctx.beginPath();
      ctx.rect(px0, py0, pw, ph);
      ctx.clip();
      ctx.fillStyle = sh.land;
      ctx.fillRect(px0, py0, pw, ph);
      const k = Math.max(0.8, Math.sqrt((pw * ph) / (THUMB_W * THUMB_H)));
      for (const p of drawn) {
        const by = east(p.box, f.box);
        if (!inside([p.box[0] + by, p.box[1], p.box[2] + by, p.box[3]])) continue;
        ctx.strokeStyle = p.colour || sh.thumbTrack;
        ctx.lineWidth = (p.colour ? 6 : 3) * k;
        ctx.beginPath();
        let lx = NaN, ly = NaN;
        for (let j = 0; j < p.xy.length; j += 2) {
          const qx = ox + (p.xy[j] + by) * s, qy = oy + p.xy[j + 1] * s;
          if (j > 0 && j < p.xy.length - 2 && Math.hypot(qx - lx, qy - ly) < 0.8) continue;
          if (j === 0) ctx.moveTo(qx, qy); else ctx.lineTo(qx, qy);
          lx = qx; ly = qy;
        }
        ctx.stroke();
      }
      ctx.restore();
    });
    const png = new Uint8Array(await (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer());
    let bin = "";
    for (let k = 0; k < png.length; k += 0x8000) bin += String.fromCharCode(...png.subarray(k, k + 0x8000));
    summary.thumb = "data:image/png;base64," + btoa(bin);
  } catch { anchorBack(); /* no picture */ }
  return summary;
}

/** Replace the game with a save's. Throws a player-readable reason, changing nothing. A save whose
 * track is not in the world frame is converted once, through longitude and latitude, and loaded in
 * it (T-308); the return value says so, and the caller then writes the slot again in the new
 * format. Money, fares and the ledger load as saved, but for anything settled after the clock
 * (`unsettleAfter`). With `fresh`, the save is a real network a new game starts from (T-731): only
 * its network and fleet are kept, the rest is a new game's (fares too, T-1906). */
export async function loadGame(bytes: Uint8Array, from: "autosave" | "file" | "new", fresh?: NewGameSpec): Promise<boolean> {
  panicState.lastEdit = "";
  newClipBox(); // T-1447: pastes into the game before, never saved, stay waiting for it
  cs.midLoad = true;
  const inactive = inactiveCities();
  try {
    return await openSave(bytes, from, fresh);
  } catch (err) {
    putInactive(inactive);
    throw err;
  } finally {
    cs.midLoad = false;
  }
}
/** `xy` (x, y pairs, world metres) without the stations in inactive cities, whose riders are no one's to load, and
 * `stops` (`TrackApi.save_line_stops`) as each line's places in it, where two or more are left */
function activeStations(xy: Float64Array, stops: Uint32Array): { xy: Float64Array; lines: number[][] } {
  const out: number[] = [], place: number[] = [], all = !inactiveCities().length;
  for (let k = 0; k + 1 < xy.length; k += 2) {
    const on = all || !inactiveAt(...packLngLat(xy[k], xy[k + 1]));
    place.push(on ? out.length / 2 : -1);
    if (on) out.push(xy[k], xy[k + 1]);
  }
  const lines: number[][] = [];
  for (let k = 0; k < stops.length; k += 1 + stops[k]) lines.push(Array.from(stops.subarray(k + 1, k + 1 + stops[k]), (i) => place[i]).filter((i) => i >= 0));
  return { xy: Float64Array.from(out), lines: lines.filter((l) => l.length > 1) };
}
function busiestAnchorCell(st: Float64Array): [number, number] | null {
  const f = cs.frame;
  const counts = new Map<string, { n: number; lng: number; lat: number }>();
  let best: { n: number; lng: number; lat: number } | null = null;
  for (let k = 3; k + 1 < st.length; k += 2) {
    const [lng, lat] = f.toLonLat(st[k], st[k + 1]);
    const cell = anchorGrid(lng, lat);
    if (!cell) continue;
    const key = `${cell[0]},${cell[1]}`;
    let entry = counts.get(key);
    if (!entry) counts.set(key, (entry = { n: 0, lng: cell[0], lat: cell[1] }));
    if (++entry.n > (best?.n ?? 0)) best = entry;
  }
  return best ? [best.lng, best.lat] : null;
}

async function openSave(bytes: Uint8Array, from: "autosave" | "file" | "new", fresh?: NewGameSpec): Promise<boolean> {
  todayState.todayGen++;
  todayState.todayLast = null;
  cs.rowsSent = ""; // a load's service starts with no line calendars (`TrackApi.set_line_rows`)
  send({ kind: "loadStep", step: "decoding the save" }); // i18n-ignore (T-4072)
  const decoded = await decodeSave(bytes);
  const { track } = decoded;
  const h: SaveHeader = currentZones(fresh
    ? { ...decoded.header, clock: startClock(fresh), cash: START_CASH, loan: undefined, loanPay: undefined, loanDays: undefined, ledger: [], hours: [], regions: undefined, lineDays: undefined, stars: undefined, goals: undefined, notes: undefined, newCars: undefined, newHeadway: undefined, newWeekendShare: undefined, guide: undefined, achievements: undefined, bought: undefined, home: undefined, copy: undefined, lineage: undefined, borders: undefined, inactive: undefined, legacyAsked: undefined, typesAsked: true as const, ...newGameHeader(fresh) }
    : decoded.header);
  if (!isThisWorld(h)) throw new Error("This save is for another world.");
  if (isRetiredTrackFormat(track)) throw new Error("This save is from an older version of the game and no longer opens.");
  // T-4014: a newer build's blocks or flag bits (`decodeSave` has refused its level, header and magic already); before
  // any conversion or write, which would keep only what this build read
  if (TrackApi.save_unread(track) > 0) throw new Error(SAVE_NEWER);
  // T-3953: a network in the model from before the track rework loads converted, so its slot is written again as TWT7
  let net = track, converted = isOldTrackModel(track) && !fresh;
  if (!isMercTrack(track)) {
    const c = TrackApi.convert_save_frame(track, MERC_FRAME_KIND);
    // an unreadable network converts to nothing: let the load below say so
    if (c.length) { net = c; converted = true; }
  }
  await openInactive(h.inactive); // before the page or the network's lines read a station
  // T-889: the demand pool opens the zones the built stations reach while the network is worked out
  const st = TrackApi.save_stations(net);
  cs.demandFine = h.demandFine;
  cs.demandBuilt = h.demandBuilt;
  cs.demandCosts = h.demandCosts;
  if (st.length > 3) {
    // Start the first network on the busiest station cell so the first deep zoom avoids a full re-anchor.
    const at = busiestAnchorCell(st);
    const cur = anchor();
    if (at && (at[0] !== cur.lng || at[1] !== cur.lat)) (cs.anchorAhead = 0), setAnchor(netAnchor(at[0], at[1], cur.version + 1));
    send({ kind: "stationsAhead", ...activeStations(st.slice(3), TrackApi.save_line_stops(net)), fine: cs.demandFine?.filter(isActive) ?? null, built: cs.demandBuilt ? activeBuilds(cs.demandBuilt) : null, home: h.home, costs: cs.demandCosts ?? null });
  }
  // T-1539: the demand result kept for this save's network can show while the network is worked out
  // (China's 17-42 s); awaited here, since the load below holds the worker
  if (st.length > 3) {
    send({ kind: "loadStep", step: "kept trips' key" }); // i18n-ignore
    await sendNetKey(net, h, false);
  }
  if (import.meta.env.DEV && panicState.panicOnLoad) { panicState.panicOnLoad = false; panicNow(); }
  // The network bytes determine which repairs apply, even when a new game resets the clock and finances.
  await openNetwork(net, decoded.header.level ?? 0);
  const a = cs.api!;
  a.set_fleets(Uint32Array.from(FLEET_FIELDS, key => h[key] ?? 0));
  cs.fares = fresh ? startFares(fresh) : loadFares(h.fares);
  goneLineFares.clear();
  tidyStationFares(a);
  setStartZone(h.start, h.dayShift); // before the ledgers, whose days follow its local time
  loadLedgers(h, ledgerDay(h.clock));
  heldCharges.clear();
  loadLineDays(h.lineDays, ledgerDay(h.clock));
  cs.stars = new Map(Object.entries(h.stars ?? {}));
  cs.goals = new Map(Object.entries(h.goals ?? {}));
  cs.bought = knownPurchases(h.bought);
  cs.achievements = h.achievements ? new Map(Object.entries(h.achievements)) : null;
  cs.lineNotes = new Map(Object.entries(h.notes ?? {}));
  cs.lineShapes = shapesFrom(h.shapes);
  cs.madeSymbols = countedSymbols(a, Object.entries(h.madeSymbols ?? {}));
  cs.hiddenLines = new Set(Array.isArray(h.hidden) ? h.hidden.filter((x) => typeof x === "string") : []);
  cs.drawings = fresh ? [] : cleanDrawings(h.drawings);
  cs.diagramCities = Array.isArray(h.schematic) ? h.schematic.filter((x) => typeof x === "string" && (x === NO_CITIES || isCity(x))) : [];
  cs.diagramInside = { stations: new Set(), stops: new Set() };
  cs.newLineCars = h.newCars ?? NEW_LINE_CARS;
  cs.newLineWeekendShare = typeof h.newWeekendShare === "number" && Number.isFinite(h.newWeekendShare) ? h.newWeekendShare : null;
  cs.newLineHeadway = cleanNewHeadways(h.newHeadway);
  cs.guide = h.guide;
  cs.home = h.home;
  cs.legacyAsked = h.legacyAsked === true;
  cs.typesAsked = h.typesAsked === true;
  putLineage(fresh ? { origin: newGameId(), ...(fresh.start ? { real: fresh.start } : {}) } : cleanLineage(h.lineage, h.copy), fresh ? undefined : typeof h.copy === "string" && h.copy ? h.copy : undefined);
  cs.modded = withModded(h.modded);
  cs.borders = h.mode === "sandbox" ? savedBorders(h.borders) : {};
  cs.lineShares = new Map(); // the last game's, whose countries would price this one's lines and upkeep
  cs.upkeepFactor = 1;
  a.set_cash(h.cash + unsettleAfter(h.clock));
  setMode(h.mode === "sandbox" ? "sandbox" : "normal");
  // paid only in the player's own game as they left it: a game from a real start, or one only looked at, pays nothing
  a.buy_missing(mode !== "sandbox" && !fresh && saves.loadingInto !== "");
  cs.loan = mode ==="sandbox" ? null : loanFromSave(h);
  cs.opened = h.opened;
  mainState.convertedOnLoad = converted;
  const legacy = !fresh && (decoded.header.level ?? 0) <= LEGACY_04_LEVEL;
  const ran = fresh ? undefined : h.running ?? (legacy ? ranInV04(a.lines_info(), lineDays) : []);
  restart(h.clock, from, legacy ? "v0.4" : undefined, ran);
  return converted;
}

/** A new game's clock (T-728): the first time from day 1 07:00 on the game clock at which it is
 * 07:00 in the start city, so every start opens on its own morning peak (Tokyo: Tue 2 07:00 there). */
export function startClock(spec?: NewGameSpec): number {
  const c = spec?.start ? CITIES.find((x) => x.id === spec.start) : undefined;
  const ahead = c ? shiftAt(c.center[0], c.center[1]) : 0;
  return START_CLOCK + (((-ahead % 86400) + 86400) % 86400);
}

/** A new game's mode, start and opened zones (T-728). */
function newGameHeader(spec?: NewGameSpec): Pick<SaveHeader, "mode" | "start" | "opened" | "demandFine" | "demandBuilt" | "demandCosts"> {
  return { mode: spec?.mode ?? "normal", start: spec?.start, opened: spec?.start ? [spec.start] : [], demandFine: undefined, demandBuilt: undefined, demandCosts: undefined };
}

export function setNewGame(spec?: NewGameSpec) {
  const g = newGameHeader(spec);
  setMode(g.mode!);
  setStartZone(g.start);
  cs.opened = g.opened;
  cs.demandFine = undefined;
  cs.demandBuilt = undefined;
  cs.demandCosts = undefined;
  cs.guide = cs.guideWanted && !saves.testPage ? { done: 0, ...(g.start ? {} : { zoom: true as const }) } : undefined;
  cs.home = undefined;
  cs.legacyAsked = false;
  cs.typesAsked = true;
  putLineage({ origin: newGameId(), ...(spec?.real && spec.start ? { real: spec.start } : {}) });
  cs.modded = withModded(undefined);
  cs.borders = {};
  cs.fares = startFares(spec);
  goneLineFares.clear();
}

/** A new game: empty, or from `spec.real`'s network (T-731). */
export async function newGame(spec?: NewGameSpec) {
  if (spec?.real) {
    await loadGame(new Uint8Array(spec.real), "new", spec);
    return;
  }
  panicState.lastEdit = "";
  putInactive([]);
  setNewGame(spec);
  cs.loan = null;
  const a = cs.api!;
  a.load(cs.emptyTrack!);
  forgetTrackGround();
  a.set_right_hand(spec?.rightHand ?? true);
  a.set_cash(START_CASH);
  a.set_fleets(new Uint32Array(0));
  clearLedgers();
  heldCharges.clear();
  loadLineDays(undefined, 0);
  cs.stars = new Map();
  cs.goals = new Map();
  cs.bought.clear();
  cs.achievements = new Map();
  cs.lineNotes = new Map();
  cs.lineShapes = new Map();
  cs.madeSymbols = new Map();
  cs.hiddenLines = new Set();
  cs.drawings = [];
  cs.diagramCities = [];
  cs.diagramInside = { stations: new Set(), stops: new Set() };
  cs.newLineCars = NEW_LINE_CARS;
  cs.newLineHeadway = {};
  cs.newLineWeekendShare = null;
  restart(startClock(spec), "new");
}

/** Messages that replace or copy the whole game. */
export async function whole(msg: Extract<ToClock, { kind: "import" | "export" | "newGame" }>) {
  if (msg.kind === "export") {
    const day = Math.floor(gameNow() / 86400), share = msg.share ? { share: true as const } : {};
    try {
      if (msg.share) {
        const bytes = await roomFor(saveBytes, true);
        send({ kind: "exported", bytes, day, ...share }, [bytes.buffer]);
      } else {
        // T-3869: a download is made in parts the page puts in the file one by one, so it needs no buffer the size
        // of the file, nor the slot's write: a game that cannot be saved for memory can still be downloaded
        const parts = await roomFor(async () => saveParts(), true);
        send({ kind: "exported", parts, day }, [...new Set(parts.map((p) => p.buffer))]);
      }
    } catch (err) {
      if (isPanic(err)) throw err;
      console.error("T-3869: the game could not be downloaded:", err); // i18n-ignore
      send({ kind: "exported", day, ...share, error: outOfRoom(err) ? NO_MEMORY_TO_SAVE : "savesPanel.downloadFailed" });
    }
  } else {
    try {
      const name = msg.name?.trim();
      // i18n-ignore: a stored name or a developer diagnostic
      if (msg.kind === "import") await intoNewSlot(name || "Loaded game", () => loadGame(new Uint8Array(msg.bytes), "file"), true);
      else {
        const spec = msg.game;
        await intoNewSlot(name || newGameName(await listSlots().catch(() => []), spec ?? { mode: "normal" }), () => newGame(spec), !!spec?.real);
      }
    } catch (err) {
      if (isPanic(err)) {
        if (msg.kind !== "import") throw err;
        // T-2820: rebuilt on the game the player had (or stopped, out of memory), then the reason this file did not open
        await recover(err, msg.kind, MODEL_RESTORED, true);
        send({ kind: "loaded", from: "file", clock: gameNow(), ...openFailReason(err, panicWhy(err), SAVE_PANIC), game });
        return;
      }
      // "file": the main thread keeps the game it has
      send({ kind: "loaded", from: "file", clock: gameNow(), error: (err as Error).message, game });
    }
  }
}
