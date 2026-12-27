import { t } from "../i18n";
import { edit, lineById, linesById, queueStopEdit, refusalText, say, stationsById, stationsByNum, world } from "./world";
import { gameStamp, type EditAnswer } from "../workers/clockClient";
import type { EditOp } from "../workers/protocol";
import { closeNetworkView, inClickOrder, lineDraft, newLine, renameLinePrompt, selection, tool } from "./ui";
import { live } from "../map/live";
import { freeStarted } from "../map/stationFree";
import { busDraft } from "../map/busDraw";
import { ferryDraft } from "../map/ferryDraw";
import { money } from "./format";
import { metresBetween } from "./frame";
import { viewedZone, type CityId } from "./cities";
import { stationZone } from "./listScope";
import { nodesOfStations } from "./links";
import type { ConstructSelection } from "./blueprintPick";
import { pickOf } from "./trainTypes";
import { refreshBlueprintQuote } from "./quotes";
import { pickColour } from "./colourPick";
import { rememberPicked, settleNewLineColour } from "./lineColour";
import type { LineInput, LineStats, StationInput, TrackEdge } from "./types";

/** The lines that share a new line's city: a line's city is its first stop's zone (the Lines tab's
 * City column); a line with no stops yet counts in the city being viewed. */
function lineMates(city: CityId | null): LineInput[] {
  const w = world.value;
  if (!w) return [];
  const at = stationsById(w);
  return w.save.lines.filter((l) => {
    const s = at.get(l.stops[0]);
    return (s ? stationZone(s) : viewedZone.peek()) === city;
  });
}

/** T-2526: the lines with any stop in the city's zone, whatever their home; a line with no stops
 * yet counts in the city being viewed. */
function linesStoppingIn(city: CityId | null): LineInput[] {
  const w = world.value;
  if (!w) return [];
  const at = stationsById(w);
  return w.save.lines.filter((l) => {
    if (!l.stops.length) return viewedZone.peek() === city;
    return l.stops.some((n) => { const s = at.get(n); return !!s && stationZone(s) === city; });
  });
}

/** T-813, T-2526: "Line m" with m the lowest number no line stopping in the city has as its name. */
function nextLineName(city: CityId | null): string {
  const taken = new Set([...linesStoppingIn(city), ...[...namesInHand].filter((h) => h.city === city)].map((x) => x.name));
  let k = 1;
  while (taken.has(t("lineActions.defaultName", { n: k }))) k++;
  return t("lineActions.defaultName", { n: k });
}
/** T-2764, T-7604: the names of new lines whose edit is not answered yet, so `world` may not hold them; once it is
 * answered, `world` alone says which names are taken. */
const namesInHand = new Set<{ city: CityId | null; name: string }>();

/** T-1278: lines with a stop this near where a new line starts set its colour, m ... */
const NEAR_M = 15_000;
/** ... topped up with the nearest lines beyond to this many. */
const NEAR_MIN = 6;

/** T-1278: the palette colour farthest in OKLab from the colours of the lines near `at` (lng, lat;
 * none: every line), ties at random; `cityLines` the lines already in the new line's city. */
export function nextFreeColour(at: [number, number] | null, cityLines = Infinity): string {
  const w = world.peek();
  const lines = w?.save.lines ?? [];
  const pos = w ? stationsById(w) : new Map<string, StationInput>();
  const near = lines.map((l) => {
    let d = Infinity;
    if (at) for (const s of l.stops) {
      const p = pos.get(s);
      if (p) d = Math.min(d, metresBetween(p.lng, p.lat, at[0], at[1]));
    }
    return { colour: l.colour, d: at ? d : 0 };
  }).sort((a, b) => a.d - b.d);
  // T-2764: a line with no stops yet (closed quickly) has no position, and a laggy game's snapshot may not
  // hold the last pick yet; both left the pick identical. Count stopless lines and our own recent picks as used.
  const stopless = lines.filter((l) => !l.stops.length).map((l) => l.colour);
  const used = [...near.filter((x, i) => x.d <= NEAR_M || i < NEAR_MIN).map((x) => x.colour), ...stopless, ...recentPicks];
  const colour = pickColour(used, cityLines);
  recentPicks.push(colour);
  if (recentPicks.length > RECENT_MAX) recentPicks.shift();
  return colour;
}

/** T-2764: the colours this function handed out last, so a pick made before the world holds the previous line still differs. */
const recentPicks: string[] = [];
const RECENT_MAX = 4;

/** Where a new line starts: its first stop, else the middle of the map. */
function startOf(first: StationInput | undefined): [number, number] | null {
  if (first) return [first.lng, first.lat];
  const c = live.map?.getCenter();
  return c ? [c.lng, c.lat] : null;
}

/** Reveal the line before asking for stops, so even an empty line can be named and edited. Given a
 * track (its inspector's New line button), the line starts with the stations at the track's ends; if
 * the track model refuses that, it starts empty. */
export async function createLine(on?: Pick<TrackEdge, "a" | "b">) {
  const ends = on ? (world.value?.save.stations ?? []).filter((s) => s.num === on.a || s.num === on.b).sort((p, q) => (p.num === on!.a ? 0 : 1) - (q.num === on!.a ? 0 : 1)).map((s) => s.num) : [];
  const first = ends.length ? world.value?.save.stations.find((s) => s.num === ends[0]) : undefined;
  const city = first ? stationZone(first) : viewedZone.peek();
  const name = nextLineName(city), colour = nextFreeColour(startOf(first), lineMates(city).length);
  const held = { city, name };
  namesInHand.add(held);
  let a: EditAnswer | null = null;
  try {
    if (ends.length) a = await edit({ op: "addLine", stops: ends, name, colour, autoFast: true }, true);
    if (!a?.ok) { ends.length = 0; a = await edit({ op: "addLine", stops: [], name, colour }); }
  } finally { namesInHand.delete(held); }
  if (!a.ok || a.line === undefined) return;
  const line = a.line;
  // T-4214: the line tool comes in its turn after map clicks still waiting
  inClickOrder(() => {
    live.tools?.exit();
    lineDraft.value = { line, stops: ends };
    renameLinePrompt.value = String(line);
    selection.value = { kind: "line", line: String(line) };
    tool.value = "line";
    newLine.value = { line, type: pickOf(world.peek()?.lineStats[String(line)]?.type) ?? "train" };
    rememberPicked(line, colour);
    void settleNewLineColour(line);
  });
}

export function newLineOn(e: TrackEdge) {
  return e.kind === 4 ? newBusLine() : createLine(e);
}

/** The N key: a new line, starting on the selected track when no line runs on it. */
export function newLineKey() {
  const s = selection.peek();
  const e = s?.kind === "track" ? world.peek()?.edges.find((x) => x.id === s.edge) : undefined;
  return createLine(e && e.lines.length === 0 ? e : undefined);
}

/** T-1464: draw a new bus line (the B key, the Lines tab's bus button, the Build tab's Bus tool):
 * click points, then finish (map/busDraw.ts). */
export function newBusLine() {
  inClickOrder(() => {
    const t = live.tools;
    if (!t || !world.peek()) return;
    t.exit();
    closeNetworkView();
    t.bus.begin(null);
  });
}

/** T-1464: the bus line's Edit route button: the tool opens with the line's route to redraw;
 * pressed again it saves the route, as the tool's other ways to finish do (T-1514). Nothing for a
 * line that is no bus line. */
export function editBusRoute(l: Pick<LineInput, "id" | "num" | "colour">) {
  inClickOrder(() => {
    const t = live.tools, bus = world.peek()?.lineStats[l.id]?.bus, route = bus?.routeLL;
    if (!t || !route) return;
    if (tool.peek() === "bus" && busDraft.peek()?.line === l.num) return void t.bus.finish();
    t.exit();
    selection.value = { kind: "line", line: l.id };
    t.bus.begin(l.num, route, l.colour, bus.kinds);
  });
}

/** T-2194: draw a new ferry line (the O key, the Lines tab's ferry button, the Build tab's Ferry tool):
 * place ports, then finish (map/ferryDraw.ts). */
export function newFerryLine() {
  inClickOrder(() => {
    const t = live.tools;
    if (!t || !world.peek()) return;
    t.exit();
    closeNetworkView();
    t.ferry.begin(null);
  });
}

/** T-2194: the ferry line's Edit route button, as the bus line's. */
export function editFerryRoute(l: Pick<LineInput, "id" | "num" | "colour">) {
  inClickOrder(() => {
    const t = live.tools, ferry = world.peek()?.lineStats[l.id]?.bus?.ferry;
    if (!t || !ferry) return;
    if (tool.peek() === "ferry" && ferryDraft.peek()?.line === l.num) return void t.ferry.finish();
    t.exit();
    selection.value = { kind: "line", line: l.id };
    t.ferry.begin(l.num, l.colour);
  });
}

/** The Edit stops button and its key: start adding and removing the line's stops, or finish. */
export function toggleEditStops(l: LineInput) {
  inClickOrder(() => {
    const bus = world.peek()?.lineStats[l.id]?.bus;
    if (bus && !bus.hand) return;
    if (tool.peek() === "line" && lineDraft.peek().line === l.num) { live.tools?.exit(); return; }
    live.tools?.exit();
    lineDraft.value = { line: l.num, stops: l.stops.map(Number) };
    tool.value = "line";
    selection.value = { kind: "line", line: l.id };
  });
}

/** Edit stops on the selected line (the S key); nothing when no line is selected. */
export function toggleEditStopsSelected() {
  const s = selection.peek();
  const l = s && (s.kind === "line" || s.kind === "train") ? lineById(s.line) : undefined;
  if (l) toggleEditStops(l);
}

type Passed = LineStats["passed"];

// Map clicks, the panel and G must all build from the stops the preceding edit left.
export function queueLineStopEdit(id: string, build: (cur: string[], passed: Passed, line: number) => EditOp | null) {
  const game = gameStamp.peek();
  return queueStopEdit(async () => {
    const w = world.peek();
    if (!w || game !== gameStamp.peek()) return;
    const l = linesById(w).get(id);
    if (!l) return;
    const op = build(l.stops, w.lineStats[id].passed, l.num);
    if (!op || !(await edit(op, false, false, false, game)).ok) return;
    const now = lineById(id);
    if (now && lineDraft.peek().line === l.num) lineDraft.value = { line: l.num, stops: now.stops.map(Number) };
  }).catch(() => {});
}

export function addPassedStops(id: string, choose: (cur: string[], passed: Passed) => Passed = (_, passed) => passed) {
  return queueLineStopEdit(id, (cur, current, line) => {
    const passed = choose(cur, current);
    if (!passed.length) return null;
    // Passes arrive in path order. One setStops lets the loop rule fill return visits in the same undo step.
    const stops: number[] = [];
    let k = 0;
    for (const [i, stop] of cur.entries()) {
      stops.push(Number(stop));
      while (passed[k]?.gap === i) stops.push(passed[k++].node);
    }
    return { op: "setStops", line, stops };
  });
}

/** The G key (T-1417): every station the selected line's path passes becomes a stop; nothing when
 * no line panel is open or the line passes none. */
export async function addAllPassedSelected() {
  const s = selection.peek();
  if (s?.kind === "line") await addPassedStops(s.line);
}

export async function constructPieces(edges: number[], stations: number[]) {
  const a = await edit({ op: "construct", edges, stations }, false, false, "click");
  const w = world.peek();
  if (a.ok && stations.length && w) {
    const byNum = stationsByNum(w), byId = stationsById(w);
    const ids = stations.flatMap(n => byNum.get(n)?.id ?? []);
    for (const id of nodesOfStations(ids)) {
      const s = byId.get(id);
      if (s) live.overlay?.renderer.setHeldStation(s.num, null);
    }
    live.overlay?.invalidate();
    refreshBlueprintQuote();
  }
  return a;
}

export function sayConstructed(a: EditAnswer, text = t("lineActions.constructed", { cost: money(a.charge * 1e6) })) {
  say(a.purchaseText ? `${text} ${a.purchaseText}` : text);
}

export async function constructPick({ edges, stations }: ConstructSelection) {
  const a = await constructPieces(edges, stations);
  if (a.ok) sayConstructed(a);
}

/** Construct every enabled blueprint piece. */
export async function constructBlueprints() {
  if (!world.peek()) return;
  const hadFree = freeStarted();
  const op = { op: "constructAll" } as const;
  // Pass quiet=true so NothingToConstruct stays silent; any other refusal still shows.
  const a = await edit(op, true, false, "click");
  if (a.ok) {
    if (hadFree) live.tools?.cancelFreeStation();
    live.overlay?.renderer.clearHeldStations();
    live.overlay?.invalidate();
    refreshBlueprintQuote();
    sayConstructed(a);
  } else if (a.issues.length && !(a.issues.length === 1 && a.issues[0] === "NothingToConstruct")) {
    say(refusalText(op, a.issues), true);
  }
}
