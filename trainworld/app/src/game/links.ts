// Linking stations into one complex by hand (T-197, SPEC 8): the station inspector's "Link to
// another station" starts it, the next station clicked on the map is linked, and a linked pair is
// undone from the inspector. The links are saved with the network (the track model's
// `link_stations`); complexes take them in (game/complexes.ts), and so does demand, which lets
// riders change between any two stations of a complex (T-161). While a passage is being placed, each
// join drawn has a remove button (map/joinButtons.ts, T-4048): a passage's removes it, a join the
// distance rule makes keeps the stations on either side of it apart (`removeJoin`). T-4083: the same pick from a bus
// stop's panel connects it to a station or another bus stop (`connectPicked`), the sim's kept stops (game/busConnections.ts).

import { t } from "../i18n";
import { signal } from "@preact/signals";
import { BOX_TOUCH_M, LINK_MAX_M, nearEnough, pairKey, platformOffsets, polylineGap, straightOffsets } from "./complexes";
import { withBuildingLinks } from "./buildings";
import { groundDist, groundScale } from "./coords";
import { complexOf } from "./complexView";
import { distance, money, roughDistance } from "./format";
import { linkFarePlan } from "./fareZonePaint";
import type { Selection, StationId } from "./types";
import { ask } from "./ui";
import { busStopsById, edit, say, stationsById, stopLabel, world } from "./world";
import { busPlaces } from "./busLinks";
import { keepLinked, placeKeeps, type Connection } from "./busConnections";
import { NO_KEEP } from "./types";
import { ahead, shown, type Show } from "./pending";
import type { EditOp } from "../workers/protocol";
import { passagePrice } from "./upgrades";

/** T-4146: the player's links as the panels show them, one still on its way to the world included */
const shownLinks = (): readonly [StationId, StationId][] => shown("links", "pairs", world.value?.save.links ?? []);
/** T-4170: a link added or taken away, in the panels' list at the click (game/editGuess.ts) */
export function linkGuess(op: EditOp): Show | null {
  if (op.op !== "link" && op.op !== "separate") return null;
  const st = world.peek()?.save.stations ?? [];
  const a = st.find((s) => s.num === op.a)?.id, b = st.find((s) => s.num === op.b)?.id;
  if (a === undefined || b === undefined) return null;
  const now = shownLinks();
  const pairs = op.op === "link" && op.on ? [...now, [a, b] as [StationId, StationId]] : now.filter(([x, y]) => !((x === a && y === b) || (x === b && y === a)));
  return { fields: new Map([["links", { pairs }]]) };
}

/** T-4083: a connection being made from a bus stop (the selection's stop and where it is drawn, lng, lat) */
export interface BusStopFrom { stop: string; at: [number, number] }

/** T-3964: Join to station (the station panel's button): the station whose station takes the one picked */
export interface JoinFrom { join: StationId }

/** What a link starts from while the player picks the other end: a station, for a passage, a bus stop, for a
 * connection (T-4083), or a station to join to another (T-3964); null otherwise. */
export const linking = signal<StationId | BusStopFrom | JoinFrom | null>(null);

export const fromBusStop = (v: StationId | BusStopFrom | JoinFrom | null): v is BusStopFrom => typeof v === "object" && v !== null && "stop" in v;
export const joining = (v: StationId | BusStopFrom | JoinFrom | null): v is JoinFrom => typeof v === "object" && v !== null && "join" in v;

export function startJoin(id: StationId) {
  linking.value = { join: id };
}

export function startConnect(stop: string, at: [number, number]) {
  linking.value = { stop, at };
}

/** Whether picking from `from` goes on with `s` selected: while its station or bus stop is. */
export function linkHolds(from: StationId | BusStopFrom | JoinFrom, s: Selection): boolean {
  return fromBusStop(from) ? s?.kind === "busStop" && s.stop === from.stop : s?.kind === "station" && s.station === (joining(from) ? from.join : from);
}

/** Whether a click on a thing of this kind would be taken as the other end. */
export function linkTarget(kind: string | undefined): boolean {
  return kind === "station" || (kind === "busStop" && fromBusStop(linking.peek()));
}

export function startLink(id: StationId) {
  linking.value = id;
}

/** Stop picking; true if a link was being made (Esc takes one thing at a time). */
export function cancelLink(): boolean {
  if (linking.peek() === null) return false;
  linking.value = null;
  return true;
}

/** A station's or bus stop's name for a notice, "Station" or "Bus stop" while it has none. */
const nameOf = (id: string) => { const w = world.peek(); return w ? stopLabel(w, id) : t("world.station"); };

/** Why `a` and `b` cannot be linked, or null if they can. */
export function linkRefusal(a: StationId, b: StationId): string | null {
  const st = world.peek()?.save.stations ?? [];
  const sa = st.find((s) => s.id === a), sb = st.find((s) => s.id === b);
  if (!sa || !sb) return t("links.pickStation");
  if (a === b) return t("links.pickAnother");
  if (complexOf(a).includes(b)) return t("links.alreadyComplex", { name: nameOf(sb.id) });
  const d = groundDist(sa.x, sa.y, sb.x, sb.y);
  if (d > LINK_MAX_M) return t("links.tooFar", { name: nameOf(sb.id), away: distance(d), reach: roughDistance(LINK_MAX_M) });
  return null;
}

/** A map click while linking: the station picked is linked with the one the link started from,
 * which stays selected; a click on anything else stops linking. A refused pick (too far, already
 * one complex) says why and keeps picking. */
export async function linkPicked(picked: Selection): Promise<void> {
  const from = linking.peek();
  if (from === null) return;
  if (fromBusStop(from)) return connectPicked(from, picked);
  if (joining(from)) return joinPicked(from.join, picked);
  // T-4079: a bus stop is no station (its line's stops move with every edit), so it takes no passage
  if (picked?.kind === "busStop") {
    say(t("links.busStop"), true);
    return; // still picking
  }
  if (picked?.kind !== "station") {
    linking.value = null;
    return;
  }
  const why = linkRefusal(from, picked.station);
  if (why) {
    say(why, true);
    return; // still picking
  }
  linking.value = null;
  const st = world.peek()?.save.stations ?? [];
  const sa = st.find((s) => s.id === from)!, sb = st.find((s) => s.id === picked.station)!;
  // a complex is in one fare area: stations in different ones ask first (Cancel leaves them unlinked)
  const fares = linkFarePlan(sa.id, sb.id);
  if (fares?.ask && !(await new Promise<boolean>((yes) => {
    ask.value = { text: t("fareZonePaint.moveAsk"), yes: t("fareZonePaint.move"), no: t("toolNotes.cancel"), run: () => yes(true), stay: () => yes(false) };
  }))) return;
  // T-4146: listed and paid at the click; a passage between constructed stations is paid at once (T-1281)
  const cost = sa.built && sb.built ? passagePrice(groundDist(sa.x, sa.y, sb.x, sb.y)) : 0;
  const a = await ahead({ cost }).send(() => edit({ op: "link", a: sa.num, b: sb.num, on: true }));
  if (a.ok && fares) await fares.apply();
  if (a.ok) say(a.charge > 0 ? t("links.built", { a: nameOf(sa.id), b: nameOf(sb.id), cost: money(a.charge * 1e6) }) : t("links.added", { a: nameOf(sa.id), b: nameOf(sb.id) }));
}

/** T-3964: the stop nodes of station `id`'s station (`save.joins`), itself included: just [id] unless it was joined. */
export function stationNodes(id: StationId): StationId[] {
  const joins = world.value?.save.joins;
  if (!joins?.length) return [id];
  const first = joins.find(([, m]) => m === id)?.[0] ?? id;
  return [first, ...joins.filter(([f]) => f === first).map(([, m]) => m)];
}

/** T-3964: one stop node of each station in `list` (the first met): a price asked through a stop node is its whole
 * station's (`TrackApi.station_upgrade_cost`), so a sum over stations counts each once. */
export function oneEach<T extends { id: StationId }>(list: T[]): T[] {
  const seen = new Set<StationId>();
  return list.filter((x) => {
    const key = stationNodes(x.id)[0];
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

/** T-3964, T-5273: a map click while joining: the station picked takes `from`'s station (`TrackApi.join_station`,
 * which unions upgrades and refuses with the reason: too far, built and blueprint, a port/BRT station, or a terminal
 * with a one-track station); `from` stays selected. A click on anything but a station stops; a pick of the same
 * station says so and keeps picking. */
async function joinPicked(from: StationId, picked: Selection): Promise<void> {
  if (picked?.kind !== "station") {
    linking.value = null;
    return;
  }
  const w = world.peek();
  const sa = w && stationsById(w).get(from), sb = w && stationsById(w).get(picked.station);
  if (!sa || !sb) return;
  if (stationNodes(from).includes(picked.station)) {
    say(t("links.joinAnother"), true);
    return; // still picking
  }
  const fromName = nameOf(sa.id), toName = nameOf(sb.id);
  const diffUpgrades = (sa.upgrades ?? 0) !== (sb.upgrades ?? 0);
  const a = await edit({ op: "joinStation", node: sa.num, to: sb.num });
  if (a.ok) {
    linking.value = null;
    if (a.charge > 0) say(t("links.joinedCost", { a: fromName, b: toName, cost: money(a.charge * 1e6) }));
    else if (diffUpgrades) say(t("links.joinedBlueprint", { a: fromName, b: toName }));
  }
}

/** The station panel's Remove on a passage: the map's remove button on it (`removeJoin`), so either one means the two
 * stations no longer connect there (T-4048, DECISIONS). */
export function unlink(a: StationId, b: StationId) {
  return removeJoin(a, b);
}

/** T-4048: every join the map draws (map/joinButtons.ts sets it): passages, the distance rule's bridges and BRT
 * stations' dashed joins, hidden ones included */
export const drawnJoins = { list: (): readonly (readonly [StationId, StationId])[] => [] };

/** T-4048: the pairs the distance rule joins between the stations on `a`'s side of the join drawn from `a` to `b`
 * and the rest of their complex. `joins`: every join the map draws in it (passages, the distance rule's
 * bridges, a BRT station's dashed joins); besides them, a passage, a station building and boxes that touch
 * (no bridge drawn) keep stations on one side. Only the pair itself where they stay joined some other way. */
export function cutPairs(a: StationId, b: StationId, joins: readonly (readonly [StationId, StationId])[]): [StationId, StationId][] {
  const w = world.peek();
  if (!w) return [];
  const members = complexOf(a);
  if (!members.includes(b)) return [];
  const byId = new Map(w.save.stations.map((s) => [s.id, s]));
  const geo = members.map((id) => byId.get(id)).filter((s) => s !== undefined);
  const at = new Map(geo.map((s, i) => [s.id, i]));
  const up = geo.map((_, i) => i);
  const top = (i: number): number => (up[i] === i ? i : (up[i] = top(up[i])));
  const join = (x: StationId, y: StationId) => {
    const i = at.get(x), j = at.get(y);
    if (i !== undefined && j !== undefined) up[top(i)] = top(j);
  };
  const clicked = pairKey(a, b);
  for (const [x, y] of joins) if (pairKey(x, y) !== clicked) join(x, y);
  for (const [x, y] of withBuildingLinks(w.save.links, w.save.buildings, w.save.stations, groundScale)) if (pairKey(x, y) !== clicked) join(x, y);
  const k = geo.map((s) => groundScale(s.y)), seg = geo.map((s, i) => straightOffsets(s, k[i])), pts = geo.map((s, i) => platformOffsets(s, k[i], seg[i]));
  for (let i = 0; i < geo.length; i++)
    for (let j = i + 1; j < geo.length; j++)
      if (polylineGap(geo[i].x, geo[i].y, pts[i], geo[j].x, geo[j].y, pts[j]) <= BOX_TOUCH_M * (k[i] + k[j]) / 2) join(geo[i].id, geo[j].id);
  const apart = new Set((w.save.apart ?? []).map(([x, y]) => pairKey(x, y)));
  const near = (i: number, j: number) => !apart.has(pairKey(geo[i].id, geo[j].id)) && nearEnough(geo[i], pts[i], seg[i], geo[j], pts[j], seg[j], (k[i] + k[j]) / 2);
  const ia = at.get(a)!, ib = at.get(b)!;
  if (top(ia) === top(ib)) return near(ia, ib) ? [[a, b]] : [];
  const out: [StationId, StationId][] = [];
  for (let i = 0; i < geo.length; i++)
    for (let j = i + 1; j < geo.length; j++)
      if ((top(i) === top(ia)) !== (top(j) === top(ia)) && near(i, j)) out.push([geo[i].id, geo[j].id]);
  return out;
}

/** T-4048: remove the join drawn between stations `a` and `b` (`cutPairs`), free and undoable: the passage between
 * them if there is one, and the distance rule's join across it. */
export async function removeJoin(a: StationId, b: StationId, joins = drawnJoins.list()) {
  const st = world.peek()?.save.stations ?? [];
  const num = new Map(st.map((s) => [s.id, s.num]));
  const sa = st.find((s) => s.id === a), sb = st.find((s) => s.id === b);
  if (!sa || !sb) return;
  const passage = shownLinks().some(([x, y]) => pairKey(x, y) === pairKey(a, b));
  const apart = cutPairs(a, b, joins).flatMap(([x, y]) => [num.get(x)!, num.get(y)!]);
  if (!passage && !apart.length) return;
  const r = await edit({ op: "separate", a: sa.num, b: sb.num, apart }, false, false, "click");
  if (r.ok) say(t(passage ? "links.removed" : "links.separated", { a: nameOf(sa.id), b: nameOf(sb.id) }));
}

/** The player's links with an end in `members` (a station or a complex). */
export function linksAmong(members: readonly StationId[]): [StationId, StationId][] {
  const inside = new Set(members);
  return shownLinks().filter(([a, b]) => inside.has(a) || inside.has(b));
}

/** T-4083: a map click while connecting from a bus stop: a station or another bus stop up to `LINK_MAX_M` away is
 * connected to it, free (her call 2 in notes/T-4080-design.md), and the bus stop stays selected; a click on anything else
 * stops. A refused pick says why and keeps picking. */
async function connectPicked(from: BusStopFrom, picked: Selection): Promise<void> {
  const w = world.peek();
  const p = w ? busPlaces(w) : null, k = p?.placeOf.get(Number(from.stop));
  const pl = p && k !== undefined ? p.places[k] : null, here = w ? busStopsById(w).get(from.stop) : undefined;
  if (!w || !pl || !here || (picked?.kind !== "station" && picked?.kind !== "busStop")) {
    linking.value = null;
    return;
  }
  const mine = placeKeeps(w, pl);
  let to: { kind: 0 | 1; target: number; tx: number; ty: number; name: string; x: number; y: number; same: boolean; already: boolean };
  if (picked.kind === "station") {
    const st = stationsById(w).get(picked.station);
    if (!st) return;
    to = { kind: 0, target: st.num, tx: 0, ty: 0, name: stopLabel(w, st.id), x: st.x, y: st.y, same: pl.stations.includes(st.id), already: mine.some((m) => keepLinked(m, 0, st.num)) };
  } else {
    const o = busStopsById(w).get(picked.stop), at = p!.placeOf.get(Number(picked.stop));
    if (!o || at === undefined) return;
    // the other place's kept stop, else a new one at the stop clicked
    const theirs = placeKeeps(w, p!.places[at]);
    to = { kind: 1, target: theirs[0]?.id ?? NO_KEEP, tx: o.x, ty: o.y, name: stopLabel(w, picked.stop), x: theirs[0]?.x ?? o.x, y: theirs[0]?.y ?? o.y, same: at === k, already: mine.some((m) => theirs.some((x) => keepLinked(m, 1, x.id))) };
  }
  // measured between the kept stops where there are any, as the sim does
  const ox = mine[0]?.x ?? here.x, oy = mine[0]?.y ?? here.y, d = groundDist(ox, oy, to.x, to.y);
  const why = to.same ? t("links.samePlace", { name: to.name }) : to.already ? t("links.alreadyConnected", { name: to.name })
    : d > LINK_MAX_M ? t("links.connectTooFar", { name: to.name, away: distance(d), reach: roughDistance(LINK_MAX_M) }) : null;
  if (why) {
    say(why, true);
    return; // still picking
  }
  linking.value = null;
  const name = stopLabel(w, from.stop);
  const stops = [here.num, ...pl.stops.filter((s) => s.station < 0 && String(s.id) !== from.stop).map((s) => s.id)];
  const a = await edit({ op: "connectBusStop", stops, x: here.x, y: here.y, kind: to.kind, target: to.target, tx: to.tx, ty: to.ty });
  if (a.ok) say(t("links.connected", { a: name, b: to.name }));
}

/** T-4083: remove a connection made from a bus stop (Remove on its row in either panel); free and undoable. */
export async function disconnect(c: Connection, a: string, b: string) {
  const r = await edit({ op: "disconnectBusStop", keep: c.keep.id, kind: c.kind, target: c.target });
  if (r.ok) say(t("links.disconnected", { a, b }));
}
