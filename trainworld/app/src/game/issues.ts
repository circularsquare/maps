// The track model's problem kinds (`TrackApi.issue_kinds`, sim/src/track/wasm.rs) in plain
// words for the player. Player-facing text: copy rules in Anita's CLAUDE.md.

import { area, length, money, roughDistance } from "./format";
import { t } from "../i18n";
import type { Vehicle } from "./vehicle";
import type { LineInput } from "./types";
import { TRACK_SPECS } from "./trackKinds";
import { buswayTrack, highSpeed, stationOnTram, tool, tramTrack, TRAM_PLATFORM } from "./ui";
import { linesByNum, world } from "./world";
import { limitWhat } from "./places";
import { parseRoom } from "../map/stationSnap";

/** T-2926: the track kind the player is working on, for the text of a limit that differs by kind */
const onTram = () => (tool.peek() === "station" ? stationOnTram.peek() : tool.peek() === "track" && tramTrack.peek());
const onBusway = () => tool.peek() === "track" && buswayTrack.peek(); // T-3378
const onHsr = () => tool.peek() === "track" && highSpeed.peek(); // T-3153: other tools do not read the track tool's type

const TEXT: Record<string, () => string> = {
  "Geom:ZeroLeg": () => t("issues.zeroLeg"),
  "Geom:Reversal": () => t("issues.reversal"),
  "Geom:RadiusTooSmall": () => t("issues.radiusTooSmall", { radius: length(TRACK_SPECS[onBusway() ? "busway" : onTram() ? "tram" : onHsr() ? "highSpeed" : "regular"].minRadius) }),
  "Geom:RampTooShort": () => t("issues.rampTooShort", { ramp: length(onTram() ? 100 : 160) }), // T-3027: the floor, params.rs RAMP_FLOOR
  "Geom:LevelRange": () => t("issues.levelRange"),
  NodeLevel: () => t("issues.levelRange"),
  GroundOverWater: () => t("issues.groundOverWater"),
  BridgeNoRoom: () => t("issues.bridgeNoRoom"),
  BridgeNoRoomStation: () => t("issues.bridgeNoRoomStation"),
  BridgeNoRoomJunction: () => t("issues.bridgeNoRoomJunction"),
  BridgeNoRoomBuilt: () => t("issues.bridgeNoRoomBuilt"),
  WaterTooLong: () => t("issues.waterTooLong", { distance: roughDistance(30000) }),
  Crossing: () => t("issues.crossing", { ramp: length(onTram() ? 100 : 160) }), // T-3027: the floor, as RampTooShort
  CrossingOverlap: () => t("issues.crossingOverlap"),
  FlatCrossing: () => t("issues.flatCrossing"), // T-5439: `plan_edges` in sim/src/track/wasm/rebuild.rs
  BesideNoRoom: () => t("issues.besideNoRoom"), // T-1916
  NodeHeading: () => t("issues.nodeHeading"),
  NodeOneSided: () => t("issues.nodeOneSided"),
  TooManyPorts: () => t("issues.tooManyPorts"),
  StationPorts: () => t("issues.stationHere"),
  // T-3963: the station tool's templates
  IslandHere: () => t("issues.islandHere"),
  NoRoomToSpread: () => t("issues.noRoomToSpread"),
  StationThroatRoom: () => t("issues.stationThroatRoom"),
  StationCurve: () => t("issues.stationCurve"),
  StrokeTooShort: () => t("issues.strokeTooShort"),
  PlatformsThere: () => t("issues.platformsThere"),
  StationJunction: () => t("issues.stationOnJunction"),
  PlatformLength: () => t("issues.platformLength", onTram() ? { tram: true, min: length(TRAM_PLATFORM.min), max: length(TRAM_PLATFORM.max) } : { tram: false, min: length(60), max: length(400) }),
  PlatformOffTrack: () => t("issues.platformOffTrack", { tram: onTram() }),
  PlatformNotLevel: () => t("issues.platformNotLevel", { tram: onTram() }),
  PlatformCrossing: () => t("issues.platformCrossing", { tram: onTram() }),
  StationGroundOverWater: () => t("issues.stationInWater"),
  StationInUse: () => t("issues.stationInUse"),
  LineStops: () => t("issues.lineStops"),
  // T-4374: what LineStops once said for every problem with a line's stops
  StopTwice: () => t("issues.stopTwice"),
  StopNotStation: () => t("issues.stopNotStation"),
  StopsOffPath: () => t("issues.linePath"),
  LinePath: () => t("issues.linePath"),
  InsertStop: () => t("issues.insertStop"),
  DropStop: () => t("issues.dropStop"),
  ViaRoute: () => t("issues.viaRoute"),
  LineSchedule: () => t("issues.lineSchedule"),
  StationCurveTight: () => t("issues.stationCurveTight"),
  SplitPoint: () => t("issues.splitPoint"),
  NoRoomForCrossover: () => t("issues.noRoomForCrossover"),
  CrossoverOnPlatform: () => t("issues.crossoverOnPlatform"),
  SplitRamp: () => t("issues.splitRamp"),
  NodeInUse: () => t("issues.nodeInUse"),
  NoSuchEdge: () => t("issues.noSuchEdge"),
  StationTrack: () => t("issues.stationTrack"),
  NoSuchNode: () => t("issues.noSuchNode"),
  NoSuchLine: () => t("issues.noSuchLine"),
  EdgeLoop: () => t("issues.edgeLoop"),
  Tracks: () => t("issues.tracks"),
  OutsideWorld: () => t("issues.outsideWorld"),
  // T-4024: what keeps a segment from taking another track (`Issue::AddTrack`)
  "AddTrack:Tight": () => t("issues.addTrackTight"),
  "AddTrack:NoFit": () => t("blueprintPick.addNone"),
  // T-5439: what keeps a piece from a new track count (`unfit` in sim/src/track/wasm/rebuild.rs)
  "AddTrack:OneWay": () => t("issues.addTrackOneWay"),
  "AddTrack:Planned": () => t("issues.addTrackPlanned"),
  // T-3321: what keeps double track from being rebuilt as single (`single_refusal` in sim/src/track/wasm/rebuild.rs)
  "NoSingle:OneWay": () => t("issues.singleOneWay"),
  "NoSingle:Flyover": () => t("issues.singleFlyover"),
  "NoSingle:Passing": () => t("issues.singlePassing"), // T-5439: `passing_cuts`' pieces that stay double
  // T-3332: one-track stations
  NoWayBack: () => t("issues.noWayBack"),
  NoLapBack: () => t("issues.noLapBack"),
  TurnbackNeeded: () => t("issues.turnbackNeeded"),
  OneWayReach: () => t("issues.oneWayReach"),
  OneTrackStop: () => t("issues.oneTrackStop"),
  OneTrackHere: () => t("issues.oneTrackHere"),
  PassingHere: () => t("issues.passingHere"),
  // T-3964: Join to station (`TrackApi.join_station`; the change walk, perdir.rs WAY_WALK_M)
  JoinFar: () => t("issues.joinFar", { distance: roughDistance(300) }),
  PassageTooLong: () => t("issues.passageTooLong", { distance: roughDistance(1000) }),
  PendingMove: () => t("issues.pendingMove"),
  JoinBuilt: () => t("issues.joinBuilt"),
  JoinKind: () => t("issues.joinKind"),
  OneTrackJoined: () => t("issues.oneTrackJoined"),
  TramTrack: () => t("issues.tramTrack"), // T-3889
  PortStop: () => t("issues.portStop"), // T-3911
  StationFamily: () => t("issues.stationFamily"),
  BuswayJoin: () => t("issues.buswayJoin"), // T-3378
  BuswayStation: () => t("issues.buswayStation"),
  BuswayTrack: () => t("issues.buswayTrack"),
  NothingToConstruct: () => t("issues.nothingToConstruct"),
  TerrainMissing: () => t("issues.terrainMissing"),
  RoadsMissing: () => t("issues.roadsMissing"),
  BranchNoRoom: () => t("issues.branchNoRoom", { tram: onTram() }),
  Internal: () => t("issues.internal"),
  BuildingCorners: () => t("issues.buildingCorners"),
  BuildingEdgesCross: () => t("issues.buildingEdgesCross"),
  BuildingTooWide: () => t("issues.buildingTooWide", { distance: roughDistance(1000) }),
  BuildingTooSmall: () => t("issues.buildingTooSmall", { area: area(1000) }),
  BuildingOverlap: () => t("issues.buildingOverlap"),
  BuildingNoStation: () => t("issues.buildingNoStation"),
  NoSuchBuilding: () => t("issues.noSuchBuilding"),
};

/** The line for line number `line`. */
export function shownLine(line: number): LineInput | undefined {
  const w = world.peek();
  return w ? linesByNum(w).get(line) : undefined;
}

/** T-3094: one-way track a line cannot go round; `line` is the line's number */
export function noWay(line: number): string {
  return t("issues.oneWayNoWay", { line: shownLine(line)?.name ?? "" });
}

/** T-3964: a platform change from the station panel refused: the line that needs the platform named, else as any
 * refusal. */
export function platformRefusal(kinds: string[]): string {
  const need = kinds.find((k) => k.startsWith("OneTrackStop:"));
  const line = need ? shownLine(Number(need.split(":")[1])) : undefined;
  return line ? t("issues.noPlatform", { line: line.name }) : describeIssues(kinds, "construction");
}

/** T-5049: no room for the crossovers a line edit needs between stations `fromId` and `toId` (the same one: a turnback);
 * T-5237: also a platform button's hover */
export function noRoomForCrossovers(fromId: number, toId: number): string {
  const w = world.peek();
  const name = (id: number) => w?.save.stations.find((s) => Number(s.id) === id)?.name ?? "";
  const from = name(fromId);
  const to = name(toId);
  if (fromId === toId && from) return t("issues.noRoomForTurnback", { station: from });
  if (from && to) return t("issues.noRoomForCrossoversBetween", { from, to });
  return t("issues.noRoomForCrossover");
}

/** What a refused edit would have bought (T-1696): the money refusal names it. */
export type Buys = "trains" | "construction";

/** T-6067: what a platform short of room meets (`Meets` in sim/src/track/net.rs); an unnamed joint is `platformJoint` */
const MEETS: Record<string, (tram: boolean) => string> = {
  End: (tram) => t("issues.platformTooLong", { tram }),
  Station: (tram) => t("issues.platformStation", { tram }),
  Junction: (tram) => t("issues.platformJunction", { tram }),
  Count: (tram) => t("issues.platformCount", { tram }),
  Kind: (tram) => t("issues.platformKind", { tram }),
  Built: (tram) => t("issues.platformBuilt", { tram }),
  Shift: (tram) => t("issues.platformShift", { tram }),
};

/** A platform short of room (`parseRoom`): what it meets, and for a station trial (`station`) how long a platform fits
 * there where no spot nearby fits this one (room -1 where one does; none in the page's own guess). Track edits under a
 * platform say only what. */
function platformRoom(kind: string, station: boolean): string {
  const { meets, room: fits } = parseRoom(kind) ?? { meets: "", room: NaN };
  const tram = onTram();
  const what = (MEETS[meets] ?? ((tram: boolean) => t("issues.platformJoint", { tram })))(tram);
  if (!station || !(fits >= 0)) return what;
  const step = tram ? TRAM_PLATFORM.step : 20; // PLATFORM_STEP in sim/src/track/params.rs
  const longest = Math.floor(fits / step) * step;
  const how = longest >= (tram ? TRAM_PLATFORM.min : 60) ? t("issues.platformFit", { tram, length: length(longest) }) : t("issues.platformNoRoom", { tram });
  return `${what} ${how}`;
}

export function describeIssue(kind: string, buys?: Buys, vehicle: Vehicle = "train", station = false): string {
  if (kind.startsWith("TrackFull:")) {
    const [, resource, node, x, y] = kind.split(":").map(Number);
    return t("schedule.limit", { full: true, what: limitWhat(resource, node, x, y, vehicle), time: "", vehicle });
  }
  if (kind.startsWith("PlatformRoom:")) return platformRoom(kind, station);
  if (kind.startsWith("Money:")) {
    const [, need, have] = kind.split(":").map(Number);
    const cost = t("issues.moneyCost", { need: money(need * 1e6), have: money(have * 1e6) });
    if (buys === "trains") return t("issues.moneyTrains", { cost, vehicle });
    if (buys === "construction") return t("issues.moneyBuild", { cost });
    return t("issues.moneyOther", { cost });
  }
  // T-3094: the line that has no other way round one-way track, by its number
  if (kind.startsWith("OneWayNoWay:")) return noWay(Number(kind.split(":")[1]));
  // T-5049: deleting a crossover still needed by a line, or no room for auto-crossovers
  if (kind.startsWith("CrossoverInUse:")) return t("issues.crossoverInUse", { line: shownLine(Number(kind.split(":")[1]))?.name ?? "" });
  if (kind.startsWith("NeedCrossovers:")) return t("issues.needCrossovers", { line: shownLine(Number(kind.split(":")[1]))?.name ?? "" });
  if (kind.startsWith("NoRoomForCrossovers:")) {
    const [, , fromId, toId] = kind.split(":").map(Number);
    return noRoomForCrossovers(fromId, toId);
  }
  // T-3964: the sim names the line; outside the station panel the stop's own text
  if (kind.startsWith("OneTrackStop:")) return t("issues.oneTrackStop");
  const text = TEXT[kind];
  return text ? text() : t("issues.fallback");
}

/** a platform short of room at both ends says only the first of these it meets (T-1870, T-5192), by the kind's name
 * before its figures */
const ROOM = ["PlatformRoom", "NoRoomToSpread"]; // i18n-ignore
const kindName = (k: string) => k.split(":")[0];
const roomPick = (kinds: string[]) => ROOM.map((r) => kinds.find((k) => kindName(k) === r)).find((k) => k !== undefined);

/** T-6067: the nodes the room refusals of `kinds` run into, in order, where `describeIssues` shows one of them (a
 * station overlap names each station from the other, one of them the trial's own, gone once it is undone) */
export function roomMarks(kinds: string[]): number[] {
  if (!parseRoom(roomPick(kinds) ?? "")) return [];
  return kinds.map((k) => parseRoom(k)?.at ?? -1).filter((at) => at >= 0);
}

/** `station`: the issues of a station trial, which draws no track: a too-tight curve there is one the split piece keeps from the track (an imported curve) */
export function describeIssues(kinds: string[], buys?: Buys, vehicle: Vehicle = "train", station = false): string {
  if (station) kinds = kinds.map((k) => (k === "Geom:RadiusTooSmall" ? "StationCurveTight" : k));
  const room = roomPick(kinds);
  const parts = [...new Set(kinds.filter((k) => !ROOM.includes(kindName(k)) || k === room).map((k) => describeIssue(k, buys, vehicle, station).trim()).filter(Boolean))];
  return parts.map((s, i) => (i < parts.length - 1 && !/[.!?。！？؟…]$/.test(s) ? `${s}.` : s)).join(" ");
}
