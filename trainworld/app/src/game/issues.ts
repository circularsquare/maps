// The track model's problem kinds (`TrackApi.issue_kinds`, sim/src/track/wasm.rs) in plain
// words for the player. Player-facing text: copy rules in Anita's CLAUDE.md.

import { area, exactTimeText, length, money, roughDistance } from "./format";
import { t } from "../i18n";
import type { Vehicle } from "./vehicle";
import type { LineInput } from "./types";
import { specOf, TRACK_SPECS, type TrackSpec } from "./trackKinds";
import type { EditOp } from "../workers/protocol";
import { edgeOf } from "./worldDiff";
import { trackSettings, stationOnTram, stationTrack, tool, tramTrack } from "./ui";
import { SMALL_WATER_M } from "./trackSpecs";
import { CAR_M } from "./boarding";
import { linesByNum, world } from "./world";
import { parseRoom } from "../map/stationSnap";

export function refusalSpec(op: EditOp): TrackSpec | undefined {
  if (op.op !== "rebuild" && op.op !== "edgesKind" && op.op !== "edgesLevel") return;
  if (op.op !== "edgesLevel" && op.kind) {
    return op.kind === 1 ? TRACK_SPECS.regular : op.kind === 2 ? TRACK_SPECS.highSpeed : TRACK_SPECS.tram;
  }
  const w = world.peek();
  if (!w) return;
  let picked: TrackSpec | undefined;
  for (const id of op.edges) {
    const edge = edgeOf(w, id);
    if (!edge) continue;
    const spec = specOf(edge);
    if (picked && (picked.family !== spec.family || picked.minRadius !== spec.minRadius)) return;
    picked = spec;
  }
  return picked;
}

/** T-2926: the track kind the player is working on, for the text of a limit that differs by kind */
const onTram = (spec?: TrackSpec) => spec ? spec.family === TRACK_SPECS.tram.family : (tool.peek() === "station" ? stationOnTram.peek() : tool.peek() === "track" && tramTrack.peek());
const currentSpec = (spec?: TrackSpec) => spec ?? (tool.peek() === "track" ? trackSettings.peek().kind : tool.peek() === "station" ? stationTrack.peek() : TRACK_SPECS.regular);

const TEXT: Record<string, (spec?: TrackSpec) => string> = {
  "Geom:ZeroLeg": () => t("issues.zeroLeg"),
  "Geom:Reversal": () => t("issues.reversal"),
  "Geom:RadiusTooSmall": (spec) => t("issues.radiusTooSmall", { radius: length(currentSpec(spec).minRadius) }),
  "Geom:LevelRange": () => t("issues.levelRange"),
  NodeLevel: () => t("issues.levelRange"),
  GroundOverWater: () => t("issues.groundOverWater", { distance: length(SMALL_WATER_M) }),
  BridgeNoRoom: () => t("issues.bridgeNoRoom"),
  BridgeNoRoomStation: () => t("issues.bridgeNoRoomStation"),
  BridgeNoRoomJunction: () => t("issues.bridgeNoRoomJunction"),
  BridgeNoRoomBuilt: () => t("issues.bridgeNoRoomBuilt"),
  WaterTooLong: () => t("issues.waterTooLong", { distance: roughDistance(30000) }),
  Crossing: () => t("issues.crossing"),
  CrossingOverlap: () => t("issues.crossingOverlap"),
  "Cable:Branch": () => t("issues.cableBranch"),
  "Cable:Shared": () => t("issues.cableShared"),
  "Cable:Pair": () => t("issues.cablePair"),
  "JoinsOwnOnly:Cable": () => t("issues.cableJoin"),
  "KeepsKind:Cable": () => t("issues.cableJoin"),
  FlatCrossing: () => t("issues.flatCrossing"), // `crossing_issue` in sim/src/track/net/validate.rs (cables)
  NodeHeading: () => t("issues.nodeHeading"),
  NodeOneSided: () => t("issues.nodeOneSided"),
  StationPorts: () => t("issues.stationHere"),
  // T-3963: the station tool's templates
  IslandHere: () => t("issues.islandHere"),
  IslandTooFar: () => t("issues.islandTooFar"),
  NoRoomToSpread: () => t("issues.noRoomToSpread"),
  "NoRoomToSpread:Split": (spec) => t("issues.noRoomToSpreadSplit", { tram: onTram(spec) }),
  PlatformsThere: () => t("issues.platformsThere"),
  StationJunction: () => t("issues.stationOnJunction"),
  PlatformLength: (spec) => {
    const [min, max] = currentSpec(spec).platform;
    return t("issues.platformLength", { tram: onTram(spec), min: length(min), max: length(max) });
  },
  PlatformOffTrack: (spec) => t("issues.platformOffTrack", { tram: onTram(spec) }),
  PlatformNotLevel: (spec) => t("issues.platformNotLevel", { tram: onTram(spec) }),
  PlatformCrossing: () => t("issues.platformCrossing"),
  TrackPlatformBlock: () => t("issues.trackPlatformBlock"),
  StationGroundOverWater: () => t("issues.stationInWater"),
  LineStops: () => t("issues.lineStops"),
  // T-4374: what LineStops once said for every problem with a line's stops
  StopTwice: () => t("issues.stopTwice"),
  StopNotStation: () => t("issues.stopNotStation"),
  StopsOffPath: () => t("issues.linePath"),
  LinePath: () => t("issues.linePath"),
  InsertStop: () => t("issues.insertStop"),
  DropStop: () => t("issues.dropStop"),
  LineSchedule: () => t("issues.scheduleChange"),
  StationCurveTight: () => t("issues.stationCurveTight"),
  PointOnCrossover: () => t("issues.pointOnCrossover"),
  NoRoomForCrossover: () => t("issues.noRoomForCrossover"),
  CrossoverOnPlatform: () => t("issues.crossoverOnPlatform"),
  BuiltStationLevel: () => t("issues.builtStationLevel"),
  NodeInUse: () => t("issues.nodeInUse"),
  NoSuchEdge: () => t("issues.noSuchEdge"),
  StationTrack: () => t("issues.stationTrack"),
  NoSuchNode: () => t("issues.noSuchNode"),
  NoSuchKeep: () => t("issues.noSuchNode"),
  NoSuchLine: () => t("issues.noSuchLine"),
  EdgeLoop: () => t("issues.edgeLoop"),
  Tracks: () => t("issues.tracks"),
  OutsideWorld: () => t("issues.outsideWorld"),
  // T-4024: what keeps a segment from taking another track (`Issue::AddTrack`)
  "AddTrack:Tight": () => t("issues.addTrackTight"),
  "AddTrack:NoFit": () => t("blueprintPick.addNone"),
  "AddTrack:Crossover": () => t("issues.addTrackCrossover"),
  // T-3332: one-track stations
  NoWayBack: () => t("issues.noWayBack"),
  NoLapBack: () => t("issues.noLapBack"),
  PlatformTwice: () => t("issues.platformTwice"),
  OneWayReach: () => t("issues.oneWayReach"),
  OneTrackStop: () => t("issues.oneTrackStop"),
  TurnsBackHere: () => t("issues.turnsBackHere"), // T-7496
  OneTrackHere: () => t("issues.oneTrackHere"),
  PassingHere: () => t("issues.passingHere"),
  // T-3964: Join to station (`TrackApi.join_station`; the change walk, perdir.rs WAY_WALK_M)
  JoinFar: () => t("issues.joinFar", { distance: roughDistance(300) }),
  PassageTooLong: () => t("issues.passageTooLong", { distance: roughDistance(1000) }),
  PendingMove: () => t("issues.pendingMove"),
  MoveKeepsTrack: () => t("issues.moveKeepsTrack"),
  JoinBuilt: () => t("issues.joinBuilt"),
  JoinKind: () => t("issues.joinKind"),
  OneTrackJoined: () => t("issues.oneTrackJoined"),
  TramTrack: () => t("issues.tramTrack"), // T-3889
  PortStop: () => t("issues.portStop"), // T-3911
  BrtStop: () => t("issues.brtStop"),
  NotAtPort: () => t("issues.notAtPort"),
  NotAtBrtStation: () => t("issues.notAtBrtStation"),
  PortBerth: () => t("ferryDraw.sayFar"),
  StationFamily: () => t("issues.stationFamily"),
  "JoinsOwnOnly:Busway": () => t("issues.buswayJoin"), // T-3378
  "JoinsOwnOnly:Monorail": () => t("issues.monorailJoin"),
  "KeepsKind:Monorail": () => t("issues.monorailJoin"),
  "JoinsOwnOnly:Maglev": () => t("issues.maglevJoin"),
  "KeepsKind:Maglev": () => t("issues.maglevJoin"),
  "JoinsOwnOnly:RubberTyred": () => t("issues.rubberTyredJoin"),
  "KeepsKind:RubberTyred": () => t("issues.rubberTyredJoin"),
  BuswayStation: () => t("issues.buswayStation"),
  "KeepsKind:Busway": () => t("issues.buswayTrack"),
  NothingToConstruct: () => t("issues.nothingToConstruct"),
  TerrainMissing: () => t("issues.terrainMissing"),
  RoadsMissing: () => t("issues.roadsMissing"),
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

/** T-3964: a platform change from the station panel refused: the line that needs the platform named, else as any
 * refusal. */
export function platformRefusal(kinds: string[]): string {
  const need = kinds.find((k) => k.startsWith("OneTrackStop:"));
  const line = need ? shownLine(Number(need.split(":")[1])) : undefined;
  return line ? t("issues.noPlatform", { line: line.name }) : describeIssues(kinds, "construction");
}

// LinePath describes missing track, which doesn't explain a bus or ferry route.
export function routeRefusal(issues: string[], general: string): string {
  return describeIssues(issues.filter((kind) => kind !== "LinePath")) || general;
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
export type Buys = Vehicle | "construction";

/** T-6067: what a platform short of room meets (`Meets` in sim/src/track/net.rs); an unnamed joint is `platformJoint` */
const MEETS: Record<string, (tram: boolean) => string> = {
  End: (tram) => t("issues.platformTooLong", { tram }),
  Station: (tram) => t("issues.platformStation", { tram }),
  Junction: (tram) => t("issues.platformJunction", { tram }),
  Family: () => t("issues.stationFamily"),
};

/** A platform short of room (`parseRoom`): what it meets, and for a station trial (`station`) how long a platform fits
 * there where no spot nearby fits this one (room -1 where one does; none in the page's own guess). Track edits under a
 * platform say only what. */
function platformRoom(kind: string, station: boolean, spec?: TrackSpec): string {
  const { meets, room: fits } = parseRoom(kind) ?? { meets: "", room: NaN };
  const tram = onTram(spec);
  const what = (MEETS[meets] ?? ((tram: boolean) => t("issues.platformJoint", { tram })))(tram);
  if (!station || !(fits >= 0)) return what;
  const longest = Math.floor(fits / CAR_M) * CAR_M;
  const how = longest >= currentSpec(spec).platform[0] ? t("issues.platformFit", { tram, length: length(longest) }) : t("issues.platformNoRoom", { tram });
  return `${what} ${how}`;
}

export function describeIssue(kind: string, buys?: Buys, station = false, spec?: TrackSpec): string {
  if (kind.startsWith("PlatformRoom:")) return platformRoom(kind, station, spec);
  if (kind.startsWith("DailyTaken:")) return t("issues.dailyTaken", { vehicle: buys, time: exactTimeText(Number(kind.split(":")[1]), 0) });
  if (kind === "DailyGone") return t("issues.dailyGone", { vehicle: buys });
  if (kind === "DailyFull") return t("issues.dailyFull", { vehicle: buys });
  if (kind.startsWith("Money:")) {
    const [, need, have] = kind.split(":").map(Number);
    const cost = t("issues.moneyCost", { need: money(need * 1e6), have: money(have * 1e6) });
    if (buys === "construction") return t("issues.moneyBuild", { cost });
    return buys ? t("issues.moneyTrains", { cost, vehicle: buys }) : t("issues.moneyOther", { cost });
  }
  // T-5049: deleting a crossover still needed by a line, or no room for auto-crossovers
  if (kind.startsWith("NeedCrossovers:")) return t("issues.needCrossovers", { line: shownLine(Number(kind.split(":")[1]))?.name ?? "" });
  if (kind.startsWith("NoRoomForCrossovers:")) {
    const [, , fromId, toId] = kind.split(":").map(Number);
    return noRoomForCrossovers(fromId, toId);
  }
  if (kind.startsWith("Geom:RampTooShort:")) return t("issues.rampTooShort", { ramp: length(Number(kind.split(":")[2])) });
  if (kind.startsWith("SplitPoint")) return t("issues.splitPoint", { what: (kind.split(":")[1] ?? "junction").toLowerCase() });
  if (kind.startsWith("SplitRamp")) return t("issues.splitRamp", { what: (kind.split(":")[1] ?? "junction").toLowerCase() });
  // T-3964: the sim names the line; outside the station panel the stop's own text
  if (kind.startsWith("OneTrackStop:")) return t("issues.oneTrackStop");
  const text = TEXT[kind];
  return text ? text(spec) : t("issues.fallback");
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
export function describeIssues(kinds: string[], buys?: Buys, station = false, spec?: TrackSpec): string {
  if (station) kinds = kinds.map((k) => (k === "Geom:RadiusTooSmall" ? "StationCurveTight" : k === "PlatformNotLevel" ? "SplitRamp:Station" : k));
  const room = roomPick(kinds);
  const parts = [...new Set(kinds.filter((k) => !ROOM.includes(kindName(k)) || k === room).map((k) => describeIssue(k, buys, station, spec).trim()).filter(Boolean))];
  return parts.map((s, i) => (i < parts.length - 1 && !/[.!?。！？؟…]$/.test(s) ? `${s}.` : s)).join(" ");
}
