import { setDisplaySound } from "../game/ui";
import { setLoadChimeHook } from "../game/loading";
import { setAfterEdit, setRefuseHook, world } from "../game/world";
import type { EditOp } from "../workers/protocol";
import type { EditAnswer } from "../workers/clockClient";
import { audioOut } from "./audioOut";
import { loadChime, sampleVoice, tickVoice } from "./buildVoices";
import { sample, type SampleName } from "./samples";

// The drawing tools already sound each placement, before the worker answers.
export const soundOf: Record<EditOp["op"], BuildSound | null> = {
  route: null, addStation: null, addBrtStation: null, addPort: null, acceptCrossoverOffer: null,
  renameStation: null, renameStations: null, renameBusStop: null, renameComplex: null, renameBuilding: null,
  bindStation: null, bindAll: null, unbindAll: null, movePlanOff: null, blueprintOff: null,
  groupName: null, undo: null, redo: null, borrow: null, repay: null,
  addTrack: "snap", addPoint: "snap", edgePis: "snap", moveNode: "snap", moveNodes: "snap",
  edgesLevel: "snap", edgesKind: "snap", pasteClip: "snap", flying: "snap", stationProps: "snap",
  separate: "snap", joinStation: "snap", separateStation: "snap", addBuilding: "snap", reshapeBuilding: "snap",
  removeEdge: "delete", removeStation: "delete", removePieces: "delete", deleteTracks: "delete", removeBuilding: "delete",
  discardMoveGroup: "delete",
  construct: "construct", constructAll: "construct", constructLine: "construct", rebuild: "construct", constructMoveGroup: "construct",
  finalizeLineCrossovers: "construct", stationTracks: "construct", stationWay: "construct", platformEdges: "construct", upgradeLegacyStation: "construct",
  upgradeAllLegacyStations: "construct", stationUpgrade: "construct", link: "construct",
  lineLook: "tick", groupLook: "tick", lineFareDist: "tick", fares: "tick", fareScale: "tick",
  fareCityScale: "tick", fareByCity: "tick", fareRef: "tick", fareRail: "tick", fareFerry: "tick",
  fareBus: "tick", fareLine: "tick", fareTransfer: "tick", border: "tick", fareZones: "tick",
  stationFares: "tick",
  oneWays: "pop", trackWays: "pop", pieceLimit: "pop", connectBusStop: "pop", disconnectBusStop: "pop",
  addBusLine: "pop", busRoute: "pop", busSpacing: "pop", busHand: "pop", busBrt: "pop",
  busSize: "pop", busHandStop: "pop", addFerryLine: "pop", ferryRoute: "pop", ferryBoat: "pop",
  addLine: "pop", copyLine: "pop", setStops: "pop", oneWayStop: "pop", linePlace: "pop",
  platformStop: "pop", toggleStop: "pop", toggleStops: "pop", stopOnly: "pop", stopPick: "pop",
  dropStop: "pop", endLineAt: "pop", stopPassed: "pop", lineExact: "pop", dropCrossover: "pop",
  turnEnd: "pop", openLoop: "pop", setTrainCount: "pop", setHeadway: "pop", weekendShare: "pop",
  weekendShareAll: "pop", setPeriods: "pop", setRowTrains: "pop", setRowHeadways: "pop", setHours: "pop",
  rowWeekend: "pop", nudgeRow: "pop", moveTrain: "pop", resetMoves: "pop", autoSpace: "pop",
  setStopTime: "pop", setDailyMode: "pop", setDailyCount: "pop", stepDailyCount: "pop", addDailyTrain: "pop", removeDailyTrain: "pop",
  moveDailyTrain: "pop", setDailyWeekendSame: "pop", removeLine: "pop", lineCars: "pop", lineType: "pop",
  lineTypes: "pop", lineOneWay: "pop", lineLimit: "pop", groupMembers: "pop",
};

function afterEditSound(op: EditOp, a: EditAnswer) {
  const sound = soundOf[op.op];
  if (a.noop || !sound) return;
  switch (op.op) {
    case "stationUpgrade": case "link":
      if (!op.on || a.charge <= 0) return playBuild("pop");
      break;
    case "stationTracks": case "stationWay": case "platformEdges": case "upgradeLegacyStation":
      if (!world.peek()?.save.stations.find((x) => x.num === op.node)?.built) return playBuild("pop");
      break;
    case "finalizeLineCrossovers":
      if (!a.crossovers?.built) return;
      break;
    case "autoSpace":
      if (a.autoSpaceWhy) return;
      break;
    case "lineLook":
      if (op.colour === undefined && op.letter === undefined) return;
      break;
  }
  playBuild(sound);
}

export function startBuildSounds() {
  setDisplaySound(() => playBuild("tick"));
  setAfterEdit(afterEditSound);
  setRefuseHook(() => playBuild("knock")); // T-1659
  setLoadChimeHook(() => playBuild("chime")); // T-1655
}

/** The loudest sample of each recording at volume 1, as a fraction of full scale. The pop sits well
 * under the others; the snap is 3 dB under its first level (T-1658); the knock sits by ear between
 * the pop and the snap, its file being a dense 0.16 s (T-1659). */
const PEAK: Record<SampleName, number> = { snap: 0.21, pop: 0.09, knock: 0.12, construct: 0.15 };

/** T-1658: the snap and the pop each play one of four variants, a little different in pitch (playback
 * rate) and level, never the same one twice in a row. The construct (T-1683) has three. */
export const VARIANTS: readonly { rate: number; gain: number }[] = [
  { rate: 0.94, gain: 0.95 }, { rate: 0.98, gain: 1 }, { rate: 1.02, gain: 0.85 }, { rate: 1.06, gain: 0.9 },
];
export const CONSTRUCT_VARIANTS: readonly { rate: number; gain: number }[] = [
  { rate: 0.96, gain: 0.95 }, { rate: 1, gain: 1 }, { rate: 1.04, gain: 0.9 },
];
const variantsOf = (kind: SampleName) => (kind === "construct" ? CONSTRUCT_VARIANTS : VARIANTS);
const lastVariant: Partial<Record<SampleName, number>> = {};
export function pickVariant(kind: SampleName, r = Math.random()): number {
  const n = variantsOf(kind).length;
  const prev = lastVariant[kind] ?? -1;
  let v = Math.floor(r * (prev < 0 ? n : n - 1));
  if (prev >= 0 && v >= prev) v++;
  return (lastVariant[kind] = v);
}

/** The level at volume 1 for the synthesised sounds, as the station sounds' master
 * (stationSound.ts `MASTER`). */
const MASTER = 0.5;

/** "station" (T-1698) is the snap three semitones lower, so a station placed sounds unlike track. */
export type BuildSound = "tick" | "delete" | "chime" | "station" | "achievement" | "goal" | SampleName;
const SNAP_RATE = { station: 2 ** (-3 / 12), delete: 2 ** (-4 / 12) };

/** The same sound twice within this many seconds plays once: a drag that places track several times. */
type SoundKey = Exclude<BuildSound, "goal">;
const GAP_S: Record<SoundKey, number> = { tick: 0.04, delete: 0.15, achievement: 2.5, chime: 1, snap: 0.15, station: 0.15, pop: 0.05, knock: 0.25, construct: 0.3 };
const last: Partial<Record<SoundKey, number>> = {};
const RISING_PEAK = 0.16;

/** The last sounds asked for, whether or not they were heard (checks read it as `tw.soundLog`). */
export const soundLog: BuildSound[] = [];

export function playBuild(kind: BuildSound) {
  if (kind !== "tick") {
    soundLog.push(kind);
    if (soundLog.length > 100) soundLog.shift();
  }
  const o = audioOut();
  if (!o) return;
  const { ctx, out } = o, t = ctx.currentTime;
  const key = kind === "goal" ? "achievement" : kind;
  if (t - (last[key] ?? -Infinity) < GAP_S[key]) return;
  if (kind === "tick") {
    tickVoice(ctx, out, t);
  } else if (kind === "achievement" || kind === "goal") {
    const s = sample("rising");
    if (!s) return;
    sampleVoice(ctx, out, t, s, kind === "goal" ? RISING_PEAK / 2 : RISING_PEAK);
  } else if (kind === "chime") {
    loadChime(ctx, out, t, 0.35 * MASTER);
  } else {
    const pitched = kind === "station" || kind === "delete";
    const file = pitched ? "snap" : kind;
    // a file still decoding stays silent, without using up the gap
    const s = sample(file);
    if (!s) return;
    const v = kind === "knock" ? { rate: 1, gain: 1 } : variantsOf(file)[pickVariant(file)];
    sampleVoice(ctx, out, t, s, PEAK[file] * v.gain, v.rate * (pitched ? SNAP_RATE[kind] : 1));
  }
  last[key] = t;
}
