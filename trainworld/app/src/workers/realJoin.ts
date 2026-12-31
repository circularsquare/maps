// The real networks a new game starts from, as one save (docs/architecture.md "Real networks").
import { NetworkJoin, TrackApi } from "../wasm/track/sim";
import { decodeSave, FLEET_FIELDS, isRetiredTrackFormat, isThisWorld, SAVE_DAMAGED, SAVE_NEWER, type RealNames, type RealPart, type SaveHeader } from "./saveFile";

/** A save read from its file. */
export interface ReadSave { header: SaveHeader; track: Uint8Array }

/** Throws a player-readable reason where this build can't open the save. */
export function checkOpens({ header, track }: ReadSave) {
  if (!isThisWorld(header)) throw new Error("This save is for another world.");
  if (isRetiredTrackFormat(track)) throw new Error("This save is from an older version of the game and no longer opens.");
  // T-4014: a newer build's blocks or flag bits (`decodeSave` has refused its level, header and magic already); before
  // any conversion or write, which would keep only what this build read
  if (TrackApi.save_unread(track) > 0) throw new Error(SAVE_NEWER);
}

/** What `openSave` opens: the downloaded file itself for one network, several joined. */
export async function openReal(parts: RealPart[]): Promise<{ save: Uint8Array | ReadSave; names?: RealNames; drop?: number[] }> {
  if (parts.length === 1) return { save: new Uint8Array(parts[0].save), names: parts[0].names, drop: parts[0].drop };
  const { header, track, names, drop } = await joinReal(parts);
  return { save: { header, track }, names, drop };
}

/** The networks as one, in order: the first one's header with every fleet added up, their names and the stations left out. */
export async function joinReal(parts: RealPart[]): Promise<ReadSave & { names: RealNames; drop: number[] }> {
  const join = new NetworkJoin();
  try {
    let header: SaveHeader | undefined;
    const names: RealNames = { stations: [], lines: [] };
    for (const p of parts) {
      const part = await decodeSave(new Uint8Array(p.save));
      checkOpens(part);
      const first = addTo(join, part);
      if (!header) header = part.header;
      else for (const key of FLEET_FIELDS) header[key] = (header[key] ?? 0) + (part.header[key] ?? 0);
      for (const row of p.names?.stations ?? []) names.stations.push(row);
      for (const [id, ...row] of p.names?.lines ?? []) names.lines.push([id + first, ...row]);
    }
    return { header: { ...header!, level: TrackApi.save_level() }, track: join.bytes(), names, drop: parts.flatMap((p) => p.drop ?? []) };
  } finally {
    join.free();
  }
}

/** The new id of the part's first line. */
function addTo(join: NetworkJoin, { header, track }: ReadSave): number {
  try {
    return join.add(track, header.level ?? 0);
  } catch (err) {
    if (typeof err !== "string") throw err; // a panic; a refusal is its reason alone
    console.error("a real network can't be joined:", err); // i18n-ignore
    throw new Error(SAVE_DAMAGED);
  }
}
