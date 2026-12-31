// docs/modding.md "The settings file": only new games take defaults, copies keep the mark.
import { decodeSave, encodeSave, LEGACY_SAVE_CITY, newGameHeader, SAVE_FORMAT, type SaveHeader } from "../workers/saveFile";
import { copyFromShare, forShare } from "./sharedSave";
import { headwaysFor } from "./newLine";
import { readMod } from "./modSettings";

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error(message);
}
const read = (fields: object) => readMod(new Blob([JSON.stringify({ version: 1, name: "Night buses", ...fields })]));
const bus = { day: 8, evening: 15, night: 10 };
const mod = await read({ minutes: { bus }, fares: { bus: 0.7 } });
check(typeof mod !== "string", "example");
for (const fields of [
  {}, { version: 2, fares: { bus: 1 } }, { name: " ", fares: { bus: 1 } }, { name: "a".repeat(41), fares: { bus: 1 } },
  { minutes: { bus: { day: 1 } } }, { minutes: { rail: { ...bus, rush: 1 } } }, { minutes: { train: bus } },
  ...[-1, 241, 2.5, "2"].map(day => ({ minutes: { bus: { ...bus, day } } })),
  ...[-1, 5.01, 1.005, null, "1"].map(bus => ({ fares: { bus } })),
  { fares: { constructor: 1 } }, { fares: { bus: 1 }, script: "" },
]) check(typeof await read(fields) === "string", JSON.stringify(fields));
for (const text of ["{", " ".repeat(4097)]) check(typeof await readMod(new Blob([text])) === "string", "bad file");

const track = new TextEncoder().encode("TWT7");
const fresh = newGameHeader({ mode: "sandbox", start: "nyc", real: [{ id: "nyc", save: track.buffer }], mod });
check(String(headwaysFor("bus", fresh.newHeadway!, 5)) === "480,480,480,900,600", "real network defaults");
check(!newGameHeader().modded && !newGameHeader().newHeadway, "ordinary game");
const header: SaveHeader = { game: "anitabuilder", format: SAVE_FORMAT, city: LEGACY_SAVE_CITY, cash: 0, clock: 0,
  ledger: [], fares: { base: 1, perKm: 1, ...mod.fares }, ...fresh };
const shared = await forShare(await encodeSave(header, track));
check(shared instanceof Uint8Array, "share");
const copy = (await decodeSave(await copyFromShare(shared, { share: "abcdefgh" }))).header;
check(copy.modded?.[0] === mod.name && copy.fares.bus === 0.7 && copy.newHeadway?.bus?.[2] === 600, "copy");