// docs/architecture.md "Format and compatibility", docs/ui-windows.md "Achievements"
import { checkSave, decodeSaveHeader, earnedOf, encodeSave, isNewerError, needsEarned, SAVE_FORMAT, type SaveHeader } from "./saveFile";

const header: SaveHeader = {
  game: "anitabuilder", format: SAVE_FORMAT, city: "nyc", clock: 0, cash: 0,
  fares: { base: 1, perKm: 0 }, ledger: [], achievements: { change: { at: 1 } },
  stars: { nyc: 1, tokyo: 2 }, goals: { nyc: { 20: 3, 30: 4 } },
};
const track = new Uint8Array(32 << 10);
const view = new DataView(track.buffer);
for (let i = 4; i < track.length; i += 2) view.setUint16(i, i);
track.set(new TextEncoder().encode("TWT7"));
// Cross an output buffer boundary while keeping the packed header under 4 KB.
const packed = await encodeSave({ ...header, opened: Array(12000).fill("nyc") }, track);
const front = packed.subarray(0, 4096);
if (await checkSave(front) !== "damaged") throw new Error("A full save check must reject the truncated track");
const read = await decodeSaveHeader(front);
if (read.opened?.length !== 12000) throw new Error("The complete header must survive buffer growth");
const earned = earnedOf(read);
if (earned.steps.join() !== "change" || earned.goals.nyc !== 30 || earned.goals.tokyo !== 10)
  throw new Error("The front alone must give the achievements and highest goals");

for (const excluded of [{ mode: "sandbox" as const }, { modded: ["test"] }, { copy: "abcdefgh" },
  { lineage: { origin: "abcdefghijkl", hops: [{ share: "abcdefgh" }] } }]) {
  const summary = earnedOf({ ...header, ...excluded });
  if (summary.steps.length || Object.keys(summary.goals).length) throw new Error("Excluded slots must contribute nothing");
}

const slot = { key: "slot-a", name: "A", at: 1, day: 1 };
if (!needsEarned(slot) || needsEarned({ ...slot, damaged: true }) || needsEarned({ ...slot, earned }))
  throw new Error("Only undamaged slots missing a summary need a read");
if (await decodeSaveHeader(front.subarray(0, 16)).then(() => true, () => false))
  throw new Error("A cut header must not supply medals");

track[3] = "8".charCodeAt(0);
const newer = await encodeSave(header, track);
if (!await decodeSaveHeader(newer.subarray(0, 4096)).then(() => false, isNewerError))
  throw new Error("The front must include the track version");
