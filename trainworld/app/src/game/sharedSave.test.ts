// docs/architecture.md "Format and compatibility"
import { copyFromShare, forShare } from "./sharedSave";
import { cleanDrawings, decodeSave, encodeSave, hasGameContent, MAX_DRAWING_POINTS, SAVE_FORMAT } from "../workers/saveFile";

const original = await encodeSave({
  game: "anitabuilder", format: SAVE_FORMAT, city: "nyc", clock: 0, cash: 0,
  fares: { base: 1, perKm: 0 }, ledger: [], currency: "JPY", drawings: [[0, 100, 200, 3, 4]],
}, new TextEncoder().encode("TWT7"));

const { header } = await decodeSave(original);
if (header.currency !== "JPY") throw new Error("A private save keeps its currency");
const lines = cleanDrawings(header.drawings);
if (!hasGameContent(lines, () => false) || hasGameContent([], () => false))
  throw new Error("A drawing alone keeps a new slot, an empty game does not");

const valid = lines[0];
const rest = Array(2 * (MAX_DRAWING_POINTS - 2) + 1).fill(1);
const kept = cleanDrawings([null, {}, [0, 1, 2], [...valid, 1], [-1, 1, 2, 3, 4],
  [0x1000000, 1, 2, 3, 4], [1, Infinity, 0, 1, 2], [0, 1, 2, 3, 0.5], valid, rest, valid]);
if (cleanDrawings({}).length || kept.length !== 2 || kept[0] !== valid || kept[1] !== rest)
  throw new Error("Only complete drawing lines within the point limit survive loading");

async function checkPrivateFields(bytes: Uint8Array) {
  const { header } = await decodeSave(bytes);
  if ("drawings" in header || "currency" in header) throw new Error("Community must omit drawings and currency");
}

const uploaded = await forShare(original);
if (!uploaded || uploaded === "big") throw new Error("Community upload refused");
await checkPrivateFields(uploaded);
// A sender can bypass the upload filter.
const copy = await copyFromShare(original, { share: "abcdefgh" });
await checkPrivateFields(copy);
