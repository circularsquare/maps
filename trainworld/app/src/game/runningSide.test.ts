// docs/world.md "Design"
import type { SaveHeader } from "../workers/saveFile";
import realNetworks from "./realNetworks.json";

// the city list reads the page's address
(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
const { zoneCountry } = await import("./cities");
const { busesOppositeOf, countryRightHand, roadRightHand } = await import("./runningSide");
const { decodeSave, encodeSave, SAVE_FORMAT } = await import("../workers/saveFile");
const { copyFromShare, forShare } = await import("./sharedSave");

function check(ok: boolean, claim: string) {
  if (!ok) throw new Error(claim);
}

const railOnly = ["EG", "TW", "ES", "IT", "PT", "SE", "AR"];
for (const c of railOnly) check(roadRightHand(c), `${c}: roads keep right`);
for (const c of ["GB", "JP", "HK", "ID"]) check(!roadRightHand(c), `${c}: roads keep left`);
for (const c of [...railOnly.filter((c) => c !== "ES"), "GB", "JP", "HK", "BE", "CN", "KR", "FR"]) check(!countryRightHand(c), `${c}: railways keep left`);
for (const c of ["ID", "ES", "US", "DE", null, undefined]) check(countryRightHand(c), `${c}: railways keep right`);

// a game from before the field, begun in one of the seven networks, whose trains keep left
const starts = new Map(realNetworks.map((n) => [n.id, n.start]));
for (const id of ["cai", "tw", "mad", "rom", "lis", "sto", "bue"]) {
  const start = starts.get(id), begun = { lineage: { real: id }, start };
  check(!!zoneCountry(start), `${id} is a real network with a country`);
  check(busesOppositeOf(begun, false) === true, `${id}: buses keep right, trains left`);
  check(busesOppositeOf(begun, true) === false, `${id}: the player had switched the side already`);
}
check(busesOppositeOf({ lineage: { real: "lon" }, start: "lon" }, false) === false, "London: all keep left");
check(busesOppositeOf({ busesOpposite: true, lineage: { real: "rom" }, start: "rom" }, true) === true, "a stored side stays through a switch");
check(busesOppositeOf({ start: "rom" }, false) === undefined && busesOppositeOf({ lineage: {}, start: "rom" }, false) === undefined,
  "an older save, or an empty game in Rome, keeps one side for all");

// a copy or shared save brings the side along, or what it is worked out from
const lineage: SaveHeader["lineage"] = { origin: "abcdefghijkl", hops: [], real: "rom" };
const track = new TextEncoder().encode("TWT7");
for (const busesOpposite of [undefined, true, false]) {
  const save = await encodeSave({ game: "anitabuilder", format: SAVE_FORMAT, city: "nyc", clock: 0, cash: 0, ledger: [],
    fares: { base: 1, perKm: 0 }, start: "rom", lineage, ...(busesOpposite === undefined ? {} : { busesOpposite }) }, track);
  const shared = await forShare(save);
  if (!shared || shared === "big") throw new Error("Community upload refused");
  const { header } = await decodeSave(await copyFromShare(shared, { share: "abcdefgh" }));
  check(header.busesOpposite === busesOpposite, `shared: busesOpposite ${busesOpposite}`);
  check(busesOppositeOf(header, false) === (busesOpposite ?? true), "shared: opens with the same bus side");
}
