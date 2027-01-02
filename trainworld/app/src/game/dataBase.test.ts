// T-8739: docs/architecture.md "Threads, pipeline and determinism": with the page setting `tw-files` every file of
// another host is asked for in that folder, at an address the downloadable game's window answers.
// Run with: npm run test:ts --prefix trainworld/app src/game/dataBase.test.ts
function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
function eq<T>(actual: T, expected: T, msg: string) {
  if (actual !== expected) throw new Error(`${msg}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
}

const FOLDER = "app://trainsworld/net/";
const DATA = "https://data.anita.garden/trainworld/v1/";
const settings: Record<string, string> = { "tw-files": FOLDER, "tw-data": DATA, "tw-terrain": "https://data.anita.garden/trainworld/terrain/" };
const asked: string[] = [];
Object.assign(globalThis, {
  document: {
    baseURI: "app://trainsworld/",
    querySelector: (s: string) => ({ content: settings[/name="([^"]+)"/.exec(s)![1]] }),
  },
  fetch: async (address: string) => {
    asked.push(address);
    // the street map's first route is refused, so that its second is asked too
    if (address.endsWith("openfreemap.org/planet")) return new Response(null, { status: 204 });
    if (address.endsWith("regions.json")) return new Response(JSON.stringify({ regions: {} }));
    return new Response(JSON.stringify({ tiles: ["https://tiles.openfreemap.org/planet/1/{z}/{x}/{y}.pbf"] }));
  },
});

const { DATA_BASE, TERRAIN_BASE, dataUrl, filesAt } = await import("./dataBase");
const { openMapTiles, TILEJSON_PROTOCOL } = await import("../map/openMapTiles");
const { regionsJson } = await import("../map/regionsJson");
const { mayAsk } = await import("../../../desktop/files.cjs" as string);

const web = "https://tiles.example/{z}/{x}/{y}.png";
eq(filesAt("")(web), web, "no setting");
eq(filesAt(undefined)(web), web, "no meta");
eq(filesAt(FOLDER)(web), `${FOLDER}tiles.example/{z}/{x}/{y}.png`, "setting");
for (const local of ["http://localhost:8800/noritetsu/", "packs/"]) eq(filesAt(FOLDER)(local), local, "local address");

eq(DATA_BASE, `${FOLDER}data.anita.garden/trainworld/v1/`, "DATA_BASE");
eq(TERRAIN_BASE, `${FOLDER}data.anita.garden/trainworld/terrain/`, "TERRAIN_BASE");
eq(dataUrl("nyc.bin"), `${DATA_BASE}nyc.bin`, "dataUrl");

const map = await openMapTiles(`${TILEJSON_PROTOCOL}://planet`);
eq(asked.join(" "), `${FOLDER}tiles.openfreemap.org/planet ${FOLDER}tiles.openfreemap.org//planet`, "street map index");
eq(map.tiles[0], `${FOLDER}tiles.openfreemap.org//planet/1/{z}/{x}/{y}.pbf`, "street map tiles");

const real = await regionsJson();
eq(real?.base, `${FOLDER}data.anita.garden/noritetsu/`, "railways");

for (const address of [...asked, ...map.tiles, dataUrl("nyc.bin"), TERRAIN_BASE]) {
  assert(address.startsWith(FOLDER), `outside the folder: ${address}`);
  const onWeb = "https://" + address.slice(FOLDER.length);
  assert(mayAsk(onWeb), `the window refuses ${onWeb}`);
}
console.log("ok");
export {};
