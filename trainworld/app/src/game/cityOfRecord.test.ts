// An achievement record finds its city after a rename (docs/zones.md "Names").
// Run with: npx vite-node src/game/cityOfRecord.test.ts
// cities.ts reads the page's address as it loads
Object.assign(globalThis, { location: { hash: "" } });
const { cityOfRecord } = await import("./cities");

function same(got: unknown, want: unknown, msg: string) {
  if (got !== want) throw new Error(`${msg}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
}

same(cityOfRecord("Krasnodar Municipality")?.name, "Krasnodar", "the registry's name");
same(cityOfRecord("Krasnodar")?.name, "Krasnodar", "the shown name");
same(cityOfRecord("Rotterdam [The Hague]")?.name, "Rotterdam", "a bracketed registry name");
same(cityOfRecord("The Hague"), undefined, "a town's name is no record of a city");
same(cityOfRecord("Yokohama"), undefined, "nor is another's");

// a corridor's record holds station names, which must not be read this way
const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
const corridor = (readFileSync(new URL("./achievements.ts", import.meta.url), "utf8") as string).split("\n").find((l) => l.includes("CORRIDORS.map"))!;
same(corridor.includes("cityShown"), false, "corridor ends are not read as cities");
same(corridor.includes("stationShown"), true, "corridor ends are read as stations");
