// docs/ui-windows.md "A new game": the written suggestions name zones of their own country.
export {};

// the city list reads the page's address
(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
const { isCity, zoneCountry } = await import("./cities");
const { NAMED } = await import("./startCities");

for (const [country, ids] of Object.entries(NAMED)) {
  for (const id of ids) {
    if (!isCity(id) || zoneCountry(id) !== country) throw new Error(`${country}: "${id}" is no zone of that country`);
  }
}
