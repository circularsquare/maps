// docs/ui-windows.md "A new game" — The new game sheet
(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
const { allRegions, clickRegion, countryAlone, partsOf, pickNames, REAL_REGIONS, REAL_STARTS, widerNetwork } = await import("./realStarts");

function check(ok: boolean, claim: string) {
  if (!ok) throw new Error(claim);
}

const twice = REAL_REGIONS.filter((id, i) => REAL_REGIONS.indexOf(id) !== i);
check(!twice.length, `each region is in one network, not ${twice}`);

const taichung = clickRegion([], "tac");
check(taichung.join() === "tac", "a click adds that region alone");
const two = clickRegion(taichung, "lon");
check(two.join() === "tac,lon", "the next click adds to the pick");
check(clickRegion(two, "tac").join() === "lon", "a second click takes the region out, and the next one is the start");
check(clickRegion(two, "none") === two, "unavailable region leaves pick alone");

const mix = partsOf(["lon", "tai", "tyo"]);
check(mix.map(part => part.row.id).join() === "lon,tw,tyo", "the networks come in the order picked");
check(mix.map(part => part.drop.length).join() === "0,9,0" && !mix[1].drop.includes("tai"), "Taiwan without its nine other regions");
check(mix.map(part => part.name).join() === "London,Taipei,Tokyo", "each network is named by its one region");
check(partsOf(["kao", "lon", "tai"]).map(part => part.name).join() === "Taiwan,London", "two regions of a country go by its name");

const tw = REAL_STARTS.find(row => row.id === "tw")!;
const taiwan = [...tw.regions].reverse();
check(partsOf(taiwan).length === 1 && !partsOf(taiwan)[0].drop.length, "the whole country is one network with nothing left out");
check(countryAlone(taiwan)?.name === "Taiwan" && pickNames(taiwan).length === 1 && !widerNetwork(taiwan), "whole country");
check(!countryAlone([...taiwan, "lon"]) && !countryAlone(["tai"]) && !countryAlone(["lon"]) && !countryAlone([]), "a country alone");
check(pickNames(["lon", ...taiwan]).map(row => row.name).join() === "London,Taiwan", "a whole country in a mix is one name");
check(widerNetwork(["lon", "tac"]) === tw && !widerNetwork(["lon"]), "the rest of a country is offered once a region of it is picked");
const part = ["kao", "tai"];
check(pickNames(part).map(row => row.regions[0]).join() === part.join(), "partial country stays in click order");

const every = allRegions(["tac", "lon"], "tyo");
check(every.length === REAL_REGIONS.length && new Set(every).size === every.length, "Select all picks every built region once");
check(every.slice(0, 4).join() === "tac,lon,tyo,nyc", "the picked ones first, then the start, then the list's order");
check(allRegions([], "mars").join() === REAL_REGIONS.join() && allRegions([], null).join() === REAL_REGIONS.join(), "a start with no network adds none");
export {};
